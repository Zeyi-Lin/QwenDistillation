"""Phase 2: Async On-Policy Self-Distillation (OPSD) on PyTRIO for Qwen3.5-4B.

Core mechanism (per PyTRIO OPSD reference + pointwise KL clipping):
- Student: Qwen/Qwen3.5-4B LoRA (either fresh E2-OPSD or resumed from E1a state for E3-OPSD),
  sees ONLY the problem prompt and generates on-policy completions.
- Frozen Teacher: Step-0 base Qwen/Qwen3.5-4B SamplingClient (never updated),
  sees problem + Claude Fable reference reasoning & answer as privileged context,
  and computes per-token logprobs on Student's exact completion tokens.
- Objective: importance_sampling with clipped per-token reverse-KL advantages:
      reverse_kl = student_logprob - teacher_logprob
      advantage  = -kl_penalty_coef * clip(reverse_kl, -kl_clip, kl_clip)
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
import json
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import pytrio as trio
import swanlab
from tqdm import tqdm

from common import (
    DEFAULT_BASE_MODEL,
    DEFAULT_SWANLAB_PROJECT,
    await_maybe,
    build_user_messages,
    inspect_qwen_template,
    render_prompt_text,
)


trio.configure(request_timeout_seconds=600)


@dataclass(frozen=True)
class OPSDPromptPair:
    row_id: str
    domain: str
    student_prompt_ids: list[int]
    teacher_prompt_ids: list[int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Async OPSD (On-Policy Self-Distillation) on PyTRIO using Claude Fable CoT as privileged context."
    )
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument(
        "--init-manifest",
        type=Path,
        default=None,
        help="Optional SFT run manifest JSON (e.g. results/runs/e1a-sft-fable-uniform.json) to warm-start Student from saved training_state.",
    )
    parser.add_argument(
        "--init-state-path",
        default=None,
        help="Optional explicit PyTRIO training_state path to warm-start Student (overrides --init-manifest).",
    )
    parser.add_argument("--train-file", type=Path, default=Path("data/processed/train.jsonl"))
    parser.add_argument("--run-name", default="e3-opsd-from-e1a")
    parser.add_argument(
        "--description",
        default="Phase 2 OPSD warm-started from E1a with Fable CoT privileged Teacher and clipped reverse-KL",
    )
    parser.add_argument("--swanlab-project", default=DEFAULT_SWANLAB_PROJECT)
    parser.add_argument("--swanlab-group", default="phase2-opsd")
    parser.add_argument(
        "--swanlab-mode",
        choices=["online", "local", "offline", "disabled"],
        default=None,
    )
    parser.add_argument("--lora-rank", type=int, default=32, help="Used only when starting fresh without init state.")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=2)
    parser.add_argument("--max-completion-tokens", type=int, default=2048)
    parser.add_argument("--max-total-tokens", type=int, default=8192)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--kl-penalty-coef", type=float, default=0.5)
    parser.add_argument("--kl-clip", type=float, default=5.0)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument(
        "--max-len-growth-ratio",
        type=float,
        default=1.25,
        help="Rolling 5-step completion length growth threshold over initial 5 steps to guard against verbose Teacher pullback.",
    )
    parser.add_argument(
        "--early-stop-on-len-drift",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Stop OPSD cleanly and save weights if rolling completion length exceeds max_len_growth_ratio after step 15.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-state", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--manifest-dir", type=Path, default=Path("results/runs"))
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_privileged_user_prompt(row: dict[str, Any]) -> str:
    return (
        f"{row['prompt'].strip()}\n\n"
        "[Privileged Reference Solution — use this to verify correctness and concise reasoning; "
        "do not mention the reference explicitly.]\n"
        f"<reference_reasoning>\n{row['reasoning'].strip()}\n</reference_reasoning>\n"
        f"<reference_answer>\n{row['answer'].strip()}\n</reference_answer>"
    )


def build_prompt_pairs(
    rows: list[dict[str, Any]],
    tokenizer: Any,
    max_completion_tokens: int,
    max_total_tokens: int,
) -> tuple[list[OPSDPromptPair], int]:
    pairs: list[OPSDPromptPair] = []
    skipped = 0
    for row in tqdm(rows, desc="Preparing OPSD prompts", unit="row"):
        student_msgs = build_user_messages(row.get("system", ""), row["prompt"])
        teacher_msgs = build_user_messages(row.get("system", ""), build_privileged_user_prompt(row))
        student_text = render_prompt_text(tokenizer, student_msgs, enable_thinking=True)
        teacher_text = render_prompt_text(tokenizer, teacher_msgs, enable_thinking=True)
        student_ids = tokenizer.encode(student_text, add_special_tokens=False)
        teacher_ids = tokenizer.encode(teacher_text, add_special_tokens=False)
        if not student_ids or not teacher_ids:
            skipped += 1
            continue
        if len(teacher_ids) + max_completion_tokens > max_total_tokens:
            skipped += 1
            continue
        pairs.append(
            OPSDPromptPair(
                row_id=str(row.get("id", "")),
                domain=str(row.get("domain", "general")),
                student_prompt_ids=student_ids,
                teacher_prompt_ids=teacher_ids,
            )
        )
    return pairs, skipped


def build_opsd_datum(
    student_prompt_ids: list[int],
    completion_ids: list[int],
    student_old_logprobs: list[float],
    advantages: list[float],
) -> trio.Datum:
    """Right-shifted importance_sampling Datum (completion-only mask)."""
    prompt_loss_len = len(student_prompt_ids) - 1
    input_ids = student_prompt_ids + completion_ids[:-1]
    target_ids = [0] * prompt_loss_len + completion_ids
    padded_logprobs = [0.0] * prompt_loss_len + student_old_logprobs
    padded_advantages = [0.0] * prompt_loss_len + advantages

    if not (len(input_ids) == len(target_ids) == len(padded_logprobs) == len(padded_advantages)):
        raise ValueError("OPSD datum fields length mismatch")

    return trio.Datum(
        model_input=trio.ModelInput.from_ints(input_ids),
        loss_fn_inputs={
            "target_tokens": np.asarray(target_ids, dtype=np.int64),
            "logprobs": np.asarray(padded_logprobs, dtype=np.float32),
            "advantages": np.asarray(padded_advantages, dtype=np.float32),
        },
    )


async def rollout_and_score_pair(
    pair: OPSDPromptPair,
    student_sampler: Any,
    teacher_client: Any,
    sampling_params: trio.SamplingParams,
    group_size: int,
    kl_penalty_coef: float,
    kl_clip: float,
    sem: asyncio.Semaphore,
) -> list[tuple[trio.Datum, np.ndarray, np.ndarray, np.ndarray]]:
    """Sample Student completions on-policy, then score exact same tokens with Privileged Teacher."""
    async with sem:
        sample_resp = await await_maybe(
            student_sampler.sample_async(
                prompt=trio.ModelInput.from_ints(pair.student_prompt_ids),
                sampling_params=sampling_params,
                num_samples=group_size,
                return_text=False,
            )
        )

    results: list[tuple[trio.Datum, np.ndarray, np.ndarray, np.ndarray]] = []
    for seq in sample_resp.sequences:
        completion_ids = list(seq.tokens or [])
        raw_student_lps = list(seq.logprobs or [])
        if (
            len(completion_ids) < 2
            or len(raw_student_lps) != len(completion_ids)
            or any(v is None for v in raw_student_lps)
        ):
            continue

        all_teacher_ids = pair.teacher_prompt_ids + completion_ids
        async with sem:
            all_teacher_lps = await await_maybe(
                teacher_client.compute_logprobs_async(trio.ModelInput.from_ints(all_teacher_ids))
            )
        teacher_lps_raw = all_teacher_lps[len(pair.teacher_prompt_ids) :]
        if len(teacher_lps_raw) != len(completion_ids) or any(v is None for v in teacher_lps_raw):
            continue

        s_lp = np.asarray([float(v) for v in raw_student_lps], dtype=np.float32)
        t_lp = np.asarray([float(v) for v in teacher_lps_raw], dtype=np.float32)
        rev_kl = s_lp - t_lp
        clipped_kl = np.clip(rev_kl, -kl_clip, kl_clip)
        advantages = -kl_penalty_coef * clipped_kl

        datum = build_opsd_datum(
            student_prompt_ids=pair.student_prompt_ids,
            completion_ids=completion_ids,
            student_old_logprobs=s_lp.tolist(),
            advantages=advantages.tolist(),
        )
        results.append((datum, rev_kl, clipped_kl, advantages))

    return results


async def main() -> None:
    args = parse_args()
    start_time = time.time()

    init_state_path = args.init_state_path
    base_model = args.base_model
    if not init_state_path and args.init_manifest is not None:
        if not args.init_manifest.exists():
            raise FileNotFoundError(f"Init manifest not found: {args.init_manifest}")
        init_manifest = json.loads(args.init_manifest.read_text(encoding="utf-8"))
        init_state_path = init_manifest.get("training_state_path")
        if init_manifest.get("base_model") and base_model == DEFAULT_BASE_MODEL:
            base_model = init_manifest["base_model"]
        if not init_state_path:
            raise ValueError(f"No 'training_state_path' in {args.init_manifest}")
        print(f"Loaded training_state_path from {args.init_manifest}: {init_state_path}")

    service_client = trio.ServiceClient()
    if init_state_path:
        print(f"Warm-starting Student TrainingClient from state: {init_state_path}")
        training_client = await service_client.create_training_client_from_state_async(
            path=init_state_path
        )
    else:
        print(f"Creating fresh Student LoRA TrainingClient for {base_model} (rank={args.lora_rank})")
        training_client = await service_client.create_lora_training_client_async(
            base_model=base_model,
            rank=args.lora_rank,
            train_attn=True,
            train_mlp=True,
        )

    # Frozen step-0 base model serves as the Privileged Teacher (never updated).
    print(f"Creating frozen step-0 Privileged Teacher SamplingClient for {base_model}...")
    teacher_client = await service_client.create_sampling_client_async(base_model=base_model)

    tokenizer = training_client.get_tokenizer()
    template_info = inspect_qwen_template(tokenizer)
    stop_tokens = [template_info.eos_token]
    print(f"Tokenizer ready. TemplateInfo={template_info}")

    rows = load_jsonl(args.train_file)
    prompt_pairs, skipped = build_prompt_pairs(
        rows,
        tokenizer=tokenizer,
        max_completion_tokens=args.max_completion_tokens,
        max_total_tokens=args.max_total_tokens,
    )
    if not prompt_pairs:
        raise ValueError("No valid prompt pairs left for OPSD after max_total_tokens filtering.")
    print(f"OPSD prompt pool ready: {len(prompt_pairs)} usable (skipped={skipped})")

    rng = random.Random(args.seed)
    rng.shuffle(prompt_pairs)

    swanlab_kwargs: dict[str, Any] = {
        "project": args.swanlab_project,
        "name": args.run_name,
        "description": args.description,
        "group": args.swanlab_group,
        "tags": ["qwen3.5-4b", "fable-cot", "opsd", "phase2"],
        "config": {
            "base_model": base_model,
            "init_state_path": init_state_path or "fresh",
            "train_file": str(args.train_file),
            "steps": args.steps,
            "batch_size": args.batch_size,
            "group_size": args.group_size,
            "max_completion_tokens": args.max_completion_tokens,
            "max_total_tokens": args.max_total_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "kl_penalty_coef": args.kl_penalty_coef,
            "kl_clip": args.kl_clip,
            "learning_rate": args.learning_rate,
            "beta1": args.beta1,
            "beta2": args.beta2,
            "usable_prompt_pool": len(prompt_pairs),
            "seed": args.seed,
        },
    }
    if args.swanlab_mode:
        swanlab_kwargs["mode"] = args.swanlab_mode
    run = swanlab.init(**swanlab_kwargs)

    sampling_params = trio.SamplingParams(
        max_tokens=args.max_completion_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        stop=stop_tokens,
    )
    adam_params = trio.AdamParams(
        learning_rate=args.learning_rate,
        beta1=args.beta1,
        beta2=args.beta2,
    )
    sem = asyncio.Semaphore(args.concurrency)

    cursor = 0
    step_history: list[dict[str, float]] = []
    progress = tqdm(range(1, args.steps + 1), desc=f"OPSD ({args.run_name})", unit="step")

    for step in progress:
        step_t0 = time.time()

        # Select batch of prompts (reshuffle on wrap-around).
        batch_pairs: list[OPSDPromptPair] = []
        for _ in range(args.batch_size):
            if cursor >= len(prompt_pairs):
                rng.shuffle(prompt_pairs)
                cursor = 0
            batch_pairs.append(prompt_pairs[cursor])
            cursor += 1

        # Refresh on-policy Student sampler every step.
        student_sampler = await await_maybe(
            training_client.save_weights_and_get_sampling_client_async()
        )

        # Concurrently roll out Student & score with frozen Privileged Teacher.
        nested_results = await asyncio.gather(
            *(
                rollout_and_score_pair(
                    pair=pair,
                    student_sampler=student_sampler,
                    teacher_client=teacher_client,
                    sampling_params=sampling_params,
                    group_size=args.group_size,
                    kl_penalty_coef=args.kl_penalty_coef,
                    kl_clip=args.kl_clip,
                    sem=sem,
                )
                for pair in batch_pairs
            )
        )

        flat_results = [item for group in nested_results for item in group]
        if not flat_results:
            print(f"[Step {step}] Warning: 0 valid trajectories produced; skipping update.")
            continue

        datums = [item[0] for item in flat_results]
        all_rev_kl = np.concatenate([item[1] for item in flat_results])
        all_clipped_kl = np.concatenate([item[2] for item in flat_results])
        all_adv = np.concatenate([item[3] for item in flat_results])
        comp_lengths = [len(item[1]) for item in flat_results]
        total_comp_tokens = int(sum(comp_lengths))
        clipped_frac = float(np.mean(np.abs(all_rev_kl) > args.kl_clip))

        fwd_bwd_future = await training_client.forward_backward_async(
            datums,
            loss_fn="importance_sampling",
        )
        optim_future = await training_client.optim_step_async(adam_params)
        fwd_bwd_result = await fwd_bwd_future
        await optim_future

        step_elapsed = time.time() - step_t0
        metrics_payload: dict[str, float] = {
            "opd/reverse_kl_mean": float(np.mean(all_rev_kl)),
            "opd/reverse_kl_std": float(np.std(all_rev_kl)),
            "opd/reverse_kl_clipped_mean": float(np.mean(all_clipped_kl)),
            "opd/reverse_kl_clipped_frac": clipped_frac,
            "opd/advantage_mean": float(np.mean(all_adv)),
            "data/datums": float(len(datums)),
            "data/completion_tokens_mean": float(np.mean(comp_lengths)),
            "data/completion_tokens_total": float(total_comp_tokens),
            "data/completion_tokens_per_second": float(total_comp_tokens / max(step_elapsed, 1e-6)),
            "time/step_elapsed_time": float(step_elapsed),
        }
        raw_trainer_metrics = getattr(fwd_bwd_result, "metrics", None) or {}
        if isinstance(raw_trainer_metrics, dict):
            for k, v in raw_trainer_metrics.items():
                if isinstance(v, (int, float)):
                    metrics_payload[f"trainer/{k}"] = float(v)

        swanlab.log(metrics_payload, step=step)
        step_history.append({"step": float(step), **metrics_payload})
        progress.set_postfix(
            kl=f"{metrics_payload['opd/reverse_kl_mean']:.3f}",
            tok=f"{metrics_payload['data/completion_tokens_mean']:.0f}",
            clip=f"{clipped_frac:.2%}",
        )

        # Length-drift guard against Verbose Step-0 Teacher pullback.
        if len(step_history) >= 15:
            init_len = float(np.mean([h["data/completion_tokens_mean"] for h in step_history[:5]]))
            recent_len = float(np.mean([h["data/completion_tokens_mean"] for h in step_history[-5:]]))
            ratio = recent_len / max(init_len, 1.0)
            swanlab.log({"data/len_growth_ratio": ratio}, step=step)
            if ratio > args.max_len_growth_ratio:
                print(
                    f"\n[Step {step}] Length-drift guard triggered: recent_5_avg={recent_len:.1f} vs "
                    f"init_5_avg={init_len:.1f} (ratio={ratio:.2f} > {args.max_len_growth_ratio:.2f})."
                )
                if args.early_stop_on_len_drift:
                    print("Stopping OPSD early to preserve concise CoT sweet spot.")
                    break

    print("Saving OPSD sampler weights...")
    sampler_weights = await await_maybe(
        training_client.save_weights_for_sampler_async(name=args.run_name)
    )
    sampler_path = getattr(sampler_weights, "path", str(sampler_weights))

    state_path = None
    if args.save_state:
        print("Saving OPSD resumable training state...")
        saved_state = await await_maybe(
            training_client.save_state_async(name=f"{args.run_name}-state", overwrite=True)
        )
        state_path = getattr(saved_state, "path", str(saved_state))

    elapsed_total = time.time() - start_time
    manifest = {
        "run_name": args.run_name,
        "method": "opsd",
        "swanlab_project": args.swanlab_project,
        "swanlab_run_id": getattr(run, "id", None),
        "base_model": base_model,
        "init_state_path": init_state_path,
        "sampler_weights_path": sampler_path,
        "training_state_path": state_path,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "group_size": args.group_size,
        "kl_penalty_coef": args.kl_penalty_coef,
        "kl_clip": args.kl_clip,
        "learning_rate": args.learning_rate,
        "first_step_metrics": step_history[0] if step_history else None,
        "last_step_metrics": step_history[-1] if step_history else None,
        "elapsed_seconds": round(elapsed_total, 2),
    }
    args.manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.manifest_dir / f"{args.run_name}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== OPSD Training Complete ===")
    print(f"Sampler weights path : {sampler_path}")
    print(f"Training state path  : {state_path}")
    print(f"Run manifest         : {manifest_path}")
    print(f"Total elapsed        : {elapsed_total:.1f}s")

    swanlab.finish()


if __name__ == "__main__":
    asyncio.run(main())
