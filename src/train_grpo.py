"""Stage 3: Async GRPO (RLVR) on PyTRIO with DeepMath-103K.

Uses PyTRIO's built-in `importance_sampling` loss with:
1. Group-relative advantage: adv = reward - mean(group_rewards), skipping degenerate groups.
2. Composite reward tailored to Qwen3.5-4B math errors:
   - Base accuracy: +1.0 if think_closed and \\boxed{} matches, else 0.0
   - Soft Overlong penalty: linear 0 -> -0.5 over last `overlong_cache` tokens (-0.5 if unclosed)
   - Anti-Repetition penalty: linear 0 -> -0.3 when rep_4gram > 0.40
3. System Prompt Dropout (50% empty / 30% short / 20% full) for prompt-agnostic math robustness.
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
import json
from pathlib import Path
import random
import shutil
import time
from typing import Any
import urllib.parse
import urllib.request

from datasets import Dataset, load_dataset
import numpy as np
import pytrio as trio
import swanlab
from tqdm import tqdm

from common import (
    DEFAULT_BASE_MODEL,
    DEFAULT_SYSTEM_PROMPT,
    DEFAULT_SWANLAB_PROJECT,
    SHORT_SYSTEM_PROMPTS,
    await_maybe,
    build_user_messages,
    compute_ngram_repetition,
    extract_boxed,
    extract_think_and_answer,
    grade_math_semantic,
    inspect_qwen_template,
    render_prompt_text,
)


trio.configure(request_timeout_seconds=600)

DEEPMATH_SHARDS = 10


@dataclass(frozen=True)
class MathProblem:
    problem_id: str
    question: str
    answer: str
    difficulty: float | None


@dataclass
class TrajectoryRecord:
    prompt_ids: list[int]
    completion_ids: list[int]
    old_logprobs: list[float]
    think_closed: bool
    has_boxed: bool
    correct: bool
    base_reward: float
    length_penalty: float
    rep_penalty: float
    total_reward: float
    rep_4gram: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Async GRPO math RLVR on PyTRIO (importance_sampling + Soft Overlong + Anti-Rep)."
    )
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument(
        "--init-manifest",
        type=Path,
        default=None,
        help="Optional prior run manifest JSON (e.g. results/runs/r4-e3-40-v2-opsd.json) to warm-start from training_state.",
    )
    parser.add_argument("--init-state-path", default=None)
    parser.add_argument("--lora-rank", type=int, default=32)

    parser.add_argument("--run-name", default="grpo-v1")
    parser.add_argument(
        "--description",
        default="grpo-v1: Stage 3 GRPO from opsd-v2 on DeepMath-103K (importance_sampling + Soft Overlong + Anti-Rep)",
    )
    parser.add_argument("--swanlab-project", default=DEFAULT_SWANLAB_PROJECT)
    parser.add_argument("--swanlab-group", default="grpo-v1")
    parser.add_argument(
        "--swanlab-mode",
        choices=["online", "local", "offline", "disabled"],
        default=None,
    )

    parser.add_argument("--dataset-repo", default="AI-ModelScope/DeepMath-103K")
    parser.add_argument("--dataset-revision", default="master")
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/deepmath"))
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--difficulty-min", type=float, default=3.0)
    parser.add_argument("--difficulty-max", type=float, default=6.5)
    parser.add_argument("--max-answer-chars", type=int, default=32)

    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=3072)
    parser.add_argument("--overlong-cache", type=int, default=1024)
    parser.add_argument("--overlong-penalty-max", type=float, default=0.50)
    parser.add_argument("--rep-threshold", type=float, default=0.40)
    parser.add_argument("--rep-penalty-max", type=float, default=0.30)

    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument(
        "--system-prompt-dropout",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-state", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--manifest-dir", type=Path, default=Path("results/runs"))
    return parser.parse_args()


def shard_name(index: int) -> str:
    return f"data/train-{index:05d}-of-{DEEPMATH_SHARDS:05d}.parquet"


def modelscope_file_url(repo: str, revision: str, file_path: str) -> str:
    namespace, name = repo.split("/", 1)
    query = urllib.parse.urlencode(
        {"Source": "SDK", "Revision": revision, "FilePath": file_path, "View": "False"}
    )
    return f"https://www.modelscope.cn/api/v1/datasets/{namespace}/{name}/repo?{query}"


def download_if_needed(url: str, local_path: Path) -> None:
    if local_path.exists():
        return
    local_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = local_path.with_suffix(local_path.suffix + ".tmp")
    print(f"Downloading {url}\n  -> {local_path}")
    req = urllib.request.Request(url, headers={"User-Agent": "qwen-fable-grpo"})
    with urllib.request.urlopen(req) as resp, tmp_path.open("wb") as out:
        shutil.copyfileobj(resp, out)
    tmp_path.replace(local_path)


def load_deepmath_problems(args: argparse.Namespace) -> list[MathProblem]:
    """Load DeepMath-103K shards from ModelScope (fallback to HF Hub if needed)."""
    ds: Dataset | None = None
    try:
        shard_paths: list[str] = []
        for idx in range(max(1, min(args.num_shards, DEEPMATH_SHARDS))):
            remote = shard_name(idx)
            local = args.dataset_dir / remote
            download_if_needed(
                modelscope_file_url(args.dataset_repo, args.dataset_revision, remote),
                local,
            )
            shard_paths.append(str(local))
        ds = load_dataset(
            "parquet",
            data_files=shard_paths,
            split="train",
            cache_dir=str(args.dataset_dir / ".datasets_cache"),
        )
    except Exception as exc:
        print(f"[WARNING] ModelScope download failed ({exc}); falling back to HF zwhe99/DeepMath-103K...")
        ds = load_dataset("zwhe99/DeepMath-103K", split="train")

    assert isinstance(ds, Dataset)
    print(f"Loaded DeepMath raw rows: {len(ds)}, columns: {ds.column_names}")

    problems: list[MathProblem] = []
    for i, row in enumerate(ds):
        q = str(row.get("question") or row.get("problem") or "").strip()
        ans = str(row.get("final_answer") or row.get("answer") or "").strip()
        if not q or not ans or len(ans) > args.max_answer_chars:
            continue
        if ans.lower() in {"yes", "no", "true", "false"}:
            continue
        diff_raw = row.get("difficulty")
        diff: float | None = None
        if diff_raw is not None:
            try:
                diff = float(diff_raw)
            except (TypeError, ValueError):
                diff = None
        if diff is not None and not (args.difficulty_min <= diff <= args.difficulty_max):
            continue
        problems.append(MathProblem(problem_id=f"dm-{i:06d}", question=q, answer=ans, difficulty=diff))

    if not problems:
        raise ValueError("No valid DeepMath problems matched the difficulty/answer filters.")
    rng = random.Random(args.seed)
    rng.shuffle(problems)
    print(
        f"Filtered DeepMath problems: {len(problems)} "
        f"(difficulty in [{args.difficulty_min}, {args.difficulty_max}])"
    )
    return problems


def compute_overlong_penalty(
    completion_len: int,
    think_closed: bool,
    max_tokens: int,
    overlong_cache: int,
    max_penalty: float,
) -> float:
    if max_penalty <= 0.0:
        return 0.0
    if not think_closed or completion_len >= max_tokens:
        return -float(max_penalty)
    if overlong_cache <= 0:
        return 0.0
    safe_limit = max_tokens - overlong_cache
    if completion_len <= safe_limit:
        return 0.0
    frac = min(1.0, (completion_len - safe_limit) / float(overlong_cache))
    return -float(max_penalty * frac)


def compute_repetition_penalty(
    rep_4gram: float,
    threshold: float,
    max_penalty: float,
) -> float:
    if max_penalty <= 0.0 or rep_4gram <= threshold:
        return 0.0
    span = max(0.25, 1.0 - threshold)
    frac = min(1.0, (rep_4gram - threshold) / span)
    return -float(max_penalty * frac)


def pick_system_prompt(use_dropout: bool, rng: random.Random) -> str:
    if not use_dropout:
        return ""
    r = rng.random()
    if r < 0.50:
        return ""
    if r < 0.80:
        return rng.choice(SHORT_SYSTEM_PROMPTS)
    return DEFAULT_SYSTEM_PROMPT


def build_grpo_datum(
    prompt_ids: list[int],
    completion_ids: list[int],
    old_logprobs: list[float],
    advantage: float,
) -> trio.Datum:
    """Right-shifted importance_sampling Datum with prompt mask = 0."""
    obs_len = len(prompt_ids) - 1
    input_ids = prompt_ids + completion_ids[:-1]
    target_ids = [0] * obs_len + completion_ids
    padded_logprobs = [0.0] * obs_len + old_logprobs
    padded_advantages = [0.0] * obs_len + [float(advantage)] * len(completion_ids)

    if not (len(input_ids) == len(target_ids) == len(padded_logprobs) == len(padded_advantages)):
        raise ValueError("GRPO datum field length mismatch")

    return trio.Datum(
        model_input=trio.ModelInput.from_ints(input_ids),
        loss_fn_inputs={
            "target_tokens": np.asarray(target_ids, dtype=np.int64),
            "logprobs": np.asarray(padded_logprobs, dtype=np.float32),
            "advantages": np.asarray(padded_advantages, dtype=np.float32),
        },
    )


async def rollout_group(
    problem: MathProblem,
    system_prompt: str,
    sampler: Any,
    tokenizer: Any,
    prompt_ends_with_think: bool,
    sampling_params: trio.SamplingParams,
    group_size: int,
    max_tokens: int,
    overlong_cache: int,
    overlong_penalty_max: float,
    rep_threshold: float,
    rep_penalty_max: float,
    sem: asyncio.Semaphore,
) -> list[TrajectoryRecord]:
    user_content = f"{problem.question}\n\nPut your final answer in \\boxed{{}}."
    messages = build_user_messages(system_prompt, user_content)
    prompt_text = render_prompt_text(tokenizer, messages, enable_thinking=True)
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)

    async with sem:
        resp = await await_maybe(
            sampler.sample_async(
                prompt=trio.ModelInput.from_ints(prompt_ids),
                sampling_params=sampling_params,
                num_samples=group_size,
                return_text=True,
            )
        )

    trajectories: list[TrajectoryRecord] = []
    for seq in resp.sequences:
        comp_ids = list(seq.tokens or [])
        raw_lps = list(seq.logprobs or [])
        if len(comp_ids) < 2 or len(raw_lps) != len(comp_ids) or any(v is None for v in raw_lps):
            continue
        raw_text = (seq.text or "").strip()
        think_text, answer_text, closed = extract_think_and_answer(
            raw_text, prompt_ends_with_think=prompt_ends_with_think
        )
        has_boxed = closed and (extract_boxed(answer_text) is not None)
        correct = closed and grade_math_semantic(answer_text, problem.answer)
        rep_4gram = compute_ngram_repetition(think_text, n=4) if think_text else 0.0

        base_reward = 1.0 if correct else 0.0
        len_pen = compute_overlong_penalty(
            len(comp_ids), closed, max_tokens, overlong_cache, overlong_penalty_max
        )
        rep_pen = compute_repetition_penalty(rep_4gram, rep_threshold, rep_penalty_max)
        total_reward = base_reward + len_pen + rep_pen

        trajectories.append(
            TrajectoryRecord(
                prompt_ids=prompt_ids,
                completion_ids=comp_ids,
                old_logprobs=[float(v) for v in raw_lps],
                think_closed=closed,
                has_boxed=has_boxed,
                correct=correct,
                base_reward=base_reward,
                length_penalty=len_pen,
                rep_penalty=rep_pen,
                total_reward=total_reward,
                rep_4gram=rep_4gram,
            )
        )
    return trajectories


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
            raise ValueError(f"No 'training_state_path' found in {args.init_manifest}")
        print(f"Loaded training_state_path from {args.init_manifest}: {init_state_path}")

    problems = load_deepmath_problems(args)

    service_client = trio.ServiceClient()
    if init_state_path:
        print(f"Warm-starting Student from state: {init_state_path}")
        training_client = await service_client.create_training_client_from_state_async(
            path=init_state_path
        )
    else:
        print(f"Creating fresh LoRA TrainingClient for {base_model} (rank={args.lora_rank})")
        training_client = await service_client.create_lora_training_client_async(
            base_model=base_model,
            rank=args.lora_rank,
            train_attn=True,
            train_mlp=True,
        )

    tokenizer = training_client.get_tokenizer()
    template_info = inspect_qwen_template(tokenizer)
    print(f"Tokenizer ready. TemplateInfo={template_info}")

    swanlab_kwargs: dict[str, Any] = {
        "project": args.swanlab_project,
        "name": args.run_name,
        "description": args.description,
        "group": args.swanlab_group,
        "tags": ["qwen3.5-4b", "math", "grpo", "rlvr"],
        "config": {
            "base_model": base_model,
            "init_state_path": init_state_path or "fresh",
            "steps": args.steps,
            "batch_size": args.batch_size,
            "group_size": args.group_size,
            "max_tokens": args.max_tokens,
            "overlong_cache": args.overlong_cache,
            "overlong_penalty_max": args.overlong_penalty_max,
            "rep_threshold": args.rep_threshold,
            "rep_penalty_max": args.rep_penalty_max,
            "difficulty_min": args.difficulty_min,
            "difficulty_max": args.difficulty_max,
            "learning_rate": args.learning_rate,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "system_prompt_dropout": args.system_prompt_dropout,
            "seed": args.seed,
        },
    }
    if args.swanlab_mode:
        swanlab_kwargs["mode"] = args.swanlab_mode
    run = swanlab.init(**swanlab_kwargs)

    sampling_params = trio.SamplingParams(
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        stop=[template_info.eos_token],
    )
    adam_params = trio.AdamParams(
        learning_rate=args.learning_rate,
        beta1=args.beta1,
        beta2=args.beta2,
    )
    sem = asyncio.Semaphore(args.concurrency)
    rng = random.Random(args.seed)
    cursor = 0

    progress = tqdm(range(1, args.steps + 1), desc=f"GRPO ({args.run_name})", unit="step")
    step_history: list[dict[str, float]] = []
    skipped_steps = 0

    for step in progress:
        step_t0 = time.time()
        sampler = await await_maybe(training_client.save_weights_and_get_sampling_client_async())

        batch_specs: list[tuple[MathProblem, str]] = []
        for _ in range(args.batch_size):
            if cursor >= len(problems):
                rng.shuffle(problems)
                cursor = 0
            batch_specs.append((problems[cursor], pick_system_prompt(args.system_prompt_dropout, rng)))
            cursor += 1

        groups = await asyncio.gather(
            *(
                rollout_group(
                    problem=prob,
                    system_prompt=sys_p,
                    sampler=sampler,
                    tokenizer=tokenizer,
                    prompt_ends_with_think=template_info.prompt_ends_with_think,
                    sampling_params=sampling_params,
                    group_size=args.group_size,
                    max_tokens=args.max_tokens,
                    overlong_cache=args.overlong_cache,
                    overlong_penalty_max=args.overlong_penalty_max,
                    rep_threshold=args.rep_threshold,
                    rep_penalty_max=args.rep_penalty_max,
                    sem=sem,
                )
                for prob, sys_p in batch_specs
            )
        )

        all_trajs: list[TrajectoryRecord] = []
        datums: list[trio.Datum] = []
        degenerate_groups = 0

        for grp in groups:
            if len(grp) < 2:
                degenerate_groups += 1
                continue
            all_trajs.extend(grp)
            rewards = np.asarray([tr.total_reward for tr in grp], dtype=np.float64)
            # Skip degenerate group where all rewards are identical.
            if float(rewards.std()) < 1e-6:
                degenerate_groups += 1
                continue
            mean_r = float(rewards.mean())
            for tr in grp:
                adv = float(tr.total_reward - mean_r)
                datums.append(
                    build_grpo_datum(
                        prompt_ids=tr.prompt_ids,
                        completion_ids=tr.completion_ids,
                        old_logprobs=tr.old_logprobs,
                        advantage=adv,
                    )
                )

        trainer_metrics: dict[str, float] = {}
        if datums:
            fb_future = await training_client.forward_backward_async(
                datums,
                loss_fn="importance_sampling",
            )
            opt_future = await training_client.optim_step_async(adam_params)
            fb_result = await fb_future
            await opt_future

            raw_metrics = getattr(fb_result, "metrics", None) or {}
            if isinstance(raw_metrics, dict):
                for k, v in raw_metrics.items():
                    if isinstance(v, (int, float)):
                        trainer_metrics[f"trainer/{k}"] = float(v)
        else:
            skipped_steps += 1
            print(f"\n[Step {step}] All groups degenerate; skipping update.")

        step_elapsed = time.time() - step_t0
        comp_lens = [len(tr.completion_ids) for tr in all_trajs]
        metrics_payload: dict[str, float] = {
            "grpo/degenerate_group_ratio": float(degenerate_groups / max(len(groups), 1)),
            "grpo/train_datums": float(len(datums)),
            "reward/accuracy": float(np.mean([tr.correct for tr in all_trajs])) if all_trajs else 0.0,
            "reward/format_rate": float(np.mean([tr.has_boxed for tr in all_trajs])) if all_trajs else 0.0,
            "reward/think_close_rate": float(np.mean([tr.think_closed for tr in all_trajs])) if all_trajs else 0.0,
            "reward/base_mean": float(np.mean([tr.base_reward for tr in all_trajs])) if all_trajs else 0.0,
            "reward/length_penalty_mean": float(np.mean([tr.length_penalty for tr in all_trajs])) if all_trajs else 0.0,
            "reward/rep_penalty_mean": float(np.mean([tr.rep_penalty for tr in all_trajs])) if all_trajs else 0.0,
            "reward/total_mean": float(np.mean([tr.total_reward for tr in all_trajs])) if all_trajs else 0.0,
            "rollout/mean_completion_tokens": float(np.mean(comp_lens)) if comp_lens else 0.0,
            "rollout/total_completion_tokens": float(sum(comp_lens)),
            "rollout/rep_4gram_mean": float(np.mean([tr.rep_4gram for tr in all_trajs])) if all_trajs else 0.0,
            "time/step_seconds": float(step_elapsed),
            **trainer_metrics,
        }
        swanlab.log(metrics_payload, step=step)
        step_history.append({"step": float(step), **metrics_payload})
        progress.set_postfix(
            acc=f"{metrics_payload['reward/accuracy']:.2%}",
            cls=f"{metrics_payload['reward/think_close_rate']:.2%}",
            deg=f"{degenerate_groups}/{len(groups)}",
            tok=f"{metrics_payload['rollout/mean_completion_tokens']:.0f}",
        )

    print("Saving GRPO sampler weights...")
    sampler_weights = await await_maybe(
        training_client.save_weights_for_sampler_async(name=args.run_name)
    )
    sampler_path = getattr(sampler_weights, "path", str(sampler_weights))

    state_path = None
    if args.save_state:
        print("Saving GRPO resumable training state...")
        saved_state = await await_maybe(
            training_client.save_state_async(name=f"{args.run_name}-state", overwrite=True)
        )
        state_path = getattr(saved_state, "path", str(saved_state))

    elapsed_total = time.time() - start_time
    manifest = {
        "run_name": args.run_name,
        "method": "grpo",
        "swanlab_project": args.swanlab_project,
        "swanlab_run_id": getattr(run, "id", None),
        "base_model": base_model,
        "init_state_path": init_state_path,
        "sampler_weights_path": sampler_path,
        "training_state_path": state_path,
        "steps": args.steps,
        "skipped_steps": skipped_steps,
        "batch_size": args.batch_size,
        "group_size": args.group_size,
        "max_tokens": args.max_tokens,
        "overlong_cache": args.overlong_cache,
        "overlong_penalty_max": args.overlong_penalty_max,
        "learning_rate": args.learning_rate,
        "first_step_metrics": step_history[0] if step_history else None,
        "last_step_metrics": step_history[-1] if step_history else None,
        "elapsed_seconds": round(elapsed_total, 2),
    }
    args.manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.manifest_dir / f"{args.run_name}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== GRPO Training Complete ===")
    print(f"Sampler weights path : {sampler_path}")
    print(f"Training state path  : {state_path}")
    print(f"Run manifest         : {manifest_path}")
    print(f"Total elapsed        : {elapsed_total:.1f}s (skipped steps: {skipped_steps})")

    swanlab.finish()


if __name__ == "__main__":
    asyncio.run(main())
