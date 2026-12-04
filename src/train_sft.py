"""Async PyTRIO LoRA SFT for distilling Claude Fable pure-CoT into Qwen3.5-4B.

Supports:
- E1a: Uniform assistant-only SFT (--think-weight 1.0 --answer-weight 1.0)
- E1b: Think/Answer differential-weight SFT (--think-weight 0.5 --answer-weight 1.0)
- Separate train/val tracking for total, think-only, and answer-only NLL in SwanLab
- Saves both sampler_weights (for eval) and training_state (for Phase 2 OPSD/OPD resume)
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
    TemplateInfo,
    await_maybe,
    build_sft_segments,
    build_user_messages,
    inspect_qwen_template,
    weighted_nll,
)


trio.configure(request_timeout_seconds=600)


@dataclass
class EncodedExample:
    datum: trio.Datum
    full_tokens: list[int]
    full_weights: np.ndarray
    full_think_mask: np.ndarray
    full_answer_mask: np.ndarray
    shifted_think_mask: np.ndarray
    shifted_answer_mask: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Async PyTRIO LoRA SFT for Qwen3.5-4B on curated Claude Fable pure-CoT data."
    )
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--train-file", type=Path, default=Path("data/processed/train.jsonl"))
    parser.add_argument("--val-file", type=Path, default=Path("data/processed/val.jsonl"))
    parser.add_argument("--run-name", default="e1a-sft-fable-uniform")
    parser.add_argument("--description", default="Phase 1 minimal closed-loop CoT SFT on Qwen3.5-4B")
    parser.add_argument("--swanlab-project", default=DEFAULT_SWANLAB_PROJECT)
    parser.add_argument("--swanlab-group", default="phase1-minimal-loop")
    parser.add_argument(
        "--swanlab-mode",
        choices=["online", "local", "offline", "disabled"],
        default=None,
    )
    parser.add_argument("--num-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--max-length", type=int, default=6144)
    parser.add_argument("--think-weight", type=float, default=1.0)
    parser.add_argument("--answer-weight", type=float, default=1.0)
    parser.add_argument("--eval-every-steps", type=int, default=50)
    parser.add_argument("--eval-max-samples", type=int, default=64)
    parser.add_argument("--max-in-flight", type=int, default=4)
    parser.add_argument("--max-train-examples", type=int, default=0)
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


def encode_dataset(
    rows: list[dict[str, Any]],
    tokenizer: Any,
    template_info: TemplateInfo,
    max_length: int,
    think_weight: float,
    answer_weight: float,
) -> tuple[list[EncodedExample], int]:
    encoded: list[EncodedExample] = []
    dropped_over_len = 0

    for row in tqdm(rows, desc="Encoding Datums", unit="sample"):
        prompt_messages = build_user_messages(row.get("system", ""), row["prompt"])
        tokens, weights, think_mask, answer_mask = build_sft_segments(
            tokenizer=tokenizer,
            prompt_messages=prompt_messages,
            reasoning=row["reasoning"],
            answer=row["answer"],
            template_info=template_info,
            think_weight=think_weight,
            answer_weight=answer_weight,
        )
        # Never truncate mid-CoT; drop if over max_length.
        if len(tokens) > max_length or len(tokens) < 2 or sum(weights[1:]) <= 0:
            dropped_over_len += 1
            continue

        datum = trio.Datum(
            model_input=trio.ModelInput.from_ints(tokens=tokens[:-1]),
            loss_fn_inputs={
                "target_tokens": np.asarray(tokens[1:], dtype=np.int32),
                "weights": np.asarray(weights[1:], dtype=np.float32),
            },
        )
        encoded.append(
            EncodedExample(
                datum=datum,
                full_tokens=tokens,
                full_weights=np.asarray(weights, dtype=np.float32),
                full_think_mask=np.asarray(think_mask, dtype=np.float32),
                full_answer_mask=np.asarray(answer_mask, dtype=np.float32),
                shifted_think_mask=np.asarray(think_mask[1:], dtype=np.float32),
                shifted_answer_mask=np.asarray(answer_mask[1:], dtype=np.float32),
            )
        )
    return encoded, dropped_over_len


async def evaluate_validation_nll(
    training_client: Any,
    val_examples: list[EncodedExample],
    concurrency: int = 8,
) -> dict[str, float]:
    """Compute held-out validation NLL (overall / think / answer) via compute_logprobs_async."""
    if not val_examples:
        return {}

    sampler = await await_maybe(training_client.save_weights_and_get_sampling_client_async())
    sem = asyncio.Semaphore(concurrency)

    async def score_one(ex: EncodedExample) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        async with sem:
            all_lps = await await_maybe(
                sampler.compute_logprobs_async(trio.ModelInput.from_ints(ex.full_tokens))
            )
        # all_lps[0] is None; align indices [1:] with full_tokens[1:]
        valid_lps = np.asarray(
            [0.0 if v is None else float(v) for v in all_lps[1:]],
            dtype=np.float64,
        )
        return (
            valid_lps,
            ex.full_weights[1:].astype(np.float64),
            ex.full_think_mask[1:].astype(np.float64),
            ex.full_answer_mask[1:].astype(np.float64),
        )

    scored = await asyncio.gather(*(score_one(ex) for ex in val_examples))
    lps = np.concatenate([s[0] for s in scored])
    ws = np.concatenate([s[1] for s in scored])
    tmask = np.concatenate([s[2] for s in scored])
    amask = np.concatenate([s[3] for s in scored])

    metrics: dict[str, float] = {}
    val_loss = weighted_nll(lps, ws)
    val_think = weighted_nll(lps, tmask)
    val_answer = weighted_nll(lps, amask)
    if val_loss is not None:
        metrics["val/loss"] = val_loss
    if val_think is not None:
        metrics["val/think_loss"] = val_think
    if val_answer is not None:
        metrics["val/answer_loss"] = val_answer
    return metrics


async def main() -> None:
    args = parse_args()
    start_time = time.time()

    train_rows = load_jsonl(args.train_file)
    val_rows = load_jsonl(args.val_file) if args.val_file.exists() else []
    if args.max_train_examples > 0:
        train_rows = train_rows[: args.max_train_examples]
    if args.eval_max_samples > 0:
        val_rows = val_rows[: args.eval_max_samples]

    service_client = trio.ServiceClient()
    if hasattr(service_client, "get_server_capabilities_async"):
        try:
            caps = await service_client.get_server_capabilities_async()
            supported = [m.model_name for m in caps.supported_models]
            if supported and args.base_model not in supported:
                print(
                    f"[WARNING] {args.base_model} not listed in supported_models: {supported}"
                )
        except Exception as exc:
            print(f"[INFO] Skipping supported_models check: {exc}")

    print(f"Creating LoRA training client for {args.base_model} (rank={args.lora_rank})...")
    training_client = await service_client.create_lora_training_client_async(
        base_model=args.base_model,
        rank=args.lora_rank,
        train_attn=True,
        train_mlp=True,
    )
    tokenizer = training_client.get_tokenizer()
    template_info = inspect_qwen_template(tokenizer)
    print(f"Tokenizer ready. TemplateInfo={template_info}")

    train_examples, train_dropped = encode_dataset(
        train_rows, tokenizer, template_info, args.max_length, args.think_weight, args.answer_weight
    )
    val_examples, val_dropped = encode_dataset(
        val_rows, tokenizer, template_info, args.max_length, args.think_weight, args.answer_weight
    )
    if not train_examples:
        raise ValueError("No valid training examples after encoding.")
    print(
        f"Encoded train={len(train_examples)} (dropped={train_dropped}), "
        f"val={len(val_examples)} (dropped={val_dropped})"
    )

    steps_per_epoch = (len(train_examples) + args.batch_size - 1) // args.batch_size
    total_steps = args.num_epochs * steps_per_epoch

    swanlab_kwargs: dict[str, Any] = {
        "project": args.swanlab_project,
        "name": args.run_name,
        "description": args.description,
        "group": args.swanlab_group,
        "tags": ["qwen3.5-4b", "fable-cot", "sft", "phase1"],
        "config": {
            "base_model": args.base_model,
            "train_file": str(args.train_file),
            "val_file": str(args.val_file),
            "num_epochs": args.num_epochs,
            "batch_size": args.batch_size,
            "lora_rank": args.lora_rank,
            "learning_rate": args.learning_rate,
            "max_length": args.max_length,
            "think_weight": args.think_weight,
            "answer_weight": args.answer_weight,
            "num_train_examples": len(train_examples),
            "num_val_examples": len(val_examples),
            "total_steps": total_steps,
            "seed": args.seed,
        },
    }
    if args.swanlab_mode:
        swanlab_kwargs["mode"] = args.swanlab_mode

    run = swanlab.init(**swanlab_kwargs)

    # Step-0 validation baseline before any gradient updates.
    best_val_loss = float("inf")
    val_history: list[dict[str, Any]] = []
    if val_examples:
        print("Running step-0 validation NLL...")
        step0_val = await evaluate_validation_nll(training_client, val_examples)
        if step0_val:
            swanlab.log(step0_val, step=0)
            best_val_loss = min(best_val_loss, step0_val.get("val/loss", float("inf")))
            val_history.append({"step": 0, **step0_val})
            print(f"[Step 0] {step0_val}")

    rng = random.Random(args.seed)
    progress = tqdm(total=total_steps, desc=f"Async SFT ({args.run_name})", unit="step")
    last_train_metrics: dict[str, float] = {}
    first_train_loss: float | None = None
    global_step = 0

    for epoch in range(args.num_epochs):
        order = list(range(len(train_examples)))
        rng.shuffle(order)
        in_flight: list[asyncio.Task[None]] = []

        for start in range(0, len(order), args.batch_size):
            batch_indices = order[start : start + args.batch_size]
            batch_exs = [train_examples[i] for i in batch_indices]
            batch_datums = [ex.datum for ex in batch_exs]
            global_step += 1
            step_now = global_step
            t0 = time.time()

            fwdbwd_future = await training_client.forward_backward_async(
                batch_datums, "cross_entropy"
            )
            optim_future = await training_client.optim_step_async(
                trio.AdamParams(learning_rate=args.learning_rate)
            )

            async def finalize_step(
                fb_fut: Any,
                opt_fut: Any,
                exs: list[EncodedExample],
                step_id: int,
                ep_idx: int,
                submit_ts: float,
            ) -> None:
                nonlocal first_train_loss, last_train_metrics
                fb_result = await fb_fut
                await opt_fut
                elapsed = time.time() - submit_ts

                lps = np.concatenate(
                    [np.asarray(out["logprobs"].tolist(), dtype=np.float64) for out in fb_result.loss_fn_outputs]
                )
                ws = np.concatenate(
                    [np.asarray(ex.datum.loss_fn_inputs["weights"].tolist(), dtype=np.float64) for ex in exs]
                )
                tmask = np.concatenate([ex.shifted_think_mask.astype(np.float64) for ex in exs])
                amask = np.concatenate([ex.shifted_answer_mask.astype(np.float64) for ex in exs])

                loss = weighted_nll(lps, ws)
                think_loss = weighted_nll(lps, tmask)
                answer_loss = weighted_nll(lps, amask)

                payload: dict[str, float] = {
                    "train/epoch": float(ep_idx + 1),
                    "train/tokens_per_batch": float(sum(len(ex.full_tokens) for ex in exs)),
                    "train/step_time_sec": float(elapsed),
                }
                if loss is not None:
                    payload["train/loss"] = loss
                    if first_train_loss is None:
                        first_train_loss = loss
                if think_loss is not None:
                    payload["train/think_loss"] = think_loss
                if answer_loss is not None:
                    payload["train/answer_loss"] = answer_loss

                last_train_metrics = payload
                swanlab.log(payload, step=step_id)
                progress.update(1)
                if loss is not None:
                    progress.set_postfix(
                        ep=f"{ep_idx + 1}/{args.num_epochs}",
                        loss=f"{loss:.4f}",
                        think=f"{think_loss:.4f}" if think_loss is not None else "-",
                        ans=f"{answer_loss:.4f}" if answer_loss is not None else "-",
                    )

            in_flight.append(
                asyncio.create_task(
                    finalize_step(fwdbwd_future, optim_future, batch_exs, step_now, epoch, t0)
                )
            )

            # Drain in-flight tasks periodically to bound concurrency or before validation.
            need_eval = (
                bool(val_examples)
                and args.eval_every_steps > 0
                and step_now % args.eval_every_steps == 0
                and step_now < total_steps
            )
            if len(in_flight) >= args.max_in_flight or need_eval:
                await asyncio.gather(*in_flight)
                in_flight.clear()

            if need_eval:
                val_metrics = await evaluate_validation_nll(training_client, val_examples)
                if val_metrics:
                    swanlab.log(val_metrics, step=step_now)
                    best_val_loss = min(best_val_loss, val_metrics.get("val/loss", float("inf")))
                    val_history.append({"step": step_now, **val_metrics})
                    print(f"\n[Step {step_now}] {val_metrics}")

        if in_flight:
            await asyncio.gather(*in_flight)
            in_flight.clear()

    progress.close()

    # Final validation after training completes.
    final_val_metrics: dict[str, float] = {}
    if val_examples:
        print("Running final validation NLL...")
        final_val_metrics = await evaluate_validation_nll(training_client, val_examples)
        if final_val_metrics:
            swanlab.log(final_val_metrics, step=global_step)
            best_val_loss = min(best_val_loss, final_val_metrics.get("val/loss", float("inf")))
            val_history.append({"step": global_step, **final_val_metrics})
            print(f"[Final Step {global_step}] {final_val_metrics}")

    print("Saving sampler weights...")
    sampler_weights = await await_maybe(
        training_client.save_weights_for_sampler_async(name=args.run_name)
    )
    sampler_path = getattr(sampler_weights, "path", str(sampler_weights))

    state_path = None
    if args.save_state:
        print("Saving resumable training state...")
        state_name = f"{args.run_name}-state"
        saved_state = await await_maybe(
            training_client.save_state_async(name=state_name, overwrite=True)
        )
        state_path = getattr(saved_state, "path", str(saved_state))

    elapsed_total = time.time() - start_time
    manifest = {
        "run_name": args.run_name,
        "swanlab_project": args.swanlab_project,
        "swanlab_run_id": getattr(run, "id", None),
        "base_model": args.base_model,
        "sampler_weights_path": sampler_path,
        "training_state_path": state_path,
        "num_train_examples": len(train_examples),
        "num_val_examples": len(val_examples),
        "total_steps": global_step,
        "think_weight": args.think_weight,
        "answer_weight": args.answer_weight,
        "first_train_loss": first_train_loss,
        "last_train_metrics": last_train_metrics,
        "best_val_loss": None if best_val_loss == float("inf") else best_val_loss,
        "final_val_metrics": final_val_metrics,
        "val_history": val_history,
        "elapsed_seconds": round(elapsed_total, 2),
    }
    args.manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.manifest_dir / f"{args.run_name}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Training Complete ===")
    print(f"Sampler weights path : {sampler_path}")
    print(f"Training state path  : {state_path}")
    print(f"Run manifest         : {manifest_path}")
    print(f"Total elapsed        : {elapsed_total:.1f}s")

    swanlab.finish()


if __name__ == "__main__":
    asyncio.run(main())
