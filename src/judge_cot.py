"""Blind randomized A/B 4-dimension LLM-as-a-Judge for CoT quality using PyTRIO.

Evaluates two predictions.jsonl files on 4 CoT quality dimensions (1-5 scale):
1. clarity       : Problem decomposition clarity
2. verification  : Effective self-verification & backtracking (vs useless looping)
3. faithfulness  : Consistency between <think> trace and final answer
4. conciseness   : Non-redundancy & signal-to-noise ratio
Plus pairwise overall winner (A / B / tie), with random per-item A/B swapping to eliminate position bias.
"""

from __future__ import annotations

import argparse
import asyncio
from collections import defaultdict
import json
from pathlib import Path
import random
import re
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
    inspect_qwen_template,
    render_prompt_text,
)


trio.configure(request_timeout_seconds=600)


PREFERRED_JUDGES = (
    "Qwen/Qwen3.8-27B",
    "Qwen/Qwen3.6-27B",
    "Qwen/Qwen3.5-27B",
    "Qwen/Qwen3-32B",
    "Qwen/Qwen3-30B-A3B",
    "Qwen/Qwen3.5-9B",
    "Qwen/Qwen3-8B",
)

JUDGE_PROMPT_TEMPLATE = """You are an impartial, strict expert evaluator comparing the Chain-of-Thought (<think>) and final answer quality of two AI assistants (Assistant A and Assistant B) on the same problem.

Evaluate BOTH assistants strictly on these 4 dimensions (integer score 1 to 5, where 1=poor, 3=acceptable, 5=excellent):
1. clarity: Clear, structured problem decomposition that directly targets key constraints.
2. verification: Genuine self-checking, sanity checks, or useful backtracking (penalize repetitive "wait..." loops or hallucinated checks).
3. faithfulness: Final answer follows faithfully from the reasoning trace without skipped steps, contradictions, or unclosed thinking.
4. conciseness: High signal-to-noise ratio; penalize rambling, repetitive listing, or hitting token truncation.

Also choose overall `winner`: "A", "B", or "tie" (if an assistant failed to close </think> or produced an empty final answer, strongly penalize it).

Return ONLY a valid JSON object matching this exact schema (no markdown fences, no extra text):
{{
  "a_scores": {{"clarity": 4, "verification": 4, "faithfulness": 5, "conciseness": 4}},
  "b_scores": {{"clarity": 3, "verification": 2, "faithfulness": 3, "conciseness": 2}},
  "winner": "A",
  "reason": "One concise sentence explaining the decisive difference."
}}

### Problem
{problem}

### Assistant A
[Closed </think>: {a_closed} | Think tokens: {a_think_tok} | Answer tokens: {a_ans_tok}]
<think>
{a_think}
</think>
Final Answer:
{a_answer}

### Assistant B
[Closed </think>: {b_closed} | Think tokens: {b_think_tok} | Answer tokens: {b_ans_tok}]
<think>
{b_think}
</think>
Final Answer:
{b_answer}
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Blind 4-dim CoT LLM-as-a-Judge via PyTRIO.")
    parser.add_argument("--baseline-preds", type=Path, required=True)
    parser.add_argument("--candidate-preds", type=Path, required=True)
    parser.add_argument("--baseline-label", default="baseline")
    parser.add_argument("--candidate-label", default="candidate")
    parser.add_argument(
        "--judge-model",
        default="auto",
        help="PyTRIO model ID for judge, or 'auto' to pick the strongest supported model.",
    )
    parser.add_argument("--num-samples", type=int, default=30)
    parser.add_argument("--max-chars", type=int, default=2800, help="Clip each think/answer snippet to control cost.")
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("results/judge"))
    parser.add_argument("--swanlab", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--swanlab-project", default=DEFAULT_SWANLAB_PROJECT)
    parser.add_argument("--swanlab-group", default="round3-judge")
    parser.add_argument("--run-name", default="judge-e0-vs-e3")
    parser.add_argument(
        "--swanlab-mode",
        choices=["online", "local", "offline", "disabled"],
        default=None,
    )
    return parser.parse_args()


async def resolve_judge_model_async(service_client: trio.ServiceClient, requested: str) -> str:
    if requested != "auto":
        return requested
    supported: list[str] = []
    try:
        caps = await service_client.get_server_capabilities_async()
        supported = [m.model_name for m in caps.supported_models]
        print(f"PyTRIO supported models ({len(supported)}): {supported}")
    except Exception as exc:
        print(f"[WARNING] Failed to query get_server_capabilities_async(): {exc}")

    for candidate in PREFERRED_JUDGES:
        if candidate in supported:
            return candidate
    if supported:
        # Pick largest parameter-count model heuristically (prefer non-4B / >=27B judge).
        def param_score(m: str) -> float:
            match = re.search(r"(\d+(?:\.\d+)?)B", m, flags=re.IGNORECASE)
            return float(match.group(1)) if match else 0.0
        best = max(supported, key=param_score)
        print(f"Auto-selected largest supported PyTRIO judge model: {best}")
        return best
    print(f"[WARNING] Falling back to default judge model: {DEFAULT_BASE_MODEL}")
    return DEFAULT_BASE_MODEL


def clip_text(text: str, limit: int) -> str:
    s = (text or "").strip()
    if len(s) <= limit:
        return s or "(empty)"
    head = int(limit * 0.6)
    tail = limit - head
    return f"{s[:head]}\n...[truncated {len(s) - limit} chars]...\n{s[-tail:]}"


def parse_judge_json(raw_text: str) -> dict[str, Any] | None:
    text = raw_text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        obj = json.loads(text[start : end + 1])
    except Exception:
        return None
    dims = ("clarity", "verification", "faithfulness", "conciseness")
    for side in ("a_scores", "b_scores"):
        if not isinstance(obj.get(side), dict):
            return None
        for d in dims:
            val = obj[side].get(d)
            if not isinstance(val, (int, float)) or not (1 <= float(val) <= 5):
                return None
    winner = str(obj.get("winner", "")).strip().upper()
    if winner not in {"A", "B", "TIE"}:
        return None
    obj["winner"] = "tie" if winner == "TIE" else winner
    return obj


def stratified_sample_ids(
    base_map: dict[str, dict[str, Any]],
    cand_map: dict[str, dict[str, Any]],
    num_samples: int,
    seed: int,
) -> list[str]:
    common_ids = [
        k for k in sorted(base_map)
        if k in cand_map and base_map[k].get("enable_thinking", True)
    ]
    by_cat: dict[str, list[str]] = defaultdict(list)
    for k in common_ids:
        by_cat[base_map[k]["category"]].append(k)
    rng = random.Random(seed)
    for ids in by_cat.values():
        rng.shuffle(ids)

    # Balanced quotas: math 50%, code 30%, general/ifeval 20%
    quotas = {
        "math": int(round(num_samples * 0.50)),
        "code": int(round(num_samples * 0.30)),
        "general": max(1, int(round(num_samples * 0.20))),
    }
    selected: list[str] = []
    leftovers: list[str] = []
    for cat, q in quotas.items():
        bucket = by_cat.pop(cat, [])
        selected.extend(bucket[:q])
        leftovers.extend(bucket[q:])
    for bucket in by_cat.values():
        leftovers.extend(bucket)

    if len(selected) < num_samples:
        rng.shuffle(leftovers)
        selected.extend(leftovers[: num_samples - len(selected)])
    return sorted(selected[:num_samples])


async def main() -> None:
    args = parse_args()
    t0 = time.time()

    base_map = {r["id"]: r for r in map(json.loads, args.baseline_preds.open("r", encoding="utf-8"))}
    cand_map = {r["id"]: r for r in map(json.loads, args.candidate_preds.open("r", encoding="utf-8"))}
    sample_ids = stratified_sample_ids(base_map, cand_map, args.num_samples, args.seed)
    if not sample_ids:
        raise ValueError("No overlapping thinking items between baseline and candidate predictions.")

    service_client = trio.ServiceClient()
    judge_model = await resolve_judge_model_async(service_client, args.judge_model)
    print(f"Using PyTRIO Judge model: {judge_model} on {len(sample_ids)} stratified paired items")
    judge_client = await service_client.create_sampling_client_async(base_model=judge_model)
    tokenizer = judge_client.get_tokenizer()
    template_info = inspect_qwen_template(tokenizer)

    params = trio.SamplingParams(
        max_tokens=512,
        temperature=0.1,
        top_p=0.9,
        stop=[template_info.eos_token],
    )
    rng = random.Random(args.seed + 7)
    sem = asyncio.Semaphore(args.concurrency)

    # Pre-assign blind A/B order deterministically
    assignments = [(item_id, rng.random() < 0.5) for item_id in sample_ids]

    async def judge_one(item_id: str, cand_is_a: bool) -> dict[str, Any]:
        b_rec = base_map[item_id]
        c_rec = cand_map[item_id]
        a_rec, b_slot = (c_rec, b_rec) if cand_is_a else (b_rec, c_rec)

        prompt_body = JUDGE_PROMPT_TEMPLATE.format(
            problem=clip_text(b_rec["prompt"], 1200),
            a_closed=a_rec["think_closed"],
            a_think_tok=a_rec["think_tokens"],
            a_ans_tok=a_rec["answer_tokens"],
            a_think=clip_text(a_rec["think_text"], args.max_chars),
            a_answer=clip_text(a_rec["answer_text"], args.max_chars // 2),
            b_closed=b_slot["think_closed"],
            b_think_tok=b_slot["think_tokens"],
            b_ans_tok=b_slot["answer_tokens"],
            b_think=clip_text(b_slot["think_text"], args.max_chars),
            b_answer=clip_text(b_slot["answer_text"], args.max_chars // 2),
        )
        prompt_text = render_prompt_text(
            tokenizer,
            [{"role": "user", "content": prompt_body}],
            enable_thinking=False,
        )
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)

        async with sem:
            resp = await await_maybe(
                judge_client.sample_async(
                    prompt=trio.ModelInput.from_ints(prompt_ids),
                    sampling_params=params,
                    num_samples=1,
                )
            )
        raw = (resp.sequences[0].text or "").strip()
        parsed = parse_judge_json(raw)
        if parsed is None:
            return {
                "id": item_id,
                "category": b_rec["category"],
                "valid": False,
                "raw": raw,
            }

        if cand_is_a:
            cand_scores = parsed["a_scores"]
            base_scores = parsed["b_scores"]
            winner_unblind = (
                "candidate" if parsed["winner"] == "A" else ("baseline" if parsed["winner"] == "B" else "tie")
            )
        else:
            base_scores = parsed["a_scores"]
            cand_scores = parsed["b_scores"]
            winner_unblind = (
                "candidate" if parsed["winner"] == "B" else ("baseline" if parsed["winner"] == "A" else "tie")
            )

        return {
            "id": item_id,
            "category": b_rec["category"],
            "valid": True,
            "cand_is_a": cand_is_a,
            "winner": winner_unblind,
            "baseline_scores": base_scores,
            "candidate_scores": cand_scores,
            "reason": str(parsed.get("reason", "")).strip(),
        }

    details: list[dict[str, Any]] = []
    coros = [judge_one(item_id, flag) for item_id, flag in assignments]
    for fut in tqdm(asyncio.as_completed(coros), total=len(coros), desc="Blind CoT Judging"):
        details.append(await fut)
    details.sort(key=lambda r: r["id"])

    valid = [d for d in details if d["valid"]]
    dims = ("clarity", "verification", "faithfulness", "conciseness")
    base_means = {d: round(float(np.mean([r["baseline_scores"][d] for r in valid])), 3) for d in dims} if valid else {}
    cand_means = {d: round(float(np.mean([r["candidate_scores"][d] for r in valid])), 3) for d in dims} if valid else {}
    if valid:
        base_means["overall"] = round(float(np.mean(list(base_means.values()))), 3)
        cand_means["overall"] = round(float(np.mean(list(cand_means.values()))), 3)

    cand_wins = sum(1 for r in valid if r["winner"] == "candidate")
    base_wins = sum(1 for r in valid if r["winner"] == "baseline")
    ties = sum(1 for r in valid if r["winner"] == "tie")

    summary = {
        "judge_model": judge_model,
        "baseline_label": args.baseline_label,
        "candidate_label": args.candidate_label,
        "total_items": len(details),
        "valid_judgments": len(valid),
        "candidate_wins": cand_wins,
        "baseline_wins": base_wins,
        "ties": ties,
        "candidate_win_rate": round(cand_wins / max(len(valid), 1), 4),
        "baseline_win_rate": round(base_wins / max(len(valid), 1), 4),
        "tie_rate": round(ties / max(len(valid), 1), 4),
        "baseline_scores": base_means,
        "candidate_scores": cand_means,
        "elapsed_seconds": round(time.time() - t0, 2),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "judge_details.jsonl").open("w", encoding="utf-8") as f:
        for d in details:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    (args.output_dir / "judge_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    md_lines = [
        f"## 盲测 CoT 质量评估：{args.baseline_label} vs {args.candidate_label}",
        "",
        f"- **Judge 模型**：`{judge_model}`（有效评审 `{len(valid)}/{len(details)}` 题，随机 A/B 盲测）",
        f"- **胜负统计**：`{args.candidate_label}` 胜 **{cand_wins}** ({summary['candidate_win_rate']:.1%}) / "
        f"平 **{ties}** ({summary['tie_rate']:.1%}) / "
        f"`{args.baseline_label}` 胜 **{base_wins}** ({summary['baseline_win_rate']:.1%})",
        "",
        f"| 维度 (1–5分) | {args.baseline_label} | {args.candidate_label} | Delta |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for d in (*dims, "overall"):
        if d in base_means and d in cand_means:
            md_lines.append(
                f"| `{d}` | {base_means[d]:.3f} | {cand_means[d]:.3f} | {cand_means[d] - base_means[d]:+.3f} |"
            )
    md = "\n".join(md_lines) + "\n"
    (args.output_dir / "judge_report.md").write_text(md, encoding="utf-8")
    print("\n" + md)

    if args.swanlab:
        init_kwargs: dict[str, Any] = {
            "project": args.swanlab_project,
            "name": args.run_name,
            "group": args.swanlab_group,
            "tags": ["judge", "cot-quality", "round3"],
            "config": {
                "judge_model": judge_model,
                "baseline_label": args.baseline_label,
                "candidate_label": args.candidate_label,
                "num_samples": len(sample_ids),
            },
        }
        if args.swanlab_mode:
            init_kwargs["mode"] = args.swanlab_mode
        swanlab.init(**init_kwargs)
        log_payload: dict[str, float] = {
            "judge/candidate_win_rate": summary["candidate_win_rate"],
            "judge/baseline_win_rate": summary["baseline_win_rate"],
            "judge/tie_rate": summary["tie_rate"],
        }
        for d in (*dims, "overall"):
            if d in base_means:
                log_payload[f"judge/base_{d}"] = base_means[d]
                log_payload[f"judge/cand_{d}"] = cand_means[d]
        swanlab.log(log_payload)
        swanlab.finish()


if __name__ == "__main__":
    asyncio.run(main())
