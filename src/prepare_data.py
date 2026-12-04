"""Download, clean, filter (no mid-CoT truncation), and stratify Claude Fable pure-CoT data.

Supports:
1. Triple schema datasets (e.g., HelioAI/Claude-Fable-5-5500x): prompt / reasoning / answer
2. Messages schema datasets (e.g., MoreThought/Fable-5.1-Max-Reasoning-Filtered-10000x)
3. Local JSONL / Parquet files via --local-file
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
from typing import Any

from datasets import Dataset, DatasetDict, load_dataset
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer

from common import (
    DEFAULT_BASE_MODEL,
    DEFAULT_SYSTEM_PROMPT,
    SHORT_SYSTEM_PROMPTS,
    build_sft_segments,
    build_user_messages,
    inspect_qwen_template,
)


AGENT_NOISE_PATTERNS = (
    "<tool_call>",
    "</tool_call>",
    "<function_call>",
    "<tool_response>",
    '"tool_calls"',
    '"tool_call_id"',
    "<antml:invoke",
    "<invoke name=",
)

MATH_KEYWORDS = (
    "prove",
    "theorem",
    "equation",
    "integral",
    "derivative",
    "matrix",
    "polynomial",
    "probability",
    "combinatorics",
    "geometry",
    "triangle",
    "prime",
    "modulo",
    "\\boxed",
    "\\frac",
    "calculate",
    "solve for",
    "求解",
    "证明",
    "方程",
    "概率",
    "几何",
    "数列",
)

CODE_KEYWORDS = (
    "```",
    "def ",
    "class ",
    "function ",
    "algorithm",
    "python",
    "javascript",
    "typescript",
    "rust",
    "c++",
    "sql",
    "regex",
    "leetcode",
    "time complexity",
    "space complexity",
    "debug",
    "refactor",
    "代码",
    "算法",
    "函数",
    "报错",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clean and curate 1K-2K pure-CoT samples from Claude Fable datasets for Qwen3.5-4B."
    )
    parser.add_argument(
        "--dataset-id",
        nargs="+",
        default=["HelioAI/Claude-Fable-5-5500x"],
        help="One or more HuggingFace dataset repo IDs (ignored if --local-file is provided).",
    )
    parser.add_argument("--dataset-config", default=None, help="Optional HF dataset config name.")
    parser.add_argument("--split", default="train", help="Dataset split to read.")
    parser.add_argument(
        "--local-file",
        type=Path,
        default=None,
        help="Optional local .jsonl or .parquet file instead of HF Hub download.",
    )
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--max-train-samples", type=int, default=2000)
    parser.add_argument("--val-samples", type=int, default=150)
    parser.add_argument("--max-length", type=int, default=6144)
    parser.add_argument("--min-think-chars", type=int, default=80)
    parser.add_argument("--min-answer-chars", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--domain-ratios",
        default="math:0.45,code:0.30,general:0.25",
        help="Target sampling ratios across math/code/general.",
    )
    parser.add_argument(
        "--system-prompt-dropout",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Mix 50%% empty native system prompt + 30%% short generic + 20%% full CoT prompt to prevent trigger overfitting.",
    )
    parser.add_argument(
        "--system-prompt",
        default=DEFAULT_SYSTEM_PROMPT,
        help="Unified system prompt when --no-system-prompt-dropout is used.",
    )
    return parser.parse_args()


def parse_domain_ratios(spec: str) -> dict[str, float]:
    ratios: dict[str, float] = {}
    for item in spec.split(","):
        key, value = item.split(":", 1)
        ratios[key.strip()] = float(value.strip())
    total = sum(ratios.values())
    if total <= 0:
        raise ValueError(f"Invalid --domain-ratios: {spec}")
    return {k: v / total for k, v in ratios.items()}


def has_agent_noise(text: str) -> bool:
    lower = text.lower()
    return any(pat.lower() in lower for pat in AGENT_NOISE_PATTERNS)


def split_think_tags(content: str) -> tuple[str, str] | None:
    """Extract (reasoning, answer) from text containing <think>...</think>."""
    match = re.search(r"<think>(.*?)</think>(.*)", content, flags=re.DOTALL)
    if not match:
        return None
    reasoning = match.group(1).strip()
    answer = match.group(2).strip()
    # Reject nested/malformed extra think tags
    if "<think>" in answer or "</think>" in answer or "<think>" in reasoning:
        return None
    return reasoning, answer


def extract_record(row: dict[str, Any], default_system: str) -> dict[str, Any] | None:
    """Normalize heterogeneous HF/ModelScope dataset schemas into a unified pure-CoT record."""
    # Schema A: messages list
    if "messages" in row and isinstance(row["messages"], list):
        messages = row["messages"]
        if any(str(m.get("role", "")).lower() == "tool" or m.get("tool_calls") for m in messages):
            return None
        user_msgs = [m for m in messages if str(m.get("role", "")).lower() == "user"]
        asst_msgs = [m for m in messages if str(m.get("role", "")).lower() == "assistant"]
        sys_msgs = [m for m in messages if str(m.get("role", "")).lower() == "system"]
        # Keep single-turn pure CoT for minimal closed-loop clarity
        if len(user_msgs) != 1 or len(asst_msgs) != 1:
            return None
        prompt = str(user_msgs[0].get("content", "")).strip()
        system = str(sys_msgs[0].get("content", "")).strip() if sys_msgs else default_system
        asst = asst_msgs[0]
        if asst.get("reasoning_content") or asst.get("reasoning"):
            reasoning = str(asst.get("reasoning_content") or asst.get("reasoning") or "").strip()
            answer = str(asst.get("content", "")).strip()
        else:
            parsed = split_think_tags(str(asst.get("content", "")))
            if parsed is None:
                return None
            reasoning, answer = parsed
        return {"system": system, "prompt": prompt, "reasoning": reasoning, "answer": answer}

    # Schema B: prompt / reasoning / answer triple (e.g. HelioAI/Claude-Fable-5-5500x)
    prompt = (
        row.get("prompt")
        or row.get("question")
        or row.get("instruction")
        or row.get("input")
        or ""
    )
    reasoning = (
        row.get("reasoning")
        or row.get("thinking")
        or row.get("thought")
        or row.get("cot")
        or row.get("reasoning_content")
        or ""
    )
    answer = (
        row.get("answer")
        or row.get("response")
        or row.get("output")
        or row.get("completion")
        or ""
    )
    system = str(row.get("system") or default_system).strip()

    prompt = str(prompt).strip()
    reasoning = str(reasoning).strip()
    answer = str(answer).strip()

    # Some datasets store `<think>...</think>answer` inside `answer`/`response` while leaving reasoning empty.
    if not reasoning and "<think>" in answer and "</think>" in answer:
        parsed = split_think_tags(answer)
        if parsed is None:
            return None
        reasoning, answer = parsed

    # Strip wrapping <think> tags if reasoning field already includes them.
    reasoning = re.sub(r"^\s*<think>\s*", "", reasoning)
    reasoning = re.sub(r"\s*</think>\s*$", "", reasoning)

    if not prompt or not reasoning or not answer:
        return None

    return {
        "system": system,
        "prompt": prompt,
        "reasoning": reasoning,
        "answer": answer,
    }


def classify_domain(prompt: str, answer: str) -> str:
    combined = f"{prompt}\n{answer[:500]}".lower()
    code_hits = sum(1 for kw in CODE_KEYWORDS if kw in combined)
    math_hits = sum(1 for kw in MATH_KEYWORDS if kw in combined)
    if code_hits >= 2 and code_hits >= math_hits:
        return "code"
    if math_hits >= 2:
        return "math"
    if code_hits >= 1:
        return "code"
    if math_hits >= 1:
        return "math"
    return "general"


def load_source_rows(args: argparse.Namespace) -> list[tuple[str, dict[str, Any]]]:
    loaded: list[tuple[str, dict[str, Any]]] = []
    if args.local_file is not None:
        suffix = args.local_file.suffix.lower()
        if suffix in {".jsonl", ".json"}:
            ds = load_dataset("json", data_files=str(args.local_file), split="train")
        elif suffix == ".parquet":
            ds = load_dataset("parquet", data_files=str(args.local_file), split="train")
        else:
            raise ValueError(f"Unsupported local file type: {args.local_file}")
        if isinstance(ds, DatasetDict):
            ds = ds[args.split]
        for row in ds:
            loaded.append((str(args.local_file), row))
        return loaded

    for ds_id in args.dataset_id:
        try:
            print(f"Loading HF dataset: {ds_id} ...")
            ds = load_dataset(ds_id, args.dataset_config, split=args.split)
            if isinstance(ds, DatasetDict):
                ds = ds[args.split]
            print(f"  -> loaded {len(ds)} rows, columns: {ds.column_names}")
            for row in ds:
                loaded.append((ds_id, row))
        except Exception as exc:
            print(f"[WARNING] Failed to load dataset '{ds_id}': {exc}")

    if not loaded:
        raise RuntimeError(f"Failed to load any rows from datasets: {args.dataset_id}")
    return loaded


def assign_system_prompt(
    use_dropout: bool,
    default_prompt: str,
    rng: random.Random,
) -> tuple[str, str]:
    """Return (system_prompt_text, bucket_label) for System Prompt Dropout."""
    if not use_dropout:
        return default_prompt, "full"
    r = rng.random()
    if r < 0.50:
        return "", "empty"
    if r < 0.80:
        return rng.choice(SHORT_SYSTEM_PROMPTS), "short"
    return default_prompt, "full"


def stratified_select(
    pool: list[dict[str, Any]],
    target_total: int,
    ratios: dict[str, float],
    rng: random.Random,
) -> list[dict[str, Any]]:
    if len(pool) <= target_total:
        selected = list(pool)
        rng.shuffle(selected)
        return selected

    by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in pool:
        by_domain[item["domain"]].append(item)
    for items in by_domain.values():
        rng.shuffle(items)

    selected: list[dict[str, Any]] = []
    leftovers: list[dict[str, Any]] = []

    for domain, ratio in ratios.items():
        quota = int(round(target_total * ratio))
        bucket = by_domain.pop(domain, [])
        selected.extend(bucket[:quota])
        leftovers.extend(bucket[quota:])

    for bucket in by_domain.values():
        leftovers.extend(bucket)

    if len(selected) < target_total:
        rng.shuffle(leftovers)
        selected.extend(leftovers[: target_total - len(selected)])
    elif len(selected) > target_total:
        rng.shuffle(selected)
        selected = selected[:target_total]

    rng.shuffle(selected)
    return selected


def summarize_lengths(values: list[int]) -> dict[str, float | int]:
    if not values:
        return {"count": 0, "min": 0, "median": 0.0, "mean": 0.0, "p90": 0.0, "max": 0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(len(values)),
        "min": int(arr.min()),
        "median": round(float(np.median(arr)), 1),
        "mean": round(float(arr.mean()), 1),
        "p90": round(float(np.percentile(arr, 90)), 1),
        "max": int(arr.max()),
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    ratios = parse_domain_ratios(args.domain_ratios)
    rng = random.Random(args.seed)

    print(f"Loading tokenizer for {args.base_model}...")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    template_info = inspect_qwen_template(tokenizer)
    print(f"Template check: {template_info}")

    print(f"Loading source dataset(s): {args.local_file or args.dataset_id}")
    raw_rows = load_source_rows(args)
    print(f"Total raw rows loaded across sources: {len(raw_rows)}")

    filter_counts = Counter()
    seen_exact: set[str] = set()
    seen_prefix: set[str] = set()
    clean_pool: list[dict[str, Any]] = []

    for idx, (src_name, row) in enumerate(tqdm(raw_rows, desc="Cleaning & token-filtering", unit="row")):
        record = extract_record(row, args.system_prompt)
        if record is None:
            filter_counts["invalid_or_missing_cot"] += 1
            continue

        joined_text = f"{record['prompt']}\n{record['reasoning']}\n{record['answer']}"
        if has_agent_noise(joined_text):
            filter_counts["agent_tool_noise"] += 1
            continue

        if len(record["reasoning"]) < args.min_think_chars or len(record["answer"]) < args.min_answer_chars:
            filter_counts["too_short"] += 1
            continue

        norm_prompt = " ".join(record["prompt"].lower().split())
        exact_hash = hashlib.sha256(norm_prompt.encode("utf-8")).hexdigest()
        prefix_hash = hashlib.sha256(norm_prompt[:200].encode("utf-8")).hexdigest()
        if exact_hash in seen_exact or prefix_hash in seen_prefix:
            filter_counts["duplicate_prompt"] += 1
            continue

        system_text, sys_bucket = assign_system_prompt(
            args.system_prompt_dropout, args.system_prompt, rng
        )
        prompt_messages = build_user_messages(system_text, record["prompt"])
        tokens, _, think_mask, answer_mask = build_sft_segments(
            tokenizer=tokenizer,
            prompt_messages=prompt_messages,
            reasoning=record["reasoning"],
            answer=record["answer"],
            template_info=template_info,
        )
        total_tokens = len(tokens)
        if total_tokens > args.max_length:
            filter_counts["over_max_length_dropped"] += 1
            continue

        seen_exact.add(exact_hash)
        seen_prefix.add(prefix_hash)
        domain = classify_domain(record["prompt"], record["answer"])
        clean_pool.append(
            {
                "id": f"fable-{idx:06d}",
                "source": src_name,
                "domain": domain,
                "system_bucket": sys_bucket,
                "system": system_text,
                "prompt": record["prompt"],
                "reasoning": record["reasoning"],
                "answer": record["answer"],
                "total_tokens": total_tokens,
                "think_tokens": int(sum(think_mask)),
                "answer_tokens": int(sum(answer_mask)),
            }
        )

    total_needed = args.max_train_samples + args.val_samples
    if len(clean_pool) < args.val_samples + 10:
        raise ValueError(
            f"Too few valid samples after cleaning ({len(clean_pool)}). "
            f"Filter breakdown: {dict(filter_counts)}"
        )

    selected = stratified_select(clean_pool, total_needed, ratios, rng)
    val_rows = selected[: args.val_samples]
    train_rows = selected[args.val_samples : args.val_samples + args.max_train_samples]

    write_jsonl(args.output_dir / "train.jsonl", train_rows)
    write_jsonl(args.output_dir / "val.jsonl", val_rows)

    stats = {
        "sources": [str(args.local_file)] if args.local_file else list(args.dataset_id),
        "base_model": args.base_model,
        "max_length": args.max_length,
        "system_prompt_dropout": args.system_prompt_dropout,
        "raw_rows": len(raw_rows),
        "clean_pool_rows": len(clean_pool),
        "filter_counts": dict(filter_counts),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "train_source_counts": dict(Counter(r["source"] for r in train_rows)),
        "train_domain_counts": dict(Counter(r["domain"] for r in train_rows)),
        "val_domain_counts": dict(Counter(r["domain"] for r in val_rows)),
        "train_system_bucket_counts": dict(Counter(r["system_bucket"] for r in train_rows)),
        "train_total_tokens": summarize_lengths([r["total_tokens"] for r in train_rows]),
        "train_think_tokens": summarize_lengths([r["think_tokens"] for r in train_rows]),
        "train_answer_tokens": summarize_lengths([r["answer_tokens"] for r in train_rows]),
        "template_info": {
            "prompt_ends_with_think": template_info.prompt_ends_with_think,
            "eos_token": template_info.eos_token,
            "think_open_ids": template_info.think_open_ids,
            "think_close_ids": template_info.think_close_ids,
        },
    }
    stats_path = args.output_dir / "stats.json"
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Data Preparation Summary ===")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"\nSaved train -> {args.output_dir / 'train.jsonl'}")
    print(f"Saved val   -> {args.output_dir / 'val.jsonl'}")
    print(f"Saved stats -> {stats_path}")


if __name__ == "__main__":
    main()
