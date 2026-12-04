"""Aggregate multiple eval_cot.py summary.json files into a single Markdown comparison table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


METRIC_ROWS = [
    ("math500_acc", "MATH-500 严格准确率"),
    ("math500_semantic_acc", "MATH-500 语义准确率"),
    ("math_builtin_acc", "数学内置10题"),
    ("math_acc", "数学总准确率"),
    ("humaneval_acc", "HumanEval 通过率"),
    ("code_builtin_acc", "代码内置6题"),
    ("code_acc", "代码总通过率"),
    ("objective_math_code_acc", "数理+代码综合"),
    ("general_strict_rate", "通用推理(严格闭合)"),
    ("ifeval_mini_acc", "指令遵循"),
    ("non_thinking_ok_rate", "非思考模式"),
    ("think_close_rate", "`<think>` 闭合率"),
    ("truncation_rate", "截断/打满率"),
    ("avg_think_tokens", "平均 `<think>` Tokens"),
    ("avg_answer_tokens", "平均 Answer Tokens"),
    ("avg_rep_4gram", "全体 4-gram 重复率"),
    ("closed_rep_4gram", "闭合样本 4-gram 重复率"),
    ("token_efficiency", "Token 效率 (Acc/1K Tok)"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a multi-run Markdown comparison table.")
    parser.add_argument("summaries", nargs="+", type=Path, help="Paths to summary.json files.")
    parser.add_argument(
        "--labels",
        nargs="+",
        default=None,
        help="Optional short display names matching each summary file (e.g. base sft-v2 opsd-v2 dapo-v1).",
    )
    parser.add_argument("--title", default="实验对比汇总", help="Markdown table title.")
    parser.add_argument("--output", type=Path, default=Path("results/all_runs_comparison.md"))
    return parser.parse_args()


def fmt_val(v: Any) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.1f}" if abs(v) >= 20 else f"{v:.4f}"
    return str(v)


def main() -> None:
    args = parse_args()
    pairs: list[tuple[str, dict[str, Any]]] = []
    for i, p in enumerate(args.summaries):
        if not p.exists():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        label = args.labels[i] if (args.labels and i < len(args.labels)) else data["run_name"]
        pairs.append((label, data))
    if not pairs:
        raise ValueError("No valid summary.json files found.")

    headers = ["指标"] + [lbl for lbl, _ in pairs]
    runs = [d for _, d in pairs]
    lines = [
        f"# {args.title}",
        "",
        "| " + " | ".join(headers) + " |",
        "| :--- | " + " | ".join([":---:"] * len(runs)) + " |",
    ]

    for key, label in METRIC_ROWS:
        if not any(key in r.get("metrics", {}) for r in runs):
            continue
        row = [label] + [fmt_val(r.get("metrics", {}).get(key)) for r in runs]
        lines.append("| " + " | ".join(row) + " |")

    md = "\n".join(lines) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(md, encoding="utf-8")
    print(md)
    print(f"Saved unified comparison -> {args.output}")


if __name__ == "__main__":
    main()
