"""FROZEN AutoResearch Scorer & Ledger Manager for QwenFable.

DO NOT MODIFY THIS FILE DURING AUTORESEARCH LOOPS.

Computes a single deterministic scalar PRIMARY_SCORE (0..100) balancing all 4 goals:
  1. MATH-500 4K accuracy          (30%)
  2. HumanEval 4K accuracy         (25%)
  3. 8K Pareto accuracy            (25% = 50% MATH-500 8K + 50% HumanEval 8K)
  4. <think> Compression & Closure (20% = 35% 4K comp + 35% 8K comp + 30% avg close_rate)

Also enforces hard quality/safety gates so degenerate shortcuts cannot win.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any


# Fixed reference baselines from Base Qwen/Qwen3.5-4B (results/r3_e0_4k & results/r3_e0_8k)
BASE_4K_THINK_TOKENS = 2662.9
BASE_8K_THINK_TOKENS = 4293.4
MAX_COMPRESSION_CAP = 0.75  # Cap compression credit at 75% reduction to prevent empty-think gaming

# Scoring weights (sum = 1.00)
W_MATH_4K = 0.30
W_CODE_4K = 0.25
W_PARETO_8K = 0.25
W_EFFICIENCY = 0.20

# Hard quality gates (all must pass for KEEP)
GATES = {
    "min_math500_4k": 0.65,
    "min_humaneval_4k": 0.80,
    "min_think_close_4k": 0.78,
    "max_avg_think_4k": 1800.0,
    "max_avg_think_8k": 2800.0,
    "min_non_thinking_ok": 0.90,
    "max_closed_rep_4k": 0.28,
}

LEDGER_COLUMNS = [
    "exp_id",
    "timestamp",
    "commit",
    "init_manifest",
    "steps",
    "primary_score",
    "math500_4k",
    "humaneval_4k",
    "math500_8k",
    "humaneval_8k",
    "think_4k",
    "think_comp_4k",
    "think_8k",
    "think_comp_8k",
    "close_4k",
    "close_8k",
    "gates",
    "status",
    "manifest_path",
    "hypothesis",
]


@dataclass(frozen=True)
class ScoreBreakdown:
    primary_score: float
    math500_4k: float
    humaneval_4k: float
    math500_8k: float
    humaneval_8k: float
    pareto_8k: float
    think_4k: float
    think_8k: float
    think_comp_4k: float
    think_comp_8k: float
    close_4k: float
    close_8k: float
    efficiency_term: float
    closed_rep_4k: float
    non_thinking_ok_4k: float
    non_thinking_ok_8k: float
    gates_passed: bool
    failed_gates: list[str]
    math500_4k_sys: float | None = None
    humaneval_4k_sys: float | None = None


def clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def load_summary_metrics(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Summary file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    metrics = data.get("metrics")
    if not isinstance(metrics, dict):
        raise ValueError(f"Invalid summary JSON (missing 'metrics'): {path}")
    return metrics


def score_run(
    eval_4k_path: Path,
    eval_8k_path: Path,
    eval_4k_sys_path: Path | None = None,
) -> ScoreBreakdown:
    m4 = load_summary_metrics(eval_4k_path)
    m8 = load_summary_metrics(eval_8k_path)

    math500_4k = float(m4["math500_acc"])
    humaneval_4k = float(m4["humaneval_acc"])
    think_4k = float(m4["avg_think_tokens"])
    close_4k = float(m4["think_close_rate"])
    closed_rep_4k = float(m4.get("closed_rep_4gram", m4.get("avg_rep_4gram", 0.0)))
    non_thinking_ok_4k = float(m4.get("non_thinking_ok_rate", 1.0))

    math500_8k = float(m8["math500_acc"])
    humaneval_8k = float(m8["humaneval_acc"])
    think_8k = float(m8["avg_think_tokens"])
    close_8k = float(m8["think_close_rate"])
    non_thinking_ok_8k = float(m8.get("non_thinking_ok_rate", 1.0))

    pareto_8k = 0.5 * math500_8k + 0.5 * humaneval_8k

    think_comp_4k = (BASE_4K_THINK_TOKENS - think_4k) / BASE_4K_THINK_TOKENS
    think_comp_8k = (BASE_8K_THINK_TOKENS - think_8k) / BASE_8K_THINK_TOKENS

    comp_4k_norm = clamp(think_comp_4k, 0.0, MAX_COMPRESSION_CAP) / MAX_COMPRESSION_CAP
    comp_8k_norm = clamp(think_comp_8k, 0.0, MAX_COMPRESSION_CAP) / MAX_COMPRESSION_CAP
    close_avg = 0.5 * close_4k + 0.5 * close_8k

    efficiency_term = 0.35 * comp_4k_norm + 0.35 * comp_8k_norm + 0.30 * close_avg

    primary_score = 100.0 * (
        W_MATH_4K * math500_4k
        + W_CODE_4K * humaneval_4k
        + W_PARETO_8K * pareto_8k
        + W_EFFICIENCY * efficiency_term
    )

    failed_gates: list[str] = []
    if math500_4k < GATES["min_math500_4k"]:
        failed_gates.append(f"math500_4k({math500_4k:.3f}<{GATES['min_math500_4k']:.2f})")
    if humaneval_4k < GATES["min_humaneval_4k"]:
        failed_gates.append(f"humaneval_4k({humaneval_4k:.3f}<{GATES['min_humaneval_4k']:.2f})")
    if close_4k < GATES["min_think_close_4k"]:
        failed_gates.append(f"close_4k({close_4k:.3f}<{GATES['min_think_close_4k']:.2f})")
    if think_4k > GATES["max_avg_think_4k"]:
        failed_gates.append(f"think_4k({think_4k:.1f}>{GATES['max_avg_think_4k']:.0f})")
    if think_8k > GATES["max_avg_think_8k"]:
        failed_gates.append(f"think_8k({think_8k:.1f}>{GATES['max_avg_think_8k']:.0f})")
    if non_thinking_ok_4k < GATES["min_non_thinking_ok"]:
        failed_gates.append(f"non_think_4k({non_thinking_ok_4k:.2f}<{GATES['min_non_thinking_ok']:.2f})")
    if non_thinking_ok_8k < GATES["min_non_thinking_ok"]:
        failed_gates.append(f"non_think_8k({non_thinking_ok_8k:.2f}<{GATES['min_non_thinking_ok']:.2f})")
    if closed_rep_4k > GATES["max_closed_rep_4k"]:
        failed_gates.append(f"closed_rep_4k({closed_rep_4k:.3f}>{GATES['max_closed_rep_4k']:.2f})")

    math500_4k_sys: float | None = None
    humaneval_4k_sys: float | None = None
    if eval_4k_sys_path and eval_4k_sys_path.exists():
        ms = load_summary_metrics(eval_4k_sys_path)
        math500_4k_sys = float(ms["math500_acc"])
        humaneval_4k_sys = float(ms["humaneval_acc"])

    return ScoreBreakdown(
        primary_score=round(primary_score, 4),
        math500_4k=math500_4k,
        humaneval_4k=humaneval_4k,
        math500_8k=math500_8k,
        humaneval_8k=humaneval_8k,
        pareto_8k=pareto_8k,
        think_4k=think_4k,
        think_8k=think_8k,
        think_comp_4k=think_comp_4k,
        think_comp_8k=think_comp_8k,
        close_4k=close_4k,
        close_8k=close_8k,
        efficiency_term=efficiency_term,
        closed_rep_4k=closed_rep_4k,
        non_thinking_ok_4k=non_thinking_ok_4k,
        non_thinking_ok_8k=non_thinking_ok_8k,
        gates_passed=(len(failed_gates) == 0),
        failed_gates=failed_gates,
        math500_4k_sys=math500_4k_sys,
        humaneval_4k_sys=humaneval_4k_sys,
    )


def read_ledger(ledger_path: Path) -> list[dict[str, str]]:
    if not ledger_path.exists():
        return []
    with ledger_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        return list(reader)


def get_best_kept(rows: list[dict[str, str]]) -> dict[str, str] | None:
    best: dict[str, str] | None = None
    best_score = -1e9
    for row in rows:
        if row.get("status") not in {"baseline", "keep"}:
            continue
        try:
            sc = float(row["primary_score"])
        except (KeyError, ValueError):
            continue
        if sc > best_score:
            best_score = sc
            best = row
    return best


def count_experiments(rows: list[dict[str, str]]) -> int:
    return sum(1 for row in rows if row.get("status") != "baseline")


def ensure_ledger_header(ledger_path: Path) -> None:
    if ledger_path.exists() and ledger_path.stat().st_size > 0:
        return
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(LEDGER_COLUMNS)


def append_ledger_row(ledger_path: Path, row: dict[str, Any]) -> None:
    ensure_ledger_header(ledger_path)
    with ledger_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow([str(row.get(col, "")).replace("\t", " ").replace("\n", " ") for col in LEDGER_COLUMNS])


def print_leaderboard(ledger_path: Path) -> None:
    rows = read_ledger(ledger_path)
    if not rows:
        print(f"Ledger is empty: {ledger_path}")
        return
    print(
        f"{'EXP_ID':<20} {'STATUS':<9} {'SCORE':>7} {'M4K':>6} {'C4K':>6} "
        f"{'M8K':>6} {'C8K':>6} {'T4K':>6} {'CMP4K':>7} {'CLS4K':>6}  HYPOTHESIS"
    )
    print("-" * 118)
    for r in rows:
        print(
            f"{r.get('exp_id',''):<20} {r.get('status',''):<9} {r.get('primary_score',''):>7} "
            f"{r.get('math500_4k',''):>6} {r.get('humaneval_4k',''):>6} "
            f"{r.get('math500_8k',''):>6} {r.get('humaneval_8k',''):>6} "
            f"{r.get('think_4k',''):>6} {r.get('think_comp_4k',''):>7} {r.get('close_4k',''):>6}  "
            f"{r.get('hypothesis','')[:50]}"
        )
    best = get_best_kept(rows)
    n_exp = count_experiments(rows)
    if best:
        print("-" * 118)
        print(
            f"BEST: {best['exp_id']} (PRIMARY_SCORE={best['primary_score']}, "
            f"commit={best['commit']}, manifest={best['manifest_path']}) | "
            f"EXPERIMENTS_RUN={n_exp}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FROZEN QwenFable AutoResearch scorer & ledger tool.")
    parser.add_argument("--eval-4k", type=Path, default=None, help="Path to 4K empty-sys summary.json")
    parser.add_argument("--eval-8k", type=Path, default=None, help="Path to 8K empty-sys summary.json")
    parser.add_argument("--eval-4k-sys", type=Path, default=None, help="Optional 4K with-sys summary.json")
    parser.add_argument(
        "--ledger",
        type=Path,
        default=Path("results/autoresearch_ledger.tsv"),
        help="Path to untracked AutoResearch ledger TSV",
    )
    parser.add_argument("--check-budget", type=int, default=None, help="Fail if non-baseline runs >= N")
    parser.add_argument("--print-best", action="store_true", help="Print current best row as JSON")
    parser.add_argument("--leaderboard", action="store_true", help="Print formatted ledger leaderboard")
    parser.add_argument("--append", action="store_true", help="Append scored result to ledger")
    parser.add_argument("--record-crash", action="store_true", help="Append a crash row to ledger")
    parser.add_argument("--status-override", default=None, choices=["baseline", "keep", "discard", "crash"])
    parser.add_argument("--exp-id", default="")
    parser.add_argument("--commit", default="")
    parser.add_argument("--init-manifest", default="")
    parser.add_argument("--manifest-path", default="")
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--hypothesis", default="")
    parser.add_argument("--min-delta", type=float, default=0.05, help="Minimum score gain over best to KEEP")
    parser.add_argument("--json", action="store_true", help="Emit full JSON breakdown")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = read_ledger(args.ledger)

    if args.check_budget is not None:
        used = count_experiments(rows)
        remaining = max(0, args.check_budget - used)
        print(f"BUDGET_STATUS: used={used}/{args.check_budget} remaining={remaining}")
        if used >= args.check_budget:
            print(
                f"ERROR: Experiment budget exhausted ({used} >= {args.check_budget}). STOP AutoResearch.",
                file=sys.stderr,
            )
            return 2
        return 0

    if args.print_best:
        best = get_best_kept(rows)
        print(json.dumps(best or {}, ensure_ascii=False, indent=2))
        return 0

    if args.leaderboard:
        print_leaderboard(args.ledger)
        return 0

    from datetime import datetime, timezone

    now_iso = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%dT%H:%M:%S")

    if args.record_crash:
        if not args.exp_id:
            print("ERROR: --exp-id is required for --record-crash", file=sys.stderr)
            return 1
        append_ledger_row(
            args.ledger,
            {
                "exp_id": args.exp_id,
                "timestamp": now_iso,
                "commit": args.commit,
                "init_manifest": args.init_manifest,
                "steps": args.steps,
                "primary_score": "0.0000",
                "gates": "CRASH",
                "status": "crash",
                "manifest_path": args.manifest_path,
                "hypothesis": args.hypothesis,
            },
        )
        print(f"DECISION: CRASH | recorded {args.exp_id} to {args.ledger}")
        return 0

    if not args.eval_4k or not args.eval_8k:
        print("ERROR: --eval-4k and --eval-8k are required to score an experiment.", file=sys.stderr)
        return 1

    bd = score_run(args.eval_4k, args.eval_8k, args.eval_4k_sys)
    best = get_best_kept(rows)
    best_score = float(best["primary_score"]) if best else -1e9
    delta = bd.primary_score - best_score if best else 0.0

    if args.status_override:
        decision = args.status_override
    elif not bd.gates_passed:
        decision = "discard"
    elif best is None or delta >= args.min_delta:
        decision = "keep"
    else:
        decision = "discard"

    gates_str = "PASS" if bd.gates_passed else "FAIL:" + ",".join(bd.failed_gates)

    if args.append:
        if not args.exp_id:
            print("ERROR: --exp-id is required when --append is set.", file=sys.stderr)
            return 1
        append_ledger_row(
            args.ledger,
            {
                "exp_id": args.exp_id,
                "timestamp": now_iso,
                "commit": args.commit,
                "init_manifest": args.init_manifest,
                "steps": args.steps,
                "primary_score": f"{bd.primary_score:.4f}",
                "math500_4k": f"{bd.math500_4k:.4f}",
                "humaneval_4k": f"{bd.humaneval_4k:.4f}",
                "math500_8k": f"{bd.math500_8k:.4f}",
                "humaneval_8k": f"{bd.humaneval_8k:.4f}",
                "think_4k": f"{bd.think_4k:.1f}",
                "think_comp_4k": f"{bd.think_comp_4k:+.1%}",
                "think_8k": f"{bd.think_8k:.1f}",
                "think_comp_8k": f"{bd.think_comp_8k:+.1%}",
                "close_4k": f"{bd.close_4k:.4f}",
                "close_8k": f"{bd.close_8k:.4f}",
                "gates": gates_str,
                "status": decision,
                "manifest_path": args.manifest_path,
                "hypothesis": args.hypothesis,
            },
        )

    if args.json:
        payload = {
            "exp_id": args.exp_id,
            "primary_score": bd.primary_score,
            "best_before": None if best is None else best_score,
            "delta_vs_best": None if best is None else round(delta, 4),
            "decision": decision.upper(),
            "gates_passed": bd.gates_passed,
            "failed_gates": bd.failed_gates,
            "breakdown": {
                "math500_4k": bd.math500_4k,
                "humaneval_4k": bd.humaneval_4k,
                "math500_8k": bd.math500_8k,
                "humaneval_8k": bd.humaneval_8k,
                "pareto_8k": round(bd.pareto_8k, 4),
                "think_4k": bd.think_4k,
                "think_comp_4k": round(bd.think_comp_4k, 4),
                "think_8k": bd.think_8k,
                "think_comp_8k": round(bd.think_comp_8k, 4),
                "close_4k": bd.close_4k,
                "close_8k": bd.close_8k,
                "efficiency_term": round(bd.efficiency_term, 4),
                "closed_rep_4k": bd.closed_rep_4k,
                "math500_4k_sys": bd.math500_4k_sys,
                "humaneval_4k_sys": bd.humaneval_4k_sys,
            },
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        delta_str = f"{delta:+.4f}" if best else "N/A"
        print(
            f"PRIMARY_SCORE: {bd.primary_score:.4f} (delta={delta_str}) | "
            f"MATH_4K: {bd.math500_4k:.1%} | CODE_4K: {bd.humaneval_4k:.1%} | "
            f"PARETO_8K: {bd.pareto_8k:.1%} (M={bd.math500_8k:.1%}, C={bd.humaneval_8k:.1%}) | "
            f"THINK_4K: {bd.think_4k:.0f} ({bd.think_comp_4k:+.1%}) | "
            f"THINK_8K: {bd.think_8k:.0f} ({bd.think_comp_8k:+.1%}) | "
            f"CLOSE: {bd.close_4k:.1%}/{bd.close_8k:.1%} | "
            f"GATES: {gates_str} | DECISION: {decision.upper()}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
