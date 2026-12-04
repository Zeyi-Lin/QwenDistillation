"""Generate a publication-grade 4-panel Benchmark figure from verified experiment JSONs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "docs" / "assets"


def load_json(rel_path: str) -> dict:
    return json.loads((ROOT / rel_path).read_text(encoding="utf-8"))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load verified summary JSONs directly from disk
    s_base_4k = load_json("results/r3_e0_4k/summary.json")["metrics"]
    s_base_8k = load_json("results/r3_e0_8k/summary.json")["metrics"]
    s_sft_4k = load_json("results/r4_e1a_v2_4k/summary.json")["metrics"]
    s_opsd_4k = load_json("results/r4_e3_40_v2_4k/summary.json")["metrics"]
    s_opsd_8k = load_json("results/r4_e3_40_v2_8k/summary.json")["metrics"]
    s_grpo_4k = load_json("results/grpo_v1_4k/summary.json")["metrics"]
    s_grpo_4k_sys = load_json("results/grpo_v1_4k_sys/summary.json")["metrics"]
    s_grpo_8k = load_json("results/grpo_v1_8k/summary.json")["metrics"]

    j_vs_base = load_json("results/grpo_v1_judge_vs_base/judge_summary.json")
    j_vs_opsd = load_json("results/grpo_v1_judge_vs_opsd/judge_summary.json")

    # Styling: crisp modern publication theme (DejaVu Sans guarantees clean Unicode arrows & symbols)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "text.color": "#0F172A",
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FAFBFC",
        }
    )

    C_BASE = "#94A3B8"      # Slate gray
    C_SFT = "#38BDF8"       # Sky blue
    C_OPSD = "#F59E0B"      # Warm amber
    C_GRPO = "#4F46E5"      # Deep indigo (hero)
    C_GRPO_SYS = "#0D9488"  # Crisp teal (hero+sys)

    fig, axes = plt.subplots(2, 2, figsize=(16.5, 10.5), dpi=300)
    fig.subplots_adjust(left=0.06, right=0.97, top=0.87, bottom=0.08, wspace=0.22, hspace=0.34)

    # Super title & subtitle
    fig.suptitle(
        "Qwen3.5-4B Reasoning Distillation Benchmark: SFT → OPSD → GRPO (PyTRIO)",
        fontsize=18,
        fontweight="bold",
        color="#0F172A",
        y=0.96,
    )
    fig.text(
        0.5,
        0.922,
        "180-Item Strict-Closure Suite (100 MATH-500 + 50 HumanEval + 30 Built-in)  |  Blind CoT Quality by Qwen/Qwen3.8-27B Judge",
        ha="center",
        fontsize=11.5,
        color="#475569",
    )

    def style_ax(ax, grid_axis="y"):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis=grid_axis, linestyle="--", linewidth=0.7, alpha=0.55, color="#CBD5E1", zorder=0)
        ax.set_axisbelow(True)

    # =========================================================================
    # Panel A: 4K Stage-by-Stage Progression (Grouped Bars)
    # =========================================================================
    ax = axes[0, 0]
    style_ax(ax, "y")
    categories = ["MATH-500\n(100 items)", "HumanEval\n(50 items)", "Math + Code\n(166 items)", "<think> Closure\n(176 items)"]
    keys_a = ["math500_acc", "humaneval_acc", "objective_math_code_acc", "think_close_rate"]

    models_a = [
        ("base", s_base_4k, C_BASE),
        ("sft-v2", s_sft_4k, C_SFT),
        ("opsd-v2", s_opsd_4k, C_OPSD),
        ("grpo-v1", s_grpo_4k, C_GRPO),
        ("grpo-v1 (sys)", s_grpo_4k_sys, C_GRPO_SYS),
    ]

    x = np.arange(len(categories))
    width = 0.155
    offsets = (np.arange(len(models_a)) - (len(models_a) - 1) / 2.0) * width

    for idx, (label, metrics, color) in enumerate(models_a):
        vals = [metrics[k] * 100.0 for k in keys_a]
        bars = ax.bar(
            x + offsets[idx],
            vals,
            width=width * 0.92,
            label=label,
            color=color,
            edgecolor="white",
            linewidth=0.6,
            zorder=3,
        )
        for bar, val in zip(bars, vals):
            is_hero = label.startswith("grpo-v1")
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 1.3,
                f"{val:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.8 if not is_hero else 8.3,
                fontweight="bold" if is_hero else "normal",
                color="#0F172A" if is_hero else "#475569",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=9.8, fontweight="medium")
    ax.set_ylabel("Score (%)", fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, 104)
    ax.set_title("A. 4K Budget Progression (Empty Prompt & Prompted)", fontsize=12.5, fontweight="bold", pad=12, loc="left")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=5,
        frameon=False,
        fontsize=8.8,
        handlelength=1.1,
        columnspacing=1.0,
    )

    # =========================================================================
    # Panel B: Accuracy vs Thinking Cost Pareto Frontier (4K & 8K)
    # =========================================================================
    ax = axes[0, 1]
    style_ax(ax, "both")

    # Trajectory lines (4K -> 8K)
    ax.plot(
        [s_base_4k["avg_think_tokens"], s_base_8k["avg_think_tokens"]],
        [s_base_4k["objective_math_code_acc"] * 100, s_base_8k["objective_math_code_acc"] * 100],
        linestyle="--",
        color=C_BASE,
        linewidth=2.0,
        zorder=2,
        label="base (4K → 8K)",
    )
    ax.plot(
        [s_opsd_4k["avg_think_tokens"], s_opsd_8k["avg_think_tokens"]],
        [s_opsd_4k["objective_math_code_acc"] * 100, s_opsd_8k["objective_math_code_acc"] * 100],
        linestyle="--",
        color=C_OPSD,
        linewidth=2.0,
        zorder=2,
        label="opsd-v2 (4K → 8K)",
    )
    ax.plot(
        [s_grpo_4k["avg_think_tokens"], s_grpo_8k["avg_think_tokens"]],
        [s_grpo_4k["objective_math_code_acc"] * 100, s_grpo_8k["objective_math_code_acc"] * 100],
        linestyle="-",
        color=C_GRPO,
        linewidth=2.6,
        zorder=3,
        label="grpo-v1 (4K → 8K)",
    )

    points = [
        ("base-4k", s_base_4k, C_BASE, "o", 95, (14, -14)),
        ("base-8k", s_base_8k, C_BASE, "s", 95, (-64, 12)),
        ("sft-v2-4k", s_sft_4k, C_SFT, "D", 95, (12, -14)),
        ("opsd-v2-4k", s_opsd_4k, C_OPSD, "o", 95, (12, -14)),
        ("opsd-v2-8k", s_opsd_8k, C_OPSD, "s", 95, (-72, 12)),
        ("grpo-v1-4k", s_grpo_4k, C_GRPO, "*", 250, (-48, -38)),
        ("grpo-v1-8k", s_grpo_8k, C_GRPO, "*", 280, (14, -8)),
        ("grpo-v1-4k (sys)", s_grpo_4k_sys, C_GRPO_SYS, "*", 270, (10, 8)),
    ]

    for name, m, color, marker, sz, offset in points:
        px = m["avg_think_tokens"]
        py = m["objective_math_code_acc"] * 100.0
        ax.scatter(px, py, c=color, marker=marker, s=sz, edgecolors="white", linewidth=1.0, zorder=5)
        is_hero = "grpo-v1" in name
        extra = " · 3.6×" if "(sys)" in name else ""
        ax.annotate(
            f"{name}\n({py:.1f}%, {px:.0f}t{extra})",
            xy=(px, py),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.0 if not is_hero else 8.3,
            fontweight="bold" if is_hero else "normal",
            color="#0F172A" if is_hero else "#334155",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=color, alpha=0.92, lw=0.9) if is_hero else None,
            zorder=6,
        )

    # Top-left Pareto indicator (well clear of grpo-v1-4k (sys) at y=75.9)
    ax.annotate(
        "Pareto Optimal (Higher Acc, Fewer Tokens)",
        xy=(960, 85.6),
        xytext=(1460, 85.6),
        arrowprops=dict(arrowstyle="->", color="#0D9488", lw=1.8),
        fontsize=8.8,
        fontweight="bold",
        color="#0F766E",
        va="center",
    )

    ax.set_xlabel("Average <think> Tokens (Lower = Faster & Cheaper)", fontsize=10.2, fontweight="bold")
    ax.set_ylabel("Math + Code Combined Accuracy (%)", fontsize=10.2, fontweight="bold")
    ax.set_xlim(800, 4800)
    ax.set_ylim(40, 89.5)
    ax.set_title("B. Accuracy–Efficiency Pareto Frontier (4K & 8K)", fontsize=12.5, fontweight="bold", pad=12, loc="left")
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.8)

    # =========================================================================
    # Panel C: 8K High-Budget Empty-Prompt Comparison
    # =========================================================================
    ax = axes[1, 0]
    style_ax(ax, "y")
    cats_c = ["MATH-500\n(Strict)", "HumanEval\n(50 items)", "Math + Code\n(166 items)", "General Logic\n(Strict)", "<think>\nClosure"]
    keys_c = ["math500_acc", "humaneval_acc", "objective_math_code_acc", "general_strict_rate", "think_close_rate"]

    models_c = [
        ("base-8k (4,293 tok)", s_base_8k, C_BASE),
        ("opsd-v2-8k (3,259 tok)", s_opsd_8k, C_OPSD),
        ("grpo-v1-8k (2,383 tok, -44.5%)", s_grpo_8k, C_GRPO),
    ]

    x_c = np.arange(len(cats_c))
    w_c = 0.255
    offs_c = (np.arange(len(models_c)) - 1.0) * w_c

    for idx, (label, m, color) in enumerate(models_c):
        vals = [m[k] * 100.0 for k in keys_c]
        bars = ax.bar(
            x_c + offs_c[idx],
            vals,
            width=w_c * 0.88,
            label=label,
            color=color,
            edgecolor="white",
            linewidth=0.7,
            zorder=3,
        )
        for bar, val in zip(bars, vals):
            is_hero = idx == 2
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 1.4,
                f"{val:.1f}" if val < 100 else "100",
                ha="center",
                va="bottom",
                fontsize=7.9 if is_hero else 7.5,
                fontweight="bold" if is_hero else "normal",
                color="#0F172A" if is_hero else "#475569",
            )

    # Delta highlight badges above MATH-500 and HumanEval
    ax.text(
        0 + offs_c[2],
        s_grpo_8k["math500_acc"] * 100 + 7.5,
        "+21.0%",
        ha="center",
        fontsize=8.5,
        fontweight="bold",
        color="#4338CA",
        bbox=dict(boxstyle="round,pad=0.2", fc="#EEF2FF", ec="#818CF8", lw=0.8),
    )
    ax.text(
        1 + offs_c[2],
        s_grpo_8k["humaneval_acc"] * 100 + 6.5,
        "+6.0%",
        ha="center",
        fontsize=8.5,
        fontweight="bold",
        color="#4338CA",
        bbox=dict(boxstyle="round,pad=0.2", fc="#EEF2FF", ec="#818CF8", lw=0.8),
    )

    ax.set_xticks(x_c)
    ax.set_xticklabels(cats_c, fontsize=9.5, fontweight="medium")
    ax.set_ylabel("Score (%)", fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, 108)
    ax.set_title("C. 8K High-Budget Benchmark (Zero System Prompt)", fontsize=12.5, fontweight="bold", pad=12, loc="left")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=3,
        frameon=False,
        fontsize=8.7,
    )

    # =========================================================================
    # Panel D: Blind CoT Quality Scores by Qwen/Qwen3.8-27B Judge (1–5 Scale)
    # =========================================================================
    ax = axes[1, 1]
    style_ax(ax, "x")
    dims = ["overall", "conciseness", "faithfulness", "verification", "clarity"]
    dim_labels = ["Overall", "Conciseness", "Faithfulness", "Verification", "Clarity"]

    base_j = [j_vs_base["baseline_scores"][d] for d in dims]
    opsd_j = [j_vs_opsd["baseline_scores"][d] for d in dims]
    grpo_j = [
        (j_vs_base["candidate_scores"][d] + j_vs_opsd["candidate_scores"][d]) / 2.0
        for d in dims
    ]

    y_d = np.arange(len(dims))
    h_d = 0.25

    b1 = ax.barh(y_d - h_d, base_j, height=h_d * 0.9, label="base", color=C_BASE, edgecolor="white", zorder=3)
    b2 = ax.barh(y_d, opsd_j, height=h_d * 0.9, label="opsd-v2", color=C_OPSD, edgecolor="white", zorder=3)
    b3 = ax.barh(y_d + h_d, grpo_j, height=h_d * 0.9, label="grpo-v1 (avg of 2 blind runs)", color=C_GRPO, edgecolor="white", zorder=3)

    for bars, is_hero in [(b1, False), (b2, False), (b3, True)]:
        for bar in bars:
            w = bar.get_width()
            ax.text(
                w + 0.06,
                bar.get_y() + bar.get_height() / 2.0,
                f"{w:.2f}",
                va="center",
                ha="left",
                fontsize=8.5 if is_hero else 8.0,
                fontweight="bold" if is_hero else "normal",
                color="#0F172A" if is_hero else "#475569",
            )

    # Pairwise Win-Rate callout box placed cleanly in dedicated bottom band (zero overlap with bars)
    win_text = (
        f"27B Blind A/B Win Rates (30 items):   "
        f"grpo-v1 vs base: {j_vs_base['candidate_win_rate']*100:.1f}% Win ({j_vs_base['candidate_wins']}W-{j_vs_base['ties']}T-{j_vs_base['baseline_wins']}L)   |   "
        f"grpo-v1 vs opsd-v2: {j_vs_opsd['candidate_win_rate']*100:.1f}% Win ({j_vs_opsd['candidate_wins']}W-{j_vs_opsd['ties']}T-{j_vs_opsd['baseline_wins']}L)"
    )
    ax.text(
        0.5,
        0.045,
        win_text,
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=7.0,
        fontweight="bold",
        color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.35", fc="#EEF2FF", ec="#A5B4FC", lw=0.9, alpha=0.98),
        zorder=6,
    )

    ax.set_yticks(y_d)
    ax.set_yticklabels(dim_labels, fontsize=10.0, fontweight="medium")
    ax.set_xlabel("Blind Judge Score (1–5 Scale, Higher is Better)", fontsize=10.2, fontweight="bold")
    ax.set_xlim(0, 5.15)
    ax.set_ylim(-1.15, 4.55)
    ax.set_title("D. Blind CoT Quality Evaluation (Qwen/Qwen3.8-27B Judge)", fontsize=12.5, fontweight="bold", pad=12, loc="left")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=3,
        frameon=False,
        fontsize=8.8,
    )

    png_path = OUT_DIR / "benchmark_overview.png"
    svg_path = OUT_DIR / "benchmark_overview.svg"
    fig.savefig(png_path, dpi=300, facecolor="white")
    fig.savefig(svg_path, facecolor="white")
    plt.close(fig)
    print(f"Saved PNG -> {png_path}")
    print(f"Saved SVG -> {svg_path}")


if __name__ == "__main__":
    main()
