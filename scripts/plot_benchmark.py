"""Generate a publication-grade 4-panel Benchmark figure across all stages + Qwen3.8-27B Ceiling."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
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
    s_grpo_4k = load_json("results/grpo_v1_4k/summary.json")["metrics"]
    s_grpo_8k = load_json("results/grpo_v1_8k/summary.json")["metrics"]
    s_v2_4k = load_json("results/grpo_opd_v2_4k/summary.json")["metrics"]
    s_v2_4k_sys = load_json("results/grpo_opd_v2_4k_sys/summary.json")["metrics"]
    s_v2_8k = load_json("results/grpo_opd_v2_8k/summary.json")["metrics"]
    s_v3_4k = load_json("results/grpo_opd_v3_4k/summary.json")["metrics"]
    s_v3_8k = load_json("results/grpo_opd_v3_8k/summary.json")["metrics"]
    s_27b_4k = load_json("results/teacher_27b_4k/summary.json")["metrics"]
    s_27b_8k = load_json("results/teacher_27b_8k/summary.json")["metrics"]

    j_v2_vs_base = load_json("results/grpo_opd_v2_judge_vs_base/judge_summary.json")
    j_v3_vs_base = load_json("results/grpo_opd_v3_judge_vs_base/judge_summary.json")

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

    C_BASE = "#94A3B8"     # Slate gray
    C_SFT = "#38BDF8"      # Sky blue
    C_GRPO = "#818CF8"     # Soft indigo
    C_V2 = "#4338CA"       # Deep royal indigo (4K champion)
    C_V2_SYS = "#0D9488"   # Crisp emerald teal (4K sys champion)
    C_V3 = "#9333EA"       # Vivid violet (8K & CoT champion)
    C_27B = "#D97706"      # Rich amber-gold (27B Teacher ceiling)

    fig, axes = plt.subplots(2, 2, figsize=(17.0, 11.0), dpi=300)
    fig.subplots_adjust(left=0.055, right=0.975, top=0.875, bottom=0.105, wspace=0.21, hspace=0.39)

    fig.suptitle(
        "Qwen3.5-4B Reasoning Distillation Benchmark vs Qwen3.8-27B Teacher Ceiling",
        fontsize=17.5,
        fontweight="bold",
        color="#0F172A",
        y=0.96,
    )
    fig.text(
        0.5,
        0.922,
        "180-Item Strict-Closure Suite (100 MATH-500 + 50 HumanEval + 30 Built-in)  |  SFT → OPSD → GRPO → GRPO+27B-OPD (v2 & v3)",
        ha="center",
        fontsize=11.0,
        color="#475569",
    )

    def style_ax(ax, grid_axis="y"):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis=grid_axis, linestyle="--", linewidth=0.7, alpha=0.55, color="#CBD5E1", zorder=0)
        ax.set_axisbelow(True)

    # =========================================================================
    # Panel A: 4K Budget Progression vs 27B Teacher Ceiling
    # =========================================================================
    ax = axes[0, 0]
    style_ax(ax, "y")
    categories = ["MATH-500\n(100 items)", "HumanEval\n(50 items)", "Math + Code\n(166 items)", "<think> Closure\n(176 items)"]
    keys_a = ["math500_acc", "humaneval_acc", "objective_math_code_acc", "think_close_rate"]

    models_a = [
        ("base (4B)", s_base_4k, C_BASE, False),
        ("sft-v2", s_sft_4k, C_SFT, False),
        ("grpo-v1", s_grpo_4k, C_GRPO, False),
        ("grpo-opd-v2", s_v2_4k, C_V2, True),
        ("grpo-opd-v2 (sys)", s_v2_4k_sys, C_V2_SYS, True),
        ("Qwen3.8-27B (Teacher)", s_27b_4k, C_27B, True),
    ]

    x = np.arange(len(categories))
    width = 0.132
    offsets = (np.arange(len(models_a)) - (len(models_a) - 1) / 2.0) * width

    for idx, (label, metrics, color, is_bold) in enumerate(models_a):
        vals = [metrics[k] * 100.0 for k in keys_a]
        is_teacher = "27B" in label
        bars = ax.bar(
            x + offsets[idx],
            vals,
            width=width * 0.90,
            label=label,
            color=color,
            edgecolor="#92400E" if is_teacher else "white",
            linewidth=0.9 if is_teacher else 0.55,
            hatch="///" if is_teacher else None,
            alpha=0.88 if is_teacher else 1.0,
            zorder=3,
        )
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 1.2,
                f"{val:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.7 if is_bold else 7.2,
                fontweight="bold" if is_bold else "normal",
                color="#92400E" if is_teacher else ("#0F172A" if is_bold else "#475569"),
            )

    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=9.6, fontweight="medium")
    ax.set_ylabel("Score (%)", fontsize=10.4, fontweight="bold")
    ax.set_ylim(0, 104)
    ax.set_title("A. 4K Budget Progression vs 27B Teacher Ceiling", fontsize=12.4, fontweight="bold", pad=11, loc="left")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=3,
        frameon=False,
        fontsize=8.2,
        handlelength=1.2,
        columnspacing=1.0,
    )

    # =========================================================================
    # Panel B: Accuracy vs Thinking Cost Pareto Frontier (4K & 8K + 27B Ceiling)
    # =========================================================================
    ax = axes[0, 1]
    style_ax(ax, "both")

    ax.plot(
        [s_base_4k["avg_think_tokens"], s_base_8k["avg_think_tokens"]],
        [s_base_4k["objective_math_code_acc"] * 100, s_base_8k["objective_math_code_acc"] * 100],
        linestyle="--",
        color=C_BASE,
        linewidth=1.9,
        zorder=2,
        label="base 4B (4K → 8K)",
    )
    ax.plot(
        [s_v2_4k["avg_think_tokens"], s_v2_8k["avg_think_tokens"]],
        [s_v2_4k["objective_math_code_acc"] * 100, s_v2_8k["objective_math_code_acc"] * 100],
        linestyle="-",
        color=C_V2,
        linewidth=2.4,
        zorder=4,
        label="grpo-opd-v2 (4K → 8K)",
    )
    ax.plot(
        [s_v3_4k["avg_think_tokens"], s_v3_8k["avg_think_tokens"]],
        [s_v3_4k["objective_math_code_acc"] * 100, s_v3_8k["objective_math_code_acc"] * 100],
        linestyle="-",
        color=C_V3,
        linewidth=2.4,
        zorder=4,
        label="grpo-opd-v3 (4K → 8K)",
    )
    ax.plot(
        [s_27b_4k["avg_think_tokens"], s_27b_8k["avg_think_tokens"]],
        [s_27b_4k["objective_math_code_acc"] * 100, s_27b_8k["objective_math_code_acc"] * 100],
        linestyle=":",
        color=C_27B,
        linewidth=2.4,
        zorder=4,
        label="Qwen3.8-27B Ceiling (4K → 8K)",
    )

    points = [
        ("base-4k", s_base_4k, C_BASE, "o", 80, (10, -14), False),
        ("base-8k", s_base_8k, C_BASE, "s", 80, (-64, 10), False),
        ("sft-v2-4k", s_sft_4k, C_SFT, "D", 75, (10, -16), False),
        ("opsd-v2-4k", s_opsd_4k, "#F59E0B", "o", 70, (10, -12), False),
        ("grpo-v1-8k", s_grpo_8k, C_GRPO, "^", 95, (12, -16), False),
        ("grpo-opd-v2-4k", s_v2_4k, C_V2, "*", 240, (-66, -30), True),
        ("grpo-opd-v2 (sys)", s_v2_4k_sys, C_V2_SYS, "*", 260, (10, 8), True),
        ("grpo-opd-v3-8k", s_v3_8k, C_V3, "*", 260, (8, 16), True),
        ("27B-4k", s_27b_4k, C_27B, "P", 130, (-42, 11), True),
        ("27B-8k", s_27b_8k, C_27B, "P", 130, (14, -4), True),
    ]

    for name, m, color, marker, sz, offset, is_hero in points:
        px = m["avg_think_tokens"]
        py = m["objective_math_code_acc"] * 100.0
        ax.scatter(px, py, c=color, marker=marker, s=sz, edgecolors="white", linewidth=0.9, zorder=5)
        extra = " · 3.94×" if "(sys)" in name else ""
        ax.annotate(
            f"{name}\n({py:.1f}%, {px:.0f}t{extra})",
            xy=(px, py),
            xytext=offset,
            textcoords="offset points",
            fontsize=7.3 if not is_hero else 7.8,
            fontweight="bold" if is_hero else "normal",
            color="#92400E" if "27B" in name else ("#0F172A" if is_hero else "#334155"),
            bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=color, alpha=0.93, lw=0.85) if is_hero else None,
            zorder=6,
        )

    ax.annotate(
        "Pareto Optimal (Higher Acc, Fewer Tokens)",
        xy=(1950, 92.2),
        xytext=(2450, 92.2),
        arrowprops=dict(arrowstyle="->", color="#0D9488", lw=1.8),
        fontsize=8.5,
        fontweight="bold",
        color="#0F766E",
        va="center",
    )

    ax.set_xlabel("Average <think> Tokens (Lower = Faster & Cheaper)", fontsize=10.1, fontweight="bold")
    ax.set_ylabel("Math + Code Combined Accuracy (%)", fontsize=10.1, fontweight="bold")
    ax.set_xlim(520, 4800)
    ax.set_ylim(41, 96.5)
    ax.set_title("B. Accuracy–Efficiency Pareto Frontier (4K & 8K)", fontsize=12.4, fontweight="bold", pad=11, loc="left")
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.0)

    # =========================================================================
    # Panel C: 8K High-Budget Benchmark (Zero System Prompt, 4B vs 27B)
    # =========================================================================
    ax = axes[1, 0]
    style_ax(ax, "y")
    cats_c = ["MATH-500\n(Strict)", "HumanEval\n(50 items)", "Math + Code\n(166 items)", "<think>\nClosure", "4-gram Rep\n(Lower Better)"]
    keys_c = ["math500_acc", "humaneval_acc", "objective_math_code_acc", "think_close_rate", "avg_rep_4gram"]

    models_c = [
        ("base-8k (4,293t)", s_base_8k, C_BASE, False),
        ("grpo-opd-v2-8k (2,233t)", s_v2_8k, C_V2, False),
        ("grpo-opd-v3-8k (2,059t, -52%)", s_v3_8k, C_V3, True),
        ("Qwen3.8-27B-8k (1,235t)", s_27b_8k, C_27B, True),
    ]

    x_c = np.arange(len(cats_c))
    w_c = 0.195
    offs_c = (np.arange(len(models_c)) - (len(models_c) - 1) / 2.0) * w_c

    for idx, (label, m, color, is_bold) in enumerate(models_c):
        vals = [m[k] * 100.0 for k in keys_c]
        is_teacher = "27B" in label
        bars = ax.bar(
            x_c + offs_c[idx],
            vals,
            width=w_c * 0.88,
            label=label,
            color=color,
            edgecolor="#92400E" if is_teacher else "white",
            linewidth=0.85 if is_teacher else 0.65,
            hatch="///" if is_teacher else None,
            alpha=0.88 if is_teacher else 1.0,
            zorder=3,
        )
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 1.3,
                f"{val:.1f}" if val < 99.9 else "100",
                ha="center",
                va="bottom",
                fontsize=7.4 if is_bold else 7.0,
                fontweight="bold" if is_bold else "normal",
                color="#92400E" if is_teacher else ("#0F172A" if is_bold else "#475569"),
            )

    ax.text(
        0 + offs_c[2],
        s_v3_8k["math500_acc"] * 100 + 7.5,
        "+27%",
        ha="center",
        fontsize=7.9,
        fontweight="bold",
        color="#6B21A8",
        bbox=dict(boxstyle="round,pad=0.18", fc="#F3E8FF", ec="#C084FC", lw=0.8),
    )
    ax.text(
        1 + offs_c[1],
        s_v2_8k["humaneval_acc"] * 100 + 8.0,
        ">27B!",
        ha="center",
        fontsize=7.6,
        fontweight="bold",
        color="#3730A3",
        bbox=dict(boxstyle="round,pad=0.18", fc="#EEF2FF", ec="#818CF8", lw=0.8),
    )

    ax.set_xticks(x_c)
    ax.set_xticklabels(cats_c, fontsize=9.3, fontweight="medium")
    ax.set_ylabel("Score / Rate (%)", fontsize=10.4, fontweight="bold")
    ax.set_ylim(0, 112)
    ax.set_title("C. 8K High-Budget Benchmark (Zero System Prompt)", fontsize=12.4, fontweight="bold", pad=11, loc="left")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=2,
        frameon=False,
        fontsize=8.2,
    )

    # =========================================================================
    # Panel D: Blind CoT Quality Scores by Qwen/Qwen3.8-27B Judge (1–5 Scale)
    # =========================================================================
    ax = axes[1, 1]
    style_ax(ax, "x")
    dims = ["overall", "conciseness", "faithfulness", "verification", "clarity"]
    dim_labels = ["Overall", "Conciseness", "Faithfulness", "Verification", "Clarity"]

    base_j = [j_v3_vs_base["baseline_scores"][d] for d in dims]
    v2_j = [j_v2_vs_base["candidate_scores"][d] for d in dims]
    v3_j = [j_v3_vs_base["candidate_scores"][d] for d in dims]

    y_d = np.arange(len(dims))
    h_d = 0.25

    b1 = ax.barh(y_d - h_d, base_j, height=h_d * 0.9, label="base (4B)", color=C_BASE, edgecolor="white", zorder=3)
    b2 = ax.barh(y_d, v2_j, height=h_d * 0.9, label="grpo-opd-v2 (76.7% Win)", color=C_V2, edgecolor="white", zorder=3)
    b3 = ax.barh(y_d + h_d, v3_j, height=h_d * 0.9, label="grpo-opd-v3 (80.0% Win)", color=C_V3, edgecolor="white", zorder=3)

    for bars, is_hero in [(b1, False), (b2, True), (b3, True)]:
        for bar in bars:
            w = bar.get_width()
            ax.text(
                w + 0.06,
                bar.get_y() + bar.get_height() / 2.0,
                f"{w:.2f}",
                va="center",
                ha="left",
                fontsize=8.2 if is_hero else 7.8,
                fontweight="bold" if is_hero else "normal",
                color="#0F172A" if is_hero else "#475569",
            )

    win_text = (
        f"27B Blind A/B (30 items):   "
        f"grpo-opd-v3 vs base: {j_v3_vs_base['candidate_win_rate']*100:.1f}% Win ({j_v3_vs_base['candidate_wins']}W-{j_v3_vs_base['ties']}T-{j_v3_vs_base['baseline_wins']}L, +1.32)   |   "
        f"v2 vs base: {j_v2_vs_base['candidate_win_rate']*100:.1f}% Win (+1.28)"
    )
    ax.text(
        0.5,
        0.04,
        win_text,
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=6.9,
        fontweight="bold",
        color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.34", fc="#F3E8FF", ec="#C084FC", lw=0.9, alpha=0.98),
        zorder=6,
    )

    ax.set_yticks(y_d)
    ax.set_yticklabels(dim_labels, fontsize=9.8, fontweight="medium")
    ax.set_xlabel("Blind Judge Score (1–5 Scale, Higher is Better)", fontsize=10.1, fontweight="bold")
    ax.set_xlim(0, 5.15)
    ax.set_ylim(-1.15, 4.55)
    ax.set_title("D. Blind CoT Quality Evaluation (Qwen/Qwen3.8-27B Judge)", fontsize=12.4, fontweight="bold", pad=11, loc="left")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=3,
        frameon=False,
        fontsize=8.3,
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
