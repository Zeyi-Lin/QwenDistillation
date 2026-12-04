#!/usr/bin/env bash
set -euo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p results/logs

echo "============================================================"
echo "[grpo-opd-v3 | Step 1/3] Training grpo-opd-v3"
echo "  Init state : results/runs/grpo-opd-v2.json"
echo "  Mix        : 75% DeepMath [4.5, 8.0] + 25% MBPP Code RLVR"
echo "  Shaping    : SoftOverlong (-0.5) + Unclosed (-0.3) + TailRep (350w, -0.5)"
echo "  OPD Teacher: Qwen/Qwen3.8-27B (kl_coef 0.30 -> 0.20 linear anneal)"
echo "============================================================"
uv run python src/train_grpo_opd.py \
  --run-name grpo-opd-v3 \
  --description "grpo-opd-v3: Multi-domain Math [4.5,8.0] (75%) + MBPP Code (25%) GRPO (TailAntiRep + UnclosedPen) + Qwen3.8-27B OPD (0.30->0.20) from grpo-opd-v2" \
  --swanlab-group grpo-opd-v3 \
  --init-manifest results/runs/grpo-opd-v2.json \
  --teacher-model Qwen/Qwen3.8-27B \
  --num-shards 1 \
  --difficulty-min 4.5 \
  --difficulty-max 8.0 \
  --code-ratio 0.25 \
  --steps 60 \
  --batch-size 4 \
  --group-size 4 \
  --max-tokens 3584 \
  --overlong-cache 1280 \
  --overlong-penalty-max 0.50 \
  --unclosed-penalty 0.30 \
  --rep-threshold 0.32 \
  --rep-penalty-max 0.50 \
  --tail-rep-words 350 \
  --kl-coef 0.30 \
  --kl-coef-end 0.20 \
  --kl-clip 5.0 \
  --adv-clip 5.0 \
  --learning-rate 6e-6 \
  --temperature 0.8 \
  --top-p 0.95 \
  --concurrency 8 \
  --system-prompt-dropout \
  --seed 3042

echo "============================================================"
echo "[grpo-opd-v3 | Step 2/3] Launching 3 Parallel Evaluations (concurrency=16 each)"
echo "  Logs: results/logs/grpo_opd_v3_*.log"
echo "============================================================"

PIDS=()
NAMES=()

launch_bg() {
  local name="$1"
  shift
  echo "  -> starting ${name} (log: results/logs/${name}.log)"
  "$@" > "results/logs/${name}.log" 2>&1 &
  PIDS+=("$!")
  NAMES+=("${name}")
}

wait_all() {
  local failed=0
  for i in "${!PIDS[@]}"; do
    if wait "${PIDS[$i]}"; then
      echo "  [OK] ${NAMES[$i]} finished."
    else
      echo "  [FAIL] ${NAMES[$i]} exited with error! Check results/logs/${NAMES[$i]}.log"
      failed=1
    fi
  done
  PIDS=()
  NAMES=()
  if [[ "${failed}" -ne 0 ]]; then
    exit 1
  fi
}

launch_bg "grpo_opd_v3_eval_4k" \
  uv run python src/eval_cot.py \
    --run-name grpo-opd-v3-4k \
    --swanlab-group grpo-opd-v3-eval \
    --run-manifest results/runs/grpo-opd-v3.json \
    --extra-math500 100 \
    --extra-humaneval 50 \
    --max-tokens 4096 \
    --concurrency 16 \
    --compare-with results/grpo_opd_v2_4k/summary.json \
    --output-dir results/grpo_opd_v3_4k

launch_bg "grpo_opd_v3_eval_4k_sys" \
  uv run python src/eval_cot.py \
    --run-name grpo-opd-v3-4k-sys \
    --swanlab-group grpo-opd-v3-eval \
    --run-manifest results/runs/grpo-opd-v3.json \
    --system-prompt "You are a helpful, rigorous assistant. Think through problems carefully inside <think>...</think> tags before giving a clear, concise final answer." \
    --extra-math500 100 \
    --extra-humaneval 50 \
    --max-tokens 4096 \
    --concurrency 16 \
    --compare-with results/grpo_opd_v2_4k_sys/summary.json \
    --output-dir results/grpo_opd_v3_4k_sys

launch_bg "grpo_opd_v3_eval_8k" \
  uv run python src/eval_cot.py \
    --run-name grpo-opd-v3-8k \
    --swanlab-group grpo-opd-v3-eval \
    --run-manifest results/runs/grpo-opd-v3.json \
    --extra-math500 100 \
    --extra-humaneval 50 \
    --max-tokens 8192 \
    --concurrency 16 \
    --compare-with results/grpo_opd_v2_8k/summary.json \
    --output-dir results/grpo_opd_v3_8k

wait_all

echo "============================================================"
echo "[grpo-opd-v3 | Step 3/3] Launching 2 Parallel 27B Blind Judges + Summaries"
echo "============================================================"

launch_bg "grpo_opd_v3_judge_vs_base" \
  uv run python src/judge_cot.py \
    --run-name judge-grpo-opd-v3-vs-base \
    --swanlab-group grpo-opd-v3-judge \
    --baseline-preds results/r3_e0_4k/predictions.jsonl \
    --candidate-preds results/grpo_opd_v3_4k/predictions.jsonl \
    --baseline-label base \
    --candidate-label grpo-opd-v3 \
    --num-samples 30 \
    --concurrency 10 \
    --output-dir results/grpo_opd_v3_judge_vs_base

launch_bg "grpo_opd_v3_judge_vs_v2" \
  uv run python src/judge_cot.py \
    --run-name judge-grpo-opd-v3-vs-v2 \
    --swanlab-group grpo-opd-v3-judge \
    --baseline-preds results/grpo_opd_v2_4k/predictions.jsonl \
    --candidate-preds results/grpo_opd_v3_4k/predictions.jsonl \
    --baseline-label grpo-opd-v2 \
    --candidate-label grpo-opd-v3 \
    --num-samples 30 \
    --concurrency 10 \
    --output-dir results/grpo_opd_v3_judge_vs_v2

wait_all

uv run python src/summarize_runs.py \
  results/r3_e0_4k/summary.json \
  results/r4_e1a_v2_4k/summary.json \
  results/r4_e3_40_v2_4k/summary.json \
  results/grpo_v1_4k/summary.json \
  results/grpo_opd_v2_4k/summary.json \
  results/grpo_opd_v3_4k/summary.json \
  results/grpo_opd_v2_4k_sys/summary.json \
  results/grpo_opd_v3_4k_sys/summary.json \
  --labels base sft-v2 opsd-v2 grpo-v1 grpo-opd-v2 grpo-opd-v3 grpo-opd-v2-sys grpo-opd-v3-sys \
  --title "4K 全阶段对比：base → sft-v2 → opsd-v2 → grpo-v1 → grpo-opd-v2 → grpo-opd-v3" \
  --output results/grpo_opd_v3_4k.md

uv run python src/summarize_runs.py \
  results/r3_e0_4k/summary.json \
  results/r3_e0_8k/summary.json \
  results/grpo_opd_v2_4k/summary.json \
  results/grpo_opd_v2_8k/summary.json \
  results/grpo_opd_v3_4k/summary.json \
  results/grpo_opd_v3_8k/summary.json \
  --labels base-4k base-8k grpo-opd-v2-4k grpo-opd-v2-8k grpo-opd-v3-4k grpo-opd-v3-8k \
  --title "4K vs 8K Pareto 对比：base vs grpo-opd-v2 vs grpo-opd-v3" \
  --output results/grpo_opd_v3_pareto.md

echo "============================================================"
echo "ALL grpo-opd-v3 STEPS COMPLETE!"
echo "  4K Summary     : results/grpo_opd_v3_4k.md"
echo "  Pareto Summary : results/grpo_opd_v3_pareto.md"
echo "  27B Judges     : results/grpo_opd_v3_judge_*/judge_report.md"
echo "============================================================"
