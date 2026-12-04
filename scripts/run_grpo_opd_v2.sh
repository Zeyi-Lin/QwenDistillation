#!/usr/bin/env bash
set -euo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p results/logs

echo "============================================================"
echo "[grpo-opd-v2 | Step 1/3] Training grpo-opd-v2 (Hybrid GRPO + Qwen3.8-27B OPD)"
echo "  Init state: results/runs/grpo-v1.json"
echo "============================================================"
uv run python src/train_grpo_opd.py \
  --run-name grpo-opd-v2 \
  --description "grpo-opd-v2: Hybrid GRPO (Outcome+SoftOverlong+AntiRep) + Qwen3.8-27B dense OPD from grpo-v1 on DeepMath [2.5, 5.5]" \
  --swanlab-group grpo-opd-v2 \
  --init-manifest results/runs/grpo-v1.json \
  --teacher-model Qwen/Qwen3.8-27B \
  --num-shards 1 \
  --difficulty-min 2.5 \
  --difficulty-max 5.5 \
  --steps 40 \
  --batch-size 4 \
  --group-size 4 \
  --max-tokens 3584 \
  --overlong-cache 1280 \
  --overlong-penalty-max 0.50 \
  --rep-threshold 0.35 \
  --rep-penalty-max 0.45 \
  --kl-coef 0.25 \
  --kl-clip 5.0 \
  --adv-clip 5.0 \
  --learning-rate 8e-6 \
  --temperature 0.8 \
  --top-p 0.95 \
  --concurrency 8 \
  --system-prompt-dropout \
  --seed 2042

echo "============================================================"
echo "[grpo-opd-v2 | Step 2/3] Launching 3 Parallel Evaluations (concurrency=16 each)"
echo "  Logs: results/logs/grpo_opd_v2_*.log"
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

launch_bg "grpo_opd_v2_eval_4k" \
  uv run python src/eval_cot.py \
    --run-name grpo-opd-v2-4k \
    --swanlab-group grpo-opd-v2-eval \
    --run-manifest results/runs/grpo-opd-v2.json \
    --extra-math500 100 \
    --extra-humaneval 50 \
    --max-tokens 4096 \
    --concurrency 16 \
    --compare-with results/grpo_v1_4k/summary.json \
    --output-dir results/grpo_opd_v2_4k

launch_bg "grpo_opd_v2_eval_4k_sys" \
  uv run python src/eval_cot.py \
    --run-name grpo-opd-v2-4k-sys \
    --swanlab-group grpo-opd-v2-eval \
    --run-manifest results/runs/grpo-opd-v2.json \
    --system-prompt "You are a helpful, rigorous assistant. Think through problems carefully inside <think>...</think> tags before giving a clear, concise final answer." \
    --extra-math500 100 \
    --extra-humaneval 50 \
    --max-tokens 4096 \
    --concurrency 16 \
    --compare-with results/grpo_v1_4k_sys/summary.json \
    --output-dir results/grpo_opd_v2_4k_sys

launch_bg "grpo_opd_v2_eval_8k" \
  uv run python src/eval_cot.py \
    --run-name grpo-opd-v2-8k \
    --swanlab-group grpo-opd-v2-eval \
    --run-manifest results/runs/grpo-opd-v2.json \
    --extra-math500 100 \
    --extra-humaneval 50 \
    --max-tokens 8192 \
    --concurrency 16 \
    --compare-with results/grpo_v1_8k/summary.json \
    --output-dir results/grpo_opd_v2_8k

wait_all

echo "============================================================"
echo "[grpo-opd-v2 | Step 3/3] Launching 2 Parallel 27B Blind Judges + Summaries"
echo "============================================================"

launch_bg "grpo_opd_v2_judge_vs_base" \
  uv run python src/judge_cot.py \
    --run-name judge-grpo-opd-v2-vs-base \
    --swanlab-group grpo-opd-v2-judge \
    --baseline-preds results/r3_e0_4k/predictions.jsonl \
    --candidate-preds results/grpo_opd_v2_4k/predictions.jsonl \
    --baseline-label base \
    --candidate-label grpo-opd-v2 \
    --num-samples 30 \
    --concurrency 10 \
    --output-dir results/grpo_opd_v2_judge_vs_base

launch_bg "grpo_opd_v2_judge_vs_grpo_v1" \
  uv run python src/judge_cot.py \
    --run-name judge-grpo-opd-v2-vs-grpo-v1 \
    --swanlab-group grpo-opd-v2-judge \
    --baseline-preds results/grpo_v1_4k/predictions.jsonl \
    --candidate-preds results/grpo_opd_v2_4k/predictions.jsonl \
    --baseline-label grpo-v1 \
    --candidate-label grpo-opd-v2 \
    --num-samples 30 \
    --concurrency 10 \
    --output-dir results/grpo_opd_v2_judge_vs_grpo_v1

wait_all

uv run python src/summarize_runs.py \
  results/r3_e0_4k/summary.json \
  results/r4_e1a_v2_4k/summary.json \
  results/r4_e3_40_v2_4k/summary.json \
  results/grpo_v1_4k/summary.json \
  results/grpo_opd_v2_4k/summary.json \
  results/grpo_v1_4k_sys/summary.json \
  results/grpo_opd_v2_4k_sys/summary.json \
  --labels base sft-v2 opsd-v2 grpo-v1 grpo-opd-v2 grpo-v1-sys grpo-opd-v2-sys \
  --title "4K 全阶段对比：base → sft-v2 → opsd-v2 → grpo-v1 → grpo-opd-v2" \
  --output results/grpo_opd_v2_4k.md

uv run python src/summarize_runs.py \
  results/r3_e0_4k/summary.json \
  results/r3_e0_8k/summary.json \
  results/grpo_v1_4k/summary.json \
  results/grpo_v1_8k/summary.json \
  results/grpo_opd_v2_4k/summary.json \
  results/grpo_opd_v2_8k/summary.json \
  --labels base-4k base-8k grpo-v1-4k grpo-v1-8k grpo-opd-v2-4k grpo-opd-v2-8k \
  --title "4K vs 8K Pareto 对比：base vs grpo-v1 vs grpo-opd-v2" \
  --output results/grpo_opd_v2_pareto.md

echo "============================================================"
echo "ALL grpo-opd-v2 STEPS COMPLETE!"
echo "  4K Summary     : results/grpo_opd_v2_4k.md"
echo "  Pareto Summary : results/grpo_opd_v2_pareto.md"
echo "  27B Judges     : results/grpo_opd_v2_judge_*/judge_report.md"
echo "============================================================"
