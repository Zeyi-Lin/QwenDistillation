#!/usr/bin/env bash
set -euo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p results/logs

echo "============================================================"
echo "[grpo-v1 | Step 1/3] Training grpo-v1 (DeepMath-103K GRPO + Soft Overlong + Anti-Rep)"
echo "  Init state: results/runs/r4-e3-40-v2-opsd.json"
echo "============================================================"
uv run python src/train_grpo.py \
  --run-name grpo-v1 \
  --description "grpo-v1: Stage 3 GRPO from opsd-v2 on DeepMath-103K (importance_sampling + Soft Overlong + Anti-Rep)" \
  --swanlab-group grpo-v1 \
  --init-manifest results/runs/r4-e3-40-v2-opsd.json \
  --num-shards 1 \
  --difficulty-min 3.0 \
  --difficulty-max 6.5 \
  --steps 40 \
  --batch-size 4 \
  --group-size 4 \
  --max-tokens 3072 \
  --overlong-cache 1024 \
  --overlong-penalty-max 0.50 \
  --rep-threshold 0.40 \
  --rep-penalty-max 0.30 \
  --learning-rate 1e-5 \
  --temperature 0.8 \
  --top-p 0.95 \
  --concurrency 8 \
  --system-prompt-dropout \
  --seed 42

echo "============================================================"
echo "[grpo-v1 | Step 2/3] Launching 3 Parallel Evaluations (concurrency=16 each)"
echo "  Logs: results/logs/grpo_v1_*.log"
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

launch_bg "grpo_v1_eval_4k" \
  uv run python src/eval_cot.py \
    --run-name grpo-v1-4k \
    --swanlab-group grpo-v1-eval \
    --run-manifest results/runs/grpo-v1.json \
    --extra-math500 100 \
    --extra-humaneval 50 \
    --max-tokens 4096 \
    --concurrency 16 \
    --compare-with results/r3_e0_4k/summary.json \
    --output-dir results/grpo_v1_4k

launch_bg "grpo_v1_eval_4k_sys" \
  uv run python src/eval_cot.py \
    --run-name grpo-v1-4k-sys \
    --swanlab-group grpo-v1-eval \
    --run-manifest results/runs/grpo-v1.json \
    --system-prompt "You are a helpful, rigorous assistant. Think through problems carefully inside <think>...</think> tags before giving a clear, concise final answer." \
    --extra-math500 100 \
    --extra-humaneval 50 \
    --max-tokens 4096 \
    --concurrency 16 \
    --compare-with results/r4_e3_40_v2_4k_sys/summary.json \
    --output-dir results/grpo_v1_4k_sys

launch_bg "grpo_v1_eval_8k" \
  uv run python src/eval_cot.py \
    --run-name grpo-v1-8k \
    --swanlab-group grpo-v1-eval \
    --run-manifest results/runs/grpo-v1.json \
    --extra-math500 100 \
    --extra-humaneval 50 \
    --max-tokens 8192 \
    --concurrency 16 \
    --compare-with results/r3_e0_8k/summary.json \
    --output-dir results/grpo_v1_8k

wait_all

echo "============================================================"
echo "[grpo-v1 | Step 3/3] Launching 2 Parallel 27B Blind Judges (Qwen/Qwen3.8-27B) + Summaries"
echo "============================================================"

launch_bg "grpo_v1_judge_vs_base" \
  uv run python src/judge_cot.py \
    --run-name judge-grpo-v1-vs-base \
    --swanlab-group grpo-v1-judge \
    --baseline-preds results/r3_e0_4k/predictions.jsonl \
    --candidate-preds results/grpo_v1_4k/predictions.jsonl \
    --baseline-label base \
    --candidate-label grpo-v1 \
    --num-samples 30 \
    --concurrency 10 \
    --output-dir results/grpo_v1_judge_vs_base

launch_bg "grpo_v1_judge_vs_opsd" \
  uv run python src/judge_cot.py \
    --run-name judge-grpo-v1-vs-opsd \
    --swanlab-group grpo-v1-judge \
    --baseline-preds results/r4_e3_40_v2_4k/predictions.jsonl \
    --candidate-preds results/grpo_v1_4k/predictions.jsonl \
    --baseline-label opsd-v2 \
    --candidate-label grpo-v1 \
    --num-samples 30 \
    --concurrency 10 \
    --output-dir results/grpo_v1_judge_vs_opsd

wait_all

uv run python src/summarize_runs.py \
  results/r3_e0_4k/summary.json \
  results/r4_e1a_v2_4k/summary.json \
  results/r4_e3_40_v2_4k/summary.json \
  results/grpo_v1_4k/summary.json \
  results/r4_e1a_v2_4k_sys/summary.json \
  results/r4_e3_40_v2_4k_sys/summary.json \
  results/grpo_v1_4k_sys/summary.json \
  --labels base sft-v2 opsd-v2 grpo-v1 sft-v2-sys opsd-v2-sys grpo-v1-sys \
  --title "4K 综合对比：base vs sft-v2 vs opsd-v2 vs grpo-v1" \
  --output results/grpo_v1_4k.md

uv run python src/summarize_runs.py \
  results/r3_e0_4k/summary.json \
  results/r3_e0_8k/summary.json \
  results/r4_e3_40_v2_4k/summary.json \
  results/r4_e3_40_v2_8k/summary.json \
  results/grpo_v1_4k/summary.json \
  results/grpo_v1_8k/summary.json \
  --labels base-4k base-8k opsd-v2-4k opsd-v2-8k grpo-v1-4k grpo-v1-8k \
  --title "4K vs 8K Pareto 对比：base vs opsd-v2 vs grpo-v1" \
  --output results/grpo_v1_pareto.md

echo "============================================================"
echo "ALL grpo-v1 STEPS COMPLETE!"
echo "  4K Summary     : results/grpo_v1_4k.md"
echo "  Pareto Summary : results/grpo_v1_pareto.md"
echo "  27B Judges     : results/grpo_v1_judge_*/judge_report.md"
echo "============================================================"
