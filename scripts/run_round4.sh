#!/usr/bin/env bash
set -euo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p results/logs

echo "============================================================"
echo "[Round 4 - Step 1/5] Preparing V2 dataset (System Prompt Dropout + Multi-Source Code CoT)"
echo "============================================================"
uv run python src/prepare_data.py \
  --dataset-id HelioAI/Claude-Fable-5-5500x MoreThought/Fable-5.1-Max-Reasoning-Filtered-10000x \
  --output-dir data/processed_v2 \
  --max-train-samples 2000 \
  --val-samples 150 \
  --max-length 6144 \
  --domain-ratios math:0.45,code:0.30,general:0.25 \
  --system-prompt-dropout \
  --seed 42

echo "============================================================"
echo "[Round 4 - Step 2/5] Training E1a-v2 (1 epoch Uniform SFT with System Prompt Dropout)"
echo "============================================================"
uv run python src/train_sft.py \
  --run-name r4-e1a-v2-sft \
  --description "Round 4 V2 SFT: 2K balanced Math/Code/General + 50/30/20 System Prompt Dropout" \
  --swanlab-group round4-v2 \
  --train-file data/processed_v2/train.jsonl \
  --val-file data/processed_v2/val.jsonl \
  --num-epochs 1 \
  --batch-size 8 \
  --lora-rank 32 \
  --learning-rate 1e-4 \
  --think-weight 1.0 \
  --answer-weight 1.0

echo "============================================================"
echo "[Round 4 - Step 3/5] Training E3-40-v2 (40-step early-stopped OPSD + length-drift guard)"
echo "============================================================"
uv run python src/train_opsd.py \
  --run-name r4-e3-40-v2-opsd \
  --description "Round 4 V2 early-stopped 40-step OPSD from E1a-v2 with length-drift guard" \
  --swanlab-group round4-v2 \
  --init-manifest results/runs/r4-e1a-v2-sft.json \
  --train-file data/processed_v2/train.jsonl \
  --steps 40 \
  --batch-size 4 \
  --group-size 2 \
  --max-completion-tokens 2048 \
  --max-total-tokens 9216 \
  --kl-penalty-coef 0.5 \
  --kl-clip 5.0 \
  --learning-rate 2e-5 \
  --max-len-growth-ratio 1.25 \
  --early-stop-on-len-drift \
  --seed 42

echo "============================================================"
echo "[Round 4 - Step 4/5] Launching 4 Parallel Evaluation Processes (concurrency=16 each)"
echo "  Logs: results/logs/r4_eval_*.log"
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

# Reuses existing results/r3_e0_4k/summary.json & results/r3_e0_8k/summary.json (exact same 180 items, empty sys prompt)
launch_bg "r4_eval_e1a_v2_4k" \
  uv run python src/eval_cot.py \
    --run-name r4-e1a-v2-4k \
    --swanlab-group round4-eval \
    --run-manifest results/runs/r4-e1a-v2-sft.json \
    --extra-math500 100 \
    --extra-humaneval 50 \
    --max-tokens 4096 \
    --concurrency 16 \
    --compare-with results/r3_e0_4k/summary.json \
    --output-dir results/r4_e1a_v2_4k

launch_bg "r4_eval_e3_40_v2_4k" \
  uv run python src/eval_cot.py \
    --run-name r4-e3-40-v2-4k \
    --swanlab-group round4-eval \
    --run-manifest results/runs/r4-e3-40-v2-opsd.json \
    --extra-math500 100 \
    --extra-humaneval 50 \
    --max-tokens 4096 \
    --concurrency 16 \
    --compare-with results/r3_e0_4k/summary.json \
    --output-dir results/r4_e3_40_v2_4k

launch_bg "r4_eval_e3_40_v2_8k" \
  uv run python src/eval_cot.py \
    --run-name r4-e3-40-v2-8k \
    --swanlab-group round4-eval \
    --run-manifest results/runs/r4-e3-40-v2-opsd.json \
    --extra-math500 100 \
    --extra-humaneval 50 \
    --max-tokens 8192 \
    --concurrency 16 \
    --compare-with results/r3_e0_8k/summary.json \
    --output-dir results/r4_e3_40_v2_8k

launch_bg "r4_eval_e3_40_v2_4k_sys" \
  uv run python src/eval_cot.py \
    --run-name r4-e3-40-v2-4k-sys \
    --swanlab-group round4-eval \
    --run-manifest results/runs/r4-e3-40-v2-opsd.json \
    --system-prompt "You are a helpful, rigorous assistant. Think through problems carefully inside <think>...</think> tags before giving a clear, concise final answer." \
    --extra-math500 100 \
    --extra-humaneval 50 \
    --max-tokens 4096 \
    --concurrency 16 \
    --compare-with results/r3_e0_4k/summary.json \
    --output-dir results/r4_e3_40_v2_4k_sys

wait_all

echo "============================================================"
echo "[Round 4 - Step 5/5] Launching 2 Parallel Strong-Judge Blind CoT Evals + Summaries"
echo "============================================================"
launch_bg "r4_judge_e0_vs_e3_v2" \
  uv run python src/judge_cot.py \
    --run-name judge-r4-e0-vs-e3-v2 \
    --swanlab-group round4-judge \
    --baseline-preds results/r3_e0_4k/predictions.jsonl \
    --candidate-preds results/r4_e3_40_v2_4k/predictions.jsonl \
    --baseline-label E0-Base \
    --candidate-label E3-40-v2 \
    --num-samples 30 \
    --concurrency 10 \
    --output-dir results/r4_judge_e0_vs_e3_v2

launch_bg "r4_judge_e1a_v2_vs_e3_v2" \
  uv run python src/judge_cot.py \
    --run-name judge-r4-e1a-v2-vs-e3-v2 \
    --swanlab-group round4-judge \
    --baseline-preds results/r4_e1a_v2_4k/predictions.jsonl \
    --candidate-preds results/r4_e3_40_v2_4k/predictions.jsonl \
    --baseline-label E1a-v2-SFT \
    --candidate-label E3-40-v2 \
    --num-samples 30 \
    --concurrency 10 \
    --output-dir results/r4_judge_e1a_v2_vs_e3_v2

wait_all

uv run python src/summarize_runs.py \
  results/r3_e0_4k/summary.json \
  results/r4_e1a_v2_4k/summary.json \
  results/r4_e3_40_v2_4k/summary.json \
  results/r4_e3_40_v2_4k_sys/summary.json \
  --output results/r4_4k_comparison.md

uv run python src/summarize_runs.py \
  results/r3_e0_4k/summary.json \
  results/r3_e0_8k/summary.json \
  results/r4_e3_40_v2_4k/summary.json \
  results/r4_e3_40_v2_8k/summary.json \
  --output results/r4_pareto_comparison.md

echo "============================================================"
echo "ALL ROUND 4 STEPS COMPLETE!"
echo "  4K Summary     : results/r4_4k_comparison.md"
echo "  Pareto Summary : results/r4_pareto_comparison.md"
echo "  Judge Reports  : results/r4_judge_*/judge_report.md"
echo "============================================================"
