#!/usr/bin/env bash
set -euo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p results/logs

echo "============================================================"
echo "[Step 1] Evaluating Qwen/Qwen3.8-27B Teacher Ceiling (4K & 8K)"
echo "  Suite: 180 items (100 MATH-500 + 50 HumanEval + 30 built-in)"
echo "  Logs : results/logs/teacher_27b_*.log"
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

launch_bg "teacher_27b_eval_4k" \
  uv run python src/eval_cot.py \
    --run-name teacher-27b-4k \
    --swanlab-group teacher-27b-eval \
    --base-model Qwen/Qwen3.8-27B \
    --extra-math500 100 \
    --extra-humaneval 50 \
    --max-tokens 4096 \
    --concurrency 12 \
    --compare-with results/grpo_opd_v2_4k/summary.json \
    --output-dir results/teacher_27b_4k

launch_bg "teacher_27b_eval_8k" \
  uv run python src/eval_cot.py \
    --run-name teacher-27b-8k \
    --swanlab-group teacher-27b-eval \
    --base-model Qwen/Qwen3.8-27B \
    --extra-math500 100 \
    --extra-humaneval 50 \
    --max-tokens 8192 \
    --concurrency 12 \
    --compare-with results/grpo_opd_v2_8k/summary.json \
    --output-dir results/teacher_27b_8k

failed=0
for i in "${!PIDS[@]}"; do
  if wait "${PIDS[$i]}"; then
    echo "  [OK] ${NAMES[$i]} finished."
  else
    echo "  [FAIL] ${NAMES[$i]} exited with error! Check results/logs/${NAMES[$i]}.log"
    failed=1
  fi
done
if [[ "${failed}" -ne 0 ]]; then
  exit 1
fi

uv run python src/summarize_runs.py \
  results/r3_e0_4k/summary.json \
  results/grpo_opd_v2_4k/summary.json \
  results/grpo_opd_v2_4k_sys/summary.json \
  results/teacher_27b_4k/summary.json \
  results/r3_e0_8k/summary.json \
  results/grpo_opd_v2_8k/summary.json \
  results/teacher_27b_8k/summary.json \
  --labels base-4k grpo-opd-v2-4k grpo-opd-v2-4k-sys teacher-27b-4k base-8k grpo-opd-v2-8k teacher-27b-8k \
  --title "Student (4B) vs Teacher Ceiling (Qwen3.8-27B): 4K & 8K" \
  --output results/teacher_27b_ceiling.md

echo "============================================================"
echo "ALL Qwen3.8-27B Ceiling Evals COMPLETE!"
echo "  Summary: results/teacher_27b_ceiling.md"
echo "============================================================"
