#!/usr/bin/env bash
# ==============================================================================
# FROZEN AutoResearch Runner for QwenFable (grpo-opd-v3 optimization loop)
#
# DO NOT MODIFY THIS FILE DURING AUTORESEARCH LOOPS.
#
# Enforces hard guardrails:
#   - MAX_EXPERIMENTS = 10  (checked against results/autoresearch_ledger.tsv)
#   - MAX_STEPS       = 60  (checked against STEPS in scripts/autoresearch_hparams.env)
#   - Fixed 4K + 8K empty-sys evaluation (100 MATH-500 + 50 HumanEval + 30 built-in)
#   - Fixed single scalar scoring via scripts/score_experiment.py
#
# Usage:
#   bash scripts/autoresearch_run.sh run <exp_id> "<hypothesis>"
#   bash scripts/autoresearch_run.sh promote <exp_id>
#   bash scripts/autoresearch_run.sh register-baseline <exp_id> <manifest_json> <eval_4k_summary> <eval_8k_summary> "<description>"
#   bash scripts/autoresearch_run.sh status
# ==============================================================================
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

readonly MAX_EXPERIMENTS=10
readonly MAX_STEPS=60
readonly LEDGER_PATH="results/autoresearch_ledger.tsv"
readonly HPARAMS_FILE="scripts/autoresearch_hparams.env"
readonly SYS_PROMPT_4K="You are a helpful, rigorous assistant. Think through problems carefully inside <think>...</think> tags before giving a clear, concise final answer."

mkdir -p results/logs results/runs

usage() {
  cat <<'EOF'
Usage:
  bash scripts/autoresearch_run.sh status
  bash scripts/autoresearch_run.sh run <exp_id> "<hypothesis>"
  bash scripts/autoresearch_run.sh promote <exp_id>
  bash scripts/autoresearch_run.sh register-baseline <exp_id> <manifest_json> <eval_4k_summary> <eval_8k_summary> "<description>"
EOF
}

resolve_best_manifest() {
  uv run python - "${LEDGER_PATH}" <<'PY'
import json, subprocess, sys
from pathlib import Path

ledger = Path(sys.argv[1])
out = subprocess.check_output(
    [sys.executable, "scripts/score_experiment.py", "--ledger", str(ledger), "--print-best"],
    text=True,
)
best = json.loads(out)
manifest = best.get("manifest_path", "")
if manifest and Path(manifest).exists():
    print(manifest)
elif Path("results/runs/grpo-opd-v3.json").exists():
    print("results/runs/grpo-opd-v3.json")
elif Path("results/runs/grpo-opd-v2.json").exists():
    print("results/runs/grpo-opd-v2.json")
else:
    print("")
PY
}

cmd_status() {
  uv run python scripts/score_experiment.py --ledger "${LEDGER_PATH}" --leaderboard
  uv run python scripts/score_experiment.py --ledger "${LEDGER_PATH}" --check-budget "${MAX_EXPERIMENTS}" || true
}

cmd_register_baseline() {
  if [[ $# -lt 5 ]]; then
    echo "ERROR: register-baseline requires 5 arguments." >&2
    usage >&2
    exit 1
  fi
  local exp_id="$1"
  local manifest_json="$2"
  local eval_4k="$3"
  local eval_8k="$4"
  local desc="$5"
  local commit_sha
  commit_sha="$(git rev-parse --short HEAD)"
  local steps=0
  if [[ -f "${manifest_json}" ]]; then
    steps="$(uv run python -c "import json,sys; print(json.load(open(sys.argv[1])).get('steps', 0))" "${manifest_json}")"
  fi

  uv run python scripts/score_experiment.py \
    --eval-4k "${eval_4k}" \
    --eval-8k "${eval_8k}" \
    --ledger "${LEDGER_PATH}" \
    --append \
    --status-override baseline \
    --exp-id "${exp_id}" \
    --commit "${commit_sha}" \
    --init-manifest "-" \
    --manifest-path "${manifest_json}" \
    --steps "${steps}" \
    --hypothesis "${desc}"
}

cmd_run() {
  if [[ $# -lt 2 ]]; then
    echo "ERROR: run requires <exp_id> and \"<hypothesis>\"." >&2
    usage >&2
    exit 1
  fi
  local exp_id="$1"
  local hypothesis="$2"

  if [[ ! "${exp_id}" =~ ^[a-zA-Z0-9._-]+$ ]]; then
    echo "ERROR: exp_id '${exp_id}' must match [a-zA-Z0-9._-]+" >&2
    exit 1
  fi

  # 1. Enforce experiment budget guardrail
  uv run python scripts/score_experiment.py --ledger "${LEDGER_PATH}" --check-budget "${MAX_EXPERIMENTS}"

  # 2. Load editable hyperparameters
  if [[ ! -f "${HPARAMS_FILE}" ]]; then
    echo "ERROR: Missing ${HPARAMS_FILE}" >&2
    exit 1
  fi
  # shellcheck disable=SC1090
  source "${HPARAMS_FILE}"

  # 3. Enforce hard steps guardrail (1..60)
  if ! [[ "${STEPS:-0}" =~ ^[0-9]+$ ]] || (( STEPS < 1 || STEPS > MAX_STEPS )); then
    echo "ERROR: STEPS=${STEPS:-unset} violates hard guardrail [1, ${MAX_STEPS}]." >&2
    exit 1
  fi

  # 4. Resolve warm-start checkpoint manifest
  local init_manifest="${INIT_MANIFEST:-auto}"
  if [[ "${init_manifest}" == "auto" ]]; then
    init_manifest="$(resolve_best_manifest)"
  fi
  if [[ -z "${init_manifest}" || ! -f "${init_manifest}" ]]; then
    echo "ERROR: Resolved init manifest does not exist: '${init_manifest}'." >&2
    echo "Hint: If grpo-opd-v3 is still training, wait for results/runs/grpo-opd-v3.json or set INIT_MANIFEST explicitly." >&2
    exit 1
  fi

  local commit_sha
  commit_sha="$(git rev-parse --short HEAD)"
  local run_name="ar-${exp_id}"
  local manifest_path="results/runs/${run_name}.json"
  local eval_4k_dir="results/ar_${exp_id}_4k"
  local eval_8k_dir="results/ar_${exp_id}_8k"
  local train_log="results/logs/ar_${exp_id}_train.log"
  local eval_4k_log="results/logs/ar_${exp_id}_eval_4k.log"
  local eval_8k_log="results/logs/ar_${exp_id}_eval_8k.log"

  echo "============================================================"
  echo "[AutoResearch | ${exp_id}] Starting experiment"
  echo "  Commit        : ${commit_sha}"
  echo "  Init Manifest : ${init_manifest}"
  echo "  Steps         : ${STEPS} (hard cap: ${MAX_STEPS})"
  echo "  Hypothesis    : ${hypothesis}"
  echo "  Train Log     : ${train_log}"
  echo "============================================================"

  local train_cmd=(
    uv run python src/train_grpo_opd.py
    --run-name "${run_name}"
    --description "AutoResearch ${exp_id}: ${hypothesis}"
    --swanlab-group "autoresearch-v3"
    --init-manifest "${init_manifest}"
    --teacher-model "${TEACHER_MODEL:-Qwen/Qwen3.8-27B}"
    --num-shards "${NUM_SHARDS:-1}"
    --difficulty-min "${DIFFICULTY_MIN:-3.5}"
    --difficulty-max "${DIFFICULTY_MAX:-7.0}"
    --code-ratio "${CODE_RATIO:-0.25}"
    --steps "${STEPS}"
    --batch-size "${BATCH_SIZE:-4}"
    --group-size "${GROUP_SIZE:-4}"
    --max-tokens "${MAX_TOKENS:-3584}"
    --overlong-cache "${OVERLONG_CACHE:-1280}"
    --overlong-penalty-max "${OVERLONG_PENALTY_MAX:-0.50}"
    --unclosed-penalty "${UNCLOSED_PENALTY:-0.30}"
    --rep-threshold "${REP_THRESHOLD:-0.32}"
    --rep-penalty-max "${REP_PENALTY_MAX:-0.50}"
    --tail-rep-words "${TAIL_REP_WORDS:-350}"
    --kl-coef "${KL_COEF:-0.30}"
    --kl-coef-end "${KL_COEF_END:-0.20}"
    --kl-clip "${KL_CLIP:-5.0}"
    --adv-clip "${ADV_CLIP:-5.0}"
    --learning-rate "${LEARNING_RATE:-6e-6}"
    --temperature "${TEMPERATURE:-0.8}"
    --top-p "${TOP_P:-0.95}"
    --concurrency "${CONCURRENCY:-8}"
    --system-prompt-dropout
    --max-len-growth-ratio "${MAX_LEN_GROWTH_RATIO:-1.30}"
    --seed "${SEED:-4042}"
  )

  if [[ "${EARLY_STOP_ON_LEN_DRIFT:-true}" == "true" ]]; then
    train_cmd+=(--early-stop-on-len-drift)
  else
    train_cmd+=(--no-early-stop-on-len-drift)
  fi

  if [[ -n "${EXTRA_TRAIN_ARGS:-}" ]]; then
    # shellcheck disable=SC2206
    local extra_arr=( ${EXTRA_TRAIN_ARGS} )
    train_cmd+=("${extra_arr[@]}")
  fi

  # 5. Execute training (log redirected to keep agent context clean)
  if ! "${train_cmd[@]}" > "${train_log}" 2>&1; then
    echo "[AutoResearch | ${exp_id}] TRAINING FAILED! Tail of ${train_log}:" >&2
    tail -n 30 "${train_log}" >&2 || true
    uv run python scripts/score_experiment.py \
      --ledger "${LEDGER_PATH}" \
      --record-crash \
      --exp-id "${exp_id}" \
      --commit "${commit_sha}" \
      --init-manifest "${init_manifest}" \
      --manifest-path "${manifest_path}" \
      --steps "${STEPS}" \
      --hypothesis "TRAIN_CRASH: ${hypothesis}"
    exit 1
  fi

  if [[ ! -f "${manifest_path}" ]]; then
    echo "[AutoResearch | ${exp_id}] ERROR: Training finished but manifest not found: ${manifest_path}" >&2
    uv run python scripts/score_experiment.py \
      --ledger "${LEDGER_PATH}" \
      --record-crash \
      --exp-id "${exp_id}" \
      --commit "${commit_sha}" \
      --init-manifest "${init_manifest}" \
      --manifest-path "${manifest_path}" \
      --steps "${STEPS}" \
      --hypothesis "NO_MANIFEST: ${hypothesis}"
    exit 1
  fi

  echo "[AutoResearch | ${exp_id}] Training finished. Launching parallel 4K + 8K evals..."

  # 6. Fixed parallel 4K + 8K empty-sys evaluation
  local compare_4k_args=()
  local compare_8k_args=()
  if [[ -f "results/grpo_opd_v2_4k/summary.json" ]]; then
    compare_4k_args=(--compare-with results/grpo_opd_v2_4k/summary.json)
  fi
  if [[ -f "results/grpo_opd_v2_8k/summary.json" ]]; then
    compare_8k_args=(--compare-with results/grpo_opd_v2_8k/summary.json)
  fi

  uv run python src/eval_cot.py \
    --run-name "${run_name}-4k" \
    --swanlab-group "autoresearch-v3-eval" \
    --run-manifest "${manifest_path}" \
    --extra-math500 100 \
    --extra-humaneval 50 \
    --max-tokens 4096 \
    --concurrency 16 \
    "${compare_4k_args[@]}" \
    --output-dir "${eval_4k_dir}" > "${eval_4k_log}" 2>&1 &
  local pid_4k=$!

  uv run python src/eval_cot.py \
    --run-name "${run_name}-8k" \
    --swanlab-group "autoresearch-v3-eval" \
    --run-manifest "${manifest_path}" \
    --extra-math500 100 \
    --extra-humaneval 50 \
    --max-tokens 8192 \
    --concurrency 16 \
    "${compare_8k_args[@]}" \
    --output-dir "${eval_8k_dir}" > "${eval_8k_log}" 2>&1 &
  local pid_8k=$!

  local eval_failed=0
  if ! wait "${pid_4k}"; then
    echo "[AutoResearch | ${exp_id}] 4K EVAL FAILED! Check ${eval_4k_log}" >&2
    eval_failed=1
  fi
  if ! wait "${pid_8k}"; then
    echo "[AutoResearch | ${exp_id}] 8K EVAL FAILED! Check ${eval_8k_log}" >&2
    eval_failed=1
  fi

  if [[ "${eval_failed}" -ne 0 ]]; then
    uv run python scripts/score_experiment.py \
      --ledger "${LEDGER_PATH}" \
      --record-crash \
      --exp-id "${exp_id}" \
      --commit "${commit_sha}" \
      --init-manifest "${init_manifest}" \
      --manifest-path "${manifest_path}" \
      --steps "${STEPS}" \
      --hypothesis "EVAL_CRASH: ${hypothesis}"
    exit 1
  fi

  # 7. Score & append to untracked ledger
  echo "------------------------------------------------------------"
  uv run python scripts/score_experiment.py \
    --eval-4k "${eval_4k_dir}/summary.json" \
    --eval-8k "${eval_8k_dir}/summary.json" \
    --ledger "${LEDGER_PATH}" \
    --append \
    --exp-id "${exp_id}" \
    --commit "${commit_sha}" \
    --init-manifest "${init_manifest}" \
    --manifest-path "${manifest_path}" \
    --steps "${STEPS}" \
    --hypothesis "${hypothesis}"
  echo "------------------------------------------------------------"
  echo "Artifacts:"
  echo "  Manifest : ${manifest_path}"
  echo "  4K Eval  : ${eval_4k_dir}/summary.json"
  echo "  8K Eval  : ${eval_8k_dir}/summary.json"
  echo "  TrainLog : ${train_log}"
}

cmd_promote() {
  if [[ $# -lt 1 ]]; then
    echo "ERROR: promote requires <exp_id>." >&2
    usage >&2
    exit 1
  fi
  local exp_id="$1"
  local run_name="ar-${exp_id}"
  local manifest_path="results/runs/${run_name}.json"
  local eval_4k_preds="results/ar_${exp_id}_4k/predictions.jsonl"
  local eval_4k_sys_dir="results/ar_${exp_id}_4k_sys"
  local judge_base_dir="results/ar_${exp_id}_judge_vs_base"
  local judge_v2_dir="results/ar_${exp_id}_judge_vs_v2"

  if [[ ! -f "${manifest_path}" || ! -f "${eval_4k_preds}" ]]; then
    echo "ERROR: Missing manifest or 4K predictions for ${exp_id}." >&2
    exit 1
  fi

  echo "============================================================"
  echo "[AutoResearch | Promote ${exp_id}] Running Tier-2 Confirmation"
  echo "  1) 4K with-system-prompt eval"
  echo "  2) 27B blind judge vs base"
  echo "  3) 27B blind judge vs grpo-opd-v2"
  echo "============================================================"

  uv run python src/eval_cot.py \
    --run-name "${run_name}-4k-sys" \
    --swanlab-group "autoresearch-v3-promote" \
    --run-manifest "${manifest_path}" \
    --system-prompt "${SYS_PROMPT_4K}" \
    --extra-math500 100 \
    --extra-humaneval 50 \
    --max-tokens 4096 \
    --concurrency 16 \
    --compare-with results/grpo_opd_v2_4k_sys/summary.json \
    --output-dir "${eval_4k_sys_dir}" > "results/logs/ar_${exp_id}_eval_4k_sys.log" 2>&1 &
  local p1=$!

  uv run python src/judge_cot.py \
    --run-name "judge-${run_name}-vs-base" \
    --swanlab-group "autoresearch-v3-promote" \
    --baseline-preds results/r3_e0_4k/predictions.jsonl \
    --candidate-preds "${eval_4k_preds}" \
    --baseline-label base \
    --candidate-label "${run_name}" \
    --num-samples 30 \
    --concurrency 10 \
    --output-dir "${judge_base_dir}" > "results/logs/ar_${exp_id}_judge_vs_base.log" 2>&1 &
  local p2=$!

  uv run python src/judge_cot.py \
    --run-name "judge-${run_name}-vs-v2" \
    --swanlab-group "autoresearch-v3-promote" \
    --baseline-preds results/grpo_opd_v2_4k/predictions.jsonl \
    --candidate-preds "${eval_4k_preds}" \
    --baseline-label grpo-opd-v2 \
    --candidate-label "${run_name}" \
    --num-samples 30 \
    --concurrency 10 \
    --output-dir "${judge_v2_dir}" > "results/logs/ar_${exp_id}_judge_vs_v2.log" 2>&1 &
  local p3=$!

  local failed=0
  wait "${p1}" || failed=1
  wait "${p2}" || failed=1
  wait "${p3}" || failed=1
  if [[ "${failed}" -ne 0 ]]; then
    echo "[AutoResearch | Promote ${exp_id}] One or more confirmation jobs failed. Check results/logs/ar_${exp_id}_*.log" >&2
    exit 1
  fi

  echo "[AutoResearch | Promote ${exp_id}] Tier-2 confirmation COMPLETE!"
  echo "  4K+sys  : ${eval_4k_sys_dir}/summary.json"
  echo "  vs Base : ${judge_base_dir}/judge_report.md"
  echo "  vs v2   : ${judge_v2_dir}/judge_report.md"
}

subcmd="${1:-}"
shift || true

case "${subcmd}" in
  status)
    cmd_status "$@"
    ;;
  run)
    cmd_run "$@"
    ;;
  promote)
    cmd_promote "$@"
    ;;
  register-baseline)
    cmd_register_baseline "$@"
    ;;
  *)
    usage
    exit 1
    ;;
esac
