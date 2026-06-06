#!/usr/bin/env bash
# Submit LLM-FE benchmark via Slurm from this directory (llmfe): logs -> ./jobs_outputs/, venv -> ./.venv312
#
# Slurm (default):
#   cd <llmfe-dir> && sbatch $REPO_ROOT/RL/scripts/ekpy_job_cpu <benchmark_llmfe.py> [args...]
#   Submits from this folder so logs go to ./jobs_outputs/; sets EKPY_VENV to ./.venv312 unless already set.
#
# Environment (optional):
#   OPENAI_BASE_URL   Ollama OpenAI-compatible /v1 base
#   API_MODEL         model name for --api-model
#   OUTPUT            CSV path (default under this folder)
#   DATASETS          space-separated stems; unset or empty = all binary CSVs
#   EKPY_VENV         venv dir for ekpy_job_cpu (default for this script: <llmfe>/.venv312)
#   SBATCH_WRAP       override batch script (default: RL/scripts/ekpy_job_cpu)
#   RUN_LOCAL=1       skip sbatch; run python with this folder's .venv312
#
# Examples:
#   ./run_llmfe_benchmark.sh
#   OPENAI_BASE_URL=http://host:9987/v1 ./run_llmfe_benchmark.sh --max-llm-samples 80
#   RUN_LOCAL=1 ./run_llmfe_benchmark.sh
#   ./run_llmfe_benchmark.sh --data-source llmfe-repo --use-api --openai-base-url http://132.72.180.65:9988/v1 \
#       --api-model llama3.1:8b --llmfe-root /home/name/RL/other_work/llmfe/vendor/LLMFE \
#       --output /home/name/RL/other_work/llmfe/llmfe_benchmark_covtype.csv --datasets covtype

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

if [[ -x "$SCRIPT_DIR/.venv312/bin/python" ]]; then
  PYTHON="${PYTHON:-$SCRIPT_DIR/.venv312/bin/python}"
else
  PYTHON="${PYTHON:-python3}"
fi

export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/RL:${PYTHONPATH:-}"

# --- CONFIG ---
: "${OPENAI_BASE_URL:=http://132.72.180.65:9988/v1}"
: "${API_MODEL:=llama3.1:8b}"
: "${OUTPUT:=$SCRIPT_DIR/llmfe_benchmark_results.csv}"
LLMFE_ROOT="${LLMFE_ROOT:-$SCRIPT_DIR/vendor/LLMFE}"
DATASETS="${DATASETS-}"
: "${SBATCH_WRAP:=$REPO_ROOT/RL/scripts/ekpy_job_cpu}"

BENCH="$SCRIPT_DIR/benchmark_llmfe.py"

if [[ ! -d "$LLMFE_ROOT" ]]; then
  echo "ERROR: LLM-FE clone not found: $LLMFE_ROOT" >&2
  echo "  git clone https://github.com/nikhilsab/LLMFE.git \"$LLMFE_ROOT\"" >&2
  exit 1
fi

if [[ ! -f "$BENCH" ]]; then
  echo "ERROR: missing $BENCH" >&2
  exit 1
fi

if [[ "${RUN_LOCAL:-0}" != "1" ]] && [[ ! -f "$SBATCH_WRAP" ]]; then
  echo "ERROR: sbatch wrapper not found: $SBATCH_WRAP" >&2
  exit 1
fi

DS_ARGS=()
if [[ -n "${DATASETS// /}" ]]; then
  read -r -a _ds <<< "$DATASETS"
  DS_ARGS=(--datasets "${_ds[@]}")
fi

BENCH_ARGS=(
  --data-source llmfe-repo
  --use-api
  --openai-base-url "$OPENAI_BASE_URL"
  --api-model "$API_MODEL"
  --llmfe-root "$LLMFE_ROOT"
  --output "$OUTPUT"
  "${DS_ARGS[@]}"
)

if [[ "${RUN_LOCAL:-0}" == "1" ]]; then
  exec "$PYTHON" "$BENCH" "${BENCH_ARGS[@]}" "$@"
fi

cd "$SCRIPT_DIR"
mkdir -p jobs_outputs
_llmfe_venv="${EKPY_VENV:-$SCRIPT_DIR/.venv312}"
# Ensure compute job sees EKPY_VENV (Slurm may strip env without --export).
job_id=$(sbatch --export=ALL,EKPY_VENV="$_llmfe_venv" "$SBATCH_WRAP" "$BENCH" "${BENCH_ARGS[@]}" "$@" | awk '{print $4}')
echo "Submitted batch job ${job_id}"
