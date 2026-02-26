#!/usr/bin/env bash
set -euo pipefail

# RCP benchmark script for 4-way comparison:
# 1) Baseline (no DCP, no RCP)
# 2) Static DCP
# 3) Static RCP
# 4) Dynamic RCP

MODEL=${MODEL:-"meta-llama/Meta-Llama-3-8B"}
OUT_DIR=${OUT_DIR:-"./rcp_benchmark_results"}

NUM_PROMPTS=${NUM_PROMPTS:-1024}
INPUT_LEN=${INPUT_LEN:-4096}
OUTPUT_LEN=${OUTPUT_LEN:-64}

TP_SIZE=${TP_SIZE:-8}
DP_SIZE=${DP_SIZE:-2}
EP_SIZE=${EP_SIZE:-1}

MAX_NUM_SEQS=${MAX_NUM_SEQS:-1024}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-131072}

DCP_SIZE=${DCP_SIZE:-4}
MAX_RCP_SIZE=${MAX_RCP_SIZE:-2}
MAX_RCP_REQS=${MAX_RCP_REQS:-8}
RCP_THRESHOLDS=${RCP_THRESHOLDS:-"1024,2048,4096"}
RCP_SYNC_INTERVAL=${RCP_SYNC_INTERVAL:-32}
RCP_MIGRATION_MODE=${RCP_MIGRATION_MODE:-serial}
RCP_LAYERS_PER_BATCH=${RCP_LAYERS_PER_BATCH:-1}

mkdir -p "${OUT_DIR}"

COMMON_ARGS=(
  --model "${MODEL}"
  --dataset-name random
  --num-prompts "${NUM_PROMPTS}"
  --input-len "${INPUT_LEN}"
  --output-len "${OUTPUT_LEN}"
  --tensor-parallel-size "${TP_SIZE}"
  --data-parallel-size "${DP_SIZE}"
  --expert-parallel-size "${EP_SIZE}"
  --max-num-seqs "${MAX_NUM_SEQS}"
  --max-model-len "${MAX_MODEL_LEN}"
)

run_case() {
  local case_name="$1"
  shift

  local json_out="${OUT_DIR}/${case_name}.json"
  local log_out="${OUT_DIR}/${case_name}.log"

  echo "===== Running ${case_name} ====="
  python -m vllm.entrypoints.cli.main bench throughput \
    "${COMMON_ARGS[@]}" \
    --output-json "${json_out}" \
    "$@" \
    2>&1 | tee "${log_out}"
}

run_case baseline

run_case static_dcp \
  --decode-context-parallel-size "${DCP_SIZE}"

run_case static_rcp \
  --enable-rcp \
  --max-rcp-size "${MAX_RCP_SIZE}" \
  --max-rcp-reqs "${MAX_RCP_REQS}" \
  --rcp-schedule-policy static \
  --rcp-kv-cache-sync-interval "${RCP_SYNC_INTERVAL}" \
  --rcp-upgrade-seq-len-thresholds "${RCP_THRESHOLDS}" \
  --rcp-migration-mode "${RCP_MIGRATION_MODE}" \
  --rcp-migration-layers-per-batch "${RCP_LAYERS_PER_BATCH}"

run_case dynamic_rcp \
  --enable-rcp \
  --max-rcp-size "${MAX_RCP_SIZE}" \
  --max-rcp-reqs "${MAX_RCP_REQS}" \
  --rcp-schedule-policy dynamic \
  --rcp-kv-cache-sync-interval "${RCP_SYNC_INTERVAL}" \
  --rcp-upgrade-seq-len-thresholds "${RCP_THRESHOLDS}" \
  --rcp-migration-mode "${RCP_MIGRATION_MODE}" \
  --rcp-migration-layers-per-batch "${RCP_LAYERS_PER_BATCH}"

echo "Benchmark completed. Results are under: ${OUT_DIR}"
