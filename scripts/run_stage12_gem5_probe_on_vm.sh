#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
  echo "Usage: $0 <gem5-root> [liteedge-root]"
  exit 1
fi

GEM5_ROOT="$1"
ROOT_DIR="${2:-/home/lar/workspace/zorp}"
BUILD_DIR="runtime_cpp/build_12_gem5"
OUT_DIR="/home/lar/workspace/zorp/quantized_m2a"
GEM5_OUT="${GEM5_OUT:-results/gem5/stage12_runtime_10o_caches}"
SUMMARY_JSON="${SUMMARY_JSON:-results/gem5/stage12_runtime_10o_caches_summary.json}"
WORKLOAD="${ROOT_DIR}/${BUILD_DIR}/int8_infer"

cd "${ROOT_DIR}"
mkdir -p "${OUT_DIR}" "${GEM5_OUT}"

echo "[INFO] 探测 gem5 root: ${GEM5_ROOT}"
find "${GEM5_ROOT}/build" -maxdepth 2 -type f -name gem5.opt -perm -111 -print 2>/dev/null || true

cmake -S runtime_cpp -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release
cmake --build "${BUILD_DIR}" --clean-first -j"$(nproc)"

"${WORKLOAD}" \
  --params /home/lar/workspace/zorp/quantized_m2a/quant_params.json \
  --weights /home/lar/workspace/zorp/quantized_m2a/int8_weight.bin \
  --report /home/lar/workspace/zorp/quantized_m2a/runtime_loader_report_12_native.json \
  --expected-tensor-count 4 \
  --expected-weight-size-bytes 136752 \
  --fc2-logits-smoke-report /home/lar/workspace/zorp/quantized_m2a/runtime_fc2_logits_smoke_12_native.json \
  --feature-output-sample-count 12

python3 quant_tool_bridge/compare_fc2_logits_smoke.py \
  --params /home/lar/workspace/zorp/quantized_m2a/quant_params.json \
  --weights /home/lar/workspace/zorp/quantized_m2a/int8_weight.bin \
  --fc2-logits-smoke-report /home/lar/workspace/zorp/quantized_m2a/runtime_fc2_logits_smoke_12_native.json \
  --output /home/lar/workspace/zorp/quantized_m2a/runtime_fc2_logits_smoke_12_native_compare.json

GEM5_BIN="${GEM5_BIN:-}" GEM5_SE_ARGS="${GEM5_SE_ARGS:---caches}" bash gem5_bridge/run_gem5_cpu.sh "${GEM5_ROOT}" "${WORKLOAD}" "${GEM5_OUT}" \
  --params /home/lar/workspace/zorp/quantized_m2a/quant_params.json \
  --weights /home/lar/workspace/zorp/quantized_m2a/int8_weight.bin \
  --report /home/lar/workspace/zorp/quantized_m2a/runtime_loader_report_12_gem5.json \
  --expected-tensor-count 4 \
  --expected-weight-size-bytes 136752 \
  --fc2-logits-smoke-report /home/lar/workspace/zorp/quantized_m2a/runtime_fc2_logits_smoke_12_gem5.json \
  --feature-output-sample-count 12

python3 gem5_bridge/parse_stats.py \
  --stats "${GEM5_OUT}/stats.txt" \
  --output "${SUMMARY_JSON}"

echo "阶段 12 gem5 探测命令完成。"
echo "gem5 output: ${GEM5_OUT}"
echo "summary: ${SUMMARY_JSON}"
