#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${1:-/home/lar/workspace/zorp}"
BUILD_DIR="runtime_cpp/build_11_gdb"
OUT_DIR="/home/lar/workspace/zorp/quantized_m2a"
GDB_LOG="${OUT_DIR}/stage11_gdb_runtime_10o.log"

cd "${ROOT_DIR}"
mkdir -p "${OUT_DIR}"

cmake -S runtime_cpp -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Debug
cmake --build "${BUILD_DIR}" --clean-first -j"$(nproc)"

"./${BUILD_DIR}/int8_infer" --help | grep "fc2-logits"

gdb --batch \
  -ex "set pagination off" \
  -ex "set confirm off" \
  -ex "set breakpoint pending on" \
  -ex "break load_quant_artifacts" \
  -ex "break validate_quant_artifacts" \
  -ex "break write_fc2_logits_smoke_report" \
  -ex "run" \
  -ex "bt 4" \
  -ex "info args" \
  -ex "continue" \
  -ex "bt 4" \
  -ex "info args" \
  -ex "continue" \
  -ex "bt 4" \
  -ex "info args" \
  -ex "continue" \
  --args "./${BUILD_DIR}/int8_infer" \
    --params /home/lar/workspace/zorp/quantized_m2a/quant_params.json \
    --weights /home/lar/workspace/zorp/quantized_m2a/int8_weight.bin \
    --report /home/lar/workspace/zorp/quantized_m2a/runtime_loader_report_11_gdb.json \
    --expected-tensor-count 4 \
    --expected-weight-size-bytes 136752 \
    --fc2-logits-smoke-report /home/lar/workspace/zorp/quantized_m2a/runtime_fc2_logits_smoke_gdb.json \
    --feature-output-sample-count 12 \
  2>&1 | tee "${GDB_LOG}"

python3 quant_tool_bridge/compare_fc2_logits_smoke.py \
  --params /home/lar/workspace/zorp/quantized_m2a/quant_params.json \
  --weights /home/lar/workspace/zorp/quantized_m2a/int8_weight.bin \
  --fc2-logits-smoke-report /home/lar/workspace/zorp/quantized_m2a/runtime_fc2_logits_smoke_gdb.json \
  --output /home/lar/workspace/zorp/quantized_m2a/runtime_fc2_logits_smoke_gdb_compare.json

echo "阶段 11 GDB 调试命令完成。"
echo "GDB log: ${GDB_LOG}"
echo "Compare report: /home/lar/workspace/zorp/quantized_m2a/runtime_fc2_logits_smoke_gdb_compare.json"
