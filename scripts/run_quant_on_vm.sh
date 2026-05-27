#!/usr/bin/env bash
set -euo pipefail

python3 quant_tool_bridge/run_quant_tool.py \
  --quant-tool "${QUANT_TOOL_PATH:-/home/user/tools/quant-tool}" \
  --model "${MODEL_PATH:-results/baseline/model_fp32.onnx}" \
  --calibration "${CALIBRATION_PATH:-data/calibration}" \
  --output "${OUTPUT_DIR:-results/quantized}" \
  "$@"
