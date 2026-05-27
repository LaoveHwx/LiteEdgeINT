#!/usr/bin/env bash
set -euo pipefail

python compression/ptq.py --model results/baseline/model_fp32.onnx --output-dir results/compressed
python compression/bn_fusion.py --checkpoint results/baseline/tinycnn.pth --output results/compressed/bn_fusion_report.json
