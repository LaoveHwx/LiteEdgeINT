#!/usr/bin/env bash
set -euo pipefail

python training/train.py --dataset fake --epochs 1 --output-dir results/baseline
python training/export_onnx.py --checkpoint results/baseline/tinycnn.pth --output results/baseline/model_fp32.onnx
