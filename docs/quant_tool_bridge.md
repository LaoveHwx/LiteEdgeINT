# quant-tool Bridge

`quant_tool_bridge/` does not contain quant-tool source code. It only calls an external quant-tool already installed or cloned on the Linux VM.

Start with a dry run:

```bash
python3 quant_tool_bridge/run_quant_tool.py \
  --quant-tool /home/user/tools/quant-tool \
  --model results/baseline/model_fp32.onnx \
  --calibration data/calibration \
  --output results/quantized \
  --dry-run
```

Then adapt `run_quant_tool.py` to the real CLI arguments of your quant-tool.
