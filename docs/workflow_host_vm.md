# Host and VM Workflow

LiteEdgeINT keeps the AI model work and system-level analysis separated.

## Host: Windows + Anaconda

The host owns model-side work:

- Train PyTorch models.
- Export ONNX models.
- Run compression experiments such as PTQ, QAT, pruning, distillation, BN fusion, and operator fusion.
- Compare ONNX Runtime providers: CPUExecutionProvider, CUDAExecutionProvider, and OpenVINOExecutionProvider.
- Produce model artifacts for the VM.

Typical outputs:

- `results/baseline/tinycnn.pth`
- `results/baseline/model_fp32.onnx`
- `results/compressed/model_ptq.onnx`
- `data/calibration/`
- `results/onnxruntime/backend_latency.json`

## VM: Linux System Environment

The VM owns deployment and CPU-side analysis:

- Call an external quant-tool already present on the VM.
- Build `runtime_cpp/` with system CMake.
- Debug runtime or quant-tool issues with GDB.
- Run the C++ workload under gem5.
- Parse gem5 `stats.txt` for CPI, ICache miss, DCache miss, memory access, and branch metrics.

Typical outputs:

- `results/quantized/int8_weight.bin`
- `results/quantized/quant_params.json`
- `runtime_cpp/build/int8_infer`
- `results/gem5/stats.txt`
- `results/gem5/summary.json`

## Boundary Rules

- Do not copy gem5 source into this repository.
- Do not copy quant-tool source into this repository.
- `quant_tool_bridge/` only calls external quant-tool commands.
- gem5 is only for CPU/cache/memory/pipeline analysis.
- ONNX Runtime is for backend comparison on the host.
- Docker files can live in this repo, but they are mainly intended for the VM.
