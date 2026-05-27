# Project Design

LiteEdgeINT demonstrates a full edge inference engineering loop:

1. Train a compact PyTorch model.
2. Export ONNX.
3. Run compression experiments.
4. Compare ONNX Runtime providers on the host.
5. Call external quant-tool on the VM.
6. Build a C++ INT8 runtime.
7. Analyze CPU-side behavior with gem5.

The repository stores scripts, config, runtime code, reports, and experiment outputs. External tools such as gem5 and quant-tool stay outside the repository.
