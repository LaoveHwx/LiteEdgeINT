# 模型压缩试验思路与报告

执行位置：主机 Windows/Anaconda 的 `HSystem` 环境。

## 试验策略

当前采用策略 B：先用 TinyCNN 跑通全流程，再逐步增大模型。这样可以先验证训练、ONNX 导出、压缩、ONNX Runtime benchmark、虚拟机 quant-tool、C++ Runtime 和 gem5 的工程链路，避免模型变大后同时暴露太多问题。

以后实验报告统一使用中文书写；代码变量名、命令和必要 JSON 字段可以保留英文，便于工程脚本继续读取。

## 本轮目标

1. PTQ 最小试验：使用 ONNX Runtime dynamic quantization 生成第一版 INT8 ONNX 文件。
2. BN Fusion 最小试验：融合 TinyCNN 中的 Conv-BN-ReLU 结构，并导出融合后的 ONNX 文件。
3. 后续扩展保留：QAT、剪枝、蒸馏、Operator Fusion、Layout Transform 暂不深入，等全链路跑通后逐项加入。

## 执行命令

```powershell
python compression/ptq.py --model results/baseline/model_fp32.onnx --calibration data/calibration --output-dir results/compressed
python compression/bn_fusion.py --checkpoint results/baseline/tinycnn.pth --output results/compressed/bn_fusion_report.json --output-model results/compressed/model_bn_fused.onnx
```

## 结果路径

- PTQ INT8 ONNX：`results/compressed/model_dynamic_int8.onnx`
- PTQ 报告：`results/compressed/ptq_report.json`
- PTQ CPU benchmark：`results/compressed/benchmark_dynamic_int8_cpu.json`
- BN Fusion ONNX：`results/compressed/model_bn_fused.onnx`
- BN Fusion 报告：`results/compressed/bn_fusion_report.json`
- BN Fusion CPU benchmark：`results/compressed/benchmark_bn_fused_cpu.json`

## 本轮实际结果

### PTQ

- 方法：ONNX Runtime dynamic quantization。
- 量化范围：只量化 `MatMul` / `Gemm` 权重，Conv 暂时保留 FP32。
- 原始模型：`results/baseline/model_fp32.onnx`
- 输出模型：`results/compressed/model_dynamic_int8.onnx`
- 原始大小：549569 bytes。
- 压缩后大小：157493 bytes。
- 体积下降比例：约 71.34%。
- CPU 推理校验：通过。
- CPU 平均延迟：约 0.053 ms。

说明：第一次尝试默认动态量化时，Conv 被转成 `ConvInteger`，当前 ONNX Runtime CPU 没有对应实现，模型无法推理。因此本轮收窄为只量化 Linear/Gemm/MatMul 权重，先保证压缩模型可执行；卷积 INT8 量化留到静态 PTQ 或虚拟机 quant-tool 阶段。

### BN Fusion

- 方法：融合 TinyCNN 中两个 Conv-BN-ReLU block。
- 输入 checkpoint：`results/baseline/tinycnn.pth`
- 输出模型：`results/compressed/model_bn_fused.onnx`
- 报告：`results/compressed/bn_fusion_report.json`
- ONNX checker：通过。
- CPU 推理校验：通过。
- CPU 平均延迟：约 0.072 ms。

说明：BN Fusion 产物用于后续和 FP32 baseline、PTQ 模型做统一 benchmark。TinyCNN 很小，单次 latency 受运行时开销影响明显，因此当前阶段只用来验证流程和产物有效性，不急于用它判断最终性能优劣。

## 验收标准

- PTQ 脚本正常退出，并生成 `model_dynamic_int8.onnx`。
- PTQ 报告记录原始模型大小、压缩模型大小和体积变化比例。
- BN Fusion 脚本正常退出，并生成 `model_bn_fused.onnx`。
- BN Fusion ONNX checker 通过。
- 两个压缩模型都完成 ONNX Runtime CPU 推理校验。

## 后续扩展顺序

1. 将 `model_fp32.onnx`、`model_dynamic_int8.onnx`、`model_bn_fused.onnx` 纳入统一 benchmark 对比。
2. 准备 calibration 数据并同步到虚拟机。
3. 用虚拟机已有 quant-tool 做真正工程主线的静态 INT8 量化。
4. 用 C++ Runtime 和 gem5 验证工程部署路径。
5. 全链路跑通后再引入更大模型，例如 MobileNetV3-Small。
