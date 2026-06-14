# 阶段 13：真实 INT8 推理补齐计划

本文档用于阶段 13 的执行参考。阶段 13 的目标不是继续堆 smoke，而是把阶段 10 的临时 INT8 链路逐步变成真实可用的 INT8 推理链路，并为后续开发版打包做准备。

## 1. 当前边界

阶段 10 已经证明 C++ Runtime 可以消费 quant-tool M2-A 生成的真实 INT8 权重，并用临时 activation requant 规则把 TinyCNN 链路跑到 logits。

但阶段 10 仍不代表真实完整 INT8 推理，原因是：

- 没有 activation calibration。
- 没有 bias 量化。
- 没有真实 requant scale。
- 没有和 FP32 ONNX Runtime 输出对齐。
- 没有真实输入样本的精度验证。
- 当前校准和训练数据仍是 FakeData，只能证明工程链路。

## 2. 阶段 13 简化为三步

### 13-A：真实 INT8 契约补齐

目标：把 quant-tool 与 Runtime 之间的产物契约从 M2-A 的“只有权重”升级为可以支持真实 INT8 推理的 v2 契约。

必须补齐：

- 权重 tensor：保留当前 `tensors` 中的 int8 weight 信息。
- bias tensor：新增 int32 bias 信息，至少包括名称、shape、scale、zero_point、offset_bytes、size_bytes。
- activation scale：记录每个关键 activation buffer 的 scale、zero_point、dtype、shape。
- requant 参数：记录每个 Conv/Gemm 后从 int32 accumulator 到 int8 activation 或 logits 的转换参数。
- 输入输出契约：记录模型输入 scale/zero_point、输出 logits 的含义和 dtype。
- graph/layer 映射：记录 Runtime 执行计划中每一步引用的 weight、bias、activation 和 requant 参数。

13-A 验收标准：

- 形成 `quant_params.json` v2 字段定义。
- 有脚本能检查当前 M2-A 产物还缺哪些 v2 字段。
- Runtime 侧不再只能依赖临时写死的 activation requant 规则。

### 13-B：真实推理对齐

目标：让 INT8 Runtime 输出和 FP32 ONNX Runtime 输出建立可度量的对齐关系。

必须补齐：

- 用相同输入生成 FP32 ONNX Runtime logits。
- 用同一输入生成 quant-tool + C++ Runtime INT8 logits。
- 对比 logits、top1、top5、最大误差、平均误差。
- 输出中文精度报告。

13-B 验收标准：

- 生成 FP32 对照输出。
- 生成 INT8 Runtime 输出。
- 生成中文对齐报告。
- 报告明确说明误差来源和当前限制。

### 13-C：开发版工具化与可重复打包

目标：先做开发版可重复打包入口，不做最终发布版。

开发版入口需要覆盖：

- 输入模型路径。
- 输入 calibration 路径。
- 输出目录。
- 调用 quant-tool 或生成调用命令。
- 验证 INT8 artifacts。
- 调用 Runtime 或生成 Runtime 命令。
- 收集 benchmark、gem5 和中文报告。

13-C 验收标准：

- 存在统一入口脚本。
- 可以生成阶段计划和虚拟机命令。
- 后续 quant-tool、Runtime、剪枝、蒸馏功能增强时，只需要扩展入口，不需要推倒重来。

## 3. 建议的 quant_params.json v2 草案

```json
{
  "schema_version": "2.0",
  "report_language": "zh-CN",
  "tool_name": "edgequant_tool",
  "tool_version": "0.2.x",
  "bit_width": 8,
  "byte_order": "little_endian",
  "weight_file": "int8_weight.bin",
  "bias_file": "int32_bias.bin",
  "model": {
    "path": "model_fp32.onnx",
    "input_name": "input",
    "input_shape": [1, 3, 32, 32],
    "output_name": "logits",
    "output_shape": [1, 10]
  },
  "tensors": [
    {
      "name": "onnx::Conv_30",
      "source_node": "/features/features.0/Conv",
      "role": "weight",
      "data_type": "int8",
      "shape": [16, 3, 3, 3],
      "scale": 0.00209479,
      "zero_point": 0,
      "quantization": "per_tensor",
      "offset_bytes": 0,
      "size_bytes": 432
    }
  ],
  "activations": [
    {
      "name": "input_i8",
      "producer": "model_input",
      "consumer": "conv1",
      "data_type": "int8",
      "shape": [1, 3, 32, 32],
      "scale": 0.0078125,
      "zero_point": 0,
      "calibration": {
        "method": "minmax",
        "sample_count": 32,
        "min": -1.0,
        "max": 1.0
      }
    }
  ],
  "biases": [
    {
      "name": "classifier.1.bias",
      "source_node": "/classifier/classifier.1/Gemm",
      "role": "bias",
      "data_type": "int32",
      "shape": [64],
      "input_scale": 0.03125,
      "weight_scale": 0.000217883,
      "scale": 0.00000680884,
      "zero_point": 0,
      "offset_bytes": 0,
      "size_bytes": 256,
      "status": "pending_activation_scale"
    }
  ],
  "requantization": [
    {
      "name": "conv1_acc_to_conv1_i8",
      "source": "conv1_acc_i32",
      "target": "conv1_i8",
      "input_scale": 0.0078125,
      "weight_scale": 0.00209479,
      "output_scale": 0.03125,
      "zero_point": 0,
      "rounding": "nearest_even",
      "saturate": "int8"
    }
  ],
  "graph": [
    {
      "name": "conv1",
      "op_type": "Conv",
      "input": "input_i8",
      "weight": "onnx::Conv_30",
      "bias": "conv1.bias",
      "output": "conv1_acc_i32",
      "requant": "conv1_acc_to_conv1_i8"
    }
  ]
}
```

## 4. 本阶段执行原则

- 虚拟机命令仍由 Codex 给出，用户运行后反馈结果。
- 主机侧文档、检查脚本、开发版入口可以直接在本仓库维护。
- 每次阶段完成后更新 `PLAN.md`，必要时更新 `AGENTS.md`。
- 报告继续使用中文。
- 阶段 13 可以一次合并多个小任务推进，但必须保留清晰验收标准。
