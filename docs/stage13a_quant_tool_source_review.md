# 阶段 13-A：quant-tool M2-A 源码信息提取

本文档根据用户从 Linux 虚拟机 `/home/lar/workspace/EdgeAIquant_toolkit` 粘贴的源码片段整理。目标是明确 M2-A 已有能力和 M3 最小改造入口。

## 1. initializer 处理逻辑

已确认的信息：

- `include/edgequant/onnx_weight_exporter.h` 定义了工程导出入口：
  - `OnnxWeightExportOptions`
  - `OnnxWeightExportResult`
  - `export_onnx_weights_to_m2_artifacts`
- `src/main/onnx_weight_exporter.cpp` 中已经有裸 protobuf reader：
  - `ProtoReader`
  - `ProtoField`
  - `parse_node`
  - `parse_tensor`
- `parse_tensor` 已能读取 ONNX `TensorProto` 的基础字段：
  - `dims`
  - `data_type`
  - `float_data`
  - `raw_data`
  - `name`
- `OnnxTensor` 当前保存：
  - `name`
  - `data_type`
  - `dims`
  - `values`
- `ExportTensor` 当前保存：
  - `name`
  - `source_node`
  - `shape`
  - `scale`
  - `offset_bytes`
  - `size_bytes`

已补充确认的信息：

- `export_quantized_weights` 遍历 `nodes`。
- 仅处理 `Conv`、`Gemm`、`MatMul`、`Linear`。
- 当前只读取 `node.inputs[1]` 作为 weight initializer。
- 如果 initializer 不存在、重复、不是 float32、没有 values、shape 元素数不匹配，则跳过。
- `source_node` 使用 ONNX node name；如果 node name 为空，则使用 `op_type + "_" + node_index`。
- 当前没有读取 `node.inputs[2]`，因此没有导出 bias。

## 2. quant_params.json 写出逻辑

已确认的信息：

- M2 contract validator 要求 `quant_params.json` 当前为 schema v1：
  - `schema_version == 1`
  - `tool_name == "edgequant_tool"`
  - `bit_width == 8`
  - `byte_order == "little_endian"`
  - `weight_file == "int8_weight.bin"`
  - `tensors` 为非空数组
- 每个 tensor 当前需要：
  - `name`
  - `source_node`
  - `role`
  - `data_type == "int8"`
  - `shape`
  - `scale`
  - `zero_point`
  - `quantization`
  - `quantization_axis`
  - `offset_bytes`
  - `size_bytes`
- validator 当前只接受 `role in {"weight", "activation"}`，没有接受 `bias`。

已补充确认的信息：

- `write_quant_params` 当前写出 `schema_version: 1`。
- `weight_file` 固定写为 `int8_weight.bin`。
- `model` 只包含 `source_format` 和 `source_path`。
- `tensors` 中每个条目的 `role` 硬编码为 `weight`。
- 当前没有写 `biases`、`activations`、`requantization`、`graph`。

## 3. int8_weight.bin 写出逻辑

已确认的信息：

- M2-A 产物中存在 `int8_weight.bin`。
- M2 contract validator 要求 `quant_report.json` 中：
  - `artifacts.int8_weight == "int8_weight.bin"`
  - `artifacts.quant_params == "quant_params.json"`
- validator 会检查每个 tensor 的 `offset_bytes + size_bytes` 不越界。
- `ExportTensor` 记录 `offset_bytes` 和 `size_bytes`，说明当前导出逻辑已经按连续字节区间组织权重。

已补充确认的信息：

- `export_quantized_weights` 使用 `std::ofstream weight_out(weight_path, std::ios::binary | std::ios::trunc)` 写 `int8_weight.bin`。
- 写每个 tensor 前用 `weight_out.tellp()` 记录 `offset_bytes`。
- `scale = max_abs / 127.0f`，如果全零则为 `1.0f`。
- 量化公式为 `round(value / scale)`，并 clamp 到 `[-127, 127]`。
- `size_bytes = tensor.values.size()`，因为每个 int8 占 1 byte。

## 4. bias / calibration / scale 相关逻辑

### bias

已确认：

- 当前 v2 检查器报告缺少 bias tensor 或 bias 量化信息。
- M2 validator 不接受 `role == "bias"`。
- 当前 TinyCNN 的 Conv 层是 `bias=False`，但 Linear 层默认有 bias；因此 ONNX initializer 中理论上可能存在 FC bias。

已确认：

- 当前 M2-A 只使用 `node.inputs[1]` 导出权重。
- 对 Gemm/Linear 来说，bias 通常位于 `node.inputs[2]`，当前不会被读取。
- 因此 FC bias 被跳过是代码路径导致的，不是验证脚本误报。

### calibration

已确认：

- `count_calibration_samples` 只统计 `calibration/samples_npy/*.npy` 数量。
- `run_onnx_report` 中 M1 报告写的是 `calibration_supported=false`。
- M2 contract validator 要求 `quant_report.json` 的 `calibration_supported == true`，但本次粘贴没有看到真实读取 `.npy` 样本并统计 min/max 的逻辑。

结论：

- 当前 calibration 很可能只进入“目录存在、样本数量”层面，尚未形成 activation scale。

### scale

已确认：

- `ExportTensor` 有 `scale` 字段。
- v1 tensor schema 中每个权重 tensor 都有 `scale` 和 `zero_point`。

当前缺口：

- 没有 activation scale。
- 没有 accumulator 到 activation/logits 的真实 requant scale。
- 没有记录 rounding/saturate 策略。

## 5. 结论

当前 quant-tool M2-A 已经具备“ONNX float32 initializer -> INT8 权重文件 + v1 参数文件”的基础能力，并且代码路径明确显示当前只导出权重，不导出 bias、activation、requant 或 graph。

阶段 13-A/M3 最小改造不应大改所有模块，而应沿着现有 `onnx_weight_exporter` 扩展：

1. 先补 graph/layer 映射，让 Runtime 不再依赖手写层名。
2. 再补 bias 识别和导出，至少覆盖 Gemm/Linear bias。
3. 再补 activation calibration 的最小 min/max 统计。
4. 最后补真实 requant 参数。

下一步可以进入 quant-tool M3 最小改造：优先扩展 `onnx_weight_exporter.cpp` 的导出结构和 JSON writer，先补 `graph` 与 `biases`，再补 activation calibration 与 requant。
