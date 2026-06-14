# 阶段 13-A：INT8 v2 契约缺口检查报告

## 1. 检查结论

当前 `quant_params.json` 仍处于 M2-A/M2-B 边界：已经包含真实 INT8 权重导出信息，但尚未满足真实完整 INT8 推理所需的 v2 契约。

用户已在 Linux 虚拟机运行：

```bash
python3 quant_tool_bridge/validate_int8_contract_v2.py \
  --params /home/lar/workspace/zorp/quantized_m2a/quant_params.json \
  --output /home/lar/workspace/zorp/quantized_m2a/int8_contract_v2_check.json \
  --allow-incomplete
```

检查结果符合预期：`status=incomplete`。

## 2. 当前缺口

`int8_contract_v2_check.json` 明确列出以下缺口：

- 缺少 activation scale/calibration 信息。
- 缺少 int32 accumulator 到 int8/logits 的 requant 参数。
- 缺少 Runtime graph/layer 映射。
- 缺少 bias tensor 或 bias 量化信息。

这些缺口就是阶段 13 后续要补齐的真实 INT8 推理核心内容。

## 3. quant-tool 当前状态

外部 quant-tool 仓库路径：

```text
/home/lar/workspace/EdgeAIquant_toolkit
```

当前已知 tag：

```text
v0.1.0-m1
v0.2.0-m2a
```

当前已知相关文件：

```text
include/edgequant/args_parser.h
include/edgequant/onnx_weight_exporter.h
src/main/args_parser.cpp
src/main/onnx_weight_exporter.cpp
src/main/quant_tool_main.cpp
scripts/smoke_m1.sh
scripts/validate_m2_artifact_contract.py
```

当前 `git status --short` 显示：

```text
 M include/edgequant/version.h
 ? third_party/CLI11
```

其中 `include/edgequant/version.h` 可能是构建时更新的版本文件，后续改造前需要用户在 quant-tool 仓库确认是否属于预期生成变化。

## 4. 下一步

下一步进入阶段 13-A 的最小改造设计：

1. 查看 `onnx_weight_exporter` 当前如何解析 ONNX initializer、写出 `int8_weight.bin` 和 `quant_params.json`。
2. 确认当前是否能读到 bias initializer。
3. 确认 calibration 目录当前是否只被检查，还是已经有可复用的数据读取逻辑。
4. 设计 v2 最小 schema：
   - 先补 graph/layer 映射。
   - 再补 bias 导出。
   - 再补 activation calibration。
   - 最后补真实 requant 参数。

本报告不代表真实 INT8 推理完成，只代表阶段 13-A 已经确认 M2-A 到 v2 契约之间的明确缺口。
