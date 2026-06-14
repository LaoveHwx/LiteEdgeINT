# LiteEdgeINT 当前状态与执行计划

本文档用于换对话框后的项目接续。长期规则见 `AGENTS.md`；本文件记录当前状态、架构、未解决问题和下一步。

## 0. 阶段编号说明

项目主阶段仍然是：

```text
10：完整 TinyCNN INT8 路径前的 Runtime 缺口补齐
11：GDB 调试
12：gem5 CPU/cache/memory/pipeline 分析
13：优化闭环与最终报告
```

`10-A`、`10-B` 等带字母的编号不是新增的项目主阶段，而是阶段 10 内部的细分验收点。它们对应之前说的“完整 TinyCNN INT8 路径前的缺口补齐”，只是为了避免一次性跳到完整 Runtime 推理时定位困难，把 loader、权重切片、kernel、执行计划、shape/layout、feature map、卷积数值链路和后处理边界拆开逐个验证。

后续沟通默认按主阶段表达；需要定位具体 Runtime 产物时，才使用 `10-A`、`10-B` 这类内部编号。

## 0.1 最终目标护栏

LiteEdgeINT 的最终目标不是只完成一组实验，而是逐步形成一个可打包的模型处理工具链：

- 第一阶段先用 TinyCNN 跑通最简单完整链路。
- 后续逐步让工具具备现实模型处理功能，包括量化、剪枝、蒸馏等。
- 工具化目标是：输入模型和必要配置/校准数据，输出压缩模型、INT8 权重/参数、Runtime 可消费产物、benchmark 结果和中文报告。
- 当前 Runtime smoke 是为了降低最终工具链的工程风险，不是项目终点。
- 每个新步骤都要回答：它是否让最终“模型输入 -> 工具处理 -> 对应输出”的链路更清晰、更可验证、更可打包。

## 1. 已完成内容

### 项目骨架

- 已建立主目录：`training/`、`compression/`、`benchmark/`、`quant_tool_bridge/`、`runtime_cpp/`、`gem5_bridge/`、`docs/`、`scripts/`、`results/`、`data/`。
- 已创建根目录长期记忆文档：`AGENTS.md`。
- 已创建并维护当前计划文档：`PLAN.md`。
- README 已追加完整阶段列表和 Remote SSH / quant-tool 说明。

### 主机环境

- 主机环境：Windows + Anaconda。
- Conda 环境：`HSystem`。
- PyTorch：2.3.1。
- PyTorch CUDA：可用。
- ONNX Runtime GPU 包已安装。
- `CUDAExecutionProvider` 已出现；由于 ORT CUDA DLL 依赖问题，benchmark 脚本已通过预加载 PyTorch CUDA 依赖解决。

### 训练与导出

- TinyCNN 已训练完成。
- 已生成 checkpoint：`results/baseline/tinycnn.pth`。
- 已生成训练指标：`results/baseline/train_metrics.json`。
- 已导出 FP32 ONNX：`results/baseline/model_fp32.onnx`。
- ONNX checker 通过，报告：`results/baseline/onnx_check_report.md`。

### ONNX Runtime 后端对比

- 已完成 CPU/CUDA/OpenVINO provider 可用性检测与 benchmark。
- benchmark JSON：`results/onnxruntime/backend_latency.json`。
- 中文报告：`results/onnxruntime/backend_compare_report.md`。
- 当前 TinyCNN 很小，CUDA 延迟高于 CPU，属于 GPU 调度和数据传输开销主导的正常现象。

### 模型压缩试验

- 已完成 PTQ 动态量化第一版。
- PTQ 策略：只量化 `MatMul/Gemm`，Conv 保留 FP32，保证 ONNX Runtime CPU 可推理。
- PTQ 输出模型：`results/compressed/model_dynamic_int8.onnx`。
- PTQ 报告：`results/compressed/ptq_report.json`。
- PTQ CPU 校验：`results/compressed/benchmark_dynamic_int8_cpu.json`。
- 已完成 BN Fusion。
- BN Fusion 输出模型：`results/compressed/model_bn_fused.onnx`。
- BN Fusion 报告：`results/compressed/bn_fusion_report.json`。
- BN Fusion CPU 校验：`results/compressed/benchmark_bn_fused_cpu.json`。
- 压缩实验中文说明：`compression/model_compression_experiment.md`。

### 校准数据准备

- 已完成阶段 6：校准数据准备。
- 脚本：`quant_tool_bridge/prepare_calibration_data.py`。
- 校准数据目录：`data/calibration/`。
- 校准样本：`data/calibration/samples_npy/`，共 32 个 `.npy`。
- 样本格式：`float32`、NCHW、shape `[1, 3, 32, 32]`。
- 校准清单：`data/calibration/calibration_manifest.json`。
- 标签文件：`data/calibration/labels.json`。
- 校准报告：`data/calibration/calibration_report.md`。

### quant-tool M1 与 bridge 固化

- 外部 `EdgeAIquant_toolkit` 已完成 M1 最小工程接口改造。
- M1 tag：`v0.1.0-m1`。
- M1 已支持工程 CLI：`--model`、`--calibration`、`--output-dir`、`--bit-width`、`--platform`。
- M1 已通过 Ubuntu 22.04 `scripts/smoke_m1.sh`。
- M1 已加入 README 验收说明和 GitHub Actions smoke。
- `quant_tool_bridge/run_quant_tool.py` 已改为调用 M1 CLI。
- `quant_tool_bridge/run_quant_tool.py` 会读取 `quant_report.json`，并校验 `status == "unsupported"` 与 `onnx_supported == false`。
- `quant_tool_bridge/parse_quant_result.py` 已支持解析 M1 `quant_report.json`。
- `quant_tool_bridge/quant_config.yaml` 已更新为当前虚拟机路径和 M1 语义。
- 用户已在虚拟机直接运行 M1 quant-tool 命令成功。
- 已生成 M1 报告：`/home/lar/workspace/zorp/quantized/quant_report.json`。
- 报告确认：`status == "unsupported"`、`onnx_supported == false`、`calibration_manifest_exists == true`、`calibration_sample_count == 32`。
- 用户已在虚拟机运行 LiteEdgeINT bridge 成功。
- bridge 已生成摘要：`/home/lar/workspace/zorp/quantized/quant_tool_bridge_summary.json`。
- bridge 已确认：`status == "unsupported"` 且 `onnx_supported == false`。

### quant-tool M2-A 与 M2-B 准备

- 外部 `EdgeAIquant_toolkit` 已完成 M2-A。
- M2-A 真实能力：ONNX initializer float32 weight -> per-tensor symmetric int8 -> `int8_weight.bin` + `quant_params.json`。
- M2-A 已生成 `status=success` 的 `quant_report.json`。
- M2-A contract validator 已通过。
- M2-A 权重 tensor 数量：4。
- M2-A `int8_weight.bin` 大小：136752 bytes。
- M2-A 真实产物目录：`/home/lar/workspace/zorp/quantized_m2a/`。
- M2-A `quant_params.json` schema：顶层包含 `schema_version`、`tool_name`、`tool_version`、`bit_width`、`byte_order`、`weight_file`、`model`、`tensors`；tensor 条目使用 `offset_bytes` 和 `data_type`。
- M2-A 尚未完成：bias 量化、activation calibration、per-channel 量化、Runtime 加载执行、真实推理正确性验证。
- `quant_tool_bridge/run_quant_tool.py` 已升级为同时支持 M1 `unsupported` 与 M2-A `success`。
- 新增 M2-B 只读验证器：`quant_tool_bridge/validate_quant_artifacts.py`。
- M2-B 目标：只读取 `quant_params.json` 与 `int8_weight.bin`，验证 offset/size/shape/总字节契约，不做推理、不接 C++ kernel。
- M2-B 已在虚拟机通过，报告：`/home/lar/workspace/zorp/quantized_m2a/artifact_validation_report.json`。

### Runtime 10-A loader 只读加载

- `runtime_cpp/` 已新增 C++ loader 只读加载能力。
- `int8_infer` 现在支持 loader 参数：`--params`、`--weights`、`--report`、`--expected-tensor-count`、`--expected-weight-size-bytes`。
- loader 解析 M2-A `quant_params.json` 的 `tensors` 列表，并支持字段：`name`、`source_node`、`role`、`data_type`、`shape`、`scale`、`zero_point`、`quantization`、`offset_bytes`、`size_bytes`。
- loader 读取 `int8_weight.bin`，按 offset/size 切片每个 tensor，并校验 shape 元素数、区间重叠、空洞和总字节数。
- loader 输出报告：`runtime_loader_report.json`。
- 注意：10-A 不执行推理，不接 Conv/Gemm kernel，不做性能测试。
- 10-A 已在虚拟机通过，报告：`/home/lar/workspace/zorp/quantized_m2a/runtime_loader_report.json`。

### Runtime 10-B 报告一致性检查

- 新增脚本：`quant_tool_bridge/compare_runtime_reports.py`。
- 目标：对比 Python M2-B `artifact_validation_report.json` 与 C++ Runtime loader `runtime_loader_report.json`。
- 校验内容：status、tensor 名称集合、tensor 数量、权重总字节数、shape、offset、size、elements、data_type、scale、zero_point。
- 输出报告：`runtime_report_compare.json`。
- 注意：10-B 仍不执行推理，不接 Conv/Gemm kernel，不做性能测试。
- 10-B 已在虚拟机通过，报告：`/home/lar/workspace/zorp/quantized_m2a/runtime_report_compare.json`。

### Runtime 10-C 权重切片 smoke

- `runtime_cpp/` 已新增权重切片 smoke 能力。
- `int8_infer` 新增参数：`--slice-smoke-report`、`--slice-sample-count`。
- 目标：C++ 侧按每个 tensor 的 offset/size 读取少量 int8 数据，输出 `first_values`、`min`、`max`、`checksum`。
- 输出报告：`runtime_weight_slice_smoke.json`。
- 注意：10-C 仍不执行推理，不接 Conv/Gemm kernel，不做性能测试。
- 10-C 已在虚拟机通过，报告：`/home/lar/workspace/zorp/quantized_m2a/runtime_weight_slice_smoke.json`。

### Runtime 10-D 权重切片一致性检查

- 新增脚本：`quant_tool_bridge/compare_weight_slice_smoke.py`。
- 目标：Python 独立读取 `int8_weight.bin`，按 `quant_params.json` 切片，并与 C++ `runtime_weight_slice_smoke.json` 对比。
- 校验内容：tensor 名称集合、weight_size、first_values、min、max、checksum、combined_checksum。
- 输出报告：`runtime_weight_slice_compare.json`。
- 注意：10-D 仍不执行推理，不接 Conv/Gemm kernel，不做性能测试。
- 10-D 已在虚拟机通过，报告：`/home/lar/workspace/zorp/quantized_m2a/runtime_weight_slice_compare.json`。

### Runtime 10-EF 单算子 + 单层小子图 kernel smoke

- `runtime_cpp/` 已新增 10-EF kernel smoke 能力。
- `int8_infer` 新增参数：`--kernel-smoke-report`、`--kernel-output-sample-count`。
- 覆盖真实权重：`onnx::Conv_30`、`onnx::Conv_33`、`classifier.1.weight`、`classifier.3.weight`。
- Conv smoke：使用合成 int8 patch，跑单点所有输出通道。
- Gemm smoke：使用合成 int8 activation，跑单 batch 所有输出行。
- 新增 Python 对比脚本：`quant_tool_bridge/compare_kernel_smoke.py`。
- 输出报告：`runtime_kernel_smoke.json`、`runtime_kernel_smoke_compare.json`。
- 注意：10-EF 仍不执行完整模型推理，不做性能结论，不跑 gem5。
- 10-EF 已在虚拟机通过，`runtime_kernel_smoke_compare.json` 显示 4 个操作与 Python 参考计算一致。

### Runtime 10-G 执行计划 skeleton

- `runtime_cpp/` 已新增 10-G 执行计划报告能力。
- `int8_infer` 新增参数：`--execution-plan-report`。
- 执行计划覆盖 TinyCNN 的输入、Conv、BN、ReLU、MaxPool、Flatten、Gemm、输出 logits 等逻辑步骤。
- 执行计划会映射 4 个 M2-A 真实 INT8 权重：`onnx::Conv_30`、`onnx::Conv_33`、`classifier.1.weight`、`classifier.3.weight`。
- 执行计划明确标注：当前只证明层顺序和权重映射，不执行完整模型推理，不做性能结论。
- 执行计划明确阻塞项：activation calibration、bias 量化、BN fusion/Runtime BN、完整 feature map 执行、FP32/INT8 输出对齐。
- 新增 Python 验证脚本：`quant_tool_bridge/validate_runtime_plan.py`，用于检查 C++ 执行计划报告是否与 `quant_params.json` 中的权重映射一致。
- 10-G 已在虚拟机编译运行通过。
- 输出报告：`runtime_execution_plan.json`、`runtime_execution_plan_validation.json`。
- 验证结果：`execution_step_count=14`，`weighted_step_count=4`。
- 注意：10-G 仍不执行完整模型推理，不做性能结论，不跑 gem5。

### Runtime 10-H 形状/布局与 feature map skeleton

- `runtime_cpp/` 已新增 10-H shape/layout skeleton 报告能力。
- `int8_infer` 新增参数：`--shape-layout-report`。
- 报告覆盖 TinyCNN 的 14 个逻辑步骤，明确每层 `input_shape`、`output_shape`、`input_layout`、`output_layout`。
- 当前 layout 契约：feature map 使用 `NCHW`，Flatten 后分类器使用 `NC`。
- 当前 flatten 契约：`32 * 8 * 8 = 2048`。
- 加权层 shape 契约：Conv/Gemm 的输入输出维度必须与 `quant_params.json` 中 4 个真实 INT8 权重 shape 对齐。
- 新增 Python 验证脚本：`quant_tool_bridge/validate_shape_layout.py`，用于独立验证 C++ shape/layout 报告与 TinyCNN 结构、`quant_params.json` 权重 shape 一致。
- 10-H 已在虚拟机编译运行通过。
- 输出报告：`runtime_shape_layout_report.json`、`runtime_shape_layout_validation.json`。
- 验证结果：`step_count=14`，`weighted_step_count=4`，`flatten_elements=2048`。
- 编译时曾出现 `ShapeLayoutStep::note` 缺初始化 warning，主机侧源码已补齐 `classifier.0 flatten` 的 `runtime_status` 字段；建议同步后重跑一次确认 warning 消失。
- 注意：10-H 仍不执行完整 feature map 推理，不做性能结论，不跑 gem5。

### Runtime 10-I feature map dry-run skeleton

- `runtime_cpp/` 已新增 10-I feature map dry-run 报告能力。
- `int8_infer` 新增参数：`--feature-dry-run-report`。
- 报告使用 batch=1 的具体 shape，声明 TinyCNN feature map buffer、layout、dtype、分配字节数和 step 读写关系。
- dry-run buffer 包括：`input_i8`、`conv1_i8`、`pool1_i8`、`conv2_i8`、`pool2_i8`、`flatten_i8`、`fc1_i8`、`logits_i32`。
- 当前 dry-run 不执行真实 Conv/Pool/Gemm 数值计算，只估算 activation buffer 和 int32 accumulator scratch。
- 新增 Python 验证脚本：`quant_tool_bridge/validate_feature_dry_run.py`，用于检查 C++ dry-run 报告的 buffer、step、权重引用和内存估算是否自洽。
- 10-I 已在虚拟机编译运行通过。
- 输出报告：`runtime_feature_dry_run_report.json`、`runtime_feature_dry_run_validation.json`。
- 验证结果：`step_count=14`，`buffer_count=8`，`allocated_activation_bytes=33896`，`estimated_accumulator_scratch_bytes=98600`。
- 注意：10-I 仍不代表完整模型推理、精度结论或性能结论，不跑 gem5。

### Runtime 10-J Conv1 full feature map 数值 smoke

- `runtime_cpp/` 已新增 10-J Conv1 full feature map smoke 报告能力。
- `int8_infer` 新增参数：`--conv1-feature-smoke-report` 和 `--feature-output-sample-count`。
- 10-J 目标：使用真实 `onnx::Conv_30` INT8 权重和合成 int8 输入，执行完整 `[1,3,32,32] -> [1,16,32,32]` Conv1 same-padding NCHW 卷积，输出 int32 accumulator。
- 新增 Python 对比脚本：`quant_tool_bridge/compare_conv1_feature_smoke.py`，用于用独立 Python 参考实现对比 C++ 输出。
- 当前状态：已在 Linux 虚拟机编译运行通过，C++ Conv1 full feature map 输出与 Python 参考计算一致。
- 10-J 已生成产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_conv1_feature_smoke.json`。
- 10-J 已生成产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_conv1_feature_smoke_compare.json`。
- 10-J 验证输出确认：`output_count=16384`，`sample_count=12`，`output_checksum=-1194969960`。
- 注意：10-J 只覆盖 Conv1 full feature map，不执行 BN/ReLU/Pool/后续层，不代表完整模型推理、精度结论或性能结论，不跑 gem5。

### Runtime 10-K Conv1 后处理与 Pool1 小链路 smoke

- 目标：定义 Conv1 int32 accumulator 到后续 int8 activation 的后处理边界。
- 建议覆盖：Conv1 int32 输出、ReLU、临时 requantize、Pool1 小链路 smoke。
- 必须对比：C++ Runtime 输出与 Python 参考实现一致。
- `runtime_cpp/` 已新增 `--conv1-postprocess-smoke-report`。
- 新增 Python 对比脚本：`quant_tool_bridge/compare_conv1_postprocess_smoke.py`。
- 当前状态：已在 Linux 虚拟机编译运行通过，C++ Conv1 后处理/Pool1 输出与 Python 参考计算一致。
- 10-K 已生成产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_conv1_postprocess_smoke.json`。
- 10-K 已生成产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_conv1_postprocess_smoke_compare.json`。
- 10-K 验证输出确认：`sample_count=12`，`conv1_checksum=-1194969960`，`pool1_checksum=224758500`。
- 当前边界：quant-tool 尚未实现 activation calibration，因此 10-K 使用临时、明确记录的 activation scale/requant 规则做工程契约 smoke，不得当成真实精度结论。
- 注意：10-K 仍不做完整模型推理、端到端准确率、性能结论或 gem5 分析。

### Runtime 10-L Pool1 -> Conv2 full feature map 数值 smoke

- 目标：把 10-K 产出的 Pool1 int8 activation 接到真实 `onnx::Conv_33` 权重，执行 Conv2 full feature map。
- 建议覆盖：Conv1 -> ReLU -> 临时 requant -> Pool1 -> Conv2 int32 accumulator。
- 必须对比：C++ Runtime 输出与 Python 参考实现一致。
- `runtime_cpp/` 已新增 `--conv2-feature-smoke-report`。
- 新增 Python 对比脚本：`quant_tool_bridge/compare_conv2_feature_smoke.py`。
- 当前状态：已在 Linux 虚拟机编译运行通过，C++ Pool1 -> Conv2 full feature map 输出与 Python 参考计算一致。
- 10-L 已生成产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_conv2_feature_smoke.json`。
- 10-L 已生成产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_conv2_feature_smoke_compare.json`。
- 10-L 验证输出确认：`sample_count=12`，`pool1_checksum=224758500`，`conv2_checksum=134758945908`。
- 当前边界：仍沿用 10-K 的临时 activation requant 规则，不代表真实 activation calibration；不执行 BN/ReLU/Pool2/Flatten/Gemm，不代表完整模型推理或性能结论。
- 注意：10-L 仍不做完整模型推理、端到端准确率、性能结论或 gem5 分析。

### Runtime 10-M Conv2 后处理、Pool2 与 Flatten smoke

- 目标：把 10-L 产出的 Conv2 int32 accumulator 继续后处理为 FC1 可消费的 2048 维 int8 activation。
- 建议覆盖：Conv2 int32 输出、ReLU、临时 requantize、Pool2、Flatten view。
- 必须对比：C++ Runtime 输出与 Python 参考实现一致。
- `runtime_cpp/` 已新增 `--conv2-postprocess-smoke-report`。
- 新增 Python 对比脚本：`quant_tool_bridge/compare_conv2_postprocess_smoke.py`。
- 当前状态：已在 Linux 虚拟机编译运行通过，C++ Conv2 后处理、Pool2 与 Flatten 输出与 Python 参考计算一致。
- 10-M 已生成产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_conv2_postprocess_smoke.json`。
- 10-M 已生成产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_conv2_postprocess_smoke_compare.json`。
- 10-M 验证输出确认：`sample_count=12`，`conv2_checksum=134758945908`，`pool2_checksum=85371320`，`flatten_checksum=85371320`。
- 当前边界：仍沿用临时 activation requant 规则，不代表真实 activation calibration；尚未执行 FC1/FC2，不代表完整模型推理或性能结论。

### Runtime 10-N Flatten -> FC1/GEMM smoke

- 目标：把 10-M 产出的 Flatten `[1,2048]` int8 activation 接到真实 `classifier.1.weight`，执行 FC1/GEMM。
- 建议覆盖：Flatten int8 activation、FC1 int8 权重、FC1 int32 accumulator。
- 必须对比：C++ Runtime 输出与 Python 参考实现一致。
- `runtime_cpp/` 已新增 `--fc1-feature-smoke-report`。
- 新增 Python 对比脚本：`quant_tool_bridge/compare_fc1_feature_smoke.py`。
- 当前状态：已在 Linux 虚拟机编译运行通过，C++ Flatten -> FC1/GEMM 输出与 Python 参考计算一致。
- 10-N 已生成产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_fc1_feature_smoke.json`。
- 10-N 已生成产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_fc1_feature_smoke_compare.json`。
- 10-N 验证输出确认：`sample_count=12`，`flatten_checksum=85371320`，`fc1_checksum=-865567656`。
- 当前边界：仍沿用临时 activation requant 规则，且 FC1 不包含 bias；尚未执行 FC1 后 ReLU/requant 和 FC2，不代表完整模型推理或性能结论。

### Runtime 10-O FC1 后处理到 FC2/logits smoke

- 目标：把 10-N 产出的 FC1 int32 accumulator 做临时 ReLU/requant，接到真实 `classifier.3.weight`，生成 TinyCNN 的 10 维 logits。
- 建议覆盖：FC1 int32 accumulator、FC1 ReLU、临时 int8 requant、FC2 int8 权重、logits int32 accumulator。
- 必须对比：C++ Runtime 输出与 Python 参考实现一致。
- `runtime_cpp/` 已新增 `--fc2-logits-smoke-report`。
- 新增 Python 对比脚本：`quant_tool_bridge/compare_fc2_logits_smoke.py`。
- 当前状态：已在 Linux 虚拟机编译运行通过，C++ FC1 后处理到 FC2/logits 输出与 Python 参考计算一致。
- 10-O 已生成产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_fc2_logits_smoke.json`。
- 10-O 已生成产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_fc2_logits_smoke_compare.json`。
- 10-O 验证输出确认：`fc1_sample_count=12`，`logits_sample_count=10`，`fc1_checksum=-865567656`，`fc1_requant_checksum=49060`，`logits_checksum=253619`。
- 当前边界：仍沿用临时 activation requant 规则，且 FC1/FC2 不包含 bias；10-O 只验证工程数值链路到 logits，不代表真实量化精度、完整推理或性能结论。

## 2. 当前正在做什么

当前处于：

```text
阶段 12 gem5 分析已通过
下一步进入阶段 13：真实 INT8 推理补齐
```

当前结论：

- 用户已把最小必须同步内容复制到虚拟机目录 `/home/lar/workspace/zorp`。
- 已复制内容在虚拟机中表现为：`/home/lar/workspace/zorp/model_fp32.onnx` 和 `/home/lar/workspace/zorp/calibration/`。
- quant-tool 源码目录已确认：`/home/lar/workspace/EdgeAIquant_toolkit`。
- 外部 quant-tool M1 已完成，已打 tag：`v0.1.0-m1`。
- M1 已满足关键前置目标：工程 CLI 已完成、`--model` 不再走旧 `--input` 文本 float 分支、`quant_report.json` 能生成、错误路径能返回非 0、Ubuntu 22.04 smoke 已通过。
- 当前 LiteEdgeINT bridge 已固化 M1 调用方式。
- 当前固化命令为：

```bash
/home/lar/workspace/EdgeAIquant_toolkit/output/bin/edgequant_tool \
  --model /home/lar/workspace/zorp/model_fp32.onnx \
  --calibration /home/lar/workspace/zorp/calibration \
  --output-dir /home/lar/workspace/zorp/quantized \
  --bit-width 8 \
  --platform cpu
```

- bridge 读取报告：`/home/lar/workspace/zorp/quantized/quant_report.json`。
- bridge 校验报告：`status == "unsupported"` 且 `onnx_supported == false`。
- 当前 M1 真实边界：可以接报告和错误边界，不能接 Runtime 消费 INT8 权重。
- 方案 A 已完成：用户已在虚拟机直接运行 `edgequant_tool` M1 命令，并生成符合预期的 `quant_report.json`。
- 方案 B 已完成：用户已在虚拟机运行 `python3 quant_tool_bridge/run_quant_tool.py ...`，bridge 已读取并校验同一个报告，生成 `quant_tool_bridge_summary.json`。
- quant-tool M2-A 已完成：现在已经有真实 `int8_weight.bin` 和 `quant_params.json`。
- M2-B 已完成：验证器已确认 tensor 数量为 4，权重总字节数为 136752，并生成 `artifact_validation_report.json`。
- Runtime 10-A 已在虚拟机通过：`int8_infer` 编译成功、只读 loader 运行成功、`runtime_loader_report.json` 已生成。
- 当前推进到 10-B：对比 Python M2-B 报告与 C++ Runtime loader 报告，确认两边看到的 tensor 契约完全一致。
- Runtime 10-B 已在虚拟机通过：`runtime_report_compare.json` 已生成，tensor 数量为 4，权重总字节数为 136752。
- Runtime 10-C 已在虚拟机通过：`runtime_weight_slice_smoke.json` 已生成，tensor 数量为 4，combined checksum 为 -46974443006。
- 当前推进到 10-D：Python 独立权重切片与 C++ 权重切片 smoke 对比，确认 C++ signed int8 解释和 Python 一致。
- Runtime 10-D 已在虚拟机通过：`runtime_weight_slice_compare.json` 已生成，所有 tensor 的 shape/offset/size/first_values/min/max/checksum 均一致。
- 当前推进到 10-EF：合并执行单算子 kernel smoke 与单层小子图 smoke，用真实权重切片和合成输入跑 Conv/Gemm 小算子，不做完整模型推理。
- Runtime 10-EF 已在虚拟机通过：`runtime_kernel_smoke_compare.json` 显示 `status=success`、`operation_count=4`、`combined_output_checksum=-17251304`，所有对比检查均为 true。
- Runtime 10-G 已在虚拟机通过：`int8_infer` 编译成功，`--execution-plan-report` 运行成功。
- 10-G 已生成产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_execution_plan.json`。
- 10-G 已生成产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_execution_plan_validation.json`。
- 10-G 验证输出确认：`execution_step_count=14`，`weighted_step_count=4`。
- Runtime 10-H 已在虚拟机通过：`int8_infer` 编译成功，`--shape-layout-report` 运行成功。
- 10-H 已生成产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_shape_layout_report.json`。
- 10-H 已生成产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_shape_layout_validation.json`。
- 10-H 验证输出确认：`step_count=14`，`weighted_step_count=4`，`flatten_elements=2048`。
- 10-H warning-clean 重跑已完成：`runtime_cpp/build_10h_clean/int8_infer` 构建成功，未再出现 `ShapeLayoutStep::note` 缺初始化 warning。
- 10-H clean 已生成产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_loader_report_10h_clean.json`。
- 10-H clean 已生成产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_shape_layout_report_clean.json`。
- Runtime 10-I 已在虚拟机通过：`int8_infer` 编译成功，`--feature-dry-run-report` 运行成功。
- 10-I 已生成产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_feature_dry_run_report.json`。
- 10-I 已生成产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_feature_dry_run_validation.json`。
- 10-I 验证输出确认：`step_count=14`，`buffer_count=8`，`allocated_activation_bytes=33896`，`estimated_accumulator_scratch_bytes=98600`。
- Runtime 10-J 已在虚拟机通过：`int8_infer` 编译成功，`--conv1-feature-smoke-report` 运行成功。
- 10-J 已生成产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_conv1_feature_smoke.json`。
- 10-J 已生成产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_conv1_feature_smoke_compare.json`。
- 10-J 验证输出确认：`output_count=16384`，`sample_count=12`，`output_checksum=-1194969960`。
- Runtime 10-K 已在虚拟机通过：`int8_infer` 编译成功，`--conv1-postprocess-smoke-report` 运行成功。
- 10-K 已生成产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_conv1_postprocess_smoke.json`。
- 10-K 已生成产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_conv1_postprocess_smoke_compare.json`。
- 10-K 验证输出确认：`sample_count=12`，`conv1_checksum=-1194969960`，`pool1_checksum=224758500`。
- Runtime 10-L 已在虚拟机通过：`int8_infer` 编译成功，`--conv2-feature-smoke-report` 运行成功。
- 10-L 已生成产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_conv2_feature_smoke.json`。
- 10-L 已生成产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_conv2_feature_smoke_compare.json`。
- 10-L 验证输出确认：`sample_count=12`，`pool1_checksum=224758500`，`conv2_checksum=134758945908`。
- Runtime 10-M 已在虚拟机通过：`int8_infer` 编译成功，`--conv2-postprocess-smoke-report` 运行成功。
- 10-M 已生成产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_conv2_postprocess_smoke.json`。
- 10-M 已生成产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_conv2_postprocess_smoke_compare.json`。
- 10-M 验证输出确认：`sample_count=12`，`conv2_checksum=134758945908`，`pool2_checksum=85371320`，`flatten_checksum=85371320`。
- Runtime 10-N 已在虚拟机通过：`int8_infer` 编译成功，`--fc1-feature-smoke-report` 运行成功。
- 10-N 已生成产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_fc1_feature_smoke.json`。
- 10-N 已生成产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_fc1_feature_smoke_compare.json`。
- 10-N 验证输出确认：`sample_count=12`，`flatten_checksum=85371320`，`fc1_checksum=-865567656`。
- Runtime 10-O 已在虚拟机通过：`int8_infer` 编译成功，`--fc2-logits-smoke-report` 运行成功。
- 10-O 已生成产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_fc2_logits_smoke.json`。
- 10-O 已生成产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_fc2_logits_smoke_compare.json`。
- 10-O 验证输出确认：`fc1_sample_count=12`，`logits_sample_count=10`，`fc1_checksum=-865567656`，`fc1_requant_checksum=49060`，`logits_checksum=253619`。
- 阶段 10 收口报告已生成：`docs/stage10_runtime_smoke_report.md`，并在 `results/runtime_cpp/stage10_runtime_smoke_report.md` 保留实验结果副本。
- 阶段 11 GDB 调试已通过：`load_quant_artifacts`、`validate_quant_artifacts`、`write_fc2_logits_smoke_report` 三个断点均命中，进程正常退出，Python 对比通过。
- 阶段 11 报告已生成：`docs/stage11_gdb_debug_report.md`。
- 阶段 12 gem5 分析已通过：X86 gem5 可运行固定 10-O workload，`stats.txt` 和 summary 已生成。
- 阶段 12 基础指标：`sim_ticks=61169782000.0`，`sim_insts=55830037.0`，`cpu_cycles=122339962.0`，`cpi=2.191292869822028`。
- 阶段 12 cache 指标：`icache_misses=140259.0`，`dcache_misses=80415.0`，`icache_miss_rate=0.0019045946099316667`，`dcache_miss_rate=0.0036950365892020843`。
- 下一步进入阶段 13：真实 INT8 推理补齐。

## 3. 未解决问题

- 虚拟机当前文件结构用户已描述为：`/home/lar/workspace/zorp/model_fp32.onnx` 和 `/home/lar/workspace/zorp/calibration/`。
- 外部 quant-tool M1 已完成，且用户已在虚拟机中直接调用 `edgequant_tool` 成功生成报告。
- LiteEdgeINT 已在虚拟机中通过 `quant_tool_bridge/run_quant_tool.py` 实际正式调用一次，并生成 bridge 摘要。
- M2-A 已生成真实权重导出产物，M2-B 已用 Python 只读验证器确认消费协议自洽。
- quant-tool 仍未实现 activation calibration、bias 量化、per-channel 量化。
- C++ Runtime loader 已在虚拟机完成编译运行验证。
- Python M2-B 报告与 C++ Runtime loader 报告一致性对比已完成。
- C++ Runtime 权重切片 smoke 已完成。
- Python 与 C++ 权重切片内容一致性检查已完成。
- 10-EF 已完成，C++ kernel smoke 与 Python 参考计算一致。
- 10-G 已完成，Runtime 执行计划 skeleton 与 `quant_params.json` 权重映射一致。
- 10-H 已完成，Runtime shape/layout skeleton 与 TinyCNN 结构、`quant_params.json` 权重 shape 一致。
- 10-H 编译 warning 已在主机源码修复，并已在虚拟机 clean build 中确认不再出现。
- 10-I 已完成，Runtime feature map buffer dry-run skeleton、读写关系和内存估算均已通过验证。
- 10-J 已完成，Conv1 full feature map 数值 smoke 与 Python 参考一致。
- 10-K 已完成，Conv1 后处理与 Pool1 小链路 smoke 与 Python 参考一致。
- 10-L 已完成，Pool1 int8 activation 接入 Conv2 full feature map smoke 与 Python 参考一致。
- 10-M 已完成，Conv2 后处理、Pool2 和 Flatten view 已形成 FC1 可消费的 2048 维 int8 activation。
- 当前不建议直接把 10-O 当作真实完整推理或精度结论；阶段 10 收口报告已明确临时 requant、无 bias、无 activation calibration、无 FP32 对齐验证等真实部署缺口。
- 阶段 11 GDB 已通过。
- gem5 路径和 X86 build 已确认：`/home/lar/gem/gem5/build/X86/gem5.opt`。阶段 12 已获得基础 CPU 与 ICache/DCache 指标。
- 阶段 13 尚未开始；需要补齐 activation calibration、bias、真实 requant scale、FP32/ONNX 输出对齐和真实输入精度验证。
- 当前训练数据仍是 FakeData，不代表真实模型精度；这是为了先跑通工程链路。
- OpenVINO provider 当前不可用，不阻塞 MVP。
- `.idea/` 为本地 IDE 目录，当前未纳入项目计划，除非用户要求，不要主动处理。

## 4. 关键架构

### 主机 Windows / Anaconda

负责：

- PyTorch 训练。
- ONNX 导出。
- 主机侧 PTQ、BN Fusion、后续 QAT/剪枝/蒸馏。
- ONNX Runtime CPU/CUDA/OpenVINO benchmark。
- 校准数据准备。

关键环境：

- Conda 环境：`HSystem`。
- 项目路径：`F:\cangku\LiteEdgeINT`。

### Linux 虚拟机

负责：

- 调用外部 quant-tool。
- 编译 C++ Runtime。
- 使用 GDB 调试。
- 使用 gem5 做 CPU/cache/memory/pipeline 分析。

边界：

- quant-tool 不复制进仓库。
- gem5 不复制进仓库。
- gem5 不用于 GPU/NPU 模拟。

### INT8 路线

当前分两层：

- ONNX Runtime PTQ：主机侧快速实验和对照组。
- quant-tool + C++ Runtime：最终工程部署主线。

最终部署结论以 quant-tool + C++ Runtime + gem5 路线为准。

## 5. 文件结构

```text
LiteEdgeINT/
  AGENTS.md                         长期项目记忆和执行规则
  PLAN.md                           当前状态与执行计划
  QUANT_TOOL_IMPROVEMENT_PLAN.txt   quant-tool 改进计划
  README.md                         项目说明和阶段列表
  training/                         训练、数据加载、ONNX 导出
  compression/                      模型压缩脚本和中文压缩报告
  benchmark/                        ONNX Runtime benchmark 和后端报告生成
  quant_tool_bridge/                校准数据准备、可选的 quant-tool 调用固化、结果解析
  runtime_cpp/                      C++ INT8 Runtime scaffold
  gem5_bridge/                      gem5 运行和 stats 解析
  docs/                             项目文档和最终报告
  scripts/                          主机/虚拟机辅助命令
  data/calibration/                 当前校准数据
  results/baseline/                 基线模型和 ONNX
  results/compressed/               压缩模型和压缩报告
  results/onnxruntime/              ONNX Runtime benchmark 结果
```

## 6. 下一步计划 B

模型规模策略 B 已确定：

```text
先用 TinyCNN 跑通完整工程链路，再逐步增大模型。
```

下一步按以下顺序执行：

1. **B-1：同步到虚拟机**
   - 最小必须复制：`results/baseline/model_fp32.onnx`。
   - 最小必须复制：整个 `data/calibration/`。
   - 可选复制：`results/compressed/model_dynamic_int8.onnx`、`results/compressed/model_bn_fused.onnx`，用于后续对照，不是 quant-tool 主线必需。
   - 可选复制：`quant_tool_bridge/`，用于固化命令、dry-run、格式转换和结果解析；如果直接在 VSCode Remote SSH 的虚拟机终端调用 quant-tool，可以暂时不复制。
   - 暂不必复制：`runtime_cpp/`、`gem5_bridge/`、`scripts/`，等进入 C++ Runtime 和 gem5 阶段再复制也可以。

2. **B-2：Remote SSH 进入虚拟机**
   - 打开 `/home/lar/workspace/zorp`。
   - 执行 `pwd`、`python3 --version`、`cmake --version`、`gdb --version`。

3. **B-3：确认外部 quant-tool**
   - 找到 quant-tool 目录。
   - 找到 quant-tool 可执行文件。
   - 运行 `quant-tool --help` 或对应帮助命令。
   - 记录真实 CLI 参数。

4. **B-4：调整 bridge 脚本**
   - 这一步是可选增强，不是调用 quant-tool 的前置条件。
   - 如果已能在虚拟机终端直接调用 quant-tool，可以先不改 bridge。
   - 当需要复现实验、固定参数、自动生成报告时，再根据 quant-tool 真实 CLI 修改 `quant_tool_bridge/run_quant_tool.py`。

5. **B-5：生成工程主线 INT8 产物**
   - 目标产物包括 `int8_weight.bin`、`quant_params.json`、`quant_report.json`。
   - 这些产物才是后续 C++ Runtime 和 gem5 的主线输入。

6. **B-6：C++ Runtime 与 gem5**
   - 编译 `runtime_cpp/`。
   - 运行最小 `int8_infer`。
   - 后续接入真实 quant-tool 产物。
   - 最后运行 gem5 并解析 `stats.txt`。

## 7. 完整阶段执行清单

本节是后续工作的主参考，不允许删除。换对话框后如果不知道下一步做什么，优先看本节和“当前正在做什么”。

### 阶段 0：运行位置确认

- 运行位置：执行任何命令前先确认。
- 主机标志：Windows PowerShell、Conda 环境 `HSystem`、路径通常为 `F:\cangku\LiteEdgeINT`。
- 虚拟机标志：Linux shell、路径通常为 `/home/user/LiteEdgeINT`，使用 `python3`、`cmake`、`gdb`。
- 验收标准：明确本次命令是在主机还是虚拟机执行。

### 阶段 1：主机环境确认

- 运行位置：主机 Windows/Anaconda。
- 目标：确认 `HSystem`、PyTorch、CUDA、ONNX Runtime provider 可用。
- 关键命令：

```powershell
conda activate HSystem
python --version
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
python -c "import onnxruntime as ort; print(ort.get_available_providers())"
```

- 当前状态：已完成。

### 阶段 2：TinyCNN 基线训练

- 运行位置：主机 Windows/Anaconda。
- 目标：生成第一版 TinyCNN checkpoint。
- 关键命令：

```powershell
python training/train.py --dataset fake --epochs 1 --output-dir results/baseline
```

- 产物：`results/baseline/tinycnn.pth`、`results/baseline/train_metrics.json`。
- 当前状态：已完成。

### 阶段 3：ONNX 导出与检查

- 运行位置：主机 Windows/Anaconda。
- 目标：导出 FP32 ONNX 并通过 ONNX checker。
- 关键命令：

```powershell
python training/export_onnx.py --checkpoint results/baseline/tinycnn.pth --output results/baseline/model_fp32.onnx --report results/baseline/onnx_check_report.md
```

- 产物：`results/baseline/model_fp32.onnx`、`results/baseline/onnx_check_report.md`。
- 当前状态：已完成。

### 阶段 4：ONNX Runtime 后端对比

- 运行位置：主机 Windows/Anaconda。
- 目标：比较 CPU、CUDA、OpenVINO provider 的可用性和延迟。
- 关键命令：

```powershell
python benchmark/benchmark_onnxruntime.py --model results/baseline/model_fp32.onnx --output results/onnxruntime/backend_latency.json
python benchmark/compare_backends.py --input results/onnxruntime/backend_latency.json --output results/onnxruntime/backend_compare_report.md
```

- 产物：`results/onnxruntime/backend_latency.json`、`results/onnxruntime/backend_compare_report.md`。
- 当前状态：已完成。

### 阶段 5：模型压缩试验

- 运行位置：主机 Windows/Anaconda。
- 目标：完成主机侧 PTQ 和 BN Fusion 对照实验。
- 关键命令：

```powershell
python compression/ptq.py --model results/baseline/model_fp32.onnx --calibration data/calibration --output-dir results/compressed
python compression/bn_fusion.py --checkpoint results/baseline/tinycnn.pth --output results/compressed/bn_fusion_report.json --output-model results/compressed/model_bn_fused.onnx
```

- 产物：`results/compressed/model_dynamic_int8.onnx`、`results/compressed/model_bn_fused.onnx`、压缩报告和 CPU 校验结果。
- 当前状态：已完成。

### 阶段 6：校准数据准备

- 运行位置：主机 Windows/Anaconda。
- 目标：为虚拟机 quant-tool 准备 calibration 数据。
- 关键命令：

```powershell
python quant_tool_bridge/prepare_calibration_data.py --dataset fake --num-samples 32 --output-dir data/calibration
```

- 产物：`data/calibration/calibration_manifest.json`、`data/calibration/labels.json`、`data/calibration/samples_npy/`、`data/calibration/calibration_report.md`。
- 当前状态：已完成。

### 阶段 7：同步必要文件到 Linux 虚拟机

- 运行位置：主机发起同步，虚拟机接收文件。
- 目标：把 quant-tool 当前真正需要的模型和校准数据放到虚拟机。
- 最小必须同步：
  - `results/baseline/model_fp32.onnx`
  - `data/calibration/`
- 可选同步：
  - `results/compressed/model_dynamic_int8.onnx`
  - `results/compressed/model_bn_fused.onnx`
  - `quant_tool_bridge/`
- 暂不必同步：
  - `runtime_cpp/`
  - `gem5_bridge/`
  - `scripts/`
- 说明：如果用户通过 VSCode Remote SSH 进入虚拟机并直接在虚拟机终端调用已有 quant-tool，那么 `quant_tool_bridge/` 不是必须项。它的作用是把手动命令固化成可复现脚本、提供 dry-run、做数据格式转换和解析结果。
- 当前状态：正在进行，用户倾向于 VSCode Remote SSH 或直接复制粘贴。
- 当前进展：用户已复制最小必须内容到虚拟机 `/home/lar/workspace/zorp`，阶段 7 视为最小同步已完成。

### 阶段 8：检查虚拟机已有 quant-tool

- 运行位置：Linux 虚拟机。
- 目标：确认虚拟机中已有 quant-tool 的真实路径、可执行文件和命令行参数。
- 当前虚拟机工作目录：`/home/lar/workspace/zorp`。
- 当前虚拟机已复制文件：
  - `/home/lar/workspace/zorp/model_fp32.onnx`
  - `/home/lar/workspace/zorp/calibration/`
- 当前 quant-tool 源码目录：`/home/lar/workspace/EdgeAIquant_toolkit`。
- 当前发现：目录中包含 `build.sh`、`CMakeLists.txt`、`CMakePresets.json`、`config/`、`src/`、`include/`、`my_results/` 等。
- 当前发现：`build.sh` 构建后会生成 `output/bin/edgequant_tool`，脚本提示示例命令为 `./output/bin/edgequant_tool --size 10`。
- 当前发现：配置文件为 `config/quant_config.json`，需要继续查看字段。
- 当前发现：工具已构建成功，`output/bin/edgequant_tool --help` 可运行。
- 当前 CLI：`--size INT [100]`、`--input TEXT`、`--output TEXT`。
- 当前配置字段：`model_path`、`calibration_dataset`、`output_path`、`bit_width`、`platform`。
- 推荐先检查已复制文件：

```bash
cd /home/lar/workspace/zorp
pwd
ls
find calibration -maxdepth 3 -type f | sort
```

- 关键命令示例：

```bash
cd /path/to/quant-tool
ls
find . -maxdepth 3 -type f -perm -111
./quant-tool --help
```

- 如果 quant-tool 是 CMake 工程，可能需要：

```bash
mkdir -p build
cd build
cmake ..
make -j$(nproc)
```

- 验收标准：
  - 找到 quant-tool 目录。
  - 找到可执行文件。
  - 能看到 `--help` 或 README 中的真实用法。
- 当前状态：已完成，并在外部 quant-tool 仓库完成 M1 最小工程接口改造。
- 执行策略：
  - 第一步：手动跑通 quant-tool。
  - 第二步：记录成功命令和输出文件。
  - 第三步：再把成功命令写进 `quant_tool_bridge/run_quant_tool.py`，并同步 `quant_tool_bridge/`。
- 当前状态：已找到源码目录、已完成构建、已确认 CLI 帮助，并完成 M1 工程 CLI。
- 当前试跑：已对 `model_fp32.onnx` 执行 `--input/--output`，但输出为空，不算跑通。
- 源码结论：`--input` 读取文本 float，不支持 ONNX。
- M1 结论：新 CLI 中 `--model` 不再走旧 `--input` 文本 float 分支，能生成 `quant_report.json`，但仍不生成真实 INT8 权重。

### 阶段 9：用 bridge 脚本调用虚拟机 quant-tool

- 运行位置：Linux 虚拟机。
- 目标：通过 `quant_tool_bridge/run_quant_tool.py` 调用外部 quant-tool M1 CLI，并明确读取报告边界。
- 先 dry run：

```bash
python3 quant_tool_bridge/run_quant_tool.py \
  --quant-tool /home/lar/workspace/EdgeAIquant_toolkit \
  --model /home/lar/workspace/zorp/model_fp32.onnx \
  --calibration /home/lar/workspace/zorp/calibration \
  --output-dir /home/lar/workspace/zorp/quantized \
  --bit-width 8 \
  --platform cpu \
  --dry-run
```

- 正式运行：去掉 `--dry-run`。
- M1 预期产物：`/home/lar/workspace/zorp/quantized/quant_report.json`。
- bridge 预期摘要：`/home/lar/workspace/zorp/quantized/quant_tool_bridge_summary.json`。
- 必须校验：`status == "unsupported"` 且 `onnx_supported == false`。
- 注意：M1 的 `unsupported` 是正确边界，表示当前还不能接 Runtime 消费 INT8 权重。
- 当前状态：已完成。LiteEdgeINT 侧脚本已固化，主机 dry-run 已通过，虚拟机正式运行已通过，并生成 `quant_tool_bridge_summary.json`。

### 阶段 10：C++ Runtime 编译运行

- 运行位置：Linux 虚拟机。
- 目标：编译并运行最小 C++ INT8 Runtime。
- 关键命令：

```bash
cmake -S runtime_cpp -B runtime_cpp/build
cmake --build runtime_cpp/build -j
./runtime_cpp/build/int8_infer
```

- 当前状态：进行中，10-A 到 10-J 已通过。
- 已完成子阶段：
  - 10-A：C++ Runtime loader 只读加载。
  - 10-B：Python M2-B 报告与 C++ Runtime loader 报告一致性检查。
  - 10-C：C++ Runtime 权重切片 smoke。
  - 10-D：Python 与 C++ 权重切片一致性检查。
  - 10-EF：C++ Runtime 单算子 + 单层小子图 kernel smoke，并与 Python 参考计算一致。
  - 10-G：Runtime 执行计划 skeleton。
  - 10-H：Runtime shape/layout skeleton，且 warning-clean 已确认。
  - 10-I：Runtime feature map dry-run skeleton。
  - 10-J：Runtime Conv1 full feature map 数值 smoke，并与 Python 参考计算一致。
- 阶段 10 内部下一检查点：10-K，定义 Conv1 int32 accumulator 到后续 int8 activation 的后处理边界，再做 ReLU/requant/Pool1 小链路 smoke。
- 当前边界：仍不做完整模型推理、端到端准确率、性能结论或 gem5 分析。

### 阶段 11：GDB 调试

- 运行位置：Linux 虚拟机。
- 目标：调试 C++ Runtime 关键路径，确认阶段 10-O 的 loader、validation、Conv/Gemm kernel、FC2 logits 输出在 Debug/GDB 下没有内存访问、shape、offset 或 accumulator 异常。
- 关键命令：

```bash
cd /home/lar/workspace/zorp
bash scripts/run_stage11_gdb_on_vm.sh
```

- 手动命令和反馈模板：`docs/stage11_gdb_debug_guide.md`。
- 当前状态：已通过。
- 报告：`docs/stage11_gdb_debug_report.md`。

### 阶段 12：gem5 CPU 侧性能分析

- 运行位置：Linux 虚拟机。
- 目标：用 gem5 分析阶段 10-O/11 固定 C++ Runtime workload 的 CPU/cache/memory/pipeline 行为。
- 注意：gem5 不用于 GPU/NPU 模拟。
- 关键命令：

```bash
bash scripts/run_stage12_gem5_probe_on_vm.sh /path/to/gem5
```

- 当前状态：主机侧将先准备 gem5 探测和固定 workload 脚本；等待用户在 Linux 虚拟机运行后反馈 gem5 路径、ISA build、`stats.txt` 和 summary。

### 阶段 13：优化闭环与最终报告

- 运行位置：主机和虚拟机都可能参与，执行前必须确认位置。
- 目标：根据 ONNX Runtime、C++ Runtime、gem5 指标定位瓶颈并优化。
- 输出：`docs/final_report.md`、`results/figures/`、优化前后 benchmark 和 gem5 对比。
- 当前状态：未开始。

## 8. 注意事项

- 每次运行命令前，先确认主机还是虚拟机。
- 所有实验报告用中文写。
- JSON 可保留英文机器字段，但要有中文说明或中文总结。
- 每次完成一组任务后，都要更新本文件的当前状态、下一步计划和“进度日志”。
- 如果任务改变长期规则或项目边界，也要同步更新 `AGENTS.md`。
- 不要把 quant-tool 或 gem5 源码复制进仓库。
- 当前校准数据是 FakeData，仅用于跑通流程；真实实验阶段再替换为 CIFAR-10 或真实数据。
- 当前 PTQ ONNX 不是最终工程 INT8，只是主机侧对照实验。
- 完整 Conv INT8 量化放到虚拟机 quant-tool 阶段处理。
- 不要急着增大模型，先完整跑通 TinyCNN 全链路。
- 如果换对话框，先读 `AGENTS.md`，再读本文件。

## 9. 进度日志

### 2026-06-10：阶段 10-I Runtime feature map dry-run skeleton 虚拟机验证通过

- 运行位置：Linux 虚拟机。
- 编译结果：`runtime_cpp/build_10i_v1/int8_infer` 构建成功。
- C++ 运行结果：Runtime loader 只读验证通过。
- C++ 输出确认：`tensor_count=4`。
- C++ 输出确认：`weight_size_bytes=136752`。
- C++ loader 报告：`/home/lar/workspace/zorp/quantized_m2a/runtime_loader_report_10i.json`。
- C++ feature dry-run 报告：`/home/lar/workspace/zorp/quantized_m2a/runtime_feature_dry_run_report.json`。
- Python 验证结果：10-I Runtime feature map dry-run skeleton 验证通过。
- Python 输出确认：`step_count=14`。
- Python 输出确认：`buffer_count=8`。
- Python 输出确认：`allocated_activation_bytes=33896`。
- Python 输出确认：`estimated_accumulator_scratch_bytes=98600`。
- Python 验证报告：`/home/lar/workspace/zorp/quantized_m2a/runtime_feature_dry_run_validation.json`。
- 结论：Runtime feature map buffer dry-run、读写关系、真实权重引用和内存估算均已形成可验证契约。
- 边界：这仍不执行真实 Conv/Pool/Gemm 数值计算，不代表完整模型推理、精度结论或性能结论。
- 下一步：进入阶段 10-J，先做 Conv1 full feature map 数值 smoke，并与 Python 参考实现对齐。

### 2026-06-10：阶段 10-J Runtime Conv1 full feature map 数值 smoke 主机侧准备完成

- 运行位置：主机项目目录 `F:\cangku\LiteEdgeINT`。
- 完成内容：`runtime_cpp/src/main.cpp` 新增 `--conv1-feature-smoke-report` 和 `--feature-output-sample-count` 参数。
- 完成内容：`runtime_cpp/include/model_loader.hpp` 新增 `write_conv1_feature_smoke_report` 接口。
- 完成内容：`runtime_cpp/src/model_loader.cpp` 新增完整 Conv1 feature map same-padding NCHW 卷积 smoke。
- 10-J 覆盖范围：只执行 Conv1，输入 shape 为 `[1,3,32,32]`，权重为 `onnx::Conv_30=[16,3,3,3]`，输出 shape 为 `[1,16,32,32]`，输出 dtype 为 int32 accumulator。
- 完成内容：新增 `quant_tool_bridge/compare_conv1_feature_smoke.py`，用于 Python 参考实现对比 C++ Conv1 full feature map 输出。
- 主机验证：已运行 `python -m py_compile quant_tool_bridge\compare_conv1_feature_smoke.py`。
- 主机验证：已运行 `git diff --check -- runtime_cpp/include/model_loader.hpp runtime_cpp/src/main.cpp runtime_cpp/src/model_loader.cpp quant_tool_bridge/compare_conv1_feature_smoke.py`，仅出现 Git 换行提示，无空白错误。
- 主机限制：当前主机 PowerShell 中未找到 `cmake`，因此 C++ 编译验证需要在 Linux 虚拟机完成。
- 预期虚拟机产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_conv1_feature_smoke.json`。
- 预期虚拟机产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_conv1_feature_smoke_compare.json`。
- 下一步：把新版 `runtime_cpp/` 和 `quant_tool_bridge/compare_conv1_feature_smoke.py` 同步到虚拟机，使用全新 build 目录编译并运行 10-J。

### 2026-06-10：阶段 10-J Runtime Conv1 full feature map 数值 smoke 虚拟机验证通过

- 运行位置：Linux 虚拟机。
- 编译结果：`runtime_cpp/build_10j_v1/int8_infer` 构建成功。
- C++ 运行结果：Runtime loader 只读验证通过。
- C++ 输出确认：`tensor_count=4`。
- C++ 输出确认：`weight_size_bytes=136752`。
- C++ loader 报告：`/home/lar/workspace/zorp/quantized_m2a/runtime_loader_report_10j.json`。
- C++ Conv1 feature smoke 报告：`/home/lar/workspace/zorp/quantized_m2a/runtime_conv1_feature_smoke.json`。
- Python 对比结果：10-J Conv1 full feature map smoke 一致性检查通过。
- Python 输出确认：`output_count=16384`。
- Python 输出确认：`sample_count=12`。
- Python 输出确认：`output_checksum=-1194969960`。
- Python 对比报告：`/home/lar/workspace/zorp/quantized_m2a/runtime_conv1_feature_smoke_compare.json`。
- 结论：C++ Runtime 已能使用真实 `onnx::Conv_30` INT8 权重和合成输入计算完整 Conv1 feature map，且输出与 Python 参考实现一致。
- 边界：这仍只覆盖 Conv1，不包含 BN/ReLU/Pool/后续层，不代表完整模型推理、精度结论或性能结论。
- 下一步：进入阶段 10-K，先定义 Conv1 int32 accumulator 到后续 int8 activation 的后处理边界，再做 ReLU/requant/Pool1 小链路 smoke。

### 2026-06-10：阶段编号口径澄清

- 运行位置：主机项目目录 `F:\cangku\LiteEdgeINT`。
- 背景：用户指出此前路线只规划了“10-H 缺口补齐、11 GDB、12 gem5、13 优化闭环”，但当前文档出现了 `10-K`，容易误解为项目主阶段膨胀。
- 澄清：项目主阶段仍是 `10 -> 11 -> 12 -> 13`。
- 澄清：`10-A` 到 `10-K` 是主阶段 10 内部的细分验收点，不是新增项目主阶段。
- 澄清：这些内部检查点对应此前说的“完整 TinyCNN INT8 路径前的缺口补齐”，用于分拆验证 loader、权重切片、kernel、执行计划、shape/layout、feature map、Conv1 数值和后处理边界。
- 文档更新：`PLAN.md` 新增“阶段编号说明”。
- 文档更新：`AGENTS.md` 的当前阶段新增编号规则说明。
- 后续沟通规则：默认按主阶段 10/11/12/13 表达；需要定位具体 Runtime 产物时，才使用 `10-A` 到 `10-K`。

### 2026-06-10：最终工具目标确认与 10-K 主机侧准备完成

- 运行位置：主机项目目录 `F:\cangku\LiteEdgeINT`。
- 用户重新确认最终目标：先跑通最简单完整链路，后续让项目具备现实模型处理功能，包括量化、剪枝、蒸馏等，最终形成可打包工具。
- 工具化目标：输入模型和必要配置/校准数据，输出压缩模型、INT8 权重/参数、Runtime 可消费产物、benchmark 结果和中文报告。
- 文档更新：`AGENTS.md` 已写入最终目标护栏，要求后续不要偏成纯 smoke 或一次性 benchmark。
- 文档更新：`PLAN.md` 已新增“最终目标护栏”。
- 完成内容：`runtime_cpp/src/main.cpp` 新增 `--conv1-postprocess-smoke-report` 参数。
- 完成内容：`runtime_cpp/include/model_loader.hpp` 新增 `write_conv1_postprocess_smoke_report` 接口。
- 完成内容：`runtime_cpp/src/model_loader.cpp` 新增 Conv1 后处理 smoke：Conv1 int32 accumulator -> ReLU -> 临时 requantize -> Pool1。
- 临时 requant 规则：`temporary_relu_divide_clamp`，divisor 为 512，zero point 为 0，clamp 范围为 `[0,127]`。
- 关键边界：该 requant 规则只用于阶段 10 内部工程 smoke；真实部署仍需要 quant-tool 后续提供 activation calibration 和 scale。
- 完成内容：新增 `quant_tool_bridge/compare_conv1_postprocess_smoke.py`，用于 Python 参考实现对比 C++ 10-K 输出。
- 主机验证：已运行 `python -m py_compile quant_tool_bridge\compare_conv1_postprocess_smoke.py`。
- 主机验证：已运行 `git diff --check -- runtime_cpp/include/model_loader.hpp runtime_cpp/src/main.cpp runtime_cpp/src/model_loader.cpp quant_tool_bridge/compare_conv1_postprocess_smoke.py`，仅出现 Git 换行提示，无空白错误。
- 预期虚拟机产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_conv1_postprocess_smoke.json`。
- 预期虚拟机产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_conv1_postprocess_smoke_compare.json`。
- 下一步：把新版 `runtime_cpp/` 和 `quant_tool_bridge/compare_conv1_postprocess_smoke.py` 同步到虚拟机，使用全新 build 目录编译并运行 10-K。

### 2026-06-10：阶段 10-K Conv1 后处理与 Pool1 小链路 smoke 虚拟机验证通过

- 运行位置：Linux 虚拟机。
- 编译结果：`runtime_cpp/build_10k_v1/int8_infer` 构建成功。
- C++ 运行结果：Runtime loader 只读验证通过。
- C++ 输出确认：`tensor_count=4`。
- C++ 输出确认：`weight_size_bytes=136752`。
- C++ loader 报告：`/home/lar/workspace/zorp/quantized_m2a/runtime_loader_report_10k.json`。
- C++ Conv1 后处理 smoke 报告：`/home/lar/workspace/zorp/quantized_m2a/runtime_conv1_postprocess_smoke.json`。
- Python 对比结果：10-K Conv1 后处理与 Pool1 smoke 一致性检查通过。
- Python 输出确认：`sample_count=12`。
- Python 输出确认：`conv1_checksum=-1194969960`。
- Python 输出确认：`pool1_checksum=224758500`。
- Python 对比报告：`/home/lar/workspace/zorp/quantized_m2a/runtime_conv1_postprocess_smoke_compare.json`。
- 结论：C++ Runtime 已能把 Conv1 int32 accumulator 经过 ReLU、临时 requant 和 Pool1 形成后续层可消费的 int8 activation，并与 Python 参考实现一致。
- 边界：当前 requantization 仍是阶段 10 内部临时规则，不是 quant-tool 真实 activation calibration 结果；不代表完整模型推理、精度结论或性能结论。
- 下一步：进入阶段 10 内部检查点 10-L，把 Pool1 int8 activation 接入真实 Conv2 权重，做 Conv2 full feature map smoke。

### 2026-06-10：阶段 10-L Pool1 到 Conv2 full feature map 数值 smoke 主机侧准备完成

- 运行位置：主机项目目录 `F:\cangku\LiteEdgeINT`。
- 完成内容：`runtime_cpp/src/main.cpp` 新增 `--conv2-feature-smoke-report` 参数。
- 完成内容：`runtime_cpp/include/model_loader.hpp` 新增 `write_conv2_feature_smoke_report` 接口。
- 完成内容：`runtime_cpp/src/model_loader.cpp` 新增 10-L 报告生成逻辑：复用 Conv1 -> ReLU -> 临时 requant -> Pool1，再用真实 `onnx::Conv_33` 权重执行 Conv2 full feature map。
- 10-L 覆盖范围：输入仍为合成 `[1,3,32,32]`，Pool1 shape 为 `[1,16,16,16]`，Conv2 权重为 `onnx::Conv_33=[32,16,3,3]`，Conv2 输出 shape 为 `[1,32,16,16]`，输出 dtype 为 int32 accumulator。
- 关键边界：10-L 仍沿用 10-K 的临时 requant 规则，不是 quant-tool 真实 activation calibration。
- 完成内容：新增 `quant_tool_bridge/compare_conv2_feature_smoke.py`，用于 Python 参考实现对比 C++ 10-L 输出。
- 主机验证：已运行 `python -m py_compile quant_tool_bridge\compare_conv2_feature_smoke.py`。
- 主机验证：已运行 `git diff --check -- runtime_cpp/include/model_loader.hpp runtime_cpp/src/main.cpp runtime_cpp/src/model_loader.cpp quant_tool_bridge/compare_conv2_feature_smoke.py PLAN.md AGENTS.md`，仅出现 Git 换行提示，无空白错误。
- 预期虚拟机产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_conv2_feature_smoke.json`。
- 预期虚拟机产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_conv2_feature_smoke_compare.json`。
- 下一步：把新版 `runtime_cpp/` 和 `quant_tool_bridge/compare_conv2_feature_smoke.py` 同步到虚拟机，使用全新 build 目录编译并运行 10-L。

### 2026-06-11：阶段 10-L Pool1 到 Conv2 full feature map 数值 smoke 虚拟机验证通过

- 运行位置：Linux 虚拟机。
- 编译结果：`runtime_cpp/build_10l_v1/int8_infer` 构建成功。
- C++ 运行结果：Runtime loader 只读验证通过。
- C++ 输出确认：`tensor_count=4`。
- C++ 输出确认：`weight_size_bytes=136752`。
- C++ loader 报告：`/home/lar/workspace/zorp/quantized_m2a/runtime_loader_report_10l.json`。
- C++ Conv2 feature smoke 报告：`/home/lar/workspace/zorp/quantized_m2a/runtime_conv2_feature_smoke.json`。
- Python 对比结果：10-L Pool1 到 Conv2 full feature map smoke 一致性检查通过。
- Python 输出确认：`sample_count=12`。
- Python 输出确认：`pool1_checksum=224758500`。
- Python 输出确认：`conv2_checksum=134758945908`。
- Python 对比报告：`/home/lar/workspace/zorp/quantized_m2a/runtime_conv2_feature_smoke_compare.json`。
- 结论：C++ Runtime 已能将 Pool1 int8 activation 接入真实 `onnx::Conv_33` 权重并执行 Conv2 full feature map，且与 Python 参考实现一致。
- 边界：当前 Pool1 activation 仍来自临时 requantization，不是 quant-tool 真实 activation calibration 结果；不代表完整模型推理、精度结论或性能结论。
- 下一步：进入阶段 10 内部检查点 10-M，把 Conv2 后处理到 Pool2/Flatten，形成 FC1 可消费的 2048 维 int8 activation。

### 2026-06-11：阶段 10-M Conv2 后处理、Pool2 与 Flatten smoke 主机侧准备完成

- 运行位置：主机项目目录 `F:\cangku\LiteEdgeINT`。
- 完成内容：`runtime_cpp/src/main.cpp` 新增 `--conv2-postprocess-smoke-report` 参数。
- 完成内容：`runtime_cpp/include/model_loader.hpp` 新增 `write_conv2_postprocess_smoke_report` 接口。
- 完成内容：`runtime_cpp/src/model_loader.cpp` 新增 10-M 报告生成逻辑：Conv2 int32 accumulator -> ReLU -> 临时 requant -> Pool2 -> Flatten view。
- 10-M 覆盖范围：Conv2 输出 shape 为 `[1,32,16,16]`，Pool2 输出 shape 为 `[1,32,8,8]`，Flatten 输出 shape 为 `[1,2048]`。
- 关键边界：10-M 仍沿用临时 requant 规则，不是 quant-tool 真实 activation calibration；仍未执行 FC1/FC2。
- 完成内容：新增 `quant_tool_bridge/compare_conv2_postprocess_smoke.py`，用于 Python 参考实现对比 C++ 10-M 输出。
- 预期虚拟机产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_conv2_postprocess_smoke.json`。
- 预期虚拟机产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_conv2_postprocess_smoke_compare.json`。
- 下一步：把新版 `runtime_cpp/` 和 `quant_tool_bridge/compare_conv2_postprocess_smoke.py` 同步到虚拟机，使用全新 build 目录编译并运行 10-M。

### 2026-06-11：阶段 10-M 首次虚拟机对比发现 flatten 报告字段缺失

- 运行位置：Linux 虚拟机发现问题，主机项目目录修复源码。
- 首次虚拟机结果：C++ 编译成功，`runtime_loader_report_10m.json` 和 `runtime_conv2_postprocess_smoke.json` 已生成。
- Python 对比失败信息：`flatten_output 对比失败: ['min_match', 'max_match']`。
- 原因：C++ 10-M 报告中的 `flatten_output` 只写了 `count`、`first_values`、`checksum` 和 `view_alias_of`，没有写 `min`、`max`；Python 对比脚本按普通 tensor 摘要检查 `min/max`。
- 判断：这不是数值链路错误，而是报告字段契约缺失。Flatten 是 `pool2_output` 的 view，`min/max/checksum` 应与 `pool2_output` 一致。
- 修复：`runtime_cpp/src/model_loader.cpp` 的 `flatten_output` 已补写 `min` 和 `max`。
- 主机验证：已运行 `python -m py_compile quant_tool_bridge\compare_conv2_postprocess_smoke.py`。
- 主机验证：已运行 `git diff --check -- runtime_cpp/src/model_loader.cpp quant_tool_bridge/compare_conv2_postprocess_smoke.py PLAN.md AGENTS.md`，仅出现 Git 换行提示，无空白错误。
- 下一步：同步修复后的 `runtime_cpp/src/model_loader.cpp` 到虚拟机，重新编译并重跑 10-M。

### 2026-06-11：阶段 10-M Conv2 后处理、Pool2 与 Flatten smoke 虚拟机验证通过

- 运行位置：Linux 虚拟机。
- 编译结果：`runtime_cpp/build_10m_v2/int8_infer` 构建成功。
- C++ 运行结果：Runtime loader 只读验证通过。
- C++ 输出确认：`tensor_count=4`。
- C++ 输出确认：`weight_size_bytes=136752`。
- C++ loader 报告：`/home/lar/workspace/zorp/quantized_m2a/runtime_loader_report_10m_v2.json`。
- C++ Conv2 后处理 smoke 报告：`/home/lar/workspace/zorp/quantized_m2a/runtime_conv2_postprocess_smoke.json`。
- Python 对比结果：10-M Conv2 后处理、Pool2 与 Flatten smoke 一致性检查通过。
- Python 输出确认：`sample_count=12`。
- Python 输出确认：`conv2_checksum=134758945908`。
- Python 输出确认：`pool2_checksum=85371320`。
- Python 输出确认：`flatten_checksum=85371320`。
- Python 对比报告：`/home/lar/workspace/zorp/quantized_m2a/runtime_conv2_postprocess_smoke_compare.json`。
- 结论：C++ Runtime 已能将 Conv2 int32 accumulator 经过 ReLU、临时 requant、Pool2 和 Flatten view 形成 FC1 可消费的 2048 维 int8 activation，并与 Python 参考实现一致。
- 边界：当前 activation 仍来自临时 requantization，不是 quant-tool 真实 activation calibration 结果；不代表完整模型推理、精度结论或性能结论。
- 下一步：进入阶段 10 内部检查点 10-N，把 Flatten int8 activation 接入真实 FC1 权重，做 FC1/GEMM smoke。

### 2026-06-11：阶段 10-N Flatten 到 FC1/GEMM smoke 主机侧准备完成

- 运行位置：主机项目目录 `F:\cangku\LiteEdgeINT`。
- 完成内容：`runtime_cpp/src/main.cpp` 新增 `--fc1-feature-smoke-report` 参数。
- 完成内容：`runtime_cpp/include/model_loader.hpp` 新增 `write_fc1_feature_smoke_report` 接口。
- 完成内容：`runtime_cpp/src/model_loader.cpp` 新增 10-N 报告生成逻辑：复用 Conv/Pool/Flatten 链路，再用真实 `classifier.1.weight` 执行 FC1/GEMM。
- 10-N 覆盖范围：Flatten 输入 shape 为 `[1,2048]`，FC1 权重为 `classifier.1.weight=[64,2048]`，FC1 输出 shape 为 `[1,64]`，输出 dtype 为 int32 accumulator。
- 关键边界：10-N 仍沿用临时 requant 规则，且 FC1 不包含 bias；仍未执行 FC1 后 ReLU/requant 和 FC2。
- 完成内容：新增 `quant_tool_bridge/compare_fc1_feature_smoke.py`，用于 Python 参考实现对比 C++ 10-N 输出。
- 预期虚拟机产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_fc1_feature_smoke.json`。
- 预期虚拟机产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_fc1_feature_smoke_compare.json`。
- 下一步：把新版 `runtime_cpp/` 和 `quant_tool_bridge/compare_fc1_feature_smoke.py` 同步到虚拟机，使用全新 build 目录编译并运行 10-N。

### 2026-06-11：阶段 10-N Flatten 到 FC1/GEMM smoke 虚拟机验证通过

- 运行位置：Linux 虚拟机。
- 编译结果：`int8_infer` 构建成功。
- C++ 运行结果：Runtime loader 只读验证通过。
- C++ 输出确认：`tensor_count=4`。
- C++ 输出确认：`weight_size_bytes=136752`。
- C++ FC1/GEMM smoke 报告：`/home/lar/workspace/zorp/quantized_m2a/runtime_fc1_feature_smoke.json`。
- Python 对比结果：10-N Flatten 到 FC1/GEMM smoke 一致性检查通过。
- Python 输出确认：`sample_count=12`。
- Python 输出确认：`flatten_checksum=85371320`。
- Python 输出确认：`fc1_checksum=-865567656`。
- Python 对比报告：`/home/lar/workspace/zorp/quantized_m2a/runtime_fc1_feature_smoke_compare.json`。
- 结论：C++ Runtime 已能把 Flatten 2048 维 int8 activation 接入真实 `classifier.1.weight` 并执行 FC1/GEMM，且输出与 Python 参考实现一致。
- 边界：当前 activation 仍来自临时 requantization，不是 quant-tool 真实 activation calibration 结果；FC1 不含 bias，不代表完整模型推理、精度结论或性能结论。
- 下一步：进入阶段 10 内部检查点 10-O，把 FC1 输出经临时 ReLU/requant 接入真实 FC2 权重，生成 logits smoke。

### 2026-06-11：阶段 10-O FC1 后处理到 FC2/logits smoke 主机侧准备完成

- 运行位置：主机项目目录 `F:\cangku\LiteEdgeINT`。
- 完成内容：`runtime_cpp/src/main.cpp` 新增 `--fc2-logits-smoke-report` 参数。
- 完成内容：`runtime_cpp/include/model_loader.hpp` 新增 `write_fc2_logits_smoke_report` 接口。
- 完成内容：`runtime_cpp/src/model_loader.cpp` 新增 10-O 报告生成逻辑：复用 Conv1、Pool1、Conv2、Pool2、Flatten、FC1 链路，再对 FC1 输出执行 ReLU 和临时 requant，最后用真实 `classifier.3.weight` 执行 FC2/GEMM 生成 logits。
- 10-O 覆盖范围：FC1 输出 shape 为 `[1,64]`，FC1 临时 requant 输出 shape 为 `[1,64]`，FC2 权重为 `classifier.3.weight=[10,64]`，logits 输出 shape 为 `[1,10]`。
- 关键边界：10-O 仍沿用临时 requant 规则，且 FC1/FC2 不包含 bias；它只验证工程数值链路到 logits，不代表真实量化精度或完整模型推理。
- 完成内容：新增 `quant_tool_bridge/compare_fc2_logits_smoke.py`，用于 Python 参考实现对比 C++ 10-O 输出。
- 预期虚拟机产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_fc2_logits_smoke.json`。
- 预期虚拟机产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_fc2_logits_smoke_compare.json`。
- 下一步：把新版 `runtime_cpp/` 和 `quant_tool_bridge/compare_fc2_logits_smoke.py` 同步到虚拟机，使用全新 build 目录编译并运行 10-O。

### 2026-06-11：阶段 10-O FC1 后处理到 FC2/logits smoke 虚拟机验证通过

- 运行位置：Linux 虚拟机。
- 编译结果：`runtime_cpp/build_10o_v2/int8_infer` 构建成功；此前 `build_10o_v1` 复用了旧二进制，出现过 `Unknown argument: --fc2-logits-smoke-report`，已通过全新 build 目录解决。
- C++ 运行结果：Runtime loader 只读验证通过。
- C++ 输出确认：`tensor_count=4`。
- C++ 输出确认：`weight_size_bytes=136752`。
- C++ loader 报告：`/home/lar/workspace/zorp/quantized_m2a/runtime_loader_report_10o.json`。
- C++ FC2/logits smoke 报告：`/home/lar/workspace/zorp/quantized_m2a/runtime_fc2_logits_smoke.json`。
- Python 对比结果：10-O FC1 后处理到 FC2/logits smoke 一致性检查通过。
- Python 输出确认：`fc1_sample_count=12`。
- Python 输出确认：`logits_sample_count=10`。
- Python 输出确认：`fc1_checksum=-865567656`。
- Python 输出确认：`fc1_requant_checksum=49060`。
- Python 输出确认：`logits_checksum=253619`。
- Python 对比报告：`/home/lar/workspace/zorp/quantized_m2a/runtime_fc2_logits_smoke_compare.json`。
- 结论：C++ Runtime 已能把 FC1 输出经临时 ReLU/requant 接入真实 `classifier.3.weight` 并生成 10 维 logits，且输出与 Python 参考实现一致。
- 边界：当前 activation 仍来自临时 requantization，不是 quant-tool 真实 activation calibration 结果；FC1/FC2 不含 bias，不代表完整模型推理、精度结论或性能结论。
- 下一步：阶段 10 收口，生成 TinyCNN INT8 Runtime 最小链路 smoke 总结，明确已完成产物、可证明结论和进入真实工具链前必须补齐的缺口。

### 2026-06-11：阶段 10 收口报告已生成

- 运行位置：主机项目目录 `F:\cangku\LiteEdgeINT`。
- 完成内容：新增阶段 10 收口报告 `docs/stage10_runtime_smoke_report.md`。
- 完成内容：在 `results/runtime_cpp/stage10_runtime_smoke_report.md` 保留同内容实验结果副本；注意 `results/**` 当前被 `.gitignore` 忽略，长期接手优先看 `docs/` 版本。
- 报告结论：TinyCNN INT8 Runtime 最小链路已经从 quant-tool M2-A 权重产物跑到 FC2/logits，并且关键 C++ 输出均已与 Python 参考实现对齐。
- 报告明确边界：当前仍不能称为真实完整 INT8 推理或精度结论，因为仍缺 activation calibration、bias、真实 requant scale、FP32/ONNX 输出对齐和真实数据集精度验证。
- 文档更新：`AGENTS.md` 已记录阶段 10 收口报告路径和下一步阶段 11 GDB 调试重点。
- 文档更新：`PLAN.md` 当前阶段已从“阶段 10 收口准备中”推进为“阶段 10 已收口，下一步进入阶段 11 GDB 调试”。
- 下一步：在 Linux 虚拟机使用 debug build 进入阶段 11，优先检查 Runtime loader、权重切片、Conv/Gemm kernel、FC2 logits 输出的内存访问、shape、offset 和 accumulator 范围。

### 2026-06-12：阶段 11 GDB 调试主机侧准备完成

- 运行位置：主机项目目录 `F:\cangku\LiteEdgeINT`。
- 协作规则确认：所有虚拟机命令只由 Codex 提供，用户在 Linux 虚拟机运行后反馈结果；Codex 不假设虚拟机命令已经执行成功。
- 完成内容：新增 `docs/stage11_gdb_debug_guide.md`，记录 Debug build、GDB batch 命令、Python 对比命令、通过标准和最小反馈模板。
- 完成内容：新增 `scripts/run_stage11_gdb_on_vm.sh`，作为可选的一键 VM 脚本，用于编译 Debug build、运行 GDB batch、生成 GDB log 并重新执行 10-O Python 对比。
- 完成内容：更新 `scripts/run_gdb_on_vm.sh`，使其转发到阶段 11 脚本，避免继续使用旧的裸 GDB 命令。
- 阶段 11 目标：调试 Runtime loader、validation、权重切片、Conv/Gemm kernel、FC2 logits 输出，确认 Debug/GDB 下无异常 backtrace，且 checksum 保持 `fc1=-865567656`、`fc1_requant=49060`、`logits=253619`。
- 预期虚拟机产物：`/home/lar/workspace/zorp/quantized_m2a/stage11_gdb_runtime_10o.log`。
- 预期虚拟机产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_fc2_logits_smoke_gdb_compare.json`。
- 当前状态：等待用户在虚拟机运行阶段 11 命令并反馈结果。

### 2026-06-12：阶段 11 GDB 调试虚拟机验证通过

- 运行位置：Linux 虚拟机。
- GDB 断点确认：`load_quant_artifacts` 命中，参数为 `/home/lar/workspace/zorp/quantized_m2a/quant_params.json` 和 `/home/lar/workspace/zorp/quantized_m2a/int8_weight.bin`。
- GDB 断点确认：`validate_quant_artifacts` 命中，`expected_tensor_count=4`，`expected_weight_size=136752`。
- GDB 断点确认：`write_fc2_logits_smoke_report` 命中，输出路径为 `/home/lar/workspace/zorp/quantized_m2a/runtime_fc2_logits_smoke_gdb.json`，`output_sample_count=12`。
- 运行结果：`[Inferior 1 (process 67061) exited normally]`。
- Python 对比结果：10-O FC1 后处理到 FC2/logits smoke 一致性检查通过。
- Python 输出确认：`fc1_sample_count=12`。
- Python 输出确认：`logits_sample_count=10`。
- Python 输出确认：`fc1_checksum=-865567656`。
- Python 输出确认：`fc1_requant_checksum=49060`。
- Python 输出确认：`logits_checksum=253619`。
- GDB log：`/home/lar/workspace/zorp/quantized_m2a/stage11_gdb_runtime_10o.log`。
- Python 对比报告：`/home/lar/workspace/zorp/quantized_m2a/runtime_fc2_logits_smoke_gdb_compare.json`。
- 文档更新：新增 `docs/stage11_gdb_debug_report.md`。
- 结论：阶段 11 通过；Debug/GDB 下阶段 10-O Runtime 链路能正常跑到 FC2 logits 且数值对比保持一致。
- 下一步：进入阶段 12 gem5 CPU/cache/memory/pipeline 分析。

### 2026-06-12：阶段 12 gem5 分析主机侧准备完成

- 运行位置：主机项目目录 `F:\cangku\LiteEdgeINT`。
- 完成内容：新增 `docs/stage12_gem5_analysis_guide.md`，记录 gem5 探测命令、固定 10-O workload、预期输出和最小反馈模板。
- 完成内容：新增 `scripts/run_stage12_gem5_probe_on_vm.sh`，用于在 Linux 虚拟机探测 gem5、编译 Release workload、原生运行 10-O 对比、再用 gem5 运行同一 workload 并解析 `stats.txt`。
- 完成内容：更新 `gem5_bridge/run_gem5_cpu.sh`，不再硬编码 ARM；改为优先探测 `build/X86/gem5.opt`、`build/ARM/gem5.opt`、`build/RISCV/gem5.opt`、`build/NULL/gem5.opt`，并支持向 workload 传入参数。
- 阶段 12 边界：只分析当前 10-O smoke workload 的 CPU/cache/memory/pipeline 行为，不作为最终真实 INT8 性能结论。
- 当前状态：等待用户在虚拟机运行阶段 12 命令并反馈 gem5 路径、可用 `gem5.opt`、`stats.txt` 和 summary。

### 2026-06-12：阶段 12 gem5 基础运行通过，cache 指标待补

- 运行位置：Linux 虚拟机。
- gem5 路径：`/home/lar/gem/gem5`。
- gem5 X86 二进制：`/home/lar/gem/gem5/build/X86/gem5.opt`。
- 原生 Runtime 10-O workload 已通过，checksum 保持 `fc1=-865567656`、`fc1_requant=49060`、`logits=253619`。
- gem5 已运行固定 10-O workload，并生成 `results/gem5/stage12_runtime_10o/stats.txt`。
- summary 已生成：`results/gem5/stage12_runtime_10o_summary.json`。
- summary 指标：`sim_ticks=61169782000.0`。
- summary 指标：`sim_insts=55830037.0`。
- summary 指标：`cpu_cycles=122339962.0`。
- summary 指标：`cpi=2.191292869822028`。
- 当前问题：summary 没有 `icache_misses`、`dcache_misses`，原因很可能是 gem5 `se.py` 第一次运行未启用 `--caches`。
- 文档更新：新增 `docs/stage12_gem5_analysis_report.md`，记录基础运行结果和 cache 指标缺口。
- 脚本更新：`gem5_bridge/run_gem5_cpu.sh` 新增 `GEM5_SE_ARGS` 支持；`scripts/run_stage12_gem5_probe_on_vm.sh` 默认使用 `--caches` 并输出到 `results/gem5/stage12_runtime_10o_caches/`；`gem5_bridge/parse_stats.py` 增加 cache access/miss 和 miss rate 解析。
- 下一步：用户同步更新后的 3 个脚本到虚拟机，重跑阶段 12 cache 版，生成 ICache/DCache 指标。

### 2026-06-13：阶段 12 gem5 cache 版运行通过

- 运行位置：Linux 虚拟机。
- 输入 workload：阶段 10-O/11 固定 C++ Runtime workload。
- gem5 输出：`results/gem5/stage12_runtime_10o_caches/stats.txt`。
- summary 输出：`results/gem5/stage12_runtime_10o_caches_summary.json`。
- summary 指标：`sim_ticks=61169782000.0`。
- summary 指标：`sim_insts=55830037.0`。
- summary 指标：`cpu_cycles=122339962.0`。
- summary 指标：`cpi=2.191292869822028`。
- summary 指标：`dcache_demand_misses=76566.0`。
- summary 指标：`dcache_misses=80415.0`。
- summary 指标：`dcache_demand_accesses=21758886.0`。
- summary 指标：`dcache_accesses=21762978.0`。
- summary 指标：`icache_demand_misses=140259.0`。
- summary 指标：`icache_misses=140259.0`。
- summary 指标：`icache_demand_accesses=73642443.0`。
- summary 指标：`icache_accesses=73642443.0`。
- summary 指标：`icache_miss_rate=0.0019045946099316667`。
- summary 指标：`dcache_miss_rate=0.0036950365892020843`。
- 结论：阶段 12 gem5 基础 CPU/cache 分析已通过。当前 ICache/DCache miss rate 都较低，本阶段不把性能瓶颈直接归因于 cache miss。
- 边界：当前 workload 仍是 10-O smoke，不是真实完整 INT8 推理，不代表最终部署性能结论。
- 文档更新：`docs/stage12_gem5_analysis_report.md` 已更新为 cache 版通过。
- 下一步：进入阶段 13，补齐真实 INT8 推理能力，包括 activation calibration、bias、真实 requant scale、FP32/ONNX 输出对齐和真实输入精度验证。

### 2026-06-10：阶段 10-H Runtime 形状/布局与 feature map skeleton 虚拟机验证通过

- 运行位置：Linux 虚拟机。
- 编译结果：`runtime_cpp/build_10h_v1/int8_infer` 构建成功。
- C++ 运行结果：Runtime loader 只读验证通过。
- C++ 输出确认：`tensor_count=4`。
- C++ 输出确认：`weight_size_bytes=136752`。
- C++ loader 报告：`/home/lar/workspace/zorp/quantized_m2a/runtime_loader_report_10h.json`。
- C++ shape/layout 报告：`/home/lar/workspace/zorp/quantized_m2a/runtime_shape_layout_report.json`。
- Python 验证结果：10-H Runtime shape/layout skeleton 验证通过。
- Python 输出确认：`step_count=14`。
- Python 输出确认：`weighted_step_count=4`。
- Python 输出确认：`flatten_elements=2048`。
- Python 验证报告：`/home/lar/workspace/zorp/quantized_m2a/runtime_shape_layout_validation.json`。
- 结论：Runtime 已能输出 TinyCNN 层间 shape/layout skeleton，并确认 NCHW/NC layout、flatten=2048、4 个真实 INT8 权重 shape 与 TinyCNN 结构一致。
- 边界：这仍不代表完整 feature map 推理，只说明 shape/layout 契约已形成可验证报告。
- 发现问题：编译时出现 `ShapeLayoutStep::note` 缺初始化 warning。
- 修复：主机侧已补齐 `classifier.0 flatten` 的 `runtime_status` 字段，避免中文 note 被误放到 runtime_status 位置。
- 下一步：同步 warning 修复后的 `runtime_cpp/src/model_loader.cpp` 到虚拟机，重跑 10-H 确认编译 warning 消失；然后进入 10-I。

### 2026-06-10：阶段 10-H warning-clean 重跑通过

- 运行位置：Linux 虚拟机。
- 编译结果：`runtime_cpp/build_10h_clean/int8_infer` 构建成功。
- 结果确认：未再出现 `ShapeLayoutStep::note` 缺初始化 warning。
- C++ 运行结果：Runtime loader 只读验证通过。
- C++ 输出确认：`tensor_count=4`。
- C++ 输出确认：`weight_size_bytes=136752`。
- C++ loader 报告：`/home/lar/workspace/zorp/quantized_m2a/runtime_loader_report_10h_clean.json`。
- C++ shape/layout 报告：`/home/lar/workspace/zorp/quantized_m2a/runtime_shape_layout_report_clean.json`。
- 结论：10-H shape/layout skeleton 已通过功能验证，且 warning-clean 已确认。
- 下一步：进入阶段 10-I，建立 Runtime feature map dry-run skeleton。

### 2026-06-10：阶段 10-I Runtime feature map dry-run skeleton 主机侧准备完成

- 运行位置：主机项目目录 `F:\cangku\LiteEdgeINT`。
- 完成内容：`runtime_cpp/src/main.cpp` 新增 `--feature-dry-run-report` 参数。
- 完成内容：`runtime_cpp/include/model_loader.hpp` 新增 `write_feature_dry_run_report` 接口。
- 完成内容：`runtime_cpp/src/model_loader.cpp` 新增 10-I feature map dry-run 报告生成逻辑。
- dry-run 内容：batch=1 的 feature map buffer、layout、dtype、分配字节数和 14 个 step 的读写关系。
- buffer 契约：`input_i8`、`conv1_i8`、`pool1_i8`、`conv2_i8`、`pool2_i8`、`flatten_i8`、`fc1_i8`、`logits_i32`。
- 内存估算：记录 allocated activation bytes、int32 accumulator scratch bytes 和 conservative total bytes。
- 完成内容：新增 `quant_tool_bridge/validate_feature_dry_run.py`，用于验证 C++ dry-run 报告与 TinyCNN buffer/step/权重引用契约一致。
- 主机验证：已运行 `python -m py_compile quant_tool_bridge\validate_feature_dry_run.py`。
- 主机验证：已运行 `git diff --check -- runtime_cpp/include/model_loader.hpp runtime_cpp/src/main.cpp runtime_cpp/src/model_loader.cpp quant_tool_bridge/validate_feature_dry_run.py`，仅出现 Git 换行提示，无空白错误。
- 主机限制：当前主机 PowerShell 中未找到 `cmake`，因此 C++ 编译验证需要在 Linux 虚拟机完成。
- 预期虚拟机产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_feature_dry_run_report.json`。
- 预期虚拟机产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_feature_dry_run_validation.json`。
- 下一步：把新版 `runtime_cpp/` 和 `quant_tool_bridge/validate_feature_dry_run.py` 同步到虚拟机，使用全新 build 目录编译并运行 10-I。

### 2026-06-10：阶段 10-H Runtime 形状/布局与 feature map skeleton 主机侧准备完成

- 运行位置：主机项目目录 `F:\cangku\LiteEdgeINT`。
- 完成内容：`runtime_cpp/src/main.cpp` 新增 `--shape-layout-report` 参数。
- 完成内容：`runtime_cpp/include/model_loader.hpp` 新增 `write_shape_layout_report` 接口。
- 完成内容：`runtime_cpp/src/model_loader.cpp` 新增 10-H shape/layout skeleton 报告生成逻辑。
- shape/layout 内容：TinyCNN 14 个逻辑步骤的 `input_shape`、`output_shape`、`input_layout`、`output_layout`。
- layout 契约：卷积和池化阶段为 `NCHW`，Flatten 后分类器阶段为 `NC`。
- flatten 契约：`32 * 8 * 8 = 2048`。
- 权重 shape 契约：`onnx::Conv_30=[16,3,3,3]`、`onnx::Conv_33=[32,16,3,3]`、`classifier.1.weight=[64,2048]`、`classifier.3.weight=[10,64]`。
- 完成内容：新增 `quant_tool_bridge/validate_shape_layout.py`，用于验证 C++ shape/layout 报告与 TinyCNN 结构和 `quant_params.json` 权重 shape 一致。
- 主机验证：已运行 `python -m py_compile quant_tool_bridge\validate_shape_layout.py`。
- 主机验证：已运行 `git diff --check -- runtime_cpp/include/model_loader.hpp runtime_cpp/src/main.cpp runtime_cpp/src/model_loader.cpp quant_tool_bridge/validate_shape_layout.py`，仅出现 Git 换行提示，无空白错误。
- 主机限制：当前主机 PowerShell 中未找到 `cmake`，因此 C++ 编译验证需要在 Linux 虚拟机完成。
- 预期虚拟机产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_shape_layout_report.json`。
- 预期虚拟机产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_shape_layout_validation.json`。
- 下一步：把新版 `runtime_cpp/` 和 `quant_tool_bridge/validate_shape_layout.py` 同步到虚拟机，使用全新 build 目录编译并运行 10-H。

### 2026-06-10：阶段 10-G Runtime 执行计划 skeleton 虚拟机验证通过

- 运行位置：Linux 虚拟机。
- 编译结果：`runtime_cpp/build_10g_v1/int8_infer` 构建成功。
- C++ 运行结果：Runtime loader 只读验证通过。
- C++ 输出确认：`tensor_count=4`。
- C++ 输出确认：`weight_size_bytes=136752`。
- C++ loader 报告：`/home/lar/workspace/zorp/quantized_m2a/runtime_loader_report_10g.json`。
- C++ 执行计划报告：`/home/lar/workspace/zorp/quantized_m2a/runtime_execution_plan.json`。
- Python 验证结果：10-G Runtime 执行计划 skeleton 验证通过。
- Python 输出确认：`execution_step_count=14`。
- Python 输出确认：`weighted_step_count=4`。
- Python 验证报告：`/home/lar/workspace/zorp/quantized_m2a/runtime_execution_plan_validation.json`。
- 结论：Runtime 已能输出 TinyCNN 执行计划 skeleton，并确认 4 个真实 INT8 权重层与 `quant_params.json` 一致。
- 边界：这仍不代表完整模型推理，只说明层顺序、权重映射和当前阻塞项已经形成可验证契约。
- 下一步：进入阶段 10-H，建立 Runtime 形状/布局与 feature map skeleton，先处理层间张量 shape/layout、真实/占位执行边界，再考虑完整推理。

### 2026-06-10：阶段 10-G Runtime 执行计划 skeleton 主机侧准备完成

- 运行位置：主机项目目录 `F:\cangku\LiteEdgeINT`。
- 完成内容：`runtime_cpp/src/main.cpp` 新增 `--execution-plan-report` 参数。
- 完成内容：`runtime_cpp/include/model_loader.hpp` 新增 `write_execution_plan_report` 接口。
- 完成内容：`runtime_cpp/src/model_loader.cpp` 新增 10-G 执行计划报告生成逻辑。
- 执行计划内容：TinyCNN 输入、Conv、BN、ReLU、MaxPool、Flatten、Gemm、logits 的逻辑步骤。
- 权重映射：`onnx::Conv_30`、`onnx::Conv_33`、`classifier.1.weight`、`classifier.3.weight`。
- 边界说明：10-G 只建立执行计划 skeleton，不执行完整模型推理，不做性能结论，不跑 gem5。
- 完成内容：新增 `quant_tool_bridge/validate_runtime_plan.py`，用于验证 C++ 执行计划报告与 `quant_params.json` 的权重映射一致。
- 主机验证：已运行 `python -m py_compile quant_tool_bridge\validate_runtime_plan.py`。
- 主机验证：已运行 `git diff --check -- runtime_cpp/include/model_loader.hpp runtime_cpp/src/main.cpp runtime_cpp/src/model_loader.cpp quant_tool_bridge/validate_runtime_plan.py`，仅出现 Git 换行提示，无空白错误。
- 主机限制：当前主机 PowerShell 中未找到 `cmake`，因此 C++ 编译验证需要在 Linux 虚拟机完成。
- 预期虚拟机产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_execution_plan.json`。
- 预期虚拟机产物：`/home/lar/workspace/zorp/quantized_m2a/runtime_execution_plan_validation.json`。
- 下一步：把新版 `runtime_cpp/` 和 `quant_tool_bridge/validate_runtime_plan.py` 同步到虚拟机，使用全新 build 目录编译并运行 10-G。

### 2026-06-10：阶段 10-EF Python 参考对比通过

- 运行位置：Linux 虚拟机。
- 已检查报告：`/home/lar/workspace/zorp/quantized_m2a/runtime_kernel_smoke_compare.json`。
- 报告字段：`status=success`。
- 报告字段：`stage=10-EF-kernel-smoke-python-cpp-consistency`。
- 报告字段：`operation_count=4`。
- 报告字段：`combined_output_checksum=-17251304`。
- 检查结果：`operation_set_match=true`、`operation_metadata_match=true`、`operation_outputs_match=true`、`combined_output_checksum_match=true`。
- 结论：C++ Runtime 10-EF kernel smoke 输出与 Python 参考计算完全一致。
- 边界：这仍不代表完整模型推理，只说明真实 int8 权重切片可以被 C++ 单算子/小子图 smoke 正确消费。
- 下一步：进入阶段 10-G，建立 Runtime 执行计划 skeleton，包括层定义、权重映射、执行顺序和 mock/真实执行边界。

### 2026-06-10：开始阶段 10-EF 单算子 + 单层小子图 kernel smoke

- 运行位置：主机项目目录 `F:\cangku\LiteEdgeINT`；本次修改 C++ Runtime 和 Python 对比脚本，等待虚拟机编译运行。
- 背景：阶段 10-D 已确认 Python 与 C++ 对 int8 权重切片内容解释一致。
- 完成内容：扩展 `runtime_cpp/src/model_loader.cpp`，新增 10-EF kernel smoke 逻辑。
- 完成内容：扩展 `runtime_cpp/src/main.cpp`，新增 `--kernel-smoke-report` 与 `--kernel-output-sample-count` 参数。
- 10-EF C++ 覆盖操作：
  - `conv1_single_point_all_output_channels` 使用 `onnx::Conv_30`。
  - `conv2_single_point_all_output_channels` 使用 `onnx::Conv_33`。
  - `fc1_single_batch_all_rows` 使用 `classifier.1.weight`。
  - `fc2_single_batch_all_rows` 使用 `classifier.3.weight`。
- 合成输入规则：`value=((index*17 + salt*31) % 127) - 63`。
- 完成内容：新增 `quant_tool_bridge/compare_kernel_smoke.py`，用于 Python 参考计算并对比 C++ `runtime_kernel_smoke.json`。
- 主机验证：已运行 `python -m py_compile quant_tool_bridge\compare_kernel_smoke.py`。
- 输出目标：`/home/lar/workspace/zorp/quantized_m2a/runtime_kernel_smoke.json` 与 `/home/lar/workspace/zorp/quantized_m2a/runtime_kernel_smoke_compare.json`。
- 下一步：把更新后的 `runtime_cpp/` 和 `compare_kernel_smoke.py` 同步到虚拟机，编译 `build_10ef`，运行 10-EF C++ smoke 与 Python 对比。
- 注意：10-EF 仍不做完整模型推理、不做性能结论、不跑 gem5。

### 2026-06-10：阶段 10-EF 首次运行发现虚拟机 runtime_cpp 未同步新版

- 运行位置：Linux 虚拟机。
- 已执行 10-EF C++ smoke 命令，但 `int8_infer` 返回：`Runtime loader 失败: Unknown argument: --kernel-smoke-report`。
- 判断：当前虚拟机中的 `runtime_cpp` 源码或 `build_10ef/int8_infer` 二进制未包含主机新增的 10-EF 参数。
- 预期新版 `runtime_cpp/src/main.cpp` 应包含 `--kernel-smoke-report` 和 `--kernel-output-sample-count`。
- 下一步：在虚拟机检查 `grep -R "kernel-smoke" runtime_cpp/src runtime_cpp/include`；如果没有输出，先重新同步主机新版 `runtime_cpp/`；如果有输出，则使用新的 build 目录重新编译，例如 `runtime_cpp/build_10ef_clean`。
- 后续检查确认：虚拟机源码已经包含 `--kernel-smoke-report` 和 `--kernel-output-sample-count`，但 `build_10ef/int8_infer --help` 仍是旧参数，说明当前问题是旧 build 目录/旧二进制未重新编译。下一步改用全新 build 目录重新 configure + build。

### 2026-06-10：阶段 10-EF C++ kernel smoke 运行成功

- 运行位置：Linux 虚拟机。
- 已使用全新目录 `runtime_cpp/build_10ef_v2` 重新编译。
- `int8_infer --help` 已显示 `--kernel-smoke-report` 和 `--kernel-output-sample-count`。
- 已生成 C++ kernel smoke 报告：`/home/lar/workspace/zorp/quantized_m2a/runtime_kernel_smoke.json`。
- 报告状态：`status=success`。
- 报告 stage：`10-EF-runtime-kernel-and-layer-smoke`。
- 覆盖操作数量：4。
- 覆盖操作：
  - `conv1_single_point_all_output_channels`
  - `conv2_single_point_all_output_channels`
  - `fc1_single_batch_all_rows`
  - `fc2_single_batch_all_rows`
- combined output checksum：`-17251304`。
- 结论：C++ Runtime 已能用真实 int8 权重切片和合成输入跑 Conv/Gemm 单点或单 batch smoke。
- 下一步：运行 `quant_tool_bridge/compare_kernel_smoke.py`，用 Python 独立参考计算对比 C++ 输出，生成 `runtime_kernel_smoke_compare.json`。

### 2026-06-10：阶段 10-D 权重切片一致性检查通过

- 运行位置：Linux 虚拟机。
- 已执行命令：

```bash
python3 /home/lar/workspace/zorp/quant_tool_bridge/compare_weight_slice_smoke.py \
  --params /home/lar/workspace/zorp/quantized_m2a/quant_params.json \
  --weights /home/lar/workspace/zorp/quantized_m2a/int8_weight.bin \
  --cpp-smoke-report /home/lar/workspace/zorp/quantized_m2a/runtime_weight_slice_smoke.json \
  --output /home/lar/workspace/zorp/quantized_m2a/runtime_weight_slice_compare.json
```

- 结果：10-D 权重切片一致性检查通过。
- 终端输出确认：`tensor_count=4`。
- 终端输出确认：`weight_size_bytes=136752`。
- 终端输出确认：`combined_checksum=-46974443006`。
- 对比报告：`/home/lar/workspace/zorp/quantized_m2a/runtime_weight_slice_compare.json`。
- 报告确认：`tensor_names_match=true`、`weight_size_match=true`、`combined_checksum_match=true`、`tensor_slice_values_match=true`。
- 每个 tensor 的 `shape_match`、`offset_match`、`size_match`、`first_values_match`、`min_match`、`max_match`、`checksum_match` 均为 true。
- 结论：Python 独立切片与 C++ Runtime 权重切片 smoke 完全一致，C++ signed int8 解释正确。
- 下一步建议：进入阶段 10-E，使用真实权重切片和合成输入做 C++ 单算子 kernel smoke；仍不做完整模型推理、不做性能结论、不跑 gem5。

### 2026-06-10：阶段 10-C 通过并准备 10-D 权重切片一致性检查

- 运行位置：Linux 虚拟机完成 10-C，主机项目目录更新脚本和文档。
- 虚拟机已生成报告：`/home/lar/workspace/zorp/quantized_m2a/runtime_weight_slice_smoke.json`。
- 报告确认：stage 为 `10-C-runtime-weight-slice-smoke`，status 为 `success`。
- 报告确认：tensor 数量为 4，sample_count 为 8，weight_size_bytes 为 136752。
- 报告确认：combined_checksum 为 `-46974443006`。
- 每个 tensor 已输出 `first_values`、`min`、`max`、`checksum`。
- 完成内容：新增 `quant_tool_bridge/compare_weight_slice_smoke.py`，用于 Python 独立切片 `int8_weight.bin` 并与 C++ smoke 报告对比。
- 主机验证：已运行 `python -m py_compile quant_tool_bridge\compare_weight_slice_smoke.py`。
- 下一步：把 `compare_weight_slice_smoke.py` 同步到虚拟机 `/home/lar/workspace/zorp/quant_tool_bridge/`，运行 10-D 对比命令，生成 `/home/lar/workspace/zorp/quantized_m2a/runtime_weight_slice_compare.json`。
- 注意：10-D 仍只验证权重内容解释一致性，不做推理、不接 kernel、不跑 gem5。

### 2026-06-10：开始阶段 10-C C++ Runtime 权重切片 smoke

- 运行位置：主机项目目录 `F:\cangku\LiteEdgeINT`；本次修改 C++ 代码，等待虚拟机编译运行。
- 背景：阶段 10-B 已确认 Python M2-B 报告与 C++ Runtime loader 报告一致。
- 完成内容：扩展 `runtime_cpp/include/model_loader.hpp`，新增 `write_weight_slice_smoke_report` 接口。
- 完成内容：扩展 `runtime_cpp/src/model_loader.cpp`，为每个 tensor 计算 `first_values`、`min`、`max`、`checksum` 和 combined checksum。
- 完成内容：扩展 `runtime_cpp/src/main.cpp`，新增 `--slice-smoke-report` 与 `--slice-sample-count` 参数。
- 输出目标：`/home/lar/workspace/zorp/quantized_m2a/runtime_weight_slice_smoke.json`。
- 下一步：把更新后的 `runtime_cpp/` 同步到虚拟机 `/home/lar/workspace/zorp/runtime_cpp/`，重新编译 `build_10c` 并运行带 `--slice-smoke-report` 的命令。
- 注意：阶段 10-C 仍只读取权重切片内容，不做完整推理、不接 kernel、不跑 gem5。

### 2026-06-10：阶段 10-B 报告一致性检查通过

- 运行位置：Linux 虚拟机。
- 已执行命令：

```bash
python3 /home/lar/workspace/zorp/quant_tool_bridge/compare_runtime_reports.py \
  --artifact-report /home/lar/workspace/zorp/quantized_m2a/artifact_validation_report.json \
  --runtime-report /home/lar/workspace/zorp/quantized_m2a/runtime_loader_report.json \
  --output /home/lar/workspace/zorp/quantized_m2a/runtime_report_compare.json
```

- 结果：10-B 报告一致性检查通过。
- 终端输出确认：`tensor_count=4`。
- 终端输出确认：`weight_size_bytes=136752`。
- 对比报告：`/home/lar/workspace/zorp/quantized_m2a/runtime_report_compare.json`。
- 结论：Python M2-B 验证器与 C++ Runtime loader 对同一份量化产物的理解一致。
- 下一步建议：进入阶段 10-C，做 C++ Runtime 权重切片 smoke，读取每个 tensor 的少量 int8 数据并输出摘要；仍不要做完整推理、kernel 性能测试或 gem5。

### 2026-06-10：阶段 10-A 通过并准备 10-B 报告一致性检查

- 运行位置：Linux 虚拟机完成 10-A，主机项目目录更新脚本和文档。
- 虚拟机已执行：

```bash
cmake -S runtime_cpp -B runtime_cpp/build_10a
cmake --build runtime_cpp/build_10a -j$(nproc)
./runtime_cpp/build_10a/int8_infer \
  --params /home/lar/workspace/zorp/quantized_m2a/quant_params.json \
  --weights /home/lar/workspace/zorp/quantized_m2a/int8_weight.bin \
  --report /home/lar/workspace/zorp/quantized_m2a/runtime_loader_report.json \
  --expected-tensor-count 4 \
  --expected-weight-size-bytes 136752
```

- 结果：C++ Runtime loader 只读验证通过。
- 终端输出确认：`tensor_count=4`。
- 终端输出确认：`weight_size_bytes=136752`。
- C++ loader 报告：`/home/lar/workspace/zorp/quantized_m2a/runtime_loader_report.json`。
- 报告内容确认：`status=success`，stage 为 `10-A-runtime-loader-read-only`，包含 4 个 tensor 的 shape、offset、size、scale、zero_point 等元数据。
- 完成内容：新增 `quant_tool_bridge/compare_runtime_reports.py`，用于对比 Python M2-B `artifact_validation_report.json` 与 C++ `runtime_loader_report.json`。
- 主机验证：已运行 `python -m py_compile quant_tool_bridge\compare_runtime_reports.py`。
- 下一步：把更新后的 `quant_tool_bridge/compare_runtime_reports.py` 同步到虚拟机 `/home/lar/workspace/zorp/quant_tool_bridge/`，运行 10-B 对比命令，生成 `/home/lar/workspace/zorp/quantized_m2a/runtime_report_compare.json`。
- 注意：10-B 仍只验证报告一致性，不做推理、不接 kernel、不跑 gem5。

### 2026-06-10：实现阶段 10-A C++ Runtime loader 只读加载

- 运行位置：主机项目目录 `F:\cangku\LiteEdgeINT`；本次未在主机编译 C++，因为主机未安装 `cmake`、`g++` 或 `cl`。
- 输入依据：虚拟机确认 `/home/lar/workspace/zorp/runtime_cpp/` 已存在，但当前 `runtime_cpp/src/main.cpp` 仍是 dummy input + dummy weight benchmark。
- 输入依据：M2-A/M2-B 产物已位于 `/home/lar/workspace/zorp/quantized_m2a/`，包含 `quant_params.json`、`int8_weight.bin`、`artifact_validation_report.json`。
- 完成内容：扩展 `runtime_cpp/include/model_loader.hpp`，新增 `QuantTensorInfo`、`QuantArtifacts` 和 loader/validation/report 接口。
- 完成内容：扩展 `runtime_cpp/src/model_loader.cpp`，支持读取 M2-A `quant_params.json` 的 `tensors` 列表，识别 `offset_bytes`、`size_bytes`、`data_type`、`shape`、`scale`、`zero_point` 等字段。
- 完成内容：C++ loader 会读取 `int8_weight.bin`，按 offset/size 切片权重，校验 tensor 数量、权重总字节数、shape 元素数、区间重叠和空洞。
- 完成内容：扩展 `runtime_cpp/src/main.cpp`，新增 `--params`、`--weights`、`--report`、`--expected-tensor-count`、`--expected-weight-size-bytes` 参数。
- 保留内容：未传入 `--params/--weights` 时仍保留原 dummy benchmark 行为。
- 输出目标：`/home/lar/workspace/zorp/quantized_m2a/runtime_loader_report.json`。
- 主机验证：无法本地编译 C++，因为 PowerShell 环境未找到 `cmake`、`g++`、`cl`。
- 下一步：把更新后的 `runtime_cpp/` 同步到虚拟机 `/home/lar/workspace/zorp/runtime_cpp/`，然后在虚拟机运行 CMake 编译和 loader 命令。
- 注意：阶段 10-A 只证明 C++ Runtime loader 能读懂量化产物契约，不做推理、不接 kernel、不跑 gem5。

### 2026-06-10：进入 M2-B 并新增只读消费协议验证器

- 运行位置：主机项目目录 `F:\cangku\LiteEdgeINT`；本次未直接调用虚拟机 quant-tool。
- 背景：外部 `EdgeAIquant_toolkit` 已完成 M2-A，真实生成 `int8_weight.bin`、`quant_params.json` 和 `status=success` 的 `quant_report.json`。
- M2-A 成功基线：权重 tensor 数量为 4，`int8_weight.bin` 大小为 136752 bytes，contract validator 已通过。
- 当前仍未完成：bias 量化、activation calibration、per-channel 量化、Runtime 加载执行、真实推理正确性验证。
- 完成内容：新增 `quant_tool_bridge/validate_quant_artifacts.py`，作为 M2-B 只读验证器。
- 验证器职责：读取 `quant_params.json` 与 `int8_weight.bin`，检查每个 tensor 的 offset/size 是否能正确切片、shape 与 int8 字节数是否一致、权重总字节数是否一致、区间是否重叠或存在空洞。
- 完成内容：`quant_tool_bridge/run_quant_tool.py` 已从只接受 M1 `unsupported` 扩展为支持 `--expected-status auto|unsupported|success`，并可用 `--require-artifacts` 要求 M2-A 产物存在。
- 完成内容：`quant_tool_bridge/parse_quant_result.py` 已能识别 M2-A `status=success` 与 `int8_weight.bin`、`quant_params.json` 是否存在。
- 完成内容：`quant_tool_bridge/quant_config.yaml` 已更新 M2-A 基线字段，包括 `expected_weight_size_bytes=136752` 和 `expected_weight_tensor_count=4`。
- 验证：已运行 `python -m py_compile quant_tool_bridge\run_quant_tool.py quant_tool_bridge\parse_quant_result.py quant_tool_bridge\validate_quant_artifacts.py`。
- 验证：已运行 M2-A bridge dry-run，命令计划包含 `--expected-status success --require-artifacts`。
- 验证：已用本地 smoke 假数据运行 `validate_quant_artifacts.py`，通过 offset/size/shape/总字节检查。
- 下一步：把更新后的 `quant_tool_bridge/` 同步到 `/home/lar/workspace/zorp/quant_tool_bridge/`，然后在虚拟机运行：

```bash
cd /home/lar/workspace/zorp
python3 quant_tool_bridge/validate_quant_artifacts.py \
  --params /home/lar/workspace/zorp/quantized/quant_params.json \
  --weights /home/lar/workspace/zorp/quantized/int8_weight.bin \
  --output /home/lar/workspace/zorp/quantized/artifact_validation_report.json \
  --expected-tensor-count 4 \
  --expected-weight-size-bytes 136752
```

- 注意：M2-B 通过后也只是证明消费协议可读，不代表 Runtime kernel 或真实推理已经正确。

### 2026-06-10：虚拟机 M2-B 首次验证发现权重路径未对齐

- 运行位置：Linux 虚拟机。
- 已执行 M2-B 验证命令：

```bash
cd /home/lar/workspace/zorp
python3 quant_tool_bridge/validate_quant_artifacts.py \
  --params /home/lar/workspace/zorp/quantized/quant_params.json \
  --weights /home/lar/workspace/zorp/quantized/int8_weight.bin \
  --output /home/lar/workspace/zorp/quantized/artifact_validation_report.json \
  --expected-tensor-count 4 \
  --expected-weight-size-bytes 136752
```

- 当前结果：验证器报错 `未找到权重 bin 文件: /home/lar/workspace/zorp/quantized/int8_weight.bin`。
- 定位结果：M2-A 真实产物位于 `/home/lar/workspace/zorp/quantized_m2a/`。
- 产物包括：`/home/lar/workspace/zorp/quantized_m2a/quant_report.json`、`/home/lar/workspace/zorp/quantized_m2a/int8_weight.bin`、`/home/lar/workspace/zorp/quantized_m2a/quant_params.json`。
- 结论：M2-B 验证器可以启动，首次失败原因是使用了旧 M1 输出目录 `/home/lar/workspace/zorp/quantized/`。
- 下一步：改用 `/home/lar/workspace/zorp/quantized_m2a/` 路径重新运行 M2-B。

### 2026-06-10：M2-B 适配 quant_params 真实 schema

- 运行位置：Linux 虚拟机发现 schema，主机项目目录更新验证器。
- 用户检查 `/home/lar/workspace/zorp/quantized_m2a/quant_params.json` 后确认顶层字段为：`schema_version`、`tool_name`、`tool_version`、`bit_width`、`byte_order`、`weight_file`、`model`、`tensors`。
- tensor 列表字段：`tensors`，数量为 4。
- 示例 tensor：`onnx::Conv_30`，字段包含 `name`、`source_node`、`role`、`data_type`、`shape`、`scale`、`zero_point`、`quantization`、`quantization_axis`、`offset_bytes`、`size_bytes`。
- 首次使用真实 M2-A 路径运行验证器时失败：`tensor onnx::Conv_30 的 offset 不是整数: None`。
- 原因：验证器此前识别 `offset`、`byte_offset`、`data_offset` 等字段，但未识别 M2-A 合约中的 `offset_bytes`。
- 修复：`quant_tool_bridge/validate_quant_artifacts.py` 已加入 `offset_bytes`、`data_offset_bytes`，并支持 `data_type` 作为 dtype 字段。
- 验证：已用本地 smoke 数据确认 `offset_bytes` + `data_type` schema 可以通过只读验证。
- 下一步：把更新后的 `quant_tool_bridge/validate_quant_artifacts.py` 同步到虚拟机 `/home/lar/workspace/zorp/quant_tool_bridge/`，然后重新运行 M2-B 验证命令。

### 2026-06-10：虚拟机 M2-B 只读消费协议验证通过

- 运行位置：Linux 虚拟机。
- 已执行命令：

```bash
python3 /home/lar/workspace/zorp/quant_tool_bridge/validate_quant_artifacts.py \
  --params /home/lar/workspace/zorp/quantized_m2a/quant_params.json \
  --weights /home/lar/workspace/zorp/quantized_m2a/int8_weight.bin \
  --output /home/lar/workspace/zorp/quantized_m2a/artifact_validation_report.json \
  --expected-tensor-count 4 \
  --expected-weight-size-bytes 136752
```

- 结果：M2-B 只读验证通过。
- 终端输出确认：tensor 数量为 4。
- 终端输出确认：权重总字节数为 136752。
- 验证报告：`/home/lar/workspace/zorp/quantized_m2a/artifact_validation_report.json`。
- 结论：`quant_params.json` 与 `int8_weight.bin` 的 offset/size/shape/总字节消费协议在 Python 只读验证器中自洽。
- 下一步：进入 Runtime loader 只读加载或 C++ schema 对齐阶段；仍不要直接做完整推理或 kernel 性能分析。

### 2026-06-10：固化 quant-tool M1 调用到 LiteEdgeINT bridge

- 运行位置：主机项目目录 `F:\cangku\LiteEdgeINT`；本次未直接调用虚拟机 quant-tool。
- 背景：外部 `EdgeAIquant_toolkit` 已完成 M1 最小工程接口改造，tag 为 `v0.1.0-m1`，Ubuntu 22.04 smoke 已通过。
- 完成内容：将 `quant_tool_bridge/run_quant_tool.py` 从旧的 `--input/--output` 调用改为 M1 工程 CLI：`--model`、`--calibration`、`--output-dir`、`--bit-width`、`--platform`。
- 完成内容：`run_quant_tool.py` 会读取 `quant_report.json`，并校验 `status == "unsupported"` 与 `onnx_supported == false`。
- 完成内容：新增 M1 边界摘要输出 `quant_tool_bridge_summary.json`，明确当前只是报告和错误边界，不代表已经生成真实 INT8 权重。
- 完成内容：`quant_tool_bridge/parse_quant_result.py` 已能解析 `quant_report.json`，并输出 `m1_boundary_confirmed`。
- 完成内容：`quant_tool_bridge/quant_config.yaml` 已更新为当前虚拟机路径和 M1 语义。
- 验证：已运行 `python -m py_compile quant_tool_bridge\run_quant_tool.py quant_tool_bridge\parse_quant_result.py`。
- 验证：已运行 `run_quant_tool.py --dry-run`，命令计划正确生成 M1 调用。
- 验证：已运行 `parse_quant_result.py`，在没有真实 report 时能生成摘要并标记 `has_quant_report=false`。
- 产物路径：`quant_tool_bridge/run_quant_tool.py`、`quant_tool_bridge/parse_quant_result.py`、`quant_tool_bridge/quant_config.yaml`、`PLAN.md`、`AGENTS.md`。
- 下一步：在 Linux 虚拟机中正式运行 `python3 quant_tool_bridge/run_quant_tool.py --quant-tool /home/lar/workspace/EdgeAIquant_toolkit --model /home/lar/workspace/zorp/model_fp32.onnx --calibration /home/lar/workspace/zorp/calibration --output-dir /home/lar/workspace/zorp/quantized --bit-width 8 --platform cpu`。
- 注意：正式运行后预期仍是 `unsupported`，这表示 M1 边界正确；在 quant-tool 生成真实 `int8_weight.bin` 和 `quant_params.json` 前，不进入 Runtime 消费权重阶段。

### 2026-06-10：虚拟机方案 A 直接运行 quant-tool M1 成功

- 运行位置：Linux 虚拟机。
- 已执行命令：

```bash
/home/lar/workspace/EdgeAIquant_toolkit/output/bin/edgequant_tool \
  --model /home/lar/workspace/zorp/model_fp32.onnx \
  --calibration /home/lar/workspace/zorp/calibration \
  --output-dir /home/lar/workspace/zorp/quantized \
  --bit-width 8 \
  --platform cpu
```

- 终端输出确认：当前版本尚未实现 ONNX 模型量化，仅完成输入检查和报告生成。
- 终端输出确认：`ONNX 支持状态: false`。
- 终端输出确认：`校准 manifest 存在: true`。
- 终端输出确认：`校准样本数量: 32`。
- 已生成报告：`/home/lar/workspace/zorp/quantized/quant_report.json`。
- 报告关键字段：`status` 为 `unsupported`，`onnx_supported` 为 `false`，`calibration_manifest_exists` 为 `true`，`calibration_sample_count` 为 32。
- 结论：方案 A 已跑通，M1 边界正确；quant-tool 没有再生成空 `.int8` 文件误导主线。
- 下一步：把主机项目中的 `quant_tool_bridge/` 复制到 `/home/lar/workspace/zorp/quant_tool_bridge/`，然后在虚拟机中运行 bridge 脚本，验证 LiteEdgeINT 能自动读取并校验该报告。
- 注意：当前仍不能进入 C++ Runtime 消费 INT8 权重阶段，因为 quant-tool 尚未生成真实 `int8_weight.bin` 和 `quant_params.json`。

### 2026-06-10：虚拟机方案 B 运行 LiteEdgeINT bridge 成功

- 运行位置：Linux 虚拟机。
- 已执行命令：

```bash
cd /home/lar/workspace/zorp
python3 quant_tool_bridge/run_quant_tool.py \
  --quant-tool /home/lar/workspace/EdgeAIquant_toolkit \
  --model /home/lar/workspace/zorp/model_fp32.onnx \
  --calibration /home/lar/workspace/zorp/calibration \
  --output-dir /home/lar/workspace/zorp/quantized \
  --bit-width 8 \
  --platform cpu
```

- quant-tool 输出确认：当前版本尚未实现 ONNX 模型量化，仅完成输入检查和报告生成。
- bridge 输出确认：`quant-tool 已完成，报告路径: /home/lar/workspace/zorp/quantized/quant_report.json`。
- bridge 输出确认：`M1 边界已确认: status == 'unsupported' 且 onnx_supported == false`。
- bridge 摘要已生成：`/home/lar/workspace/zorp/quantized/quant_tool_bridge_summary.json`。
- 结论：阶段 9 已完成。LiteEdgeINT 已能通过 bridge 自动调用 quant-tool M1，并识别当前边界。
- 下一步：不要进入 Runtime 消费权重阶段；应进入 quant-tool M2 规划或实现，让工具生成真实 `int8_weight.bin` 和 `quant_params.json` 后再对接 C++ Runtime。

### 2026-05-28：恢复完整阶段执行清单

- 运行位置：主机项目目录，不涉及实验命令。
- 问题：之前将 `PLAN.md` 改为当前状态总览时，压缩了原始阶段计划，导致后续参考不够完整。
- 修复：在 `PLAN.md` 中新增“完整阶段执行清单”，恢复阶段 0 到阶段 13 的主流程。
- 明确：阶段 8 是“检查虚拟机已有 quant-tool”，运行位置为 Linux 虚拟机。
- 产物路径：`PLAN.md`。
- 下一步：继续阶段 7，同步必要文件到 Linux 虚拟机，然后进入阶段 8 检查 quant-tool。

### 2026-05-28：纠正阶段 7 同步范围和 quant_tool_bridge 定位

- 运行位置：主机项目目录，不涉及实验命令。
- 问题：之前 `PLAN.md` 把 `quant_tool_bridge/`、`runtime_cpp/`、`gem5_bridge/`、`scripts/` 都写成“必须同步”，容易让人误解为调用虚拟机 quant-tool 前全部必需。
- 修正：阶段 7 的最小必须同步内容改为 `results/baseline/model_fp32.onnx` 和 `data/calibration/`。
- 修正：`results/compressed/*.onnx` 是可选对照模型；`quant_tool_bridge/` 是可选的命令固化/复现工具；`runtime_cpp/`、`gem5_bridge/`、`scripts/` 可等后续阶段再同步。
- 明确：如果通过 VSCode Remote SSH 进入虚拟机终端，完全可以先直接调用虚拟机已有 quant-tool；等真实 CLI 跑通后，再决定是否更新 `quant_tool_bridge/run_quant_tool.py`。
- 产物路径：`PLAN.md`、`AGENTS.md`。
- 下一步：按最小同步范围复制 FP32 ONNX 和校准数据到虚拟机，然后进入阶段 8 检查 quant-tool。

### 2026-05-28：阶段 7 最小同步已由用户完成，进入阶段 8

- 运行位置：主机项目目录记录状态；实际下一步命令将在 Linux 虚拟机执行。
- 用户已完成：将 `results/baseline/model_fp32.onnx` 和 `data/calibration/` 复制到虚拟机 `/home/lar/workspace/zorp`。
- 用户确定三步法：先手动跑通 quant-tool，再记录成功命令，最后写入 `quant_tool_bridge/run_quant_tool.py` 并同步 `quant_tool_bridge/`。
- 当前阶段更新：阶段 7 最小同步已完成，进入阶段 8“检查虚拟机已有 quant-tool”。
- 未解决问题：quant-tool 实际路径、可执行文件名、CLI 参数、是否接受 `.npy` 校准样本仍待确认。
- 产物路径：`PLAN.md`、`AGENTS.md`。
- 下一步：在 VSCode Remote SSH 的虚拟机终端中执行文件检查和 quant-tool 帮助命令。

### 2026-05-28：确认虚拟机 quant-tool 源码目录

- 运行位置：Linux 虚拟机；本条为主机项目文档记录。
- 用户已进入目录：`/home/lar/workspace/EdgeAIquant_toolkit`。
- 目录内容包括：`build.sh`、`CMakeLists.txt`、`CMakePresets.json`、`config/`、`src/`、`include/`、`third_party/`、`my_results/`、`edgequant_delivery_v1.tar`。
- 当前发现：`find . -maxdepth 3 -type f -perm -111` 只发现 `./build.sh` 和 git hooks，尚未发现真正的量化工具二进制。
- 结论：下一步需要先检查 `build.sh`、CMake preset、配置样例和 `my_results/`，然后构建工具并寻找生成的可执行文件。
- 产物路径：`PLAN.md`、`AGENTS.md`。
- 下一步：在虚拟机终端执行 `sed -n '1,200p' build.sh`、`find config -maxdepth 3 -type f | sort`、`find src -maxdepth 3 -type f | sort | head -80`、`find my_results -maxdepth 3 -type f | sort`。

### 2026-05-28：确认 EdgeAIquant_toolkit 构建入口

- 运行位置：Linux 虚拟机；本条为主机项目文档记录。
- 用户已查看 `build.sh`，脚本使用 `cmake --preset ninja-release` 和 `cmake --build out/build/ninja-release` 构建。
- `build.sh` 提示构建产物路径为 `output/`，运行命令为 `./output/bin/edgequant_tool --size 10`。
- 已发现配置文件：`config/quant_config.json`。
- 已发现源码入口：`src/main/quant_tool_main.cpp`、`src/main/args_parser.cpp`。
- 未发现项目 README，只有 `third_party/CLI11/README.md`。
- 当前结论：下一步应先运行 `bash build.sh`，再查看 `output/bin/edgequant_tool --help` 和 `config/quant_config.json`。
- 产物路径：`PLAN.md`、`AGENTS.md`。
- 下一步：在虚拟机终端构建工具并贴出帮助信息和配置内容。

### 2026-05-28：edgequant_tool 构建成功并确认 CLI

- 运行位置：Linux 虚拟机；本条为主机项目文档记录。
- 已执行：`cd /home/lar/workspace/EdgeAIquant_toolkit && bash build.sh`。
- 构建结果：成功。
- 可执行文件：`/home/lar/workspace/EdgeAIquant_toolkit/output/bin/edgequant_tool`。
- CLI 帮助显示：`--size INT [100]`、`--input TEXT`、`--output TEXT`。
- 配置文件内容：`config/quant_config.json` 包含 `model_path=models/mobilenet.onnx`、`calibration_dataset=data/calib/`、`output_path=output/quantized_model.int8`、`bit_width=8`、`platform=ascend`。
- 当前判断：CLI 没有显式 calibration 参数，需要先用 `--input` 和 `--output` 手动试跑 FP32 ONNX；如果结果异常，再阅读 `src/main/args_parser.cpp` 和 `src/main/quant_tool_main.cpp` 确认配置文件是否参与。
- 产物路径：`PLAN.md`、`AGENTS.md`。
- 下一步：在虚拟机终端创建输出目录，并执行 `edgequant_tool --input /home/lar/workspace/zorp/model_fp32.onnx --output /home/lar/workspace/zorp/quantized/model_fp32_edgequant.int8`。

### 2026-05-28：新增 quant-tool 改进计划并修正虚拟机 zorp 路径

- 运行位置：主机项目目录，不涉及实验命令。
- 用户说明虚拟机 `/home/lar/workspace/zorp` 下实际结构为：`model_fp32.onnx` 和 `calibration/`，不是 `results/baseline/model_fp32.onnx`。
- 修正：后续手动试跑命令改为读取 `/home/lar/workspace/zorp/model_fp32.onnx`。
- 判断：当前不建议先大改 quant-tool，应先用现有 `edgequant_tool` 手动跑通；如果阻塞，再做最小必要改进。
- 新增文档：`QUANT_TOOL_IMPROVEMENT_PLAN.txt`。
- 产物路径：`PLAN.md`、`AGENTS.md`、`QUANT_TOOL_IMPROVEMENT_PLAN.txt`。
- 下一步：在虚拟机终端运行 `edgequant_tool --input /home/lar/workspace/zorp/model_fp32.onnx --output /home/lar/workspace/zorp/quantized/model_fp32_edgequant.int8`。

### 2026-05-28：手动试跑 edgequant_tool 发现 ONNX 未被解析

- 运行位置：Linux 虚拟机；本条为主机项目文档记录。
- 已执行命令：

```bash
mkdir -p /home/lar/workspace/zorp/quantized
/home/lar/workspace/EdgeAIquant_toolkit/output/bin/edgequant_tool \
  --input /home/lar/workspace/zorp/model_fp32.onnx \
  --output /home/lar/workspace/zorp/quantized/model_fp32_edgequant.int8
```

- 终端结果：工具显示“从文件读取 0 个元素”，量化张量大小为 0。
- 输出文件：`/home/lar/workspace/zorp/quantized/model_fp32_edgequant.int8`。
- 输出检查：文件大小为 0，`file` 显示 `empty`。
- 结论：这次不算真正跑通 quant-tool；当前工具很可能没有 ONNX 解析能力，`--input` 可能要求原始张量数据。
- 未解决问题：需要确认 `--input` 的真实格式、`config/quant_config.json` 是否被读取、calibration 是否参与。
- 下一步：在虚拟机终端查看 `src/main/args_parser.cpp`、`src/main/quant_tool_main.cpp`、`src/quantizer/tensor_utils.cpp`。

### 2026-05-28：源码确认 edgequant_tool 只是文本张量量化 demo

- 运行位置：Linux 虚拟机；本条为主机项目文档记录。
- 已查看：`src/main/args_parser.cpp`。
- 结论：CLI 只支持 `--size`、`--input`、`--output`。
- 已查看：`src/main/quant_tool_main.cpp`。
- 结论：当传入 `--input` 时，程序使用 `std::ifstream` 按文本 float 逐个读取，逻辑为 `while (in >> val) tensor.push_back(val);`。
- 结论：当前程序没有 ONNX parser，也没有读取 `config/quant_config.json`，没有使用 calibration 数据。
- 解释：此前 `.onnx` 输入读到 0 个元素，是因为 ONNX 是二进制模型文件，不是文本 float 列表。
- 当前判断：现有工具不能直接完成 LiteEdgeINT 目标中的 ONNX + calibration -> INT8 权重/参数。
- 下一步建议：进入 quant-tool 最小必要改造，而不是继续把 ONNX 直接喂给 `--input`。

### 2026-05-28：标记阶段 8.5 并完善 quant-tool 改进交接计划

- 运行位置：主机项目目录 `F:\cangku\LiteEdgeINT`，仅更新项目文档，不执行虚拟机命令。
- 当前工作进程已标记为：阶段 8.5，准备改进虚拟机 quant-tool。
- 已明确 LiteEdgeINT 主线暂停在 quant-tool 能力阻塞点：现有 `edgequant_tool` 是文本 float 张量 demo，不能直接解析 ONNX，也没有使用 calibration。
- 已完善 `QUANT_TOOL_IMPROVEMENT_PLAN.txt`，让它可以复制到 `/home/lar/workspace/EdgeAIquant_toolkit` 仓库，作为另一个对话框中 Codex 的执行任务书。
- 当前推荐路线：先做 M1 最小工程接口改造，保留旧 demo，新增 `--model`、`--calibration`、`--output-dir`、`--bit-width`、`--platform`、`--config`、`--mode`，生成中文 `quant_report.json`，不要伪造空的 INT8 成功产物。
- 未来大改路线已保留：ONNX parser、calibration 统计、真实 `int8_weight.bin`、`quant_params.json`、C++ Runtime schema、性能分析闭环。
- 产物路径：`PLAN.md`、`AGENTS.md`、`QUANT_TOOL_IMPROVEMENT_PLAN.txt`。
- 下一步：用户切换到 `/home/lar/workspace/EdgeAIquant_toolkit` 后，把 `QUANT_TOOL_IMPROVEMENT_PLAN.txt` 放到该仓库根目录，让 Codex 按 M1 执行。

### 2026-05-28：加入长期进度记录规则

- 运行位置：主机项目目录，不涉及实验命令。
- 完成内容：在 `AGENTS.md` 中新增“进度记录规则”，要求每次完成一组任务后更新 `PLAN.md`，必要时同步更新 `AGENTS.md`。
- 完成内容：在 `PLAN.md` 的注意事项中加入进度记录要求。
- 产物路径：`AGENTS.md`、`PLAN.md`。
- 当前阶段：仍处于阶段 7，准备同步文件到 Linux 虚拟机并检查已有 quant-tool。
- 下一步：开始阶段 7 的文件同步或 Remote SSH 检查。

## 10. 快速恢复工作步骤

换对话框后建议按这个顺序恢复：

1. 读取 `AGENTS.md`。
2. 读取 `PLAN.md`。
3. 执行 `git status --short` 查看本地改动。
4. 明确本轮命令要在主机还是虚拟机执行。
5. 如果继续当前任务，从“阶段 7：同步到虚拟机”开始。
 
## 阶段 13 当前进展：真实 INT8 推理补齐与开发版工具化

阶段 13 已开始。根据当前目标，阶段 13 不再拆成很多小编号，而是压缩为三步：

1. `13-A`：真实 INT8 契约补齐。
2. `13-B`：真实推理对齐。
3. `13-C`：开发版工具化与可重复打包。

本次已完成主机侧骨架：

- 新增 `docs/stage13_true_int8_contract.md`，记录阶段 13 三步计划、当前边界、验收标准和 `quant_params.json` v2 草案。
- 新增 `quant_tool_bridge/validate_int8_contract_v2.py`，用于检查当前 M2-A `quant_params.json` 距离真实 INT8 v2 契约还缺哪些字段。
- 新增 `liteedgeint_cli.py`，作为开发版统一入口骨架，当前支持：
  - `python liteedgeint_cli.py stage13-plan`
  - `python liteedgeint_cli.py vm-commands --stage 13a`
  - `python liteedgeint_cli.py write-dev-plan --output results/dev_package/stage13_dev_plan.json`
- 已生成开发版运行计划：`results/dev_package/stage13_dev_plan.json`。

当前正在做：

- 阶段 `13-A`：先用契约检查器确认当前 M2-A 产物缺少 activation、bias、requant、graph 等真实 INT8 推理字段。
- 虚拟机命令仍由 Codex 给出，用户运行后反馈结果。

下一步：

1. 把 `quant_tool_bridge/validate_int8_contract_v2.py` 同步到虚拟机 `/home/lar/workspace/zorp/quant_tool_bridge/`。
2. 在虚拟机运行阶段 13-A 契约检查命令。
3. 查看外部 quant-tool 中 quant_params、calibration、scale、bias 相关代码位置。
4. 根据反馈决定 quant-tool 侧 v2 契约的最小改造点。

进度日志：

- 2026-06-13，主机 Windows，开始阶段 13。新增真实 INT8 v2 契约文档、契约检查脚本和开发版 CLI 骨架；本地验证 `stage13-plan`、`vm-commands`、`write-dev-plan` 和 `py_compile` 均通过。下一步等待用户在虚拟机运行 13-A 检查命令并反馈。
- 2026-06-13，Linux 虚拟机，用户运行阶段 13-A v2 契约检查。结果为 `status=incomplete`，缺口包括 activation scale/calibration、requant 参数、Runtime graph/layer 映射和 bias tensor/量化信息。已新增 `docs/stage13a_contract_gap_report.md` 记录缺口。下一步查看 quant-tool 的 `onnx_weight_exporter`、CLI 和 calibration 相关实现，制定最小 v2 改造方案。
- 2026-06-13，主机 Windows，根据用户粘贴的 quant-tool 源码片段完成阶段 13-A 源码信息提取。已新增 `docs/stage13a_quant_tool_source_review.md` 和 `QUANT_TOOL_M3_MINIMAL_PLAN.txt`。结论：当前 M2-A 已有 ONNX TensorProto 基础解析、权重 scale/offset/size 契约和 calibration 样本计数；但尚未确认完整 initializer 导出循环和文件 writer，且缺少 bias、activation scale、requant 与 graph v2 契约。下一步补充查看 `export_onnx_weights_to_m2_artifacts` 主体。
- 2026-06-13，主机 Windows，根据用户补充粘贴的 `onnx_weight_exporter.cpp` 关键区域更新 13-A 源码结论。已确认 M2-A 只处理 `node.inputs[1]` 作为 weight，`role` 硬编码为 `weight`，scale 采用 `max_abs/127`，量化采用 `round(value/scale)` 并 clamp 到 `[-127,127]`，不会读取 `node.inputs[2]` 的 bias。已更新 v2 检查器，使未来独立 `biases` 数组可被识别。下一步进入 quant-tool M3 最小改造设计/执行。
- 2026-06-13，主机 Windows，完成阶段 13-A 主机端独立产物。新增 `quant_tool_bridge/extract_onnx_initializers.py`，已运行并把 `results/baseline/model_fp32.onnx` 中 8 个 initializer 落到 `results/stage13/initializers/`（4 weight + 4 bias）。修正旧记录”Conv 层 bias=False”：BN fusion 折进 Conv 后实际有 bias，4 个 bias 名为 `onnx::Conv_31`、`onnx::Conv_34`、`classifier.1.bias`、`classifier.3.bias`。新增 `quant_tool_bridge/generate_fp32_reference.py`，已运行并用 ONNX Runtime CPUExecutionProvider 在全部 32 个校准样本上跑 FP32 推理，输出 11 个 activation 的 min/max/abs_max/percentile 与 `[32,10]` logits 到 `results/stage13/fp32_reference/`。当前 FP32 top1=9.38%（≈随机基线 10%），符合 FakeData 训练预期，仅作为 13-B 对齐基础。新增 `docs/stage13a_fp32_reference_report.md`。本步完全在主机执行，不依赖虚拟机；下一步等待用户在虚拟机将 `QUANT_TOOL_M3_MINIMAL_PLAN.txt` 复制到 `/home/lar/workspace/EdgeAIquant_toolkit` 推进 quant-tool M3 改造，主机侧无需改动。
- 2026-06-13，主机 Windows + Linux 虚拟机，完成 quant-tool M3-2 / M3-3 改造和验收。主机端在 `quant_tool_bridge/m3_patches/` 写好 4 个完整新版本文件（`onnx_weight_exporter.h`、`onnx_weight_exporter.cpp`、`quant_tool_main.cpp`、`validate_m2_artifact_contract.py`），并新增主机独立交叉验证器 `quant_tool_bridge/compare_m3_with_fp32_reference.py`。用户在虚拟机 `m3-int8-contract-v2` 分支粘贴这 4 个文件、`bash build.sh` 重建 `edgequant_tool`、运行 `--mode onnx-weight-export` 生成 `/home/lar/workspace/zorp/quantized_m3/` 全套产物：`int8_weight.bin=136752 B`（与 M2-A 一致）、`float32_bias.bin=488 B`、`quant_params.json` schema_version=2、`quant_report.json` status=success；虚拟机 validator 通过 schema v2，bias=4、graph=10、activations=0、requantization=0。用户拷回主机 `results/stage13/quantized_m3/` 后，主机跑 `validate_int8_contract_v2.py` 输出 `status=incomplete` 但缺口仅剩 activation/requant 2 项；主机跑 `compare_m3_with_fp32_reference.py` 输出 `status=success`，graph 10 step 与 ONNX node 一一对齐、4 个 bias 全部 `bytes_match=true`（用 `np.array_equal` 对照 13-A `results/stage13/initializers/biases/*.npy` 字节级相等）。新增 `docs/stage13a_m3_partial_acceptance_report.md`。下一步进入 M3-4：activation calibration 最小实现，先在主机用 ONNX Runtime 旁路统计每层 abs_max/percentile 并塞回 quant_params.json，再把 bias 从 float32 升级为 int32。
- 2026-06-13，主机 Windows，完成阶段 13-A 最后两项缺口（M3-4 activation calibration + M3-5 requant），13-A 收口。新增 `quant_tool_bridge/apply_activation_calibration.py`：以 `results/stage13/fp32_reference/activation_stats.json` 为 ground truth，对 11 个 activation 按 `abs_max/127` 求对称 int8 scale、对 4 个 Conv/Gemm 求 requant 参数（multiplier=input_scale*weight_scale/output_scale）、把 4 个 bias 用 `input_scale*weight_scale` 升级为 int32 并写出 `int32_bias.bin`。产物在 `results/stage13/quantized_m3_calibrated/`（`quant_params.json`、`int32_bias.bin`=488 B、`int8_weight.bin`=136752 B、`host_calibration_summary.json`）。`validate_int8_contract_v2.py` 对该产物输出 `status=success`：tensor=4、activation=11、bias=4、requant=4、graph=10。requant multiplier 均 <1，int32 bias 无溢出，数值自洽。新增 `docs/stage13a_m3_calibration_report.md`。本步为主机 ground truth，外部 quant-tool 在 VM 实现 M3-4/M3-5 时应对齐本契约。下一步进入阶段 13-B：C++ Runtime 用该 v2 `quant_params.json`（去掉临时 requant）跑 TinyCNN INT8，输出 logits 并与 FP32 对齐，产出中文精度报告。
- 2026-06-13，主机 Windows，完成阶段 13-B 主机侧全部代码与验证（C++ 编译/运行待虚拟机确认）。新增 `quant_tool_bridge/prepare_int8_input.py`（32 样本按 input_scale 量化为 `input_i8.bin`，98304 B）、`quant_tool_bridge/int8_reference_infer.py`（Python INT8 参考前向，与 C++ 整数运算逐位等价）、`quant_tool_bridge/compare_int8_fp32_logits.py`（INT8 vs FP32 对齐）。`runtime_cpp` 扩展：`model_loader.hpp/.cpp` 新增 `QuantBiasInfo`/`RequantInfo`/`write_int8_inference_report`（解析 v2 biases/requantization、加载 int32_bias.bin 与 input_i8.bin、跑完整 TinyCNN INT8 前向），`main.cpp` 新增 `--int8-infer-report/--input-i8/--bias-weights/--inference-sample-count`。requant 口径：`out=clip(round(acc·multiplier),0,127)`、`multiplier=accumulator_scale/output_scale`、层间 scale 链一致、末层 logits 以 accumulator_scale 反量化；取整四舍五入半值远离零。主机 Python 参考结果（C++ 应逐位一致，`combined_logits_checksum=5516080`）：**INT8 vs FP32 top1 一致率 32/32=100%**、logits 最大绝对误差 0.00514、平均 0.00123、INT8 与 FP32 对标签准确率均 9.38%（FakeData，仅工程对照）。修正 13-A requant 的 scale 链：output_scale 取下一加权层 input_scale 而非 pre-ReLU 输出 scale，已重跑 calibration 并保持 v2 契约 `status=success`。新增 `docs/stage13b_int8_alignment_report.md`。下一步：把更新后的 `runtime_cpp` 源码与 calibrated 产物（quant_params.json/int8_weight.bin/int32_bias.bin/input_i8.bin）同步到虚拟机，重建 `int8_infer`，跑 `--int8-infer-report`，拷回 `runtime_int8_inference.json` 后在主机运行 `compare_int8_fp32_logits.py` 确认 C++ 与 Python 参考逐位一致；随后进入阶段 13-C 工具化打包。
- 2026-06-13，Linux 虚拟机，阶段 13-B 正式确认通过。用户干净重建 `int8_infer`（GNU 11.4.0，零 warning/error），运行 `--int8-infer-report` 成功，生成 `~/workspace/zorp/quantized_m3_calibrated/runtime_int8_inference.json`，终端打印 `tensor_count=4`、`weight_size_bytes=136752`、`int8_infer_report=...`，且 **`combined_logits_checksum=5516080`，与主机 Python 参考逐位一致**。证明 C++ Runtime 用 v2 quant_params 跑的完整 TinyCNN INT8 前向与主机参考 bit-exact，最小全过程的真实 INT8 推理已跑通。下一步进入阶段 13-C：把 13-A/13-B 主机脚本整合进 `liteedgeint_cli.py` 统一入口，形成可重复开发版链路与中文汇总打包。
- 2026-06-13，主机 Windows，完成阶段 13-C 并收口阶段 13。扩展 `liteedgeint_cli.py`：新增 `host-pipeline`（按序跑 13-A calibration→v2 契约检查→13-B 量化输入→Python 参考→INT8/FP32 对齐，实测 status=success 全过）、`vm-commands --stage 13b`（输出虚拟机重建+推理命令）、`package`（收集产物与报告到 `results/dev_package/stage13/`，生成 `stage13_manifest.json` 与中文 `stage13_summary.md`）。`stage13-plan` 更新为含每步状态。新增 `docs/stage13c_dev_package_report.md`。至此阶段 13 三步全部完成，最小全过程已实质跑通真实 INT8 推理：13-A v2 契约 status=success；13-B 虚拟机 C++ INT8 完整前向 combined_logits_checksum=5516080、INT8 vs FP32 top1 32/32、logits 最大误差 0.005；13-C 统一入口+可重复打包。后续可在同一入口扩展更大模型与剪枝/蒸馏。
