# LiteEdgeINT 长期项目记忆

本文档记录必须长期遵守的项目规则。后续即使换对话框，也应先阅读本文件和 `PLAN.md`，再继续工作。

## 1. 项目定位

LiteEdgeINT 是一个边缘轻量化 AI 推理与系统级性能优化项目，目标是跑通：

```text
PyTorch 训练
-> ONNX 导出
-> 主机侧模型压缩与 ONNX Runtime benchmark
-> 虚拟机 quant-tool 量化
-> C++ INT8 Runtime
-> GDB 调试
-> gem5 CPU/cache/memory/pipeline 分析
```

最终目标不是停留在实验脚手架，而是形成一个有现实功能的模型处理工具链：

- 初期先用 TinyCNN 跑通最简单完整链路，保证每一段都可验证、可复现。
- 后续逐步提供量化、剪枝、蒸馏等模型压缩能力。
- 工具化目标是：用户输入模型和必要配置/校准数据，工具输出对应的压缩模型、INT8 权重/参数、部署 Runtime 可读产物、benchmark 与中文报告。
- 主线要服务“可打包、可复现、可交付”的工具形态，不能只堆一次性 smoke、benchmark 或临时脚本。
- 当前阶段 10 内部 smoke 的作用只是降低工程风险，帮助最终工具链补齐 Runtime 消费契约，不得偏离最终工具化目标。

## 2. 运行位置必须先确认

每次执行命令前，必须先确认运行位置：

- 主机 Windows/Anaconda：路径通常是 `F:\cangku\LiteEdgeINT`，Conda 环境是 `HSystem`。
- Linux 虚拟机：路径通常是 `/home/user/LiteEdgeINT`，使用系统 `python3`、`cmake`、`gdb`。

默认分工：

- 主机执行：PyTorch 训练、ONNX 导出、模型压缩、ONNX Runtime CPU/CUDA/OpenVINO benchmark、校准数据准备。
- 虚拟机执行：外部 quant-tool、C++ Runtime 编译、GDB 调试、gem5 分析。

## 3. 实验报告语言

所有实验报告必须使用中文。

- Markdown 报告必须以中文为主。
- JSON 可以保留必要英文机器字段，例如 `provider`、`mean_ms`、`status`，但必须提供中文说明字段或中文总结。
- 后续新增报告、阶段总结、结果解释、路径说明都使用中文。

## 4. 模型规模策略

采用策略 B：

```text
先用 TinyCNN 跑通完整工程链路，再逐步增大模型。
```

当前不要急着换大模型。必须先用 TinyCNN 跑通：

1. 训练
2. ONNX 导出
3. ONNX Runtime benchmark
4. 主机侧压缩试验
5. 校准数据准备
6. 虚拟机 quant-tool
7. C++ Runtime
8. gem5 CPU 分析

全链路稳定后，再按 TinyCNN -> MobileNetV3-Small -> ResNet 的顺序逐步扩大。

## 5. INT8 路线区分

当前主机侧 PTQ 和后续虚拟机 quant-tool 不是同一个层级：

- ONNX Runtime PTQ：主机侧快速实验和对照组，用于验证模型体积、量化兼容性和 ONNX 推理可行性。
- quant-tool + C++ Runtime：最终工程主线，用于生成部署需要的 INT8 权重、scale、zero-point 和 C++ Runtime 可读产物。

最终部署结论以虚拟机 quant-tool + C++ Runtime + gem5 路线为准。

## 6. 外部工具边界

- 不要把 gem5 源码复制进本仓库。
- 不要把 quant-tool 源码复制进本仓库。
- `quant_tool_bridge/` 只保存调用脚本、配置、数据转换和结果解析逻辑。它不是必须同步到虚拟机才能运行 quant-tool；如果用户直接在 VSCode Remote SSH 的虚拟机终端调用 quant-tool，最小只需要模型和校准数据。
- gem5 只用于 CPU/cache/memory/pipeline 分析，不描述为 GPU/NPU 模拟。

## 7. 当前关键事实

- `HSystem` 环境可用。
- PyTorch 2.3.1 可用。
- PyTorch CUDA 可用。
- ONNX Runtime GPU 包已安装。
- CUDA provider 需要预加载 PyTorch CUDA 依赖才能稳定启用；`benchmark_onnxruntime.py` 已处理这一点。
- TinyCNN baseline 已训练。
- FP32 ONNX 已导出。
- ONNX Runtime CPU/CUDA benchmark 已跑过。
- PTQ 动态量化已完成，当前只量化 `MatMul/Gemm`，Conv 保留 FP32。
- BN Fusion 已完成。
- 校准数据已准备，位于 `data/calibration/`。
- 虚拟机中 quant-tool 源码目录已确认：`/home/lar/workspace/EdgeAIquant_toolkit`。
- `build.sh` 显示构建产物路径为 `/home/lar/workspace/EdgeAIquant_toolkit/output`。
- 预期量化工具可执行文件为 `/home/lar/workspace/EdgeAIquant_toolkit/output/bin/edgequant_tool`。
- 配置文件已发现：`/home/lar/workspace/EdgeAIquant_toolkit/config/quant_config.json`。
- `edgequant_tool` 已在虚拟机构建成功。
- `edgequant_tool --help` 当前显示参数：`--size`、`--input`、`--output`。
- `config/quant_config.json` 包含 `model_path`、`calibration_dataset`、`output_path`、`bit_width`、`platform`，但尚未确认程序是否实际读取该配置。
- 用户虚拟机当前最小同步路径为 `/home/lar/workspace/zorp/model_fp32.onnx` 和 `/home/lar/workspace/zorp/calibration/`，不是 `results/baseline/...` 结构。
- 已新增 quant-tool 改进计划：`QUANT_TOOL_IMPROVEMENT_PLAN.txt`。
- 已手动试跑 `edgequant_tool --input /home/lar/workspace/zorp/model_fp32.onnx --output /home/lar/workspace/zorp/quantized/model_fp32_edgequant.int8`。
- 试跑结果：工具读取 0 个元素，输出文件大小为 0，说明当前 edgequant_tool 并未真正解析 ONNX 模型。
- 已查看源码：`src/main/quant_tool_main.cpp` 使用 `std::ifstream in(args.input_file); float val; while (in >> val) tensor.push_back(val);`，说明 `--input` 期望的是文本 float 张量，不是 ONNX。
- `config/quant_config.json` 当前没有在 `args_parser.cpp` 或 `quant_tool_main.cpp` 中被读取。
- 结论：现有 edgequant_tool 是张量量化 demo，不是完整 ONNX + calibration -> INT8 权重/参数工具。后续若要满足 LiteEdgeINT 工程主线，必须做最小必要改造。
- 外部 quant-tool 的 M1 最小工程接口改造已完成，已打 tag：`v0.1.0-m1`。
- M1 后的 `edgequant_tool` 已支持 `--model`、`--calibration`、`--output-dir`、`--bit-width`、`--platform`，并能生成 `quant_report.json`。
- M1 真实边界：当前只生成检查报告和明确错误边界，`status == "unsupported"` 且 `onnx_supported == false`；尚不能生成 Runtime 可消费的真实 INT8 权重。
- `quant_tool_bridge/run_quant_tool.py` 已改为调用 M1 CLI，并校验 `/home/lar/workspace/zorp/quantized/quant_report.json`。
- 用户已在虚拟机直接运行 M1 quant-tool 命令成功，生成 `/home/lar/workspace/zorp/quantized/quant_report.json`，报告内容符合预期：`status` 为 `unsupported`、`onnx_supported` 为 `false`、`calibration_manifest_exists` 为 `true`、`calibration_sample_count` 为 32。
- 用户已在虚拟机运行 LiteEdgeINT bridge 成功：`python3 quant_tool_bridge/run_quant_tool.py ...`，bridge 已确认 M1 边界，并生成 `/home/lar/workspace/zorp/quantized/quant_tool_bridge_summary.json`。
- 外部 quant-tool M2-A 已完成真实能力：ONNX initializer float32 weight -> per-tensor symmetric int8 -> `int8_weight.bin` + `quant_params.json`。
- M2-A 成功基线：`status=success`，权重 tensor 数量为 4，`int8_weight.bin` 大小为 136752 bytes，contract validator 已通过。
- M2-A 真实产物目录为 `/home/lar/workspace/zorp/quantized_m2a/`，包含 `quant_report.json`、`int8_weight.bin`、`quant_params.json`。
- M2-A `quant_params.json` 的 tensor schema 使用 `tensors` 列表；offset 字段名为 `offset_bytes`，dtype 字段名为 `data_type`。
- M2-A 尚未完成：bias 量化、activation calibration、per-channel 量化、Runtime 加载执行、真实推理正确性验证。
- `quant_tool_bridge/validate_quant_artifacts.py` 已新增为 M2-B 只读验证器，只检查 `quant_params.json` 和 `int8_weight.bin` 的 offset/size/shape/总字节契约，不做推理、不接 C++ kernel。
- 用户已在虚拟机运行 M2-B 只读验证成功，tensor 数量为 4，权重总字节数为 136752，报告路径为 `/home/lar/workspace/zorp/quantized_m2a/artifact_validation_report.json`。
- `runtime_cpp/` 已进入阶段 10-A：C++ Runtime loader 只读加载。代码已支持 `--params`、`--weights`、`--report`、`--expected-tensor-count`、`--expected-weight-size-bytes`，只读解析和校验 M2-A 产物，不执行推理。
- 用户已在虚拟机完成阶段 10-A：C++ Runtime loader 编译成功，运行成功，生成 `/home/lar/workspace/zorp/quantized_m2a/runtime_loader_report.json`，报告 `status=success`、tensor 数量为 4、权重总字节数为 136752。
- `quant_tool_bridge/compare_runtime_reports.py` 已新增为阶段 10-B 对比脚本，用于比较 Python M2-B `artifact_validation_report.json` 与 C++ `runtime_loader_report.json` 是否一致。
- 用户已在虚拟机完成阶段 10-B：Python M2-B 报告与 C++ Runtime loader 报告一致性检查通过，生成 `/home/lar/workspace/zorp/quantized_m2a/runtime_report_compare.json`，tensor 数量为 4，权重总字节数为 136752。
- `runtime_cpp/` 已进入阶段 10-C：C++ Runtime 权重切片 smoke。`int8_infer` 新增 `--slice-smoke-report` 和 `--slice-sample-count`，用于输出每个 tensor 的前几个 int8 值、min/max、checksum；仍不执行推理。
- 用户已在虚拟机完成阶段 10-C：C++ Runtime 权重切片 smoke 成功，生成 `/home/lar/workspace/zorp/quantized_m2a/runtime_weight_slice_smoke.json`，tensor 数量为 4，combined checksum 为 -46974443006。
- `quant_tool_bridge/compare_weight_slice_smoke.py` 已新增为阶段 10-D 脚本，用于 Python 独立切片 `int8_weight.bin` 并与 C++ `runtime_weight_slice_smoke.json` 对比。
- 用户已在虚拟机完成阶段 10-D：Python 与 C++ 权重切片内容一致性检查通过，生成 `/home/lar/workspace/zorp/quantized_m2a/runtime_weight_slice_compare.json`；tensor 数量为 4，权重总字节数为 136752，combined checksum 为 -46974443006，所有 tensor 的 shape/offset/size/first_values/min/max/checksum 均一致。
- `runtime_cpp/` 已进入阶段 10-EF：C++ Runtime 单算子 + 单层小子图 kernel smoke。`int8_infer` 新增 `--kernel-smoke-report` 和 `--kernel-output-sample-count`，覆盖 conv1、conv2、fc1、fc2 四个真实权重 smoke。
- `quant_tool_bridge/compare_kernel_smoke.py` 已新增为阶段 10-EF 对比脚本，用于 Python 参考计算对比 C++ kernel smoke 输出。
- 用户已在虚拟机完成阶段 10-EF：`runtime_kernel_smoke_compare.json` 显示 `status=success`、`operation_count=4`、`combined_output_checksum=-17251304`，并且 `operation_set_match`、`operation_metadata_match`、`operation_outputs_match`、`combined_output_checksum_match` 全部为 true。
- `runtime_cpp/` 已进入阶段 10-G：Runtime 执行计划 skeleton。`int8_infer` 新增 `--execution-plan-report`，用于输出 TinyCNN 的层顺序、权重映射、当前可执行边界和阻塞项。
- `quant_tool_bridge/validate_runtime_plan.py` 已新增为阶段 10-G 验证脚本，用于检查 C++ 执行计划报告是否与 `quant_params.json` 中的 4 个真实 INT8 权重一致。
- 用户已在虚拟机完成阶段 10-G：`runtime_execution_plan_validation.json` 验证通过，`execution_step_count=14`，`weighted_step_count=4`。
- 阶段 10-G 当前边界：已证明 Runtime 执行计划 skeleton 与 4 个真实 INT8 权重映射一致；仍不代表完整模型推理或性能结论。
- `runtime_cpp/` 已进入阶段 10-H：Runtime 形状/布局与 feature map skeleton。`int8_infer` 新增 `--shape-layout-report`，用于输出 TinyCNN 每层 input/output shape 与 layout。
- `quant_tool_bridge/validate_shape_layout.py` 已新增为阶段 10-H 验证脚本，用于检查 C++ shape/layout 报告是否与 TinyCNN 结构和 `quant_params.json` 权重 shape 一致。
- 用户已在虚拟机完成阶段 10-H：`runtime_shape_layout_validation.json` 验证通过，`step_count=14`，`weighted_step_count=4`，`flatten_elements=2048`。
- 阶段 10-H 当前边界：已证明 Runtime shape/layout skeleton 与 TinyCNN 结构和 4 个真实 INT8 权重 shape 一致；仍不代表完整 feature map 推理或性能结论。
- 10-H 编译时曾出现 `ShapeLayoutStep::note` 缺初始化 warning；主机源码已修复 `classifier.0 flatten` 的 `runtime_status` 字段，用户已在虚拟机 clean build 重跑确认 warning 消失。
- `runtime_cpp/` 已进入阶段 10-I：Runtime feature map dry-run skeleton。`int8_infer` 新增 `--feature-dry-run-report`，用于输出 batch=1 的 feature map buffer、layout、dtype、分配字节数和 step 读写关系。
- `quant_tool_bridge/validate_feature_dry_run.py` 已新增为阶段 10-I 验证脚本，用于检查 C++ dry-run 报告中的 buffer、step、真实权重引用和内存估算是否自洽。
- 用户已在虚拟机完成阶段 10-I：`runtime_feature_dry_run_validation.json` 验证通过，`step_count=14`，`buffer_count=8`，`allocated_activation_bytes=33896`，`estimated_accumulator_scratch_bytes=98600`。
- 阶段 10-I 当前边界：已证明 Runtime feature map buffer dry-run、读写关系、真实权重引用和内存估算自洽；仍不执行真实 Conv/Pool/Gemm 数值计算，不代表完整推理或性能结论。
- `runtime_cpp/` 已进入阶段 10-J：Runtime Conv1 full feature map 数值 smoke。`int8_infer` 新增 `--conv1-feature-smoke-report` 和 `--feature-output-sample-count`。
- `quant_tool_bridge/compare_conv1_feature_smoke.py` 已新增为阶段 10-J 对比脚本，用于 Python 参考实现对比 C++ Conv1 full feature map 输出。
- 用户已在虚拟机完成阶段 10-J：`runtime_conv1_feature_smoke_compare.json` 验证通过，`output_count=16384`，`sample_count=12`，`output_checksum=-1194969960`。
- 阶段 10-J 当前边界：已证明 C++ Runtime Conv1 full feature map 数值输出与 Python 参考一致；只覆盖 Conv1，不包含 BN/ReLU/Pool/后续层，不代表完整模型推理、精度结论或性能结论。
- `runtime_cpp/` 已进入阶段 10 内部检查点 10-K：Conv1 后处理与 Pool1 小链路 smoke。`int8_infer` 新增 `--conv1-postprocess-smoke-report`。
- `quant_tool_bridge/compare_conv1_postprocess_smoke.py` 已新增为 10-K 对比脚本，用于 Python 参考实现对比 C++ Conv1 -> ReLU -> 临时 requant -> Pool1 输出。
- 用户已在虚拟机完成阶段 10-K：`runtime_conv1_postprocess_smoke_compare.json` 验证通过，`sample_count=12`，`conv1_checksum=-1194969960`，`pool1_checksum=224758500`。
- 阶段 10-K 当前边界：已证明 C++ Runtime Conv1 -> ReLU -> 临时 requant -> Pool1 输出与 Python 参考一致；10-K 使用临时 activation requant 规则，不代表真实 activation calibration、完整模型推理、精度结论或性能结论。
- `runtime_cpp/` 已进入阶段 10 内部检查点 10-L：Pool1 -> Conv2 full feature map 数值 smoke。`int8_infer` 新增 `--conv2-feature-smoke-report`。
- `quant_tool_bridge/compare_conv2_feature_smoke.py` 已新增为 10-L 对比脚本，用于 Python 参考实现对比 C++ Conv1 -> ReLU -> 临时 requant -> Pool1 -> Conv2 输出。
- 用户已在虚拟机完成阶段 10-L：`runtime_conv2_feature_smoke_compare.json` 验证通过，`sample_count=12`，`pool1_checksum=224758500`，`conv2_checksum=134758945908`。
- 阶段 10-L 当前边界：已证明 C++ Runtime Pool1 -> Conv2 full feature map 输出与 Python 参考一致；仍使用临时 activation requant 规则，不代表真实 activation calibration、完整模型推理、精度结论或性能结论。
- `runtime_cpp/` 已进入阶段 10 内部检查点 10-M：Conv2 后处理、Pool2 与 Flatten smoke。`int8_infer` 新增 `--conv2-postprocess-smoke-report`。
- `quant_tool_bridge/compare_conv2_postprocess_smoke.py` 已新增为 10-M 对比脚本，用于 Python 参考实现对比 C++ Conv2 -> ReLU -> 临时 requant -> Pool2 -> Flatten 输出。
- 用户已在虚拟机完成阶段 10-M：`runtime_conv2_postprocess_smoke_compare.json` 验证通过，`sample_count=12`，`conv2_checksum=134758945908`，`pool2_checksum=85371320`，`flatten_checksum=85371320`。
- 阶段 10-M 当前边界：已证明 C++ Runtime Conv2 -> ReLU -> 临时 requant -> Pool2 -> Flatten 输出与 Python 参考一致；仍使用临时 activation requant 规则，不代表真实 activation calibration、完整模型推理、精度结论或性能结论。
- `runtime_cpp/` 已完成阶段 10 内部检查点 10-N：Flatten -> FC1/GEMM smoke。`int8_infer` 已支持 `--fc1-feature-smoke-report`。
- `quant_tool_bridge/compare_fc1_feature_smoke.py` 已新增为 10-N 对比脚本，用于 Python 参考实现对比 C++ Flatten -> FC1/GEMM 输出。
- 用户已在虚拟机完成阶段 10-N：`runtime_fc1_feature_smoke_compare.json` 验证通过，`sample_count=12`，`flatten_checksum=85371320`，`fc1_checksum=-865567656`。
- 阶段 10-N 当前边界：已证明 C++ Runtime 能把 Flatten 2048 维 int8 activation 接入真实 FC1 int8 权重并执行 GEMM；仍使用临时 activation requant 规则且不包含 bias，不代表真实 activation calibration、完整模型推理、精度结论或性能结论。
- `runtime_cpp/` 已完成阶段 10 内部检查点 10-O：FC1 后处理到 FC2/logits smoke。`int8_infer` 已支持 `--fc2-logits-smoke-report`。
- `quant_tool_bridge/compare_fc2_logits_smoke.py` 已新增为 10-O 对比脚本，用于 Python 参考实现对比 C++ FC1 -> ReLU -> 临时 requant -> FC2/logits 输出。
- 用户已在虚拟机完成阶段 10-O：`runtime_fc2_logits_smoke_compare.json` 验证通过，`fc1_sample_count=12`，`logits_sample_count=10`，`fc1_checksum=-865567656`，`fc1_requant_checksum=49060`，`logits_checksum=253619`。
- 阶段 10-O 当前边界：已证明 C++ Runtime 能把 FC1 输出经临时 ReLU/requant 接入真实 FC2 int8 权重并生成 10 维 logits；仍使用临时 activation requant 规则且不包含 bias，不代表真实 activation calibration、完整模型推理、精度结论或性能结论。

## 8. 当前阶段

阶段编号规则：

- 项目主阶段仍然是 `10 -> 11 -> 12 -> 13`。
- `10-A`、`10-B` 等带字母的编号是阶段 10 内部的细分验收点，不是新增项目主阶段。
- 这些内部编号对应此前说的“完整 TinyCNN INT8 路径前的缺口补齐”，用于逐项验证 loader、权重切片、kernel、执行计划、shape/layout、feature map、卷积数值链路和后处理边界。
- 后续沟通默认按主阶段表达；需要定位具体 Runtime 产物时，才使用 `10-A`、`10-B` 这类内部编号。

当前处于：

```text
主阶段 10 进行中：完整 TinyCNN INT8 路径前的 Runtime 缺口补齐
阶段 12 gem5 分析已通过：X86 gem5 能运行固定 10-O workload，已获得 CPI、ICache/DCache miss 和 miss rate；下一步进入阶段 13 真实 INT8 推理补齐
```

下一步重点：

1. 用户已把最小必要文件复制到虚拟机 `/home/lar/workspace/zorp`。
2. quant-tool M1 已完成，源码目录为 `/home/lar/workspace/EdgeAIquant_toolkit`。
3. 当前 bridge 固化命令为：`edgequant_tool --model /home/lar/workspace/zorp/model_fp32.onnx --calibration /home/lar/workspace/zorp/calibration --output-dir /home/lar/workspace/zorp/quantized --bit-width 8 --platform cpu`。
4. M2-A 已生成真实 `int8_weight.bin` 和 `quant_params.json`，并已进入 C++ Runtime 分阶段消费验证。
5. M2-B 已通过，`artifact_validation_report.json` 已生成。
6. 阶段 10-A 已通过，`runtime_loader_report.json` 已生成。
7. 阶段 10-B 已通过，`runtime_report_compare.json` 已生成。
8. 阶段 10-C 已通过，`runtime_weight_slice_smoke.json` 已生成。
9. 阶段 10-D 已通过，`runtime_weight_slice_compare.json` 已生成。
10. 阶段 10-EF 已通过，`runtime_kernel_smoke.json` 和 `runtime_kernel_smoke_compare.json` 均已生成。
11. 阶段 10-G 已通过，`runtime_execution_plan.json` 和 `runtime_execution_plan_validation.json` 均已生成。
12. 阶段 10-H 已通过，`runtime_shape_layout_report.json` 和 `runtime_shape_layout_validation.json` 均已生成。
13. 阶段 10-H warning-clean 已确认，`runtime_loader_report_10h_clean.json` 和 `runtime_shape_layout_report_clean.json` 均已生成。
14. 阶段 10-I 已通过，`runtime_feature_dry_run_report.json` 和 `runtime_feature_dry_run_validation.json` 均已生成。
15. 阶段 10-J 已通过，`runtime_conv1_feature_smoke.json` 和 `runtime_conv1_feature_smoke_compare.json` 均已生成。
16. 阶段 10-K 已通过，`runtime_conv1_postprocess_smoke.json` 和 `runtime_conv1_postprocess_smoke_compare.json` 均已生成。
17. 阶段 10-L 已通过，`runtime_conv2_feature_smoke.json` 和 `runtime_conv2_feature_smoke_compare.json` 均已生成。
18. 阶段 10-M 已通过，`runtime_conv2_postprocess_smoke.json` 和 `runtime_conv2_postprocess_smoke_compare.json` 均已生成。
19. 阶段 10-N 已通过，`runtime_fc1_feature_smoke.json` 和 `runtime_fc1_feature_smoke_compare.json` 均已生成；验证输出确认：`sample_count=12`，`flatten_checksum=85371320`，`fc1_checksum=-865567656`。
20. 阶段 10-O 已通过，`runtime_fc2_logits_smoke.json` 和 `runtime_fc2_logits_smoke_compare.json` 均已生成；验证输出确认：`fc1_sample_count=12`，`logits_sample_count=10`，`fc1_checksum=-865567656`，`fc1_requant_checksum=49060`，`logits_checksum=253619`。
21. 阶段 10 收口报告已生成：`docs/stage10_runtime_smoke_report.md`，并在 `results/runtime_cpp/stage10_runtime_smoke_report.md` 保留实验结果副本。报告明确当前 TinyCNN INT8 Runtime 已跑到 logits，但仍缺真实 activation calibration、bias、requant scale、真实输入/输出对齐和精度验证。
22. 阶段 11 GDB 调试已通过：`load_quant_artifacts`、`validate_quant_artifacts`、`write_fc2_logits_smoke_report` 三个断点均命中，进程正常退出，Python 对比通过。
23. 阶段 11 报告已生成：`docs/stage11_gdb_debug_report.md`。关键 checksum 保持 `fc1=-865567656`、`fc1_requant=49060`、`logits=253619`。
24. 阶段 12 gem5 主机侧准备已完成：`docs/stage12_gem5_analysis_guide.md` 已生成，`scripts/run_stage12_gem5_probe_on_vm.sh` 已新增，`gem5_bridge/run_gem5_cpu.sh` 已改为自动探测 `build/*/gem5.opt` 并支持 workload 参数。
25. 阶段 12 gem5 分析已通过：`stats.txt` 已生成，summary 包含 `sim_ticks=61169782000.0`、`sim_insts=55830037.0`、`cpu_cycles=122339962.0`、`cpi=2.191292869822028`。
26. 阶段 12 cache 指标已获得：`icache_misses=140259.0`、`dcache_misses=80415.0`、`icache_miss_rate=0.0019045946099316667`、`dcache_miss_rate=0.0036950365892020843`。`docs/stage12_gem5_analysis_report.md` 已更新。下一步进入阶段 13：真实 INT8 推理补齐。

## 9. 重要产物路径

主机侧已有产物：

- 基线 checkpoint：`results/baseline/tinycnn.pth`
- FP32 ONNX：`results/baseline/model_fp32.onnx`
- ONNX 导出报告：`results/baseline/onnx_check_report.md`
- 后端 benchmark：`results/onnxruntime/backend_latency.json`
- 后端对比报告：`results/onnxruntime/backend_compare_report.md`
- PTQ ONNX：`results/compressed/model_dynamic_int8.onnx`
- PTQ 报告：`results/compressed/ptq_report.json`
- BN Fusion ONNX：`results/compressed/model_bn_fused.onnx`
- BN Fusion 报告：`results/compressed/bn_fusion_report.json`
- 校准数据目录：`data/calibration/`
- 校准报告：`data/calibration/calibration_report.md`

## 10. 接手工作顺序

换对话框后，先执行以下阅读顺序：

1. 读 `AGENTS.md`。
2. 读 `PLAN.md`。
3. 看 `git status --short`。
4. 确认本次命令运行位置是主机还是虚拟机。
5. 再继续下一阶段。

## 11. 进度记录规则

每次完成一组任务后，必须像记笔记和日志一样更新项目文档：

- 更新 `PLAN.md` 的当前状态、已完成内容、未解决问题和下一步计划。
- 在 `PLAN.md` 的“进度日志”中追加一条记录，写明日期、运行位置、完成内容、产物路径、发现的问题和下一步。
- 如果任务改变了长期规则、项目边界、环境约定、模型策略或报告规范，必须同步更新 `AGENTS.md`。
- 不依赖聊天上下文记忆；跨对话继续工作时，以 `AGENTS.md` 和 `PLAN.md` 为准。
 
## 12. 阶段 13 执行约定

阶段 13 已开始，目标是从阶段 10 的 smoke 链路转向真实 INT8 推理补齐和开发版工具化。

阶段 13 不再拆成过多小编号，默认按三步推进：

1. `13-A`：真实 INT8 契约补齐，包括 activation calibration、bias、真实 requant scale、`quant_params.json` v2 契约和 Runtime 消费字段。
2. `13-B`：真实推理对齐，包括 FP32 ONNX Runtime logits、INT8 Runtime logits、误差/top1 对齐和中文精度报告。
3. `13-C`：开发版工具化与可重复打包，包括统一入口、虚拟机命令生成、产物校验和中文汇总报告。

当前采用“开发版可重复打包”策略，不做最终发布版。后续 quant-tool、Runtime、剪枝、蒸馏等能力增强时，应扩展同一套入口和契约，不推倒重来。

阶段 13 已新增主机侧骨架：

- `docs/stage13_true_int8_contract.md`：真实 INT8 推理补齐计划和 `quant_params.json` v2 草案。
- `quant_tool_bridge/validate_int8_contract_v2.py`：检查当前 `quant_params.json` 距离 v2 契约还缺什么。
- `liteedgeint_cli.py`：开发版统一入口骨架，可输出阶段计划、虚拟机命令和开发版运行计划。
- 用户已在虚拟机运行阶段 13-A v2 契约检查，结果符合预期：当前 M2-A 产物 `status=incomplete`，缺少 activation scale/calibration、requant 参数、Runtime graph/layer 映射和 bias tensor/量化信息。
- 阶段 13-A 缺口报告已生成：`docs/stage13a_contract_gap_report.md`。
- 阶段 13-A quant-tool 源码信息提取报告已生成：`docs/stage13a_quant_tool_source_review.md`。
- quant-tool M3 最小改造计划已生成：`QUANT_TOOL_M3_MINIMAL_PLAN.txt`。后续可复制到 `/home/lar/workspace/EdgeAIquant_toolkit` 作为外部 quant-tool 仓库的执行任务书。
- 已确认 quant-tool M2-A 只用 `node.inputs[1]` 导出权重，`quant_params.json` 中 tensor `role` 硬编码为 `weight`；不会读取 `node.inputs[2]` 的 bias。权重量化 scale 为 `max_abs/127`，量化为 `round(value/scale)` 后 clamp 到 `[-127,127]`。
- 已修正旧记录"TinyCNN Conv 层 bias=False"。BN fusion 折进 Conv 之后，`results/baseline/model_fp32.onnx` 现含 8 个 initializer：4 个 weight（`onnx::Conv_30`、`onnx::Conv_33`、`classifier.1.weight`、`classifier.3.weight`）和 4 个 bias（`onnx::Conv_31`、`onnx::Conv_34`、`classifier.1.bias`、`classifier.3.bias`）。M3 改造必须读 `node.inputs[2]` 才能完整覆盖 bias。
- 已新增主机端独立工具：`quant_tool_bridge/extract_onnx_initializers.py` 把 8 个 initializer 落到 `results/stage13/initializers/`（含 `index.json`、`weights/*.npy`、`biases/*.npy`），用于给 quant-tool M3 改造做独立 ground truth。
- 已新增主机端 FP32 参考工具：`quant_tool_bridge/generate_fp32_reference.py` 用 ONNX Runtime 在全部 32 个校准样本上跑 FP32 推理，导出 11 个 activation 的 min/max/abs_max/percentiles 和 `[32,10]` logits 到 `results/stage13/fp32_reference/`，包含 `activation_stats.json`、`fp32_logits.npy/.json`、逐样本 `per_sample/*.npz`。
- 当前 FP32 top1 准确率 9.38%（接近随机基线 10%），符合 FakeData 训练预期，仅作为 13-B FP32 vs INT8 对齐的工程对照，不代表真实模型精度。
- 阶段 13-A 主机端独立产物报告已生成：`docs/stage13a_fp32_reference_report.md`。
- quant-tool M3-2 / M3-3 已完成并通过主机端独立交叉验证。`quant_params.json` 已升到 schema_version=2，新增 `biases`（float32，488 B）、`graph`（10 step，与 ONNX node 1:1）、`activations: []`、`requantization: []`、`schema_status` 字段；`int8_weight.bin` 仍是 136752 B 与 M2-A 完全一致。bias 当前以 float32 形式落盘且 `status=pending_activation_scale`，等 M3-4 拿到真实 input_scale 后再升级为 int32。
- 主机端独立交叉验证器 `quant_tool_bridge/compare_m3_with_fp32_reference.py` 用 `np.array_equal` 对照主机 13-A 的 `results/stage13/initializers/biases/*.npy`，确认 quant-tool 输出的 4 个 bias 字节级一致；graph 10 step 与 ONNX 模型 node 列表逐项匹配。验收报告：`docs/stage13a_m3_partial_acceptance_report.md`。
- M3 quant-tool 改造文件草案存放在 `quant_tool_bridge/m3_patches/`，包含 `onnx_weight_exporter.h/.cpp`、`quant_tool_main.cpp`、`validate_m2_artifact_contract.py` 完整新版本，已粘贴到虚拟机 `m3-int8-contract-v2` 分支。M2 validator 现兼容 schema v1 与 v2。
- 阶段 13-A 缺口已从 4 项收敛到 2 项：仅剩 activation calibration（M3-4）和真实 requant 参数（M3-5）。M3-4 计划走主机 ONNX Runtime 旁路实现，使用 `results/stage13/fp32_reference/activation_stats.json` 已有的 abs_max/percentile 作为 ground truth。
- 阶段 13-A 已收口：M3-4/M3-5 由主机脚本 `quant_tool_bridge/apply_activation_calibration.py` 旁路补齐。产物在 `results/stage13/quantized_m3_calibrated/`，`quant_params.json` 已过 v2 契约 `status=success`（tensor=4、activation=11、bias=4、requant=4、graph=10）。口径：全部 per-tensor 对称量化、zero_point=0；activation scale=abs_max/127；requant multiplier=input_scale*weight_scale/output_scale；bias_int32=round(bias_fp32/(input_scale*weight_scale))；末层 logits 保留 int32 以 output_scale 反量化。该产物为主机 ground truth，外部 quant-tool 在 VM 实现 M3-4/M3-5 时须对齐此契约。新增 `docs/stage13a_m3_calibration_report.md`。下一步进入阶段 13-B 真实推理对齐。
- 阶段 13-B 主机侧已完成并验证（C++ 编译/运行待虚拟机确认）：C++ Runtime 用 v2 quant_params 跑完整 TinyCNN INT8 前向并与 FP32 对齐。新增主机脚本 `prepare_int8_input.py`、`int8_reference_infer.py`、`compare_int8_fp32_logits.py`；`runtime_cpp` 新增 `write_int8_inference_report` 与 CLI `--int8-infer-report/--input-i8/--bias-weights/--inference-sample-count`。requant 口径：`out=clip(round(acc·multiplier),0,127)`、层间 scale 链衔接、末层 logits 以 accumulator_scale 反量化、取整半值远离零。主机 Python 参考（C++ 应逐位一致，combined_logits_checksum=5516080）：INT8 vs FP32 top1 一致率 32/32、logits 最大误差 0.00514、INT8/FP32 对标签准确率均 9.38%（FakeData 仅工程对照）。13-A requant 已修正为 output_scale=下一加权层 input_scale 以保证 scale 链一致。新增 `docs/stage13b_int8_alignment_report.md`。calibrated 产物在 `results/stage13/quantized_m3_calibrated/`（quant_params.json/int8_weight.bin/int32_bias.bin/input_i8.bin）。下一步：同步到虚拟机重建 `int8_infer`、跑推理、拷回报告在主机对齐，再进入阶段 13-C 工具化打包。
- 阶段 13-B 已在虚拟机正式确认：`int8_infer` 干净重建零 warning，`runtime_int8_inference.json` 的 `combined_logits_checksum=5516080` 与主机 Python 参考逐位一致，C++ 完整 TinyCNN INT8 前向 bit-exact。最小全过程的真实 INT8 推理已跑通。下一步阶段 13-C：整合 `liteedgeint_cli.py` 统一入口（host-pipeline / vm-commands 13b / package）形成可重复开发版链路。
- 阶段 13-C 已完成，阶段 13 收口。`liteedgeint_cli.py` 现支持 `stage13-plan`、`host-pipeline`（按序跑 13-A/13-B 主机脚本，实测 status=success）、`vm-commands --stage 13a|13b`、`package`（产物收集+中文汇总到 `results/dev_package/stage13/`）。新增 `docs/stage13c_dev_package_report.md`。最小全过程（训练→ONNX→压缩/benchmark→quant-tool→C++ INT8 Runtime→GDB→gem5）已实质跑通真实 INT8 推理。后续工具链增强（更大模型、剪枝、蒸馏）在同一入口与 v2 契约上扩展，不推倒重来。
