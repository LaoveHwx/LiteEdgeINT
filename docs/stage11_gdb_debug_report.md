# 阶段 11 GDB 调试报告

生成日期：2026-06-12  
运行位置：Linux 虚拟机 `/home/lar/workspace/zorp`  
主机记录位置：`F:\cangku\LiteEdgeINT`

## 1. 结论

阶段 11 GDB 调试通过。Debug/GDB 下阶段 10-O Runtime 链路能正常运行到 FC2 logits，进程正常退出，Python 参考对比通过，关键 checksum 与阶段 10-O 保持一致。

阶段 11 证明：

- Debug build 下 loader 能读取 `quant_params.json` 和 `int8_weight.bin`。
- GDB 能命中 loader、validation、FC2 logits 报告函数。
- Runtime 在 GDB 下没有 crash 或异常 backtrace。
- FC2 logits smoke 输出与 Python 参考实现一致。

阶段 11 不证明真实完整 INT8 推理精度；activation calibration、bias、真实 requant scale、FP32/ONNX 输出对齐仍留到后续阶段补齐。

## 2. GDB 命中断点

已命中断点：

```text
Breakpoint 1, load_quant_artifacts
Breakpoint 2, validate_quant_artifacts
Breakpoint 3, write_fc2_logits_smoke_report
```

断点位置：

```text
runtime_cpp/src/model_loader.cpp:749
runtime_cpp/src/model_loader.cpp:792
runtime_cpp/src/model_loader.cpp:1673
```

关键参数：

```text
params_path=/home/lar/workspace/zorp/quantized_m2a/quant_params.json
weights_path=/home/lar/workspace/zorp/quantized_m2a/int8_weight.bin
expected_tensor_count=4
expected_weight_size=136752
output_sample_count=12
```

进程结果：

```text
[Inferior 1 (process 67061) exited normally]
```

## 3. 数值对比结果

Python 对比脚本输出：

```text
10-O FC1 后处理到 FC2/logits smoke 一致性检查通过
fc1_sample_count=12
logits_sample_count=10
fc1_checksum=-865567656
fc1_requant_checksum=49060
logits_checksum=253619
```

对比报告：

```text
/home/lar/workspace/zorp/quantized_m2a/runtime_fc2_logits_smoke_gdb_compare.json
```

GDB log：

```text
/home/lar/workspace/zorp/quantized_m2a/stage11_gdb_runtime_10o.log
```

## 4. 阶段 11 通过标准检查

| 检查项 | 结果 |
|---|---|
| Debug build 可运行 | 通过 |
| 命中 `load_quant_artifacts` | 通过 |
| 命中 `validate_quant_artifacts` | 通过 |
| 命中 `write_fc2_logits_smoke_report` | 通过 |
| 进程正常退出 | 通过 |
| Python 参考对比通过 | 通过 |
| `fc1_checksum=-865567656` | 通过 |
| `fc1_requant_checksum=49060` | 通过 |
| `logits_checksum=253619` | 通过 |

## 5. 下一步

进入阶段 12：gem5 CPU/cache/memory/pipeline 分析。

阶段 12 只分析当前稳定 Runtime workload 的系统行为，不宣称最终真实 INT8 性能。运行前需要先确认虚拟机中的 gem5 路径、可用 ISA build 和配置脚本。
