# 阶段 12 gem5 CPU 分析报告

生成日期：2026-06-13  
运行位置：Linux 虚拟机 `/home/lar/workspace/zorp`  
gem5 路径：`/home/lar/gem/gem5`  
gem5 二进制：`/home/lar/gem/gem5/build/X86/gem5.opt`

## 1. 当前结论

阶段 12 gem5 CPU/cache/memory 基础分析已通过。gem5 X86 build 已能运行阶段 10-O/11 固定的 C++ Runtime workload，并生成 `stats.txt` 和 summary。第二次启用 `--caches` 后，已经获得 ICache/DCache miss 和 miss rate。

当前已确认：

- X86 gem5 可用。
- Release workload 可编译。
- 原生 10-O Runtime 对比通过。
- gem5 能启动并运行 workload。
- `stats.txt` 已生成。
- summary 已生成基础 CPU 指标和 cache 指标。

阶段 12 当前仍不代表最终真实 INT8 性能结论，因为 workload 仍是阶段 10-O smoke，使用临时 requant、无 bias、无真实 activation calibration。

## 2. 已生成产物

```text
results/gem5/stage12_runtime_10o/stats.txt
results/gem5/stage12_runtime_10o_summary.json
results/gem5/stage12_runtime_10o_caches/stats.txt
results/gem5/stage12_runtime_10o_caches_summary.json
/home/lar/workspace/zorp/quantized_m2a/runtime_fc2_logits_smoke_12_native_compare.json
```

## 3. 基础指标与 Cache 指标

```json
{
  "sim_ticks": 61169782000.0,
  "sim_insts": 55830037.0,
  "cpu_cycles": 122339962.0,
  "dcache_demand_misses": 76566.0,
  "dcache_misses": 80415.0,
  "dcache_demand_accesses": 21758886.0,
  "dcache_accesses": 21762978.0,
  "icache_demand_misses": 140259.0,
  "icache_misses": 140259.0,
  "icache_demand_accesses": 73642443.0,
  "icache_accesses": 73642443.0,
  "cpi": 2.191292869822028,
  "icache_miss_rate": 0.0019045946099316667,
  "dcache_miss_rate": 0.0036950365892020843
}
```

## 4. 解释

当前 CPI 约为 `2.19`，说明该 smoke workload 在当前 gem5 配置下平均每条指令消耗约 2.19 个周期。

Cache 指标：

- ICache miss rate 约为 `0.190%`。
- DCache miss rate 约为 `0.370%`。
- 两个 miss rate 都不高，当前 smoke workload 的主要瓶颈暂时不能直接归因于 cache miss。
- 由于 workload 仍是合成输入和临时 requant 的工程 smoke，以上指标只用于阶段性系统行为记录，不作为最终优化结论。

## 5. 下一步

阶段 12 已完成当前 smoke workload 的基础 gem5 分析。下一步进入阶段 13：真实 INT8 推理补齐。

阶段 13 重点不再继续增加 smoke，而是补齐真实 INT8 推理缺口：activation calibration、bias、真实 requant scale、FP32/ONNX 输出对齐和真实输入精度验证。
