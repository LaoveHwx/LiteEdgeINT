# gem5 CPU 分析

gem5 用于 CPU/缓存/内存/流水线分析。在这个项目中，它不是 GPU/NPU 模拟器。

在运行时存在后运行：

```bash
bash gem5_bridge/run_gem5_cpu.sh /path/to/gem5 ./runtime_cpp/build/int8_infer results/gem5
python3 gem5_bridge/parse_stats.py --stats results/gem5/stats.txt --output results/gem5/summary.json
```

优化循环：

- 高 ICache 未命中：减少分支，内联热点函数，简化热点代码布局。
- 高 DCache 未命中：改进连续访问，改变循环顺序，使用阻塞/分块。
- 高 CPI：检查停滞、加载-使用依赖和内存等待。
- 高延迟但缓存未命中率低：检查运算符数学、SIMD、INT8 内核和融合。