# gem5 CPU 分析笔记

仅使用 gem5 进行 CPU/缓存/内存/流水线分析。第一个工作负载应为 `runtime_cpp/build/int8_infer`。

需要跟踪的指标：

- `simTicks`
- `simInsts`
- 从周期/指令中得出的 CPI
- ICache 缺失
- DCache 缺失
- 内存访问行为
- 分支行为

如果 DCache 缺失较高，请检查循环顺序、连续访问、阻塞、分块和中间写入。如果 CPI 较高，请检查流水线停顿和加载-使用依赖。