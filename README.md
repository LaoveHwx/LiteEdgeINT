# LiteEdgeINT

LiteEdgeINT is a compact engineering project for edge inference optimization. It connects PyTorch training, ONNX export, model compression, external quant-tool integration, a small C++ INT8 runtime, ONNX Runtime backend benchmarking, and gem5 CPU-side performance analysis.

The project is split across two real environments:

- Host Windows + Anaconda: PyTorch training, ONNX export, compression experiments, ONNX Runtime CPU/CUDA/OpenVINO comparison.
- Linux VM: external quant-tool invocation, C++ runtime build, GDB debugging, gem5 CPU/cache/memory/pipeline analysis.

gem5 is used only for CPU-side behavior. It is not used to simulate GPU/NPU execution.

## Layout

```text
LiteEdgeINT/
  training/            PyTorch training, datasets, ONNX export
  compression/         PTQ, QAT, pruning, distillation, BN/operator/layout experiments
  benchmark/           ONNX Runtime backend comparison
  quant_tool_bridge/   Scripts that call an external quant-tool in the VM
  runtime_cpp/         Minimal C++ inference runtime scaffold
  gem5_bridge/         gem5 launch and stats parsing helpers
  scripts/             Host and VM setup/run notes
  docs/                Project design and workflow docs
  results/             Generated models, reports, benchmark outputs
```

## Host Quick Start

Create the Conda environment on Windows:

```powershell
conda create -n LiteEdgeINT python=3.10.13 -y
conda activate LiteEdgeINT
python -m pip install --upgrade pip setuptools wheel
pip install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cpu
pip install numpy==1.26.4 onnx==1.16.1 onnxruntime==1.18.1 tqdm==4.66.4 pyyaml==6.0.2
```

Train the first TinyCNN baseline with generated image data:

```powershell
python training/train.py --dataset fake --epochs 1 --output-dir results/baseline
```

Export the checkpoint to ONNX:

```powershell
python training/export_onnx.py --checkpoint results/baseline/tinycnn.pth --output results/baseline/model_fp32.onnx
```

Benchmark ONNX Runtime providers:

```powershell
python benchmark/benchmark_onnxruntime.py --model results/baseline/model_fp32.onnx --output results/onnxruntime/backend_latency.json
```

If you later test CUDA, replace CPU ONNX Runtime with GPU ONNX Runtime:

```powershell
pip uninstall onnxruntime -y
pip install onnxruntime-gpu==1.18.1
```

## VM Quick Start

On the Linux VM, keep gem5 and quant-tool outside this repository. Clone or sync LiteEdgeINT into the VM, then check system tools:

```bash
python3 --version
cmake --version
gdb --version
```

Build the runtime scaffold:

```bash
cd LiteEdgeINT/runtime_cpp
cmake -S . -B build
cmake --build build -j
./build/int8_infer
```

Call an external quant-tool through the bridge script:

```bash
python3 quant_tool_bridge/run_quant_tool.py \
  --quant-tool /home/user/tools/quant-tool \
  --model results/baseline/model_fp32.onnx \
  --calibration data/calibration \
  --output results/quantized
```

Run gem5 only after the C++ workload exists:

```bash
bash gem5_bridge/run_gem5_cpu.sh /path/to/gem5 ./runtime_cpp/build/int8_infer results/gem5
python3 gem5_bridge/parse_stats.py --stats results/gem5/stats.txt --output results/gem5/summary.json
```

## MVP Memory

Day 1: run TinyCNN training on the host.
Day 2: export ONNX and verify it.
Day 3: benchmark ONNX Runtime CPU, then CUDA/OpenVINO if available.
Day 4: add minimal PTQ and BN fusion experiments.
Day 5: send ONNX and calibration data to the VM and call external quant-tool.
Day 6: build and debug C++ runtime with CMake/GDB.
Day 7: run the C++ workload under gem5 and analyze CPI/cache misses.


## 中文翻译

# LiteEdgeINT

LiteEdgeINT 是一个面向边缘推理优化的小型工程项目。它连接了 PyTorch 训练、ONNX 导出、模型压缩、外部量化工具集成、一个小型的 C++ INT8 运行时、ONNX Runtime 后端基准测试，以及 gem5 的 CPU 端性能分析。

该项目分布在两个真实运行环境中：

- 主机（Windows + Anaconda）：用于 PyTorch 训练、ONNX 导出、压缩实验、ONNX Runtime 的 CPU/CUDA/OpenVINO 对比测试。
- Linux 虚拟机（VM）：用于调用外部量化工具、构建 C++ 运行时、GDB 调试、以及使用 gem5 进行 CPU/缓存/内存/流水线分析。

注意：gem5 仅用于 CPU 端行为的模拟，不用于 GPU/NPU 的模拟。

## 目录结构

```text
LiteEdgeINT/
  training/            PyTorch 训练、数据集、ONNX 导出
  compression/         PTQ、QAT、剪枝、蒸馏、BN/算子/布局 实验
  benchmark/           ONNX Runtime 后端对比
  quant_tool_bridge/   用于在 VM 中调用外部量化工具的脚本
  runtime_cpp/         最小化的 C++ 推理运行时框架
  gem5_bridge/         启动 gem5 与解析统计的辅助脚本
  scripts/             主机和 VM 的设置/运行说明
  docs/                项目设计与工作流文档
  results/             生成的模型、报告、基准输出
```

## 主机（Windows）快速开始

在 Windows 上创建 Conda 环境：

```powershell
conda create -n LiteEdgeINT python=3.10.13 -y
conda activate LiteEdgeINT
python -m pip install --upgrade pip setuptools wheel
pip install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cpu
pip install numpy==1.26.4 onnx==1.16.1 onnxruntime==1.18.1 tqdm==4.66.4 pyyaml==6.0.2
```

使用生成的图像数据训练第一个 TinyCNN 基线模型：

```powershell
python training/train.py --dataset fake --epochs 1 --output-dir results/baseline
```

将检查点导出为 ONNX：

```powershell
python training/export_onnx.py --checkpoint results/baseline/tinycnn.pth --output results/baseline/model_fp32.onnx
```

基准测试 ONNX Runtime 提供者：

```powershell
python benchmark/benchmark_onnxruntime.py --model results/baseline/model_fp32.onnx --output results/onnxruntime/backend_latency.json
```

如果之后测试 CUDA，将 CPU 的 ONNX Runtime 替换为 GPU 版本：

```powershell
pip uninstall onnxruntime -y
pip install onnxruntime-gpu==1.18.1
```

## 虚拟机（VM）快速开始

在 Linux VM 上，请将 gem5 和量化工具放在仓库之外。将 LiteEdgeINT 克隆或同步到 VM，然后检查系统工具：

```bash
python3 --version
cmake --version
gdb --version
```

构建运行时框架：

```bash
cd LiteEdgeINT/runtime_cpp
cmake -S . -B build
cmake --build build -j
./build/int8_infer
```

通过桥接脚本调用外部量化工具：

```bash
python3 quant_tool_bridge/run_quant_tool.py \
  --quant-tool /home/user/tools/quant-tool \
  --model results/baseline/model_fp32.onnx \
  --calibration data/calibration \
  --output results/quantized
```

只有在 C++ 工作负载存在后再运行 gem5：

```bash
bash gem5_bridge/run_gem5_cpu.sh /path/to/gem5 ./runtime_cpp/build/int8_infer results/gem5
python3 gem5_bridge/parse_stats.py --stats results/gem5/stats.txt --output results/gem5/summary.json
```

## 最小可行目标（MVP）记要

第 1 天：在主机上运行 TinyCNN 训练。
第 2 天：导出 ONNX 并验证。
第 3 天：基准测试 ONNX Runtime 的 CPU，然后在可用时测试 CUDA/OpenVINO。
第 4 天：添加最小的 PTQ 和 BN 融合实验。
第 5 天：将 ONNX 和校准数据发送到 VM 并调用外部量化工具。
第 6 天：使用 CMake/GDB 构建并调试 C++ 运行时。
第 7 天：在 gem5 下运行 C++ 工作负载并分析 CPI/缓存未命中等指标。

