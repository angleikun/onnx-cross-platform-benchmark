# ONNX 跨平台部署对比 Demo

在 WSL2 Ubuntu 22.04 上对 YOLOv8n NEU-DET INT8 ONNX 模型做推理基准测试，与 Windows 11 端做严格对比，验证 ONNX 模型跨平台部署的延迟差异。

## 实验背景

主项目（[metal-defect-detection](https://github.com/angleikun/metal-defect-detection)）的 Day 6 在 Windows 端完成了 YOLOv8n 的 ONNX FP32/INT8 量化，并得出"INT8 在 AMD Zen 3+ 上慢于 FP32"的结论。本 demo 把同一组模型搬到 WSL2 Linux 端，验证跨平台延迟一致性。

## 关键发现

**同一硬件、同一 ORT 版本（1.23.2）、同一脚本、同一输入图片**，仅操作系统层不同，INT8 vs FP32 的延迟方向相反：

| 平台 | FP32 mean | INT8 mean | INT8 / FP32 |
|---|---|---|---|
| Windows 11 | 109.55 ms | 117.92 ms | **1.08x 慢** |
| WSL2 Ubuntu 22.04 | 119.09 ms | 113.04 ms | **0.95x 快** |

**根因推测**：ONNX Runtime Windows wheel 与 manylinux wheel 在 ConvInteger 算子上的 kernel dispatch 策略差异，导致同一模型在两个平台的 INT8 推理路径不一致。

## 工程结论

1. ONNX 模型本身平台无关，但**运行时 wheel 包的编译选项会影响实际推理性能**
2. 嵌入式部署的速度收益不仅取决于硬件能力，还取决于运行时实现
3. 工业部署必须做**跨平台一致性测试**，不能假设 Windows 测试通过的模型在 Linux 上有同样表现

## 复现实验

### 环境

- WSL2 Ubuntu 22.04 LTS
- Python 3.10.12
- onnxruntime 1.23.2 (CPU)
- 硬件：AMD Ryzen 7 6800H（Zen 3+，无 AVX-VNNI）

### 准备模型和测试图

ONNX 模型和测试图来自主项目 metal-defect-detection：
cp /path/to/metal-defect-detection/quantize/yolov8n_neu_fp32.onnx ./

cp /path/to/metal-defect-detection/quantize/yolov8n_neu_int8.onnx ./

cp /path/to/metal-defect-detection/data/raw/NEU-DET/train/images/crazing/crazing_1.jpg ./test_image.jpg

### 安装依赖
python3 -m venv venv

source venv/bin/activate

pip install --upgrade pip

pip install onnxruntime numpy Pillow

### 运行 benchmark
python benchmark_linux.py

## 实验设计的关键细节

- **50 iters + 5 iters warmup**：避免冷启动污染
- **单线程 (intra_op=inter_op=1, ORT_SEQUENTIAL)**：排除多线程调度噪声
- **真实图片输入**（不是 np.random）：保证 INT8 动态量化算 scale/zero_point 时基于真实激活分布
- **CPUExecutionProvider**：显式指定，不让 ORT 走 Azure provider

## 局限性

- WSL2 不是真实嵌入式 Linux 环境，仍跑在 x86_64 Windows host 上
- 未做 ARM 真机部署（树莓派 / Jetson）的对照实验
- 未做 ORT profiler 直接验证 ConvInteger 在两个平台走的 kernel 名字
- 单张图片的 benchmark，未做完整数据集 mAP 验证

## 关联项目

- 主项目：https://github.com/angleikun/metal-defect-detection
- 量化实验报告：quantize/verification_report.md
- v1 vs v2 证伪实验：quantize/quantization_v1_vs_v2_comparison.md
