"""
benchmark_linux.py
Linux 端 ONNX 推理延迟 benchmark
对比 FP32 vs INT8 在 WSL2 Ubuntu 上的表现
跟 Windows 端 benchmark_latency.py 严格保持同条件：
  - 50 iters，单线程
  - 同一张测试图作为输入
  - CPUExecutionProvider
  - graph_optimization_level=ORT_ENABLE_ALL
"""

import os
import time
import platform
import numpy as np
from PIL import Image
import onnxruntime as ort

# ============================================================
# 配置（与 Windows 端 benchmark_latency.py 严格一致）
# ============================================================
FP32_MODEL = "yolov8n_neu_fp32.onnx"
INT8_MODEL = "yolov8n_neu_int8.onnx"
TEST_IMAGE = "test_image.jpg"
IMGSZ = 640
WARMUP_ITERS = 5
BENCH_ITERS = 50
THREADS = 1


def preprocess(image_path):
    """读图 + resize + 归一化 + NCHW 转换，输出 (1, 3, 640, 640) float32"""
    img = Image.open(image_path).convert("RGB").resize((IMGSZ, IMGSZ))
    arr = np.asarray(img, dtype=np.float32) / 255.0  # HWC, [0,1]
    arr = arr.transpose(2, 0, 1)                     # CHW
    arr = np.expand_dims(arr, axis=0)                # NCHW
    return np.ascontiguousarray(arr)


def make_session(model_path):
    """创建 ORT session，单线程、全图优化"""
    so = ort.SessionOptions()
    so.intra_op_num_threads = THREADS
    so.inter_op_num_threads = THREADS
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(model_path, sess_options=so, providers=["CPUExecutionProvider"])


def benchmark(model_path, input_tensor):
    """跑一次模型的 benchmark，返回延迟数据 dict"""
    print(f"\n[Benchmark] {model_path}")
    print(f"  Loading session...")
    sess = make_session(model_path)
    input_name = sess.get_inputs()[0].name

    # warmup
    print(f"  Warmup {WARMUP_ITERS} iters...")
    for _ in range(WARMUP_ITERS):
        _ = sess.run(None, {input_name: input_tensor})

    # benchmark
    print(f"  Benchmarking {BENCH_ITERS} iters...")
    latencies_ms = []
    for _ in range(BENCH_ITERS):
        t0 = time.perf_counter()
        _ = sess.run(None, {input_name: input_tensor})
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000)

    arr = np.array(latencies_ms)
    return {
        "mean_ms": float(arr.mean()),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
        "std_ms": float(arr.std()),
        "fps": 1000.0 / float(arr.mean()),
    }


def main():
    # 平台信息
    print("=" * 60)
    print(f"Platform:    {platform.system()} {platform.release()}")
    print(f"Python:      {platform.python_version()}")
    print(f"ORT:         {ort.__version__}")
    print(f"Providers:   {ort.get_available_providers()}")
    print("=" * 60)

    # 预处理一次（两个模型共用）
    input_tensor = preprocess(TEST_IMAGE)
    print(f"\nInput tensor shape: {input_tensor.shape}, dtype: {input_tensor.dtype}")

    # 跑两个模型
    results = {}
    results["FP32"] = benchmark(FP32_MODEL, input_tensor)
    results["INT8"] = benchmark(INT8_MODEL, input_tensor)

    # 汇总
    print("\n" + "=" * 60)
    print("Results Summary (50 iters, 1 thread, CPUExecutionProvider)")
    print("=" * 60)
    header = f"{'Model':<8} {'Mean':>10} {'Median':>10} {'P95':>10} {'Min':>10} {'Max':>10} {'Std':>10} {'FPS':>8}"
    print(header)
    print("-" * len(header))
    for name, r in results.items():
        print(f"{name:<8} {r['mean_ms']:>9.2f}ms {r['median_ms']:>9.2f}ms {r['p95_ms']:>9.2f}ms "
              f"{r['min_ms']:>9.2f}ms {r['max_ms']:>9.2f}ms {r['std_ms']:>9.2f}ms {r['fps']:>7.2f}")

    # INT8 vs FP32 加速比
    print()
    speedup = results["FP32"]["mean_ms"] / results["INT8"]["mean_ms"]
    if speedup > 1:
        print(f"INT8 vs FP32: {speedup:.2f}x faster")
    else:
        print(f"INT8 vs FP32: {1/speedup:.2f}x SLOWER (expected on no-VNNI hardware)")


if __name__ == "__main__":
    main()
