# 用途：TRT engine latency benchmark（warm-up + percentile 統計）
# 執行：python benchmark.py --precision fp16
#        python benchmark.py --precision fp16 --batch_size 8 --n_runs 200

import argparse
import time
from pathlib import Path

import numpy as np

ENGINE_DIR = Path("E:/claude/nvidia-medical-ai/models/exported/chest-xray-classifier")
IMAGE_SIZE = 224
NUM_CLASSES = 14


def run_benchmark(engine_path: Path, batch_size: int, n_runs: int, n_warmup: int) -> dict:
    """
    TRT engine latency benchmark。

    Returns
    -------
    dict
        {"mean_ms", "p50_ms", "p95_ms", "p99_ms", "throughput_fps"}
    """
    import tensorrt as trt
    import pycuda.driver as cuda
    import pycuda.autoinit  # noqa

    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(TRT_LOGGER)
    engine  = runtime.deserialize_cuda_engine(engine_path.read_bytes())
    context = engine.create_execution_context()
    context.set_input_shape("input", (batch_size, 3, IMAGE_SIZE, IMAGE_SIZE))

    dummy = np.random.randn(batch_size, 3, IMAGE_SIZE, IMAGE_SIZE).astype(np.float32)
    out   = np.zeros((batch_size, NUM_CLASSES), dtype=np.float32)

    d_in  = cuda.mem_alloc(dummy.nbytes)
    d_out = cuda.mem_alloc(out.nbytes)
    stream = cuda.Stream()

    cuda.memcpy_htod_async(d_in, dummy, stream)
    stream.synchronize()

    # Warm-up
    for _ in range(n_warmup):
        context.execute_async_v2([int(d_in), int(d_out)], stream.handle)
    stream.synchronize()

    # Benchmark
    latencies = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        context.execute_async_v2([int(d_in), int(d_out)], stream.handle)
        stream.synchronize()
        latencies.append((time.perf_counter() - t0) * 1000)

    latencies = np.array(latencies)
    return {
        "mean_ms":        float(np.mean(latencies)),
        "p50_ms":         float(np.percentile(latencies, 50)),
        "p95_ms":         float(np.percentile(latencies, 95)),
        "p99_ms":         float(np.percentile(latencies, 99)),
        "throughput_fps": float(batch_size / np.mean(latencies) * 1000),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="TRT engine latency benchmark")
    parser.add_argument("--precision",  choices=["fp16", "int8"], default="fp16")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--n_runs",     type=int, default=200)
    parser.add_argument("--n_warmup",   type=int, default=20)
    args = parser.parse_args()

    engine_path = ENGINE_DIR / f"densenet121_{args.precision}.engine"
    if not engine_path.exists():
        print(f"[ERROR] Engine not found: {engine_path}")
        return

    print(f"Benchmarking {args.precision.upper()}  batch={args.batch_size}  runs={args.n_runs}")
    results = run_benchmark(engine_path, args.batch_size, args.n_runs, args.n_warmup)

    print(f"\n  Mean latency : {results['mean_ms']:.2f} ms")
    print(f"  P50          : {results['p50_ms']:.2f} ms")
    print(f"  P95          : {results['p95_ms']:.2f} ms")
    print(f"  P99          : {results['p99_ms']:.2f} ms")
    print(f"  Throughput   : {results['throughput_fps']:.1f} fps (batch={args.batch_size})")


if __name__ == "__main__":
    main()
