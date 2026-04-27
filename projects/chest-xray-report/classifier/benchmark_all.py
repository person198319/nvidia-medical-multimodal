# 用途：DenseNet-121 全格式效能比較（PyTorch / ONNX / TRT FP16 / TRT INT8）
# 用法：python benchmark_all.py
#        python benchmark_all.py --batch_size 4 --n_runs 300

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch
import numpy as np

CKPT_DIR    = Path("E:/claude/nvidia-medical-stack/models/checkpoints/chest-xray-classifier")
ENGINE_DIR  = Path("E:/claude/nvidia-medical-stack/models/exported/chest-xray-classifier")
RESULT_DIR  = Path("E:/claude/nvidia-medical-stack/experiments/chest-xray-classifier")
IMAGE_SIZE  = 224
NUM_CLASSES = 14


def bench_pytorch(batch_size: int, n_runs: int, n_warmup: int) -> dict:
    from model import build_model
    model = build_model(num_classes=NUM_CLASSES, pretrained=False).cuda().eval()
    ckpt = torch.load(CKPT_DIR / "best.pt", map_location="cuda")
    model.load_state_dict(ckpt["model_state_dict"])

    x = torch.randn(batch_size, 3, IMAGE_SIZE, IMAGE_SIZE, device="cuda")
    with torch.no_grad():
        for _ in range(n_warmup):
            _ = model(x)
        torch.cuda.synchronize()

        latencies = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _ = model(x)
            torch.cuda.synchronize()
            latencies.append((time.perf_counter() - t0) * 1000)

    return _stats(latencies, batch_size)


def bench_onnx(batch_size: int, n_runs: int, n_warmup: int) -> dict:
    import onnxruntime as ort
    sess = ort.InferenceSession(
        str(ENGINE_DIR / "densenet121.onnx"),
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    x = np.random.randn(batch_size, 3, IMAGE_SIZE, IMAGE_SIZE).astype(np.float32)
    inp_name = sess.get_inputs()[0].name

    for _ in range(n_warmup):
        sess.run(None, {inp_name: x})

    latencies = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        sess.run(None, {inp_name: x})
        latencies.append((time.perf_counter() - t0) * 1000)

    return _stats(latencies, batch_size)


def bench_trt(precision: str, batch_size: int, n_runs: int, n_warmup: int) -> dict:
    import tensorrt as trt
    engine_path = ENGINE_DIR / f"densenet121_{precision}.engine"
    TRT_LOGGER  = trt.Logger(trt.Logger.WARNING)
    runtime     = trt.Runtime(TRT_LOGGER)
    engine      = runtime.deserialize_cuda_engine(engine_path.read_bytes())
    context     = engine.create_execution_context()
    context.set_input_shape("input", (batch_size, 3, IMAGE_SIZE, IMAGE_SIZE))

    d_in  = torch.randn(batch_size, 3, IMAGE_SIZE, IMAGE_SIZE, dtype=torch.float32, device="cuda")
    d_out = torch.zeros(batch_size, NUM_CLASSES, dtype=torch.float32, device="cuda")
    bindings = [d_in.data_ptr(), d_out.data_ptr()]

    for _ in range(n_warmup):
        context.execute_v2(bindings)
    torch.cuda.synchronize()

    latencies = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        context.execute_v2(bindings)
        torch.cuda.synchronize()
        latencies.append((time.perf_counter() - t0) * 1000)

    return _stats(latencies, batch_size)


def _stats(latencies: list, batch_size: int) -> dict:
    a = np.array(latencies)
    return {
        "mean_ms":        round(float(np.mean(a)), 3),
        "p50_ms":         round(float(np.percentile(a, 50)), 3),
        "p95_ms":         round(float(np.percentile(a, 95)), 3),
        "p99_ms":         round(float(np.percentile(a, 99)), 3),
        "throughput_fps": round(float(batch_size / np.mean(a) * 1000), 1),
    }


def plot_results(results: dict, batch_size: int, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels  = list(results.keys())
    means   = [results[k]["mean_ms"]   for k in labels]
    p95s    = [results[k]["p95_ms"]    for k in labels]
    fps_vals= [results[k]["throughput_fps"] for k in labels]

    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
    x = np.arange(len(labels))
    width = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"DenseNet-121 Inference Benchmark  (batch={batch_size}, RTX 3060 12GB)",
                 fontsize=13, fontweight="bold")

    bars = ax1.bar(x, means, width, label="Mean", color=colors, alpha=0.85)
    ax1.bar(x + width, p95s, width, label="P95", color=colors, alpha=0.50, hatch="//")
    for bar, val in zip(bars, means):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                 f"{val:.2f}", ha="center", va="bottom", fontsize=9)
    ax1.set_xticks(x + width / 2)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Latency (ms)")
    ax1.set_title("Latency Comparison")
    ax1.legend()
    ax1.grid(axis="y", alpha=0.3)

    bars2 = ax2.bar(x, fps_vals, color=colors, alpha=0.85)
    for bar, val in zip(bars2, fps_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                 f"{val:.0f}", ha="center", va="bottom", fontsize=9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Throughput (FPS)")
    ax2.set_title("Throughput Comparison")
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Chart saved: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--n_runs",     type=int, default=200)
    parser.add_argument("--n_warmup",   type=int, default=20)
    args = parser.parse_args()

    bs, nr, nw = args.batch_size, args.n_runs, args.n_warmup
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    results = {}
    steps = [
        ("PyTorch",  lambda: bench_pytorch(bs, nr, nw)),
        ("ONNX",     lambda: bench_onnx(bs, nr, nw)),
        ("TRT FP16", lambda: bench_trt("fp16", bs, nr, nw)),
        ("TRT INT8", lambda: bench_trt("int8", bs, nr, nw)),
    ]

    for name, fn in steps:
        print(f"\nBenchmarking {name}...")
        try:
            r = fn()
            results[name] = r
            print(f"  Mean={r['mean_ms']:.2f}ms  P95={r['p95_ms']:.2f}ms  "
                  f"FPS={r['throughput_fps']:.1f}")
        except Exception as e:
            print(f"  [SKIP] {e}")

    if not results:
        print("No results.")
        return

    out_json = RESULT_DIR / f"benchmark_bs{bs}.json"
    out_png  = RESULT_DIR / f"benchmark_bs{bs}.png"

    with open(out_json, "w") as f:
        json.dump({"batch_size": bs, "n_runs": nr, "results": results}, f, indent=2)
    print(f"\nJSON saved: {out_json}")

    plot_results(results, bs, out_png)

    print("\n" + "=" * 55)
    print(f"{'Format':<12} {'Mean(ms)':>10} {'P95(ms)':>10} {'FPS':>8}")
    print("-" * 55)
    for name, r in results.items():
        print(f"{name:<12} {r['mean_ms']:>10.2f} {r['p95_ms']:>10.2f} {r['throughput_fps']:>8.1f}")
    if "PyTorch" in results and "TRT INT8" in results:
        speedup = results["PyTorch"]["mean_ms"] / results["TRT INT8"]["mean_ms"]
        print(f"\n  TRT INT8 speedup vs PyTorch: {speedup:.2f}x")


if __name__ == "__main__":
    main()
