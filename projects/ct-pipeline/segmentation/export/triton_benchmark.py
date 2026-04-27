# [警告] 本腳本處理醫療影像資料，執行前請確認資料已完成去識別化。
# WARNING: This script processes medical imaging data.
#          Ensure all data has been de-identified before use.
#
# 用途：Table 2 — Triton Inference Server gRPC 推論效能比較
#       量測各模型格式的端到端延遲、QPS、Dice（sliding window 評估）
#
# 前置條件：
#   1. Triton 服務已啟動（見 README 或 run_triton.bat）
#   2. pip install tritonclient[grpc] grpcio matplotlib
#
# 執行範例：
#   python triton_benchmark.py
#   python triton_benchmark.py --host localhost --port 8001 --n_runs 100

import argparse
import json
import time
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    import tritonclient.grpc as triton_grpc
    from tritonclient.grpc import InferInput, InferRequestedOutput
    _TRITON_AVAILABLE = True
except ImportError:
    _TRITON_AVAILABLE = False
    print("[警告] tritonclient 未安裝。pip install tritonclient[grpc]")

import torch
from monai.data import CacheDataset, DataLoader, decollate_batch
from monai.inferers import sliding_window_inference
from monai.metrics import DiceMetric
from monai.transforms import (
    Activations, AsDiscrete, Compose,
    EnsureChannelFirstd, LoadImaged,
    NormalizeIntensityd, Orientationd,
    ScaleIntensityRanged, Spacingd, ToTensord,
)

_ROOT       = Path("E:/claude/nvidia-medical-stack")
_SPLIT_JSON = _ROOT / "data/splits/task03_split_v1.json"
_RESULTS    = _ROOT / "results"

# Table 1 直接 SDK 結果（用於對比 Δ）
_TABLE1 = {
    "PyTorch CPU FP32":  {"latency_ms": 2428.3, "mean_dice": 0.9652},
    "ONNX Runtime CPU":  {"latency_ms": 3007.3, "mean_dice": 0.9653},
    "PyTorch CUDA FP32": {"latency_ms":   79.9, "mean_dice": 0.9652},
    "ONNX CUDA":         {"latency_ms":   82.0, "mean_dice": 0.9652},
    "TRT FP32":          {"latency_ms":   66.3, "mean_dice": 0.9652},
    "TRT FP16":          {"latency_ms":   24.0, "mean_dice": 0.9653},
    "TRT INT8":          {"latency_ms":   21.9, "mean_dice": 0.9586},
}

VAL_TRANSFORMS = Compose([
    LoadImaged(keys=["image", "label"]),
    EnsureChannelFirstd(keys=["image", "label"]),
    Orientationd(keys=["image", "label"], axcodes="RAS"),
    Spacingd(keys=["image", "label"], pixdim=(2.0, 2.0, 2.0),
             mode=("bilinear", "nearest")),
    ScaleIntensityRanged(keys=["image"],
                         a_min=-17, a_max=201,
                         b_min=0.0, b_max=1.0, clip=True),
    NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
    ToTensord(keys=["image", "label"]),
])

POST_PRED  = Compose([Activations(softmax=True),
                      AsDiscrete(argmax=True, to_onehot=3)])
POST_LABEL = AsDiscrete(to_onehot=3)


def make_triton_predictor(client, model_name: str, input_name: str = "input",
                          output_name: str = "output"):
    """
    Return a predictor function compatible with MONAI sliding_window_inference.
    Sends patch via Triton gRPC and returns logits tensor.

    Parameters
    ----------
    client : triton_grpc.InferenceServerClient
    model_name : str
        Triton model name
    input_name : str
        ONNX/TRT input tensor name
    output_name : str
        ONNX/TRT output tensor name

    Returns
    -------
    callable
        predictor(x: torch.Tensor) -> torch.Tensor  (stays on CPU from Triton)
    """
    def predictor(x: torch.Tensor) -> torch.Tensor:
        arr = x.cpu().numpy().astype(np.float32)
        inp = InferInput(input_name, arr.shape, "FP32")
        inp.set_data_from_numpy(arr)
        out = InferRequestedOutput(output_name)
        response = client.infer(model_name=model_name,
                                inputs=[inp], outputs=[out])
        result = response.as_numpy(output_name)
        return torch.from_numpy(result)
    return predictor


def benchmark_triton(
    client,
    model_name: str,
    val_loader: DataLoader,
    n_warmup: int = 3,
    n_runs: int = 20,
    roi_size: tuple = (96, 96, 96),
    sw_batch_size: int = 4,
    input_name: str = "input",
    output_name: str = "output",
) -> dict:
    """
    Measure Triton gRPC end-to-end latency and Dice for one model.

    Parameters
    ----------
    client : triton_grpc.InferenceServerClient
        Connected Triton client
    model_name : str
        Triton model name
    val_loader : DataLoader
        Validation data loader (batch_size=1)
    n_warmup : int
        Warmup inferences before timing
    n_runs : int
        Number of timing runs (patch-level, not full volume)
    roi_size : tuple
        Sliding window patch size
    sw_batch_size : int
        Sliding window batch size

    Returns
    -------
    dict
        latency_ms, qps, liver_dice, tumor_dice, mean_dice
    """
    predictor = make_triton_predictor(client, model_name,
                                      input_name=input_name,
                                      output_name=output_name)
    dice_metric = DiceMetric(include_background=False, reduction="mean_batch",
                             get_not_nans=False)

    # Warmup — avoid JIT / TRT init overhead
    dummy = torch.zeros(1, 1, *roi_size)
    for _ in range(n_warmup):
        predictor(dummy)

    # Patch latency — time one patch at a time for fair comparison
    latencies = []
    patch = torch.zeros(1, 1, *roi_size)
    for _ in range(n_runs):
        t0 = time.perf_counter()
        predictor(patch)
        latencies.append((time.perf_counter() - t0) * 1000)

    mean_latency = float(np.mean(latencies))
    qps = 1000.0 / mean_latency

    # Dice — full sliding window on val set
    device = torch.device("cpu")  # Triton returns CPU tensors
    for batch in val_loader:
        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        preds = sliding_window_inference(
            inputs=images, roi_size=roi_size,
            sw_batch_size=sw_batch_size,
            predictor=predictor, overlap=0.25,
        )
        preds_list  = [POST_PRED(p) for p in decollate_batch(preds)]
        labels_list = [POST_LABEL(l) for l in decollate_batch(labels)]
        dice_metric(y_pred=preds_list, y=labels_list)

    per_class = dice_metric.aggregate()
    return {
        "latency_ms": mean_latency,
        "qps":        qps,
        "liver_dice": float(per_class[0]),
        "tumor_dice": float(per_class[1]),
        "mean_dice":  float(per_class.mean()),
    }


def print_table(results: list[dict], ref_latency: Optional[float] = None) -> None:
    """
    Print Table 2 comparison table to stdout.

    Parameters
    ----------
    results : list[dict]
        Each dict has: name, latency_ms, qps, liver_dice, tumor_dice,
                       mean_dice, table1_latency_ms (optional)
    ref_latency : float, optional
        CPU baseline latency for speedup column (defaults to first entry)
    """
    if ref_latency is None:
        ref_latency = results[0]["latency_ms"]

    print("\n" + "=" * 100)
    print("  Table 2: Triton gRPC End-to-End Inference Benchmark")
    print("  Model: SegResNet (init_filters=32, 18.8M params)  —  RTX 3060 12GB  —  Input: 96×96×96 patch")
    print("=" * 100)
    hdr = f"  {'Model':<25} {'Triton ms':>10} {'Speedup':>8} {'QPS':>6} {'Liver':>7} {'Tumor':>7} {'Mean':>7} {'vs SDK ms':>10}"
    print(hdr)
    print(f"  {'-'*25} {'-'*10} {'-'*8} {'-'*6} {'-'*7} {'-'*7} {'-'*7} {'-'*10}")

    for r in results:
        speedup = ref_latency / r["latency_ms"]
        t1_str  = f"{r.get('table1_latency_ms', float('nan')):.1f}" if "table1_latency_ms" in r else "N/A"
        print(
            f"  {r['name']:<25} {r['latency_ms']:>10.1f} {speedup:>8.1f}x {r['qps']:>6.1f}"
            f" {r['liver_dice']:>7.4f} {r['tumor_dice']:>7.4f} {r['mean_dice']:>7.4f} {t1_str:>10}"
        )
    print("=" * 100)
    print(
        "\n  Note: Triton latency includes gRPC serialization / network overhead (~1-3ms).\n"
        "  SDK latency from Table 1 uses direct Python API without network stack."
    )


def plot_table2(results: list[dict], output_path: Path,
                ref_latency: Optional[float] = None) -> None:
    """
    Generate bar chart comparing Triton gRPC vs direct SDK latencies.

    Parameters
    ----------
    results : list[dict]
        Triton benchmark results
    output_path : Path
        Output PNG path
    ref_latency : float, optional
        CPU baseline for speedup calculation
    """
    if ref_latency is None:
        ref_latency = results[0]["latency_ms"]

    names   = [r["name"] for r in results]
    triton  = [r["latency_ms"] for r in results]
    sdk     = [r.get("table1_latency_ms", 0) for r in results]
    dice    = [r["mean_dice"] for r in results]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(
        "Table 2: Triton Inference Server gRPC Benchmark\n"
        "CT Liver & Tumor Segmentation (SegResNet, RTX 3060)",
        fontsize=13, fontweight="bold",
    )

    colors = ["#e74c3c", "#e67e22", "#f39c12", "#27ae60", "#2980b9", "#8e44ad"]

    # Plot 1: Latency
    ax = axes[0]
    x = np.arange(len(names))
    w = 0.35
    b1 = ax.bar(x - w/2, triton, w, label="Triton gRPC", color=colors[:len(names)], alpha=0.85)
    if any(s > 0 for s in sdk):
        b2 = ax.bar(x + w/2, sdk, w, label="Direct SDK", color=colors[:len(names)], alpha=0.4, hatch="//")
    ax.set_title("Latency (ms, lower is better)", fontsize=11)
    ax.set_ylabel("ms")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    for bar in b1:
        ax.annotate(f"{bar.get_height():.0f}",
                    xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=7)

    # Plot 2: Speedup
    ax = axes[1]
    speedups = [ref_latency / t for t in triton]
    bars = ax.bar(names, speedups, color=colors[:len(names)], alpha=0.85)
    ax.set_title("Speedup vs CPU baseline", fontsize=11)
    ax.set_ylabel("× speedup")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    for bar in bars:
        ax.annotate(f"{bar.get_height():.1f}×",
                    xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=8)

    # Plot 3: Dice
    ax = axes[2]
    bars = ax.bar(names, dice, color=colors[:len(names)], alpha=0.85)
    ax.set_title("Mean Dice Score", fontsize=11)
    ax.set_ylabel("Dice")
    ax.set_ylim(0, 1)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    for bar in bars:
        ax.annotate(f"{bar.get_height():.4f}",
                    xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=8)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"[Table 2] Chart saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Table 2: Triton gRPC inference benchmark",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--host",   default="localhost", help="Triton server host")
    parser.add_argument("--port",   default=8001, type=int, help="gRPC port")
    parser.add_argument("--n_runs", default=50, type=int, help="Timing iterations per model")
    parser.add_argument("--n_warmup", default=5, type=int, help="Warmup iterations")
    parser.add_argument("--output", type=Path,
                        default=_RESULTS / "triton_benchmark.png")
    args = parser.parse_args()

    if not _TRITON_AVAILABLE:
        print("ERROR: Install tritonclient: pip install tritonclient[grpc]")
        return

    # Connect to Triton
    print(f"Connecting to Triton at {args.host}:{args.port} ...")
    client = triton_grpc.InferenceServerClient(url=f"{args.host}:{args.port}")
    if not client.is_server_live():
        print("ERROR: Triton server is not running. Start it with run_triton.bat")
        return
    print("Triton server ready.")

    # List available models — pytriton restricts repository index API;
    # check model readiness directly instead.
    # 模型名稱與 models/triton/*/config.pbtxt 的 name 欄位一致（使用 hyphen）
    all_model_names = [
        "ct-seg-pytorch",       # TorchScript，PyTorch backend
        "ct-seg-segresnet",     # ONNX，onnxruntime backend
        "ct-seg-trt-fp32",      # TensorRT FP32
        "ct-seg-trt-fp16",      # TensorRT FP16（Tensor Core）
        "ct-seg-trt-int8",      # TensorRT INT8（最高吞吐）
    ]
    available = set()
    for model_name in all_model_names:
        try:
            if client.is_model_ready(model_name):
                available.add(model_name)
        except Exception:
            pass
    print(f"Available models: {sorted(available)}")

    # Load validation data (3 cases for speed; use full set for final eval)
    with open(_SPLIT_JSON) as f:
        splits = json.load(f)
    val_list = splits.get("val", [])[:3]  # 3 cases for quick benchmark
    print(f"Using {len(val_list)} validation cases for Dice evaluation")

    dataset = CacheDataset(data=val_list, transform=VAL_TRANSFORMS,
                           cache_rate=1.0, num_workers=0)
    loader  = DataLoader(dataset, batch_size=1, num_workers=0)

    # Benchmark each model（依延遲由慢到快，凸顯各 backend 加速效果）
    # (Triton model name, 顯示名稱, Table 1 key, input_name, output_name)
    # PyTorch backend (libtorch) 使用 TorchScript 位置命名：input__0 / output__0
    # ONNX 與 TRT backend 使用 ONNX export 指定的名稱：input / output
    models_to_test = [
        ("ct-seg-pytorch",   "PyTorch .pt (Triton)", "PyTorch CUDA FP32", "input__0", "output__0"),
        ("ct-seg-segresnet", "ONNX ORT (Triton)",    "ONNX CUDA",         "input",    "output"),
        ("ct-seg-trt-fp32",  "TRT FP32 (Triton)",    "TRT FP32",          "input",    "output"),
        ("ct-seg-trt-fp16",  "TRT FP16 (Triton)",    "TRT FP16",          "input",    "output"),
        ("ct-seg-trt-int8",  "TRT INT8 (Triton)",    "TRT INT8",          "input",    "output"),
    ]

    results = []
    cpu_ref = _TABLE1["PyTorch CPU FP32"]["latency_ms"]

    for model_name, display_name, t1_key, inp_name, out_name in models_to_test:
        if model_name not in available:
            print(f"[SKIP] {model_name} not available in Triton")
            continue
        print(f"\n[Benchmarking] {display_name} ...")
        metrics = benchmark_triton(
            client, model_name, loader,
            n_warmup=args.n_warmup, n_runs=args.n_runs,
            input_name=inp_name, output_name=out_name,
            sw_batch_size=1,   # Triton 固定 shape [1,1,96,96,96]，不支援 batch > 1
        )
        r = {
            "name": display_name,
            **metrics,
            "table1_latency_ms": _TABLE1.get(t1_key, {}).get("latency_ms"),
        }
        results.append(r)
        print(f"  Latency: {r['latency_ms']:.1f} ms  ({cpu_ref/r['latency_ms']:.1f}x speedup)"
              f"  Dice: {r['mean_dice']:.4f}")

    if not results:
        print("No models benchmarked. Check Triton server and model names.")
        return

    # Save results
    out_json = _RESULTS / "triton_benchmark.json"
    out_json.parent.mkdir(exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved: {out_json}")

    print_table(results, ref_latency=cpu_ref)
    plot_table2(results, args.output, ref_latency=cpu_ref)


if __name__ == "__main__":
    main()
