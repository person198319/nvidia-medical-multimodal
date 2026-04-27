# [警告] 本腳本處理醫療影像資料，執行前請確認資料已完成去識別化。
# WARNING: This script processes medical imaging data.
#          Ensure all data has been de-identified before use.
#
# 用途：比較 .pth / ONNX / TensorRT (FP32/FP16/INT8) 各格式的
#       推論速度、模型大小、Dice 精度差異
#
# 執行方式：
#   conda activate monai
#   python projects/ct-segmentation/export/model_format_comparison.py
#
#   僅跑速度 benchmark（不計算 Dice，較快）：
#   python model_format_comparison.py --skip-dice
#
#   使用既有 TRT engines（不重新建構）：
#   python model_format_comparison.py --skip-trt-build

import argparse
import json
import os
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch

# ── 路徑常數 ─────────────────────────────────────────────────────────────────
_ROOT         = Path("E:/claude/nvidia-medical-stack")
_CHECKPOINT   = _ROOT / "models/checkpoints/ct-seg-run3/best.pth"
_ONNX_PATH    = _ROOT / "models/exported/ct-seg_segresnet_run3.onnx"
_TRT_FP32     = _ROOT / "models/exported/ct-seg_segresnet_run3_fp32.trt"
_TRT_FP16     = _ROOT / "models/exported/ct-seg_segresnet_run3_fp16.trt"
_TRT_INT8     = _ROOT / "models/exported/ct-seg_segresnet_run3_int8.trt"
_SPLITS_JSON  = _ROOT / "data/splits/task03_split_v1.json"
_RESULTS_DIR  = _ROOT / "results"

_DATA_ROOT_OLD = Path("D:/claude/nvidia-medical-stack")   # split 檔舊路徑
_DATA_ROOT_NEW = _ROOT                                  # 實際路徑（E 槽）

INPUT_SHAPE   = (1, 1, 96, 96, 96)
NUM_CLASSES   = 3
N_WARMUP      = 5
N_RUNS        = 50
DICE_N_SAMPLES = 5    # 計算 Dice 用的 val 樣本數（增加可提升準確度，但較慢）

# 與訓練一致的前處理參數（來自 checkpoint config）
HU_MIN, HU_MAX = -17.0, 201.0      # ScaleIntensityRange
PIXDIM = (2.0, 2.0, 2.0)           # Spacingd 重採樣解析度


# ─────────────────────────────────────────────────────────────────────────────
# 資料載入工具
# ─────────────────────────────────────────────────────────────────────────────

def _fix_path(p: str) -> Path:
    """將 split JSON 中的舊路徑（D 槽）替換為實際路徑（E 槽）。"""
    return Path(str(p).replace(str(_DATA_ROOT_OLD), str(_DATA_ROOT_NEW)))


def load_val_samples(n: int = DICE_N_SAMPLES):
    """
    從 task03_split_v1.json val 集載入 CT + 標籤，前處理與訓練一致：
    1. Spacingd 重採樣至 2mm 等向性（PIXDIM）
    2. ScaleIntensityRange（HU_MIN ~ HU_MAX → [0, 1]）
    3. 從體積中心萃取 96^3 patch

    Parameters
    ----------
    n : int
        要載入的樣本數

    Returns
    -------
    list of dict
        每個 dict 含 'image' (float32 ndarray, 1×1×D×H×W)、
        'label' (int64 ndarray, D×H×W)、'name'
    """
    from monai.transforms import (
        Compose, LoadImaged, EnsureChannelFirstd,
        Spacingd, ScaleIntensityRanged, CropForegroundd,
    )

    transforms = Compose([
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        Spacingd(keys=["image", "label"], pixdim=PIXDIM,
                 mode=["bilinear", "nearest"]),
        ScaleIntensityRanged(
            keys=["image"],
            a_min=HU_MIN, a_max=HU_MAX,
            b_min=0.0, b_max=1.0, clip=True,
        ),
        CropForegroundd(keys=["image", "label"], source_key="image"),
    ])

    with open(_SPLITS_JSON) as f:
        splits = json.load(f)

    samples = []
    pd_shape = INPUT_SHAPE[2:]   # (96,96,96)

    for item in splits["val"]:
        img_path = _fix_path(item["image"])
        lbl_path = _fix_path(item["label"])
        if not img_path.exists() or not lbl_path.exists():
            continue

        data = transforms({"image": str(img_path), "label": str(lbl_path)})
        img = data["image"].numpy()[0]    # (D,H,W) float32
        lbl = data["label"].numpy()[0].astype(np.int64)   # (D,H,W)

        # 中心萃取 96^3 patch
        d, h, w = img.shape
        d0 = max((d - pd_shape[0]) // 2, 0)
        h0 = max((h - pd_shape[1]) // 2, 0)
        w0 = max((w - pd_shape[2]) // 2, 0)
        img_p = img[d0:d0+pd_shape[0], h0:h0+pd_shape[1], w0:w0+pd_shape[2]]
        lbl_p = lbl[d0:d0+pd_shape[0], h0:h0+pd_shape[1], w0:w0+pd_shape[2]]

        # padding（若體積小於 96^3）
        if img_p.shape != pd_shape:
            p_i = np.zeros(pd_shape, dtype=np.float32)
            p_l = np.zeros(pd_shape, dtype=np.int64)
            s = img_p.shape
            p_i[:s[0], :s[1], :s[2]] = img_p
            p_l[:s[0], :s[1], :s[2]] = lbl_p
            img_p, lbl_p = p_i, p_l

        samples.append({
            "image": img_p[np.newaxis, np.newaxis].astype(np.float32),  # (1,1,D,H,W)
            "label": lbl_p,
            "name":  img_path.name,
        })
        print(f"  [Dice] 載入 {img_path.name}（{img.shape} → patch {img_p.shape}）")
        if len(samples) >= n:
            break

    print(f"  [Dice] 共 {len(samples)} 張 val 樣本就緒")
    return samples


def dice_per_class(pred: np.ndarray, label: np.ndarray, num_classes: int = NUM_CLASSES):
    """
    計算每個類別的 Dice score。

    Parameters
    ----------
    pred : np.ndarray
        預測類別圖，shape (D, H, W)，值為 0~num_classes-1
    label : np.ndarray
        真實標籤，shape (D, H, W)
    num_classes : int
        類別數（含背景）

    Returns
    -------
    dict
        {'liver': float, 'tumor': float, 'mean_fg': float}
    """
    scores = {}
    for c in range(1, num_classes):   # 跳過背景（class 0）
        p = (pred == c).astype(np.float32)
        g = (label == c).astype(np.float32)
        inter = (p * g).sum()
        union = p.sum() + g.sum()
        scores[c] = float(2 * inter / (union + 1e-6)) if union > 0 else 1.0
    scores["mean_fg"] = float(np.mean(list(scores.values())))
    return scores


# ─────────────────────────────────────────────────────────────────────────────
# PyTorch (.pth) benchmark + Dice
# ─────────────────────────────────────────────────────────────────────────────

def benchmark_pytorch(checkpoint_path: Path, samples: list, n_runs: int = N_RUNS,
                      skip_dice: bool = False, device_str: str = "cuda") -> dict:
    """
    載入 .pth 權重，執行推論 benchmark 與 Dice 計算。

    Parameters
    ----------
    checkpoint_path : Path
        best.pth 路徑
    samples : list
        val 樣本（來自 load_val_samples）
    n_runs : int
        計時次數
    skip_dice : bool
        True 時跳過 Dice 計算
    device_str : str
        "cuda" 或 "cpu"

    Returns
    -------
    dict
        label, avg_ms, std_ms, size_mb, dice_liver, dice_tumor, dice_mean
    """
    from monai.networks.nets import SegResNet

    use_cuda = (device_str == "cuda") and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")

    model = SegResNet(
        spatial_dims=3, in_channels=1, out_channels=NUM_CLASSES,
        init_filters=32, blocks_down=[1, 2, 2, 4], blocks_up=[1, 1, 1],
        dropout_prob=0.2,
    ).to(device)

    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    # 支援多種 checkpoint 格式
    if isinstance(state, dict):
        if "model_state" in state:
            state = state["model_state"]
        elif "net" in state:
            state = state["net"]
    # 去除 key 前綴（如 "net." 或 "module."）
    state = {k.replace("net.", "", 1).replace("module.", "", 1)
             if (k.startswith("net.") or k.startswith("module.")) else k: v
             for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"  [Warning] Missing keys: {len(missing)} (e.g. {missing[:2]})")
    if unexpected:
        print(f"  [Warning] Unexpected keys: {len(unexpected)}")
    model.eval()

    dummy = torch.zeros(INPUT_SHAPE, device=device)
    dev_label = "CPU" if not use_cuda else "CUDA"

    # Speed benchmark
    with torch.no_grad():
        for _ in range(N_WARMUP):
            _ = model(dummy)
    if use_cuda:
        torch.cuda.synchronize()

    times = []
    with torch.no_grad():
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _ = model(dummy)
            if use_cuda:
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)

    size_mb = checkpoint_path.stat().st_size / 1024**2
    result = {
        "label":   f"PyTorch .pth ({dev_label} FP32)",
        "avg_ms":  float(np.mean(times)),
        "std_ms":  float(np.std(times)),
        "size_mb": size_mb,
        "device":  dev_label,
    }

    # Dice evaluation
    if not skip_dice and samples:
        all_dice = []
        with torch.no_grad():
            for s in samples:
                inp = torch.from_numpy(s["image"]).to(device)
                logits = model(inp)
                pred = logits.argmax(dim=1).squeeze().cpu().numpy()
                scores = dice_per_class(pred, s["label"])
                all_dice.append(scores)
        result["dice_liver"] = float(np.mean([d[1] for d in all_dice]))
        result["dice_tumor"] = float(np.mean([d[2] for d in all_dice]))
        result["dice_mean"]  = float(np.mean([d["mean_fg"] for d in all_dice]))

    print(f"  [.pth {dev_label} FP32]  avg {result['avg_ms']:.1f} ms  size {size_mb:.1f} MB"
          + (f"  Dice(liver/tumor) = {result['dice_liver']:.4f}/{result['dice_tumor']:.4f}"
             if "dice_mean" in result else ""))
    return result


# ─────────────────────────────────────────────────────────────────────────────
# ONNX Runtime (GPU) benchmark + Dice
# ─────────────────────────────────────────────────────────────────────────────

def benchmark_onnx(onnx_path: Path, samples: list, n_runs: int = N_RUNS,
                   skip_dice: bool = False, use_gpu: bool = True) -> dict:
    """
    以 ONNX Runtime 執行推論 benchmark 與 Dice 計算。

    Parameters
    ----------
    onnx_path : Path
        .onnx 檔案路徑
    samples : list
        val 樣本
    n_runs : int
        計時次數
    skip_dice : bool
        True 時跳過 Dice 計算
    use_gpu : bool
        True 使用 CUDAExecutionProvider，False 只用 CPUExecutionProvider

    Returns
    -------
    dict
        label, avg_ms, std_ms, size_mb, dice_liver, dice_tumor, dice_mean
    """
    import onnxruntime as ort

    providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                 if use_gpu else ["CPUExecutionProvider"])
    sess = ort.InferenceSession(str(onnx_path), providers=providers)
    actual_ep = sess.get_providers()[0]
    ep_short = actual_ep.replace("ExecutionProvider", "")
    print(f"  [ONNX] ExecutionProvider: {actual_ep}")

    dummy = np.zeros(INPUT_SHAPE, dtype=np.float32)
    input_name = sess.get_inputs()[0].name

    # Speed benchmark
    for _ in range(N_WARMUP):
        sess.run(None, {input_name: dummy})

    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        sess.run(None, {input_name: dummy})
        times.append((time.perf_counter() - t0) * 1000)

    size_mb = onnx_path.stat().st_size / 1024**2
    dev_label = "CPU" if not use_gpu or "CPU" in actual_ep else "CUDA"
    result = {
        "label":   f"ONNX Runtime ({ep_short})",
        "avg_ms":  float(np.mean(times)),
        "std_ms":  float(np.std(times)),
        "size_mb": size_mb,
        "device":  dev_label,
    }

    # Dice evaluation
    if not skip_dice and samples:
        all_dice = []
        for s in samples:
            out = sess.run(None, {input_name: s["image"]})[0]   # (1,3,D,H,W)
            pred = np.argmax(out[0], axis=0)                     # (D,H,W)
            scores = dice_per_class(pred, s["label"])
            all_dice.append(scores)
        result["dice_liver"] = float(np.mean([d[1] for d in all_dice]))
        result["dice_tumor"] = float(np.mean([d[2] for d in all_dice]))
        result["dice_mean"]  = float(np.mean([d["mean_fg"] for d in all_dice]))

    print(f"  [ONNX {ep_short}]  avg {result['avg_ms']:.1f} ms  size {size_mb:.1f} MB"
          + (f"  Dice(liver/tumor) = {result['dice_liver']:.4f}/{result['dice_tumor']:.4f}"
             if "dice_mean" in result else ""))
    return result


# ─────────────────────────────────────────────────────────────────────────────
# TensorRT benchmark + Dice
# ─────────────────────────────────────────────────────────────────────────────

def benchmark_trt_engine(engine_path: Path, label: str, samples: list,
                         n_runs: int = N_RUNS, skip_dice: bool = False) -> dict:
    """
    載入已建構的 TensorRT Engine，執行 benchmark 與 Dice 計算。

    Parameters
    ----------
    engine_path : Path
        .trt engine 檔案路徑
    label : str
        顯示標籤（如 "TRT FP32"）
    samples : list
        val 樣本
    n_runs : int
        計時次數
    skip_dice : bool
        True 時跳過 Dice 計算

    Returns
    -------
    dict
        label, avg_ms, std_ms, size_mb, dice_liver, dice_tumor, dice_mean
    """
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    with open(engine_path, "rb") as f:
        engine = runtime.deserialize_cuda_engine(f.read())
    context = engine.create_execution_context()

    in_buf  = torch.zeros(INPUT_SHAPE, dtype=torch.float32, device="cuda")
    out_buf = torch.zeros(
        (INPUT_SHAPE[0], NUM_CLASSES, *INPUT_SHAPE[2:]),
        dtype=torch.float32, device="cuda"
    )
    in_name  = engine.get_tensor_name(0)
    out_name = engine.get_tensor_name(1)
    context.set_tensor_address(in_name,  in_buf.data_ptr())
    context.set_tensor_address(out_name, out_buf.data_ptr())
    stream = torch.cuda.Stream()

    # Speed benchmark
    for _ in range(N_WARMUP):
        context.execute_async_v3(stream_handle=stream.cuda_stream)
    torch.cuda.synchronize()

    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        context.execute_async_v3(stream_handle=stream.cuda_stream)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)

    size_mb = engine_path.stat().st_size / 1024**2
    result = {
        "label":   label,
        "avg_ms":  float(np.mean(times)),
        "std_ms":  float(np.std(times)),
        "size_mb": size_mb,
    }

    # Dice evaluation
    if not skip_dice and samples:
        all_dice = []
        for s in samples:
            in_buf.copy_(torch.from_numpy(s["image"]))
            context.execute_async_v3(stream_handle=stream.cuda_stream)
            torch.cuda.synchronize()
            pred = out_buf[0].argmax(dim=0).cpu().numpy()   # (D,H,W)
            scores = dice_per_class(pred, s["label"])
            all_dice.append(scores)
        result["dice_liver"] = float(np.mean([d[1] for d in all_dice]))
        result["dice_tumor"] = float(np.mean([d[2] for d in all_dice]))
        result["dice_mean"]  = float(np.mean([d["mean_fg"] for d in all_dice]))

    print(f"  [{label}]  avg {result['avg_ms']:.1f} ms  size {size_mb:.1f} MB"
          + (f"  Dice(liver/tumor) = {result['dice_liver']:.4f}/{result['dice_tumor']:.4f}"
             if "dice_mean" in result else ""))
    return result


# ─────────────────────────────────────────────────────────────────────────────
# 輸出：摘要表
# ─────────────────────────────────────────────────────────────────────────────

def print_summary_table(results: list) -> None:
    """
    摘要比較表（文字版）。
    排列順序：CPU 組（PyTorch CPU、ONNX CPU）→ GPU 組（PyTorch GPU、ONNX GPU、TRT FP32/FP16/INT8）
    加速比以 PyTorch CPU 為基準（1x）。
    """
    has_dice = any("dice_mean" in r for r in results)

    # 以 PyTorch CPU 結果作為 baseline；若找不到則用第一筆
    cpu_result = next(
        (r for r in results if r.get("device") == "CPU" and "PyTorch" in r["label"]),
        results[0]
    )
    baseline_ms = cpu_result["avg_ms"]

    print("\n" + "=" * 92)
    print("  Model Format Comparison -- Summary")
    print(f"  GPU    : {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'}")
    print(f"  Baseline (1x): {cpu_result['label']}  {baseline_ms:.1f} ms")
    print("=" * 92)

    hdr_base = f"  {'Format':<38} {'Lat(ms)':>8} {'±std':>6} {'Size(MB)':>9} {'Speedup':>8}"
    sep_base = f"  {'-'*38} {'-'*8} {'-'*6} {'-'*9} {'-'*8}"
    if has_dice:
        hdr_base += f" {'Liver Dice':>11} {'Tumor Dice':>11} {'Mean Dice':>10} {'Dice Δ':>10}"
        sep_base += f" {'-'*11} {'-'*11} {'-'*10} {'-'*10}"

    # 精度基準：PyTorch GPU FP32（損失量以此為參照）
    gpu_fp32_ref = next(
        (r for r in results if r.get("device") != "CPU" and "PyTorch" in r["label"]
         and "dice_mean" in r),
        None
    )
    ref_dice = gpu_fp32_ref["dice_mean"] if gpu_fp32_ref else None

    def _row(r):
        sp = baseline_ms / r["avg_ms"]
        sz = f"{r['size_mb']:.1f}" if r.get("size_mb") else "—"
        line = (f"  {r['label']:<38} {r['avg_ms']:>8.1f} {r['std_ms']:>6.1f}"
                f" {sz:>9} {sp:>7.1f}x")
        if has_dice:
            dl = f"{r['dice_liver']:.4f}" if "dice_liver" in r else "—"
            dt = f"{r['dice_tumor']:.4f}" if "dice_tumor" in r else "—"
            dm = f"{r['dice_mean']:.4f}"  if "dice_mean"  in r else "—"
            # Dice Δ：相對 PyTorch GPU FP32 的精度損失（負值 = 下降）
            if ref_dice and "dice_mean" in r:
                delta = r["dice_mean"] - ref_dice
                dd = f"{delta:+.4f}"
            else:
                dd = "—"
            line += f" {dl:>11} {dt:>11} {dm:>10} {dd:>10}"
        return line

    # 分組：CPU → GPU
    cpu_results = [r for r in results if r.get("device") == "CPU"]
    gpu_results = [r for r in results if r.get("device") != "CPU"]

    print(hdr_base)
    print(sep_base)
    if cpu_results:
        print("  -- CPU --")
        for r in cpu_results:
            print(_row(r))
    if gpu_results:
        print("  -- GPU --")
        for r in gpu_results:
            print(_row(r))
    print("=" * 92)
    print("\n  Notes:")
    print("   - Speedup baseline = PyTorch CPU FP32 (1x)")
    print("   - Dice delta (Δ) = difference vs PyTorch GPU FP32 (accuracy reference)")
    print("   - FP16/INT8 speed gain from Ampere Tensor Cores (SM 8.6)")
    print("   - Dice computed on center-crop 96^3 patches (val set)")
    print("   - INT8 Dice may differ from FP32 by +/-1-3% (PTQ effect)")


# ─────────────────────────────────────────────────────────────────────────────
# 輸出：圖表
# ─────────────────────────────────────────────────────────────────────────────

def plot_comparison(results: list, output_path: Path) -> None:
    """
    繪製四格比較圖：推論速度、模型大小、加速倍率、Dice 精度。

    Parameters
    ----------
    results : list[dict]
        各格式的 benchmark + Dice 結果
    output_path : Path
        輸出 PNG 路徑
    """
    has_dice = any("dice_mean" in r for r in results)
    ncols = 4 if has_dice else 3
    labels    = [r["label"] for r in results]
    latencies = [r["avg_ms"] for r in results]
    sizes     = [r.get("size_mb") or 0 for r in results]

    # 加速比基準：PyTorch CPU
    cpu_r = next((r for r in results if r.get("device") == "CPU" and "PyTorch" in r["label"]),
                 results[0])
    baseline_ms = cpu_r["avg_ms"]
    speedups  = [baseline_ms / ms for ms in latencies]

    # 顏色：CPU 用較淡色，GPU 用鮮明色
    palette = {
        "INT8":   "#e74c3c",
        "FP16":   "#e67e22",
        "FP32":   "#f1c40f",
        ".pth":   "#3498db",
        "ONNX":   "#2ecc71",
        "CPU":    "#bdc3c7",   # CPU 結果統一用灰色
    }
    colors = []
    for r in results:
        lbl = r["label"]
        c = "#95a5a6"
        # CPU 結果統一灰色，避免與 GPU 同色混淆
        if r.get("device") == "CPU":
            c = palette["CPU"]
        else:
            for k, v in palette.items():
                if k in lbl:
                    c = v
                    break
        colors.append(c)

    fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols + 1, 6))
    fig.suptitle(
        "Model Format Comparison -- CT Liver & Tumor Segmentation\n"
        "RTX 3060 (Ampere SM 8.6) | Input: 1x96x96x96 patch",
        fontsize=13, fontweight="bold"
    )

    # ── 1. 推論延遲 ──────────────────────────────────────────────
    ax = axes[0]
    bars = ax.barh(labels, latencies, color=colors, edgecolor="white")
    ax.axvline(baseline_ms, color="gray", linestyle="--", lw=1.2,
               label=f"PyTorch CPU: {baseline_ms:.0f} ms")
    for bar, val in zip(bars, latencies):
        ax.text(val + 2, bar.get_y() + bar.get_height()/2,
                f"{val:.1f}", va="center", fontsize=8)
    ax.set_xlabel("Latency (ms, lower is better)")
    ax.set_title("Inference Latency")
    ax.legend(fontsize=8)
    ax.grid(axis="x", alpha=0.3)

    # ── 2. 模型大小 ──────────────────────────────────────────────
    ax = axes[1]
    valid = [(l, s, c) for l, s, c in zip(labels, sizes, colors) if s > 0]
    if valid:
        lv, sv, cv = zip(*valid)
        bars2 = ax.barh(lv, sv, color=cv, edgecolor="white")
        for bar, val in zip(bars2, sv):
            ax.text(val + 0.5, bar.get_y() + bar.get_height()/2,
                    f"{val:.1f}", va="center", fontsize=8)
    ax.set_xlabel("File Size (MB)")
    ax.set_title("Model File Size")
    ax.grid(axis="x", alpha=0.3)

    # ── 3. 加速倍率 ──────────────────────────────────────────────
    ax = axes[2]
    bars3 = ax.barh(labels, speedups, color=colors, edgecolor="white")
    ax.axvline(1.0, color="gray", linestyle="--", lw=1.2, label="ORT CPU (1x)")
    for bar, val in zip(bars3, speedups):
        ax.text(val + 0.2, bar.get_y() + bar.get_height()/2,
                f"{val:.1f}x", va="center", fontsize=8)
    ax.set_xlabel("Speedup vs ORT CPU (higher is better)")
    ax.set_title("Speedup vs ORT CPU")
    ax.legend(fontsize=8)
    ax.grid(axis="x", alpha=0.3)

    # ── 4. Dice 精度（若有）─────────────────────────────────────
    if has_dice:
        ax = axes[3]
        dice_liver = [r.get("dice_liver", 0) for r in results]
        dice_tumor = [r.get("dice_tumor", 0) for r in results]
        y = np.arange(len(labels))
        h = 0.35
        bars4a = ax.barh(y - h/2, dice_liver, h, color="#3498db",
                         label="Liver (class 1)", edgecolor="white")
        bars4b = ax.barh(y + h/2, dice_tumor,  h, color="#e74c3c",
                         label="Tumor (class 2)", edgecolor="white")
        for bar, val in zip(list(bars4a) + list(bars4b),
                            dice_liver + dice_tumor):
            if val > 0:
                ax.text(val + 0.002, bar.get_y() + bar.get_height()/2,
                        f"{val:.3f}", va="center", fontsize=7)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlim(0, 1.05)
        ax.set_xlabel("Dice Score (higher is better)")
        ax.set_title("Dice Accuracy (val set)")
        ax.legend(fontsize=8)
        ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"\n  Plot saved --> {output_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────────────────────────────────────────

def main():
    """
    依序執行各格式的 benchmark（速度 + Dice）並彙整比較報告與圖表。
    順序：[CPU] PyTorch CPU → ONNX CPU → [GPU] PyTorch GPU → ONNX GPU → TRT FP32 → TRT FP16 → TRT INT8
    加速比基準：PyTorch CPU FP32（1x）
    """
    parser = argparse.ArgumentParser(
        description="Model format comparison: .pth vs ONNX vs TRT (speed + Dice)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--skip-trt-build", action="store_true",
                        help="跳過 TRT 建構（使用已存在的 .trt）")
    parser.add_argument("--skip-dice", action="store_true",
                        help="跳過 Dice 計算（僅速度 benchmark）")
    parser.add_argument("--dice-samples", type=int, default=DICE_N_SAMPLES,
                        help="Dice 評估用 val 樣本數")
    parser.add_argument("--runs", type=int, default=N_RUNS,
                        help="速度 benchmark 次數")
    parser.add_argument("--output", type=Path,
                        default=_RESULTS_DIR / "model_format_comparison.png")
    args = parser.parse_args()

    print("=" * 65)
    print("  Model Format Comparison (Speed + Dice)")
    print("=" * 65)

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"  GPU  : {props.name}")
        print(f"  VRAM : {props.total_memory/1024**3:.1f} GB")
        print(f"  SM   : {props.major}.{props.minor}")
    else:
        print("  WARNING: CUDA not available")

    # 預先載入 val 樣本（供各格式共用）
    samples = []
    if not args.skip_dice:
        print(f"\n--- Loading val samples for Dice ({args.dice_samples} cases) ---")
        samples = load_val_samples(n=args.dice_samples)

    results = []

    # ══════════════════════════ CPU 組 ════════════════════════════════════════

    # ── 1. PyTorch CPU FP32 ───────────────────────────────────────────────────
    print("\n--- PyTorch .pth (CPU FP32) ---")
    if _CHECKPOINT.exists():
        r = benchmark_pytorch(_CHECKPOINT, samples,
                              n_runs=args.runs, skip_dice=args.skip_dice,
                              device_str="cpu")
        results.append(r)
    else:
        print(f"  [Skip] checkpoint not found: {_CHECKPOINT}")

    # ── 2. ONNX Runtime (CPU) ─────────────────────────────────────────────────
    print("\n--- ONNX Runtime (CPU EP) ---")
    if _ONNX_PATH.exists():
        r = benchmark_onnx(_ONNX_PATH, samples,
                           n_runs=args.runs, skip_dice=args.skip_dice,
                           use_gpu=False)
        results.append(r)
    else:
        print(f"  [Skip] ONNX not found: {_ONNX_PATH}")

    # ══════════════════════════ GPU 組 ════════════════════════════════════════

    # ── 3. PyTorch GPU FP32 ───────────────────────────────────────────────────
    print("\n--- PyTorch .pth (CUDA FP32) ---")
    if _CHECKPOINT.exists():
        r = benchmark_pytorch(_CHECKPOINT, samples,
                              n_runs=args.runs, skip_dice=args.skip_dice,
                              device_str="cuda")
        results.append(r)
    else:
        print(f"  [Skip] checkpoint not found: {_CHECKPOINT}")

    # ── 4. ONNX Runtime (GPU) ─────────────────────────────────────────────────
    print("\n--- ONNX Runtime (CUDA EP) ---")
    if _ONNX_PATH.exists():
        r = benchmark_onnx(_ONNX_PATH, samples,
                           n_runs=args.runs, skip_dice=args.skip_dice,
                           use_gpu=True)
        results.append(r)
    else:
        print(f"  [Skip] ONNX not found: {_ONNX_PATH}")

    # ── 5. TensorRT engines ───────────────────────────────────────────────────
    trt_configs = [
        (_TRT_FP32, "TRT FP32", False, False),
        (_TRT_FP16, "TRT FP16", True,  False),
        (_TRT_INT8, "TRT INT8", True,  True),
    ]

    for engine_path, label, fp16, int8 in trt_configs:
        print(f"\n--- {label} ---")
        if not engine_path.exists() and not args.skip_trt_build:
            print(f"  Building engine → {engine_path}")
            import sys
            sys.path.insert(0, str(Path(__file__).parent))
            from export_trt import build_engine, SegResNetCalibrator
            try:
                calib = SegResNetCalibrator() if int8 else None
                build_engine(_ONNX_PATH, engine_path,
                             use_fp16=fp16, use_int8=int8,
                             workspace_gb=6.0, calibrator=calib)
            except Exception as e:
                print(f"  [Error] Build failed: {e}")
                continue

        if engine_path.exists():
            try:
                r = benchmark_trt_engine(engine_path, label, samples,
                                         n_runs=args.runs, skip_dice=args.skip_dice)
                results.append(r)
            except Exception as e:
                print(f"  [Error] Benchmark failed: {e}")
        else:
            print(f"  [Skip] Engine not found: {engine_path}")

    # ── 輸出 ──────────────────────────────────────────────────────────────────
    if results:
        print_summary_table(results)
        plot_comparison(results, args.output)
    else:
        print("\n[Warning] No results collected.")


if __name__ == "__main__":
    main()
