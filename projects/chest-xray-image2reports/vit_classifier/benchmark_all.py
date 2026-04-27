# [警告] 本腳本處理醫療影像資料，執行前請確認資料已完成去識別化。
# WARNING: This script processes medical imaging data.
#          Ensure all data has been de-identified before use.
#
# 用途：Phase 7-b ViT 三路比較
#       PyTorch FP32 vs TRT FP16 vs TRT INT8
#       指標：val AUC（準確度）+ 延遲（ms/batch）+ 吞吐量（FPS）
#
# 執行：python benchmark_all.py

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np
import torch
import yaml
from sklearn.metrics import roc_auc_score

SCRIPT_DIR  = Path(__file__).parent
CONFIG_FILE = SCRIPT_DIR / "config.yaml"
CKPT_PATH   = Path("/workspace/models/checkpoints/chest-xray-vit/best.pt")
EXPORT_DIR  = Path("/workspace/models/exported/chest-xray-vit")

NUM_CLASSES  = 14
PATCHES_SIDE = 14
N_WARMUP     = 20
N_RUNS       = 200

LABELS_14 = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration",
    "Mass", "Nodule", "Pneumonia", "Pneumothorax",
    "Consolidation", "Edema", "Emphysema", "Fibrosis",
    "Pleural Thickening", "Hernia",
]

sys.path.insert(0, str(SCRIPT_DIR))


# ─────────────────────────────────────────────────────────────────────────────
# AUC 評估
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def eval_pytorch(model: torch.nn.Module, loader,
                 device: torch.device) -> dict:
    """
    PyTorch 全 val set 推論 → per-class AUC + mean AUC + 平均延遲。

    Parameters
    ----------
    model  : ViTClassifier（eval, no_grad）
    loader : DataLoader
    device : torch.device

    Returns
    -------
    dict  {"aucs", "mean_auc", "mean_ms", "fps"}
    """
    all_probs, all_labels, latencies = [], [], []

    for imgs, labels in loader:
        imgs = imgs.to(device)
        t0   = time.perf_counter()
        logits = model(imgs)
        torch.cuda.synchronize()
        latencies.append((time.perf_counter() - t0) * 1000)

        all_probs.append(torch.sigmoid(logits).cpu().numpy())
        all_labels.append(labels.numpy())

    all_probs  = np.vstack(all_probs)
    all_labels = np.vstack(all_labels)

    aucs = _compute_aucs(all_probs, all_labels)
    valid = [v for v in aucs.values() if not np.isnan(v)]
    mean_auc = float(np.mean(valid)) if valid else float("nan")

    mean_ms = float(np.mean(latencies))
    batch_size = next(iter(loader))[0].shape[0]  # nominal batch size
    fps = batch_size / mean_ms * 1000.0

    return {"aucs": aucs, "mean_auc": mean_auc, "mean_ms": mean_ms, "fps": fps}


def eval_trt(engine_path: Path, loader, image_size: int) -> dict:
    """
    TRT engine 全 val set 推論 → per-class AUC + mean AUC + 平均延遲。

    Parameters
    ----------
    engine_path : Path
    loader      : DataLoader（batch_size ≤ engine max_batch）
    image_size  : int

    Returns
    -------
    dict  {"aucs", "mean_auc", "mean_ms", "fps"}
    """
    import tensorrt as trt

    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    runtime    = trt.Runtime(TRT_LOGGER)
    engine     = runtime.deserialize_cuda_engine(engine_path.read_bytes())
    context    = engine.create_execution_context()

    all_probs, all_labels, latencies = [], [], []
    first_bs = None

    for imgs, labels in loader:
        bs = imgs.shape[0]
        if first_bs is None:
            first_bs = bs
        context.set_input_shape("input", (bs, 1, image_size, image_size))

        d_in      = imgs.to("cuda", dtype=torch.float32).contiguous()
        d_logits  = torch.zeros(bs, NUM_CLASSES,
                                dtype=torch.float32, device="cuda")
        d_heatmap = torch.zeros(bs, PATCHES_SIDE, PATCHES_SIDE,
                                dtype=torch.float32, device="cuda")

        t0 = time.perf_counter()
        context.execute_v2([d_in.data_ptr(), d_logits.data_ptr(), d_heatmap.data_ptr()])
        torch.cuda.synchronize()
        latencies.append((time.perf_counter() - t0) * 1000)

        all_probs.append(torch.sigmoid(d_logits).cpu().numpy())
        all_labels.append(labels.numpy())

    all_probs  = np.vstack(all_probs)
    all_labels = np.vstack(all_labels)

    aucs = _compute_aucs(all_probs, all_labels)
    valid = [v for v in aucs.values() if not np.isnan(v)]
    mean_auc = float(np.mean(valid)) if valid else float("nan")

    mean_ms  = float(np.mean(latencies))
    fps      = (first_bs or 8) / mean_ms * 1000.0

    return {"aucs": aucs, "mean_auc": mean_auc, "mean_ms": mean_ms, "fps": fps}


def _compute_aucs(probs: np.ndarray, labels: np.ndarray) -> dict:
    """
    計算 per-class AUC，類別全為負樣本時回傳 NaN。

    Parameters
    ----------
    probs  : ndarray (N, 14)
    labels : ndarray (N, 14)

    Returns
    -------
    dict[str, float]
    """
    aucs = {}
    for i, name in enumerate(LABELS_14):
        if labels[:, i].sum() == 0:
            aucs[name] = float("nan")
        else:
            aucs[name] = roc_auc_score(labels[:, i], probs[:, i])
    return aucs


# ─────────────────────────────────────────────────────────────────────────────
# 延遲基準（純速度，batch=1 & 8）
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def speed_pytorch(model: torch.nn.Module, image_size: int, batch_size: int,
                  device: torch.device) -> dict:
    """
    PyTorch 延遲基準。

    Parameters
    ----------
    model      : ViTClassifier（eval）
    image_size : int
    batch_size : int
    device     : torch.device

    Returns
    -------
    dict  {"mean_ms", "p50_ms", "p95_ms", "p99_ms", "fps"}
    """
    dummy = torch.randn(batch_size, 1, image_size, image_size, device=device)
    for _ in range(N_WARMUP):
        model(dummy)
    torch.cuda.synchronize()

    latencies = []
    for _ in range(N_RUNS):
        t0 = time.perf_counter()
        model(dummy)
        torch.cuda.synchronize()
        latencies.append((time.perf_counter() - t0) * 1000)

    return _lat_stats(latencies, batch_size)


def speed_trt(engine_path: Path, image_size: int, batch_size: int) -> dict:
    """
    TRT engine 延遲基準。

    Parameters
    ----------
    engine_path : Path
    image_size  : int
    batch_size  : int

    Returns
    -------
    dict  {"mean_ms", "p50_ms", "p95_ms", "p99_ms", "fps"}
    """
    import tensorrt as trt

    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    runtime    = trt.Runtime(TRT_LOGGER)
    engine     = runtime.deserialize_cuda_engine(engine_path.read_bytes())
    context    = engine.create_execution_context()
    context.set_input_shape("input", (batch_size, 1, image_size, image_size))

    d_in      = torch.randn(batch_size, 1, image_size, image_size,
                            dtype=torch.float32, device="cuda")
    d_logits  = torch.zeros(batch_size, NUM_CLASSES,
                            dtype=torch.float32, device="cuda")
    d_heatmap = torch.zeros(batch_size, PATCHES_SIDE, PATCHES_SIDE,
                            dtype=torch.float32, device="cuda")
    bindings  = [d_in.data_ptr(), d_logits.data_ptr(), d_heatmap.data_ptr()]

    for _ in range(N_WARMUP):
        context.execute_v2(bindings)
    torch.cuda.synchronize()

    latencies = []
    for _ in range(N_RUNS):
        t0 = time.perf_counter()
        context.execute_v2(bindings)
        torch.cuda.synchronize()
        latencies.append((time.perf_counter() - t0) * 1000)

    return _lat_stats(latencies, batch_size)


def _lat_stats(latencies: list, batch_size: int) -> dict:
    """
    延遲列表 → 統計指標。

    Parameters
    ----------
    latencies  : list[float]  ms per batch
    batch_size : int

    Returns
    -------
    dict  {"mean_ms", "p50_ms", "p95_ms", "p99_ms", "fps"}
    """
    lat = np.array(latencies)
    return {
        "mean_ms": float(np.mean(lat)),
        "p50_ms":  float(np.percentile(lat, 50)),
        "p95_ms":  float(np.percentile(lat, 95)),
        "p99_ms":  float(np.percentile(lat, 99)),
        "fps":     float(batch_size / np.mean(lat) * 1000),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    """PyTorch / TRT FP16 / TRT INT8 三路評估：AUC + 速度。"""
    with open(CONFIG_FILE) as f:
        cfg = yaml.safe_load(f)

    device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image_size = cfg["data"]["image_size"]

    from model   import build_model
    from dataset import ChestXrayDataset
    from torch.utils.data import DataLoader

    # ── 載入 PyTorch 模型 ─────────────────────────────────────────────────────
    model = build_model(cfg).to(device)
    ckpt  = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"Checkpoint: epoch={ckpt['epoch']}  val_AUC={ckpt['val_mean_auc']:.4f}")

    # ── val DataLoader ─────────────────────────────────────────────────────────
    val_ds = ChestXrayDataset(
        labels_csv=cfg["data"]["labels_csv"],
        splits_json=cfg["data"]["splits_json"],
        split="val",
        image_size=image_size,
        win_prefix=cfg["data"].get("win_prefix"),
        mnt_prefix=cfg["data"].get("mnt_prefix"),
    )
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=4)
    print(f"Val set: {len(val_ds)} images")

    fp16_engine = EXPORT_DIR / "vit_small_fp16.engine"
    int8_engine = EXPORT_DIR / "vit_small_int8.engine"

    backends = [("PyTorch", None)]
    if fp16_engine.exists():
        backends.append(("TRT FP16", fp16_engine))
    else:
        print(f"[WARN] FP16 engine not found: {fp16_engine}")
    if int8_engine.exists():
        backends.append(("TRT INT8", int8_engine))
    else:
        print(f"[WARN] INT8 engine not found: {int8_engine}")

    # ═══════════════════════════════════════════════════════════════════════
    # 1. AUC 評估
    # ═══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  AUC Evaluation（val set）")
    print("=" * 70)

    results = {}
    for name, path in backends:
        print(f"\n[{name}] Evaluating...")
        if path is None:
            results[name] = eval_pytorch(model, val_loader, device)
        else:
            results[name] = eval_trt(path, val_loader, image_size)
        print(f"  mean AUC = {results[name]['mean_auc']:.4f}")

    # ── AUC 表格 ──────────────────────────────────────────────────────────────
    col_w    = 10
    hdr_lbls = [n for n, _ in backends]
    print(f"\n{'Label':<22}", end="")
    for n in hdr_lbls:
        print(f"  {n:>{col_w}}", end="")
    print()
    print("-" * (22 + (col_w + 2) * len(hdr_lbls)))

    for label in LABELS_14:
        row = f"{label:<22}"
        for n in hdr_lbls:
            auc = results[n]["aucs"].get(label, float("nan"))
            row += f"  {auc:{col_w}.4f}"
        print(row)

    print("-" * (22 + (col_w + 2) * len(hdr_lbls)))
    row = f"{'Mean AUC':<22}"
    for n in hdr_lbls:
        row += f"  {results[n]['mean_auc']:{col_w}.4f}"
    print(row)

    # ═══════════════════════════════════════════════════════════════════════
    # 2. 延遲基準
    # ═══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  Latency Benchmark（warm-up={}, runs={}）".format(N_WARMUP, N_RUNS))
    print("=" * 70)

    for bs in [1, 8]:
        print(f"\n--- Batch size = {bs} ---")
        hdr = f"{'Backend':<14} {'mean_ms':>8} {'p50_ms':>8} {'p95_ms':>8} {'p99_ms':>8} {'fps':>8}"
        print(hdr)
        print("-" * len(hdr))

        for name, path in backends:
            if path is None:
                r = speed_pytorch(model, image_size, bs, device)
            else:
                r = speed_trt(path, image_size, bs)
            print(f"{name:<14} {r['mean_ms']:8.2f} {r['p50_ms']:8.2f} "
                  f"{r['p95_ms']:8.2f} {r['p99_ms']:8.2f} {r['fps']:8.1f}")

    # ═══════════════════════════════════════════════════════════════════════
    # 3. 摘要
    # ═══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  Summary（batch=1）")
    print("=" * 70)

    pt_r   = speed_pytorch(model, image_size, 1, device)
    pt_ms  = pt_r["mean_ms"]
    pt_auc = results["PyTorch"]["mean_auc"]

    print(f"\n{'Backend':<14} {'mean AUC':>10} {'mean_ms':>9} {'speedup':>9}")
    print("-" * 46)
    print(f"{'PyTorch':<14} {pt_auc:>10.4f} {pt_ms:>9.2f} {'1.00x':>9}")

    for name, path in backends[1:]:
        trt_r  = speed_trt(path, image_size, 1)
        trt_ms = trt_r["mean_ms"]
        trt_auc= results[name]["mean_auc"]
        speedup= pt_ms / trt_ms
        print(f"{name:<14} {trt_auc:>10.4f} {trt_ms:>9.2f} {speedup:>9.2f}x")

    print("\n完成。")


if __name__ == "__main__":
    main()
