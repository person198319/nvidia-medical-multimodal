# [警告] 本腳本處理醫療影像資料，執行前請確認資料已完成去識別化。
# WARNING: This script processes medical imaging data.
#          Ensure all data has been de-identified before use.
#
# 用途：MONAI ViT 多標籤分類器訓練（Phase 7-b Step 1）
# 執行：python train.py
#        python train.py --config config.yaml --epochs 30

import argparse
import logging
import time
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from sklearn.metrics import roc_auc_score
from torch.amp import GradScaler, autocast
from transformers import get_scheduler

from dataset import LABELS_14, build_dataloaders
from model import build_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

CONFIG_FILE = Path(__file__).parent / "config.yaml"


def load_config(path: Path) -> dict:
    """
    載入 YAML config。

    Parameters
    ----------
    path : Path

    Returns
    -------
    dict
    """
    with open(path) as f:
        return yaml.safe_load(f)


def setup_mlflow(cfg: dict):
    """
    初始化 MLflow，連線失敗時自動 fallback 至 local mlruns。

    Parameters
    ----------
    cfg : dict

    Returns
    -------
    mlflow module
    """
    import os
    import mlflow

    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "5")
    try:
        mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
        mlflow.set_experiment(cfg["mlflow"]["experiment"])
        mlflow.search_experiments()
        logger.info(f"MLflow: {cfg['mlflow']['tracking_uri']}")
    except Exception:
        mlflow.set_tracking_uri("mlruns")
        mlflow.set_experiment(cfg["mlflow"]["experiment"])
        logger.info("MLflow: local mlruns（伺服器未啟動）")
    return mlflow


def compute_auc(all_logits: list, all_labels: list) -> dict:
    """
    計算各標籤 AUC 與平均 AUC。

    Parameters
    ----------
    all_logits : list[Tensor]
    all_labels : list[Tensor]

    Returns
    -------
    dict  {"Atelectasis": 0.81, ..., "mean": 0.79}
    """
    import numpy as np

    logits = torch.cat(all_logits).cpu().numpy()
    labels = torch.cat(all_labels).cpu().numpy()

    aucs = {}
    for i, name in enumerate(LABELS_14):
        col = labels[:, i]
        if col.sum() == 0 or col.sum() == len(col):
            aucs[name] = float("nan")
        else:
            aucs[name] = roc_auc_score(col, logits[:, i])

    valid = [v for v in aucs.values() if v == v]  # 排除 nan
    aucs["mean"] = sum(valid) / len(valid) if valid else 0.0
    return aucs


@torch.no_grad()
def evaluate(model, loader, criterion, device) -> tuple[float, dict]:
    """
    驗證集評估：計算 loss 與各標籤 AUC。

    Parameters
    ----------
    model : ViTClassifier
    loader : DataLoader
    criterion : loss function
    device : torch.device

    Returns
    -------
    (avg_loss, aucs_dict)
    """
    model.eval()
    total_loss, n = 0.0, 0
    all_logits, all_labels = [], []

    for imgs, lbls in loader:
        imgs, lbls = imgs.to(device), lbls.to(device)
        with autocast("cuda"):
            logits = model(imgs)
            loss = criterion(logits, lbls)
        total_loss += loss.item() * len(imgs)
        n += len(imgs)
        all_logits.append(logits.float())
        all_labels.append(lbls)

    return total_loss / n, compute_auc(all_logits, all_labels)


def train_one_epoch(model, loader, optimizer, criterion, scaler, scheduler, device, grad_clip) -> float:
    """
    單 epoch 訓練。

    Parameters
    ----------
    model : ViTClassifier
    loader : DataLoader
    optimizer : Optimizer
    criterion : loss function
    scaler : GradScaler
    scheduler : LR scheduler
    device : torch.device
    grad_clip : float

    Returns
    -------
    float  平均訓練 loss
    """
    model.train()
    total_loss, n = 0.0, 0

    for imgs, lbls in loader:
        imgs, lbls = imgs.to(device), lbls.to(device)
        optimizer.zero_grad()

        with autocast("cuda"):
            logits = model(imgs)
            loss = criterion(logits, lbls)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        total_loss += loss.item() * len(imgs)
        n += len(imgs)

    return total_loss / n


def main() -> None:
    """訓練主流程。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(CONFIG_FILE))
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    if args.epochs:
        cfg["training"]["epochs"] = args.epochs

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")
    if device.type == "cuda":
        logger.info(f"  {torch.cuda.get_device_name(0)}")

    # ── Data ──────────────────────────────────────────────────────────────────
    logger.info("Loading data...")
    loaders = build_dataloaders(cfg)
    pos_weight = loaders["train"].dataset.pos_weight.to(device)
    logger.info(f"  train={len(loaders['train'].dataset)}  val={len(loaders['val'].dataset)}")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = build_model(cfg).to(device)
    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    logger.info(f"Model: {cfg['model']['name']}  params={total_params:.1f}M")

    # ── Loss / Optimizer ──────────────────────────────────────────────────────
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="mean")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["lr"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    scaler = GradScaler("cuda")

    n_epochs = cfg["training"]["epochs"]
    n_steps  = n_epochs * len(loaders["train"])
    warmup   = int(n_steps * cfg["training"]["scheduler"]["warmup_ratio"])
    scheduler = get_scheduler(
        cfg["training"]["scheduler"]["name"],
        optimizer=optimizer,
        num_warmup_steps=warmup,
        num_training_steps=n_steps,
    )
    logger.info(f"Scheduler: {cfg['training']['scheduler']['name']}  warmup={warmup} steps")

    # ── Checkpoint dir ────────────────────────────────────────────────────────
    ckpt_dir = Path(cfg["checkpoint"]["dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_auc, best_epoch = 0.0, 0

    # ── MLflow ────────────────────────────────────────────────────────────────
    mlflow = setup_mlflow(cfg)

    # ── Training loop ─────────────────────────────────────────────────────────
    with mlflow.start_run():
        mlflow.log_params({
            "model":        cfg["model"]["name"],
            "hidden_size":  cfg["model"]["hidden_size"],
            "num_layers":   cfg["model"]["num_layers"],
            "num_heads":    cfg["model"]["num_heads"],
            "patch_size":   cfg["model"]["patch_size"],
            "epochs":       n_epochs,
            "batch_size":   cfg["training"]["batch_size"],
            "lr":           cfg["training"]["lr"],
            "weight_decay": cfg["training"]["weight_decay"],
        })

        for epoch in range(1, n_epochs + 1):
            t0 = time.time()
            train_loss = train_one_epoch(
                model, loaders["train"], optimizer, criterion,
                scaler, scheduler, device, cfg["training"]["grad_clip"],
            )
            val_loss, val_aucs = evaluate(model, loaders["val"], criterion, device)
            elapsed = time.time() - t0
            mean_auc = val_aucs["mean"]

            logger.info(
                f"Epoch {epoch:02d}/{n_epochs}  "
                f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
                f"val_AUC={mean_auc:.4f}  ({elapsed:.0f}s)"
            )

            top3 = sorted(
                [(k, v) for k, v in val_aucs.items() if k != "mean" and v == v],
                key=lambda x: -x[1],
            )[:3]
            logger.info("  Top-3 AUC: " + "  ".join(f"{k}={v:.3f}" for k, v in top3))

            mlflow.log_metrics({
                "train_loss":   train_loss,
                "val_loss":     val_loss,
                "val_mean_auc": mean_auc,
            }, step=epoch)

            if mean_auc > best_auc:
                best_auc, best_epoch = mean_auc, epoch
                torch.save({
                    "epoch":         epoch,
                    "model_state_dict": model.state_dict(),
                    "val_mean_auc":  mean_auc,
                    "val_aucs":      val_aucs,
                    "cfg":           cfg,
                }, ckpt_dir / "best.pt")
                logger.info(f"  ✓ New best saved (AUC={mean_auc:.4f})")

        logger.info(f"\nBest: epoch={best_epoch}  val_AUC={best_auc:.4f}")
        logger.info(f"Checkpoint: {ckpt_dir / 'best.pt'}")
        mlflow.log_metric("best_val_auc", best_auc)


if __name__ == "__main__":
    main()
