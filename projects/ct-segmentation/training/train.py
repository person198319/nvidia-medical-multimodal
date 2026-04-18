# 用途：CT 肝臟分割訓練主程式
# 執行：python train.py --config config.yaml

import argparse
import faulthandler
import logging
import os
import shutil
import sys
import time
from pathlib import Path

# segfault 時輸出 C-level stack trace，協助診斷 ITK/CUDA crash
faulthandler.enable()

import torch
import torch.nn as nn
import yaml
from monai.data import decollate_batch
from monai.inferers import sliding_window_inference
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric
from monai.transforms import AsDiscreted, Compose, Activationsd
from monai.utils import set_determinism

# 同目錄模組
sys.path.insert(0, str(Path(__file__).parent))
from dataset import get_dataloaders, load_config
from model import build_model, count_parameters
from transforms import get_post_transforms

# MLflow（若未安裝或伺服器未啟動則降級為本地記錄）
try:
    import mlflow
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)


def _is_oom(exc: BaseException, _depth: int = 0) -> bool:
    """
    遞迴檢查例外鏈（__cause__ / __context__）是否為記憶體不足錯誤。

    涵蓋以下幾種形式：
    - MemoryError / numpy._ArrayMemoryError：isinstance 直接判斷
    - PyTorch CPU allocator：訊息含 "not enough memory"
    - CUDA OOM：訊息含 "out of memory"
    - NumPy OOM：訊息含 "unable to allocate"

    MONAI Transform pipeline 會用
        raise RuntimeError("applying transform ...") from original_exc
    包裝內層錯誤，需遞迴追溯整條例外鏈才能識別。
    """
    if _depth > 10 or exc is None:
        return False
    # isinstance 直接捕捉 MemoryError 及其子類別（含 numpy._ArrayMemoryError）
    if isinstance(exc, MemoryError):
        return True
    msg = str(exc).lower()
    if any(kw in msg for kw in (
        "not enough memory",       # PyTorch CPU allocator
        "out of memory",           # CUDA OOM
        "unable to allocate",      # numpy _ArrayMemoryError
        "memoryerror",             # bare MemoryError（nibabel bytearray）reraised by DataLoader worker
    )):
        return True
    if exc.__cause__ is not None and _is_oom(exc.__cause__, _depth + 1):
        return True
    if exc.__context__ is not None and _is_oom(exc.__context__, _depth + 1):
        return True
    return False


def parse_args() -> argparse.Namespace:
    """
    解析命令列參數。

    Returns
    -------
    argparse.Namespace
        包含 --config 與 --resume 的 Namespace
    """
    parser = argparse.ArgumentParser(description="CT 肝臟分割訓練腳本")
    parser.add_argument(
        "--config", type=str,
        default=str(Path(__file__).parent / "config.yaml"),
        help="訓練設定檔路徑",
    )
    parser.add_argument(
        "--resume", type=str, default=None,
        help="從指定 checkpoint 路徑繼續訓練",
    )
    return parser.parse_args()


def setup_mlflow(config: dict) -> bool:
    """
    初始化 MLflow 追蹤。
    優先嘗試 config 指定的遠端伺服器；連線失敗時自動降級為本地檔案儲存，
    確保實驗記錄不因伺服器未啟動而完全中斷。
    同名 experiment 已存在時直接沿用，不報錯。

    Parameters
    ----------
    config : dict
        完整設定字典（使用 output 區塊）

    Returns
    -------
    bool
        成功初始化（遠端或本地）回傳 True；MLflow 未安裝回傳 False
    """
    if not MLFLOW_AVAILABLE:
        logger.warning("MLflow not installed; skipping experiment tracking")
        return False

    exp_name = config["output"]["mlflow_experiment"]
    remote_uri = config["output"]["mlflow_tracking_uri"]

    # 優先嘗試遠端伺服器
    try:
        mlflow.set_tracking_uri(remote_uri)
        mlflow.set_experiment(exp_name)   # 已存在則沿用，不存在則建立
        mlflow.search_experiments()       # 測試連線是否真的可用
        logger.info(f"MLflow remote: {remote_uri} / {exp_name}")
        return True
    except Exception as remote_err:
        logger.warning(f"MLflow remote connection failed ({remote_err}); falling back to local storage")

    # 降級：使用本地檔案儲存（log_dir/mlruns）
    try:
        local_dir = Path(config["output"]["log_dir"]) / "mlruns"
        local_dir.mkdir(parents=True, exist_ok=True)
        local_uri = local_dir.as_uri()
        mlflow.set_tracking_uri(local_uri)
        mlflow.set_experiment(exp_name)
        logger.info(f"MLflow local: {local_uri} / {exp_name}")
        return True
    except Exception as local_err:
        logger.warning(f"MLflow local initialization also failed ({local_err}); disabling experiment tracking")
        return False


def log_config_to_mlflow(config: dict) -> None:
    """
    將 config.yaml 的所有超參數記錄至 MLflow。
    使用扁平化 key（如 training.batch_size）方便比較不同 run。

    Parameters
    ----------
    config : dict
        完整設定字典
    """
    def flatten(d: dict, prefix: str = "") -> dict:
        """遞迴扁平化巢狀 dict"""
        items = {}
        for k, v in d.items():
            key = f"{prefix}.{k}" if prefix else k
            if isinstance(v, dict):
                items.update(flatten(v, key))
            else:
                items[key] = v
        return items

    flat = flatten(config)
    # MLflow 參數值必須為字串，且長度 <= 500
    for k, v in flat.items():
        try:
            mlflow.log_param(k, str(v)[:500])
        except Exception:
            pass


def build_optimizer(model: nn.Module, config: dict) -> torch.optim.Optimizer:
    """
    依 config 建立 optimizer。

    Parameters
    ----------
    model : nn.Module
        待訓練模型
    config : dict
        完整設定字典

    Returns
    -------
    torch.optim.Optimizer
        Adam 或 AdamW optimizer

    Example
    -------
    >>> optimizer = build_optimizer(model, config)
    """
    cfg = config["training"]
    opt_name = cfg.get("optimizer", "Adam").lower()

    if opt_name == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=cfg["learning_rate"],
            weight_decay=cfg["weight_decay"],
        )
    else:
        return torch.optim.Adam(
            model.parameters(),
            lr=cfg["learning_rate"],
            weight_decay=cfg["weight_decay"],
        )


def build_scheduler(optimizer: torch.optim.Optimizer, config: dict):
    """
    建立 LR Scheduler（線性 warmup + cosine annealing）。

    Warmup 階段：前 warmup_epochs 個 epoch，LR 從 0 線性爬升至設定值。
    Cosine 階段：從 warmup_epochs 到 max_epochs，LR 依餘弦函數衰減。

    Parameters
    ----------
    optimizer : torch.optim.Optimizer
    config : dict

    Returns
    -------
    torch.optim.lr_scheduler.SequentialLR
        組合後的 scheduler
    """
    cfg = config["training"]
    warmup_epochs = cfg.get("warmup_epochs", 10)
    max_epochs    = cfg["max_epochs"]

    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=0.1,
        end_factor=1.0,
        total_iters=warmup_epochs,
    )
    cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max_epochs - warmup_epochs,
        eta_min=1e-7,
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup_epochs],
    )


def train_one_epoch(
    model: nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    loss_fn: DiceCELoss,
    device: torch.device,
    scaler=None,
) -> float:
    """
    執行一個 epoch 的訓練，回傳平均 loss。

    Parameters
    ----------
    model : nn.Module
        SegResNet（訓練模式）
    loader : DataLoader
        訓練 DataLoader（每批次包含 batch_size × num_samples 個 patch）
    optimizer : torch.optim.Optimizer
    loss_fn : DiceCELoss
        Dice + Cross Entropy 複合損失
    device : torch.device
    scaler : torch.cuda.amp.GradScaler, optional
        AMP 梯度縮放器（config.amp=True 時使用）

    Returns
    -------
    float
        該 epoch 的平均訓練 loss
    """
    model.train()
    total_loss = 0.0
    n_steps = 0

    # 使用 iterator 模式，讓 RAM OOM 的 batch 可單獨捕捉並跳過
    loader_iter = iter(loader)
    while True:
        try:
            batch = next(loader_iter)
        except StopIteration:
            break
        except (RuntimeError, MemoryError) as e:
            if _is_oom(e):
                logger.warning(f"[train] RAM OOM: skipping batch ({type(e).__name__})")
                torch.cuda.empty_cache()
                continue
            raise

        try:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad()

            if scaler is not None:
                # AMP 混合精度前向傳播（Pascal 架構效果有限）
                with torch.amp.autocast("cuda"):
                    outputs = model(images)
                    loss = loss_fn(outputs, labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(images)
                loss = loss_fn(outputs, labels)
                loss.backward()
                optimizer.step()

            total_loss += loss.item()
            n_steps += 1

        except (RuntimeError, MemoryError) as e:
            if _is_oom(e):
                logger.warning(f"[train] VRAM/RAM OOM: skipping batch ({type(e).__name__})")
                torch.cuda.empty_cache()
            else:
                raise

    return total_loss / max(n_steps, 1)


def validate(
    model: nn.Module,
    loader,
    post_transforms: Compose,
    dice_metric: DiceMetric,
    device: torch.device,
    roi_size: list,
    sw_batch_size: int = 1,
) -> dict:
    """
    以 Sliding Window Inference 對驗證集計算 Dice Score。

    Sliding Window Inference 說明：
    驗證時輸入為完整 CT 體積（不裁 patch），體積過大無法直接送入 GPU，
    改以滑動窗口方式逐一推論 [96,96,96] 的 patch，再拼接為完整預測圖。
    overlap=0.25 減少重疊計算量，降低 GTX 1080 Ti 11GB VRAM 壓力。

    Parameters
    ----------
    model : nn.Module
        SegResNet（推論模式）
    loader : DataLoader
        驗證 DataLoader（batch_size=1，全體積）
    post_transforms : Compose
        後處理 Pipeline（softmax + argmax + one-hot）
    dice_metric : DiceMetric
        MONAI Dice 計算器（include_background=False）
    device : torch.device
    roi_size : list
        滑動窗口大小，需與訓練 patch 一致
    sw_batch_size : int
        滑動窗口推論的批次大小，設 1 減少 VRAM 峰值用量

    Returns
    -------
    dict
        {"liver_dice": float, "tumor_dice": float, "mean_dice": float}
    """
    model.eval()
    dice_metric.reset()
    torch.cuda.empty_cache()

    with torch.no_grad():
        for batch in loader:
            # 取得檔名（供 OOM 訊息顯示）
            fname_raw = batch.get("image_meta_dict", {}).get("filename_or_obj", ["unknown"])
            if isinstance(fname_raw, (list, tuple)):
                fname_raw = fname_raw[0]
            fname = Path(str(fname_raw)).name

            try:
                images = batch["image"].to(device)
                labels = batch["label"].to(device)

                # 滑動窗口推論：overlap=0.25 降低 VRAM 壓力
                val_outputs = sliding_window_inference(
                    inputs=images,
                    roi_size=roi_size,
                    sw_batch_size=sw_batch_size,
                    predictor=model,
                    overlap=0.25,
                    progress=False,
                )

                # 後處理：decollate 移除 batch 維度（(1,C,D,H,W) → (C,D,H,W)），
                # 使 post_transforms 的 softmax/argmax 正確沿 dim=0（類別維度）運作
                for pred_item, label_item in zip(
                    decollate_batch(val_outputs), decollate_batch(labels)
                ):
                    data = post_transforms({"pred": pred_item, "label": label_item})
                    # unsqueeze 還原 batch 維度供 DiceMetric 使用
                    dice_metric(
                        y_pred=data["pred"].unsqueeze(0),
                        y=data["label"].unsqueeze(0),
                    )

            except (RuntimeError, MemoryError) as e:
                if _is_oom(e):
                    logger.warning(f"OOM skipped: {fname}")
                else:
                    raise
            finally:
                torch.cuda.empty_cache()

    torch.cuda.empty_cache()

    # 計算最終 Dice（shape: (num_classes-1,) = (2,)）
    dice_scores = dice_metric.aggregate().cpu().numpy()
    dice_metric.reset()

    return {
        "liver_dice": float(dice_scores[0]) if len(dice_scores) > 0 else 0.0,
        "tumor_dice": float(dice_scores[1]) if len(dice_scores) > 1 else 0.0,
        "mean_dice":  float(dice_scores.mean()),
    }


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: dict,
    config: dict,
    is_best: bool = False,
) -> Path:
    """
    依命名規則儲存 checkpoint，並在 is_best=True 時額外複製一份 best.pth。

    命名格式（依 config.yaml）：
    ct-seg_segresnet_{epoch:04d}_dice{val_dice:.4f}.pth

    Parameters
    ----------
    model : nn.Module
    optimizer : torch.optim.Optimizer
    epoch : int
    metrics : dict
        含 mean_dice, liver_dice, tumor_dice 的指標字典
    config : dict
    is_best : bool
        若為 True，額外儲存 best.pth

    Returns
    -------
    Path
        儲存的 checkpoint 路徑
    """
    ckpt_dir = Path(config["output"]["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # 依命名規則組合檔名
    name = (
        config["output"]["checkpoint_name_pattern"]
        .format(epoch=epoch, val_dice=metrics["mean_dice"])
    )
    ckpt_path = ckpt_dir / name

    torch.save({
        "epoch":       epoch,
        "model_state": model.state_dict(),
        "optim_state": optimizer.state_dict(),
        "metrics":     metrics,
        "config":      config,
    }, ckpt_path)

    if is_best:
        best_path = ckpt_dir / "best.pth"
        shutil.copyfile(ckpt_path, best_path)
        logger.info(f"Best model updated: {best_path}  (mean_dice={metrics['mean_dice']:.4f})")

    return ckpt_path


def main() -> None:
    """
    訓練主流程：
    設定 seed → 載入 config → 建立 DataLoader / Model / Loss / Optimizer / Scheduler
    → 訓練迴圈（train one epoch → validate → checkpoint → MLflow log）
    → 輸出最終結果
    """
    args = parse_args()
    config = load_config(Path(args.config))

    # ── 基礎設定 ─────────────────────────────────────────
    seed = config["training"]["seed"]
    set_determinism(seed=seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}  seed: {seed}")

    # ── MLflow 初始化 ────────────────────────────────────
    use_mlflow = setup_mlflow(config)

    # ── DataLoader ───────────────────────────────────────
    cache_rate  = config["dataloader"]["cache_rate"]
    num_workers = config["dataloader"]["num_workers"]
    logger.info(f"Building DataLoader (cache_rate={cache_rate}, num_workers={num_workers})...")
    train_loader, val_loader, _ = get_dataloaders(config)

    # ── Model ────────────────────────────────────────────
    model = build_model(config, device)
    params = count_parameters(model)
    logger.info(f"SegResNet trainable parameters: {params['trainable']:,}")

    # ── 從 checkpoint 繼續訓練 ───────────────────────────
    start_epoch = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        start_epoch = ckpt["epoch"] + 1
        logger.info(f"Resuming from epoch {start_epoch} ({args.resume})")

    # ── Loss / Metric ────────────────────────────────────
    # DiceCELoss：Dice loss（處理類別不平衡）+ CE loss（穩定訓練初期梯度）
    # class_weights：[background, liver, tumor] = [0.2, 1.0, 3.0]，強化稀少 tumor 的梯度
    _cw = config["loss"].get("class_weights")
    _weight = torch.tensor(_cw, dtype=torch.float32).to(device) if _cw else None
    loss_fn = DiceCELoss(
        to_onehot_y=True,      # 自動將 label 轉為 one-hot
        softmax=True,          # 對 logits 套用 softmax
        lambda_dice=config["loss"]["lambda_dice"],
        lambda_ce=config["loss"]["lambda_ce"],
        weight=_weight,        # CE 部分的類別權重
    )

    # DiceMetric：不含背景，分別計算肝臟（class 1）與腫瘤（class 2）
    dice_metric = DiceMetric(
        include_background=False,
        reduction="mean_batch",
        get_not_nans=False,
    )

    # 後處理 Pipeline（softmax + argmax + one-hot，供 DiceMetric 使用）
    post_transforms = get_post_transforms(num_classes=config["data"]["num_classes"])

    # ── Optimizer / Scheduler ────────────────────────────
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)

    # AMP：Ampere（RTX 3060）Tensor Core 完整支援，使用新版 API（PyTorch 2.6+）
    use_amp = config["training"].get("amp", False)
    scaler  = torch.amp.GradScaler("cuda") if use_amp and device.type == "cuda" else None
    if use_amp:
        logger.info("AMP mixed precision enabled (Ampere Tensor Core FP16 acceleration)")

    # ── 訓練狀態追蹤 ────────────────────────────────────
    max_epochs    = config["training"]["max_epochs"]
    val_interval  = config["training"].get("val_interval", 5)
    best_dice     = -1.0
    best_epoch    = -1
    best_metrics  = {}
    # Early Stopping：連續 es_patience 輪 validation 無改善則提前結束
    # 0 = 停用；15 = 連續 15 次 val（若 val_interval=5 即最多等 75 epoch）
    es_patience       = config["training"].get("early_stopping_patience", 0)
    es_no_improve     = 0      # 當前連續未改善的 val 輪數

    # ── MLflow Run ──────────────────────────────────────
    logger.info("Starting MLflow run...")
    mlflow_run = None
    if use_mlflow:
        mlflow_run = mlflow.start_run()
        log_config_to_mlflow(config)
    import psutil
    ram = psutil.virtual_memory()
    logger.info(f"[init] MLflow run OK  RAM: {ram.used/1024**3:.1f}/{ram.total/1024**3:.1f} GB  Entering training loop")

    try:
        # ── 主訓練迴圈 ───────────────────────────────────
        for epoch in range(start_epoch, max_epochs):
            epoch_start = time.time()

            train_loss = train_one_epoch(
                model, train_loader, optimizer, loss_fn, device, scaler
            )
            scheduler.step()

            epoch_time = time.time() - epoch_start
            current_lr = optimizer.param_groups[0]["lr"]
            logger.info(
                f"Epoch [{epoch+1:3d}/{max_epochs}]  "
                f"loss={train_loss:.4f}  "
                f"lr={current_lr:.2e}  "
                f"time={epoch_time:.0f}s"
            )

            # MLflow：每 epoch 記錄 train_loss
            if use_mlflow:
                mlflow.log_metric("train_loss", train_loss, step=epoch)
                mlflow.log_metric("lr", current_lr, step=epoch)

            # ── Validation ───────────────────────────────
            if (epoch + 1) % val_interval == 0:
                logger.info(f"Epoch {epoch+1}: Running Sliding Window Validation...")
                val_start = time.time()

                metrics = validate(
                    model, val_loader, post_transforms, dice_metric,
                    device, config["transforms"]["roi_size"],
                    sw_batch_size=config["training"].get("sw_batch_size", 1),
                )

                val_time = time.time() - val_start
                logger.info(
                    f"  val_dice（mean）  = {metrics['mean_dice']:.4f}  "
                    f"  liver = {metrics['liver_dice']:.4f}  "
                    f"  tumor = {metrics['tumor_dice']:.4f}  "
                    f"  ({val_time:.0f}s)"
                )

                # MLflow：分類別 Dice
                if use_mlflow:
                    mlflow.log_metric("val_dice_mean",  metrics["mean_dice"],  step=epoch)
                    mlflow.log_metric("val_dice_liver", metrics["liver_dice"], step=epoch)
                    mlflow.log_metric("val_dice_tumor", metrics["tumor_dice"], step=epoch)

                # 儲存 checkpoint（is_best 時額外存 best.pth）
                is_best = metrics["mean_dice"] > best_dice
                save_checkpoint(model, optimizer, epoch, metrics, config, is_best)

                if is_best:
                    best_dice    = metrics["mean_dice"]
                    best_epoch   = epoch + 1
                    best_metrics = metrics.copy()
                    es_no_improve = 0
                else:
                    es_no_improve += 1
                    if es_patience > 0:
                        logger.info(
                            f"  Early stop counter: {es_no_improve}/{es_patience}  "
                            f"(best={best_dice:.4f} @ epoch {best_epoch})"
                        )

                # Early Stopping 觸發
                if es_patience > 0 and es_no_improve >= es_patience:
                    logger.info(
                        f"Early stopping triggered: no improvement for "
                        f"{es_patience} validation rounds "
                        f"(best mean_dice={best_dice:.4f} @ epoch {best_epoch})"
                    )
                    break

    finally:
        # 確保 MLflow run 無論是否中途中斷都能正常結束
        if use_mlflow and mlflow_run is not None:
            mlflow.end_run()

    # ── 訓練結束摘要 ─────────────────────────────────────
    logger.info("=" * 55)
    logger.info("Training complete")
    logger.info(f"Best Epoch     : {best_epoch}")
    logger.info(f"Best mean Dice : {best_dice:.4f}")
    logger.info(f"  liver Dice   : {best_metrics.get('liver_dice', 0):.4f}")
    logger.info(f"  tumor Dice   : {best_metrics.get('tumor_dice', 0):.4f}")
    logger.info(f"Best model saved: {config['output']['checkpoint_dir']}/best.pth")
    logger.info("=" * 55)


# Windows multiprocessing 需要 main guard
if __name__ == "__main__":
    main()
