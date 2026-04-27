# [警告] 本腳本處理醫療影像資料，執行前請確認資料已完成去識別化。
# WARNING: This script processes medical imaging data.
#          Ensure all data has been de-identified before use.
#
# 用途：NVIDIA FLARE Learner — 每個醫院 (site) 本地訓練 SegResNet CT 分割模型
#       FedAvg 聯合學習：local train → weight diff → server aggregation → repeat
#
# 架構：
#   SegResNetModel  — 供 server persistor 建立初始模型
#   SegLearner      — client 端 Learner，實作 train / validate / get_model_for_validation
#
# Cache 路徑：/fl_cache/{site_name}/train（kind extraMount → E:\claude\fl-kind\fl_cache\）

import logging
import os
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from monai.data import DataLoader, PersistentDataset, decollate_batch
from monai.inferers import sliding_window_inference
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric
from monai.networks.nets import SegResNet
from monai.transforms import (
    Activations,
    AsDiscrete,
    Compose,
    EnsureChannelFirstd,
    LoadImaged,
    NormalizeIntensityd,
    Orientationd,
    RandCropByPosNegLabeld,
    RandFlipd,
    RandRotate90d,
    ScaleIntensityRanged,
    SpatialPadd,
    Spacingd,
    ToTensord,
)

from nvflare.apis.dxo import DXO, DataKind, from_shareable
from nvflare.apis.fl_constant import ReturnCode
from nvflare.apis.fl_context import FLContext
from nvflare.apis.shareable import Shareable, make_reply
from nvflare.apis.signal import Signal
from nvflare.app_common.abstract.learner_spec import Learner as _FlareLearner
from nvflare.app_common.app_constant import AppConstants, ValidateType

try:
    from data_utils import load_site_datalist           # FLARE runtime (custom/ on sys.path)
except ImportError:
    from custom.data_utils import load_site_datalist   # standalone / fallback

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Model wrapper — used by PTFileModelPersistor on the server side
# ─────────────────────────────────────────────────────────────────────────────

class SegResNetModel(nn.Module):
    """
    Thin nn.Module wrapper around MONAI SegResNet.
    Server-side persistor uses this to create and serialize the global model.

    Parameters
    ----------
    init_filters : int
        Base number of filters (default 8)
    blocks_down : list[int]
        Residual blocks per encoder stage
    blocks_up : list[int]
        Residual blocks per decoder stage
    out_channels : int
        Segmentation classes (3: background / liver / tumor)
    """

    def __init__(
        self,
        init_filters: int = 8,
        blocks_down: list = None,
        blocks_up: list = None,
        out_channels: int = 3,
    ):
        super().__init__()
        blocks_down = blocks_down or [1, 2, 2, 4]
        blocks_up   = blocks_up   or [1, 1, 1]
        self.net = SegResNet(
            spatial_dims=3,
            in_channels=1,
            out_channels=out_channels,
            init_filters=init_filters,
            blocks_down=blocks_down,
            blocks_up=blocks_up,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ─────────────────────────────────────────────────────────────────────────────
# Transform pipelines
# ─────────────────────────────────────────────────────────────────────────────

def _train_transforms(patch_size=(96, 96, 96)):
    return Compose([
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        Spacingd(keys=["image", "label"], pixdim=(2.0, 2.0, 2.0),
                 mode=("bilinear", "nearest")),
        ScaleIntensityRanged(keys=["image"],
                             a_min=-175, a_max=250, b_min=0.0, b_max=1.0, clip=True),
        NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
        SpatialPadd(keys=["image", "label"], spatial_size=patch_size),
        RandCropByPosNegLabeld(keys=["image", "label"], label_key="label",
                               spatial_size=patch_size, pos=3, neg=1, num_samples=2),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
        RandRotate90d(keys=["image", "label"], prob=0.1, max_k=3),
        ToTensord(keys=["image", "label"]),
    ])


def _val_transforms():
    return Compose([
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        Spacingd(keys=["image", "label"], pixdim=(2.0, 2.0, 2.0),
                 mode=("bilinear", "nearest")),
        ScaleIntensityRanged(keys=["image"],
                             a_min=-175, a_max=250, b_min=0.0, b_max=1.0, clip=True),
        NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
        ToTensord(keys=["image", "label"]),
    ])


# ─────────────────────────────────────────────────────────────────────────────
# Learner
# ─────────────────────────────────────────────────────────────────────────────

class SegLearner(_FlareLearner):
    """
    NVIDIA FLARE Learner for CT liver/tumor segmentation.

    Cache 策略：PersistentDataset 將前處理結果寫至 /fl_cache/{site_name}/
    （kind extraMount → E:\\claude\\fl-kind\\fl_cache\\{site_name}\\）
      - Round 0：建立磁碟 cache（~13 min/site）
      - Round 1+：直接讀取（~30 sec/site）

    Parameters
    ----------
    data_root : str
        Root directory of NIfTI files（pod 內為 /data）
    splits_json : str
        JSON listing train/val per site（pod 內 FL_SPLITS_JSON env 優先）
    local_epochs : int
        Local training epochs per FL round（Strategy A=5, Strategy B=1）
    """

    def __init__(
        self,
        data_root: str = "/data",
        splits_json: str = "/data/splits/fl_splits_linux.json",
        local_epochs: int = 1,
        train_batch_size: int = 2,
        val_patch_size: list = None,
        lr: float = 1e-4,
        init_filters: int = 8,
        blocks_down: list = None,
        blocks_up: list = None,
        out_channels: int = 3,
    ):
        super().__init__()
        self.data_root        = Path(data_root)
        self.splits_json      = splits_json
        self.local_epochs     = local_epochs
        self.train_batch_size = train_batch_size
        self.val_patch_size   = tuple(val_patch_size or [96, 96, 96])
        self.lr               = lr
        self.init_filters     = init_filters
        self.blocks_down      = blocks_down or [1, 2, 2, 4]
        self.blocks_up        = blocks_up   or [1, 1, 1]
        self.out_channels     = out_channels

        self.model       = None
        self.optimizer   = None
        self.device      = None
        self.train_loader = None
        self.val_loader  = None
        self.dice_metric = None
        self.post_pred   = None
        self.post_label  = None
        self.scaler      = None
        self.loss_fn     = None

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def initialize(self, parts: dict, fl_ctx: FLContext) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        site_name   = fl_ctx.get_identity_name()
        logger.info(f"[{site_name}] Device: {self.device}")

        self.model = SegResNetModel(
            init_filters=self.init_filters,
            blocks_down=self.blocks_down,
            blocks_up=self.blocks_up,
            out_channels=self.out_channels,
        ).to(self.device)

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)

        self.loss_fn = DiceCELoss(
            to_onehot_y=True, softmax=True, squared_pred=True,
            weight=torch.tensor([0.2, 1.0, 5.0]).to(self.device),
            lambda_ce=3.0,
        )

        # AMP：RTX 3060 Ampere SM 8.6 完整支援 FP16 Tensor Core
        self.scaler = torch.cuda.amp.GradScaler(enabled=(self.device.type == "cuda"))

        # ── Data loaders with PersistentDataset ───────────────────────────────
        # Cache 路徑：/fl_cache/{site_name}/ → E:\claude\fl-kind\fl_cache\{site_name}\
        # 由 kind extraMount + pod hostPath volume 串聯持久至 E: 槽
        splits_path = os.environ.get("FL_SPLITS_JSON", self.splits_json)
        train_list, val_list = load_site_datalist(splits_path, site_name)
        logger.info(f"[{site_name}] {len(train_list)} train / {len(val_list)} val cases")

        train_cache = Path(f"/fl_cache/{site_name}/train")
        val_cache   = Path(f"/fl_cache/{site_name}/val")
        train_cache.mkdir(parents=True, exist_ok=True)
        val_cache.mkdir(parents=True, exist_ok=True)

        cached = len(list(train_cache.glob("*"))) > 0
        logger.info(
            f"[{site_name}] PersistentDataset cache: "
            f"{'hit (skipping preprocessing)' if cached else 'miss (building ~13 min)'}"
        )

        self.train_loader = DataLoader(
            PersistentDataset(data=train_list,
                              transform=_train_transforms(self.val_patch_size),
                              cache_dir=str(train_cache)),
            batch_size=self.train_batch_size, shuffle=True, num_workers=0,
        )
        self.val_loader = DataLoader(
            PersistentDataset(data=val_list,
                              transform=_val_transforms(),
                              cache_dir=str(val_cache)),
            batch_size=1, shuffle=False, num_workers=0,
        )

        self.dice_metric = DiceMetric(
            include_background=False, reduction="mean_batch", get_not_nans=False
        )
        self.post_pred  = Compose([Activations(softmax=True),
                                   AsDiscrete(argmax=True, to_onehot=self.out_channels)])
        self.post_label = AsDiscrete(to_onehot=self.out_channels)

    def finalize(self, fl_ctx: FLContext) -> None:
        pass

    # ── Train ─────────────────────────────────────────────────────────────────

    def train(self, shareable: Shareable, fl_ctx: FLContext,
              abort_signal: Signal) -> Shareable:
        site          = fl_ctx.get_identity_name()
        current_round = shareable.get_header(AppConstants.CURRENT_ROUND)
        logger.info(f"[{site}] Round {current_round}: local training ({self.local_epochs} epochs)")

        dxo = from_shareable(shareable)
        if dxo.data_kind != DataKind.WEIGHTS:
            return make_reply(ReturnCode.BAD_TASK_DATA)

        global_weights = {
            k: (torch.from_numpy(v) if isinstance(v, np.ndarray) else v).to(self.device)
            for k, v in dxo.data.items()
        }
        self.model.load_state_dict(global_weights)
        self.model.train()

        total_loss, steps = 0.0, 0
        for epoch in range(self.local_epochs):
            if abort_signal.triggered:
                return make_reply(ReturnCode.TASK_ABORTED)
            for batch in self.train_loader:
                if abort_signal.triggered:
                    return make_reply(ReturnCode.TASK_ABORTED)
                images = batch["image"].to(self.device)
                labels = batch["label"].to(self.device)
                self.optimizer.zero_grad()
                with torch.cuda.amp.autocast(enabled=(self.device.type == "cuda")):
                    outputs = self.model(images)
                    loss    = self.loss_fn(outputs, labels)
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
                total_loss += loss.item()
                steps += 1

        avg_loss = total_loss / max(steps, 1)
        logger.info(f"[{site}] Round {current_round}: loss={avg_loss:.4f}")

        local_weights = self.model.state_dict()
        weight_diff   = {
            k: (local_weights[k] - global_weights[k]).cpu().numpy()
            for k in local_weights
        }
        num_samples = len(self.train_loader.dataset)

        return DXO(
            data_kind=DataKind.WEIGHT_DIFF,
            data=weight_diff,
            meta={
                AppConstants.NUM_EPOCHS_CURRENT_ROUND: self.local_epochs,
                "NUM_STEPS_CURRENT_ROUND": num_samples,
                "num_samples": num_samples,
                "train_loss": avg_loss,
            },
        ).to_shareable()

    # ── Validate ──────────────────────────────────────────────────────────────

    def validate(self, shareable: Shareable, fl_ctx: FLContext,
                 abort_signal: Signal) -> Shareable:
        site = fl_ctx.get_identity_name()
        logger.info(f"[{site}] Validation")

        dxo = from_shareable(shareable)
        if dxo.data_kind not in (DataKind.WEIGHTS, DataKind.WEIGHT_DIFF):
            return make_reply(ReturnCode.BAD_TASK_DATA)

        self.model.load_state_dict({
            k: (torch.from_numpy(v) if isinstance(v, np.ndarray) else v).to(self.device)
            for k, v in dxo.data.items()
        })
        self.model.eval()
        self.dice_metric.reset()

        with torch.no_grad(), torch.cuda.amp.autocast(enabled=(self.device.type == "cuda")):
            for batch in self.val_loader:
                if abort_signal.triggered:
                    return make_reply(ReturnCode.TASK_ABORTED)
                images  = batch["image"].to(self.device)
                labels  = batch["label"].to(self.device)
                outputs = sliding_window_inference(
                    inputs=images, roi_size=self.val_patch_size,
                    sw_batch_size=1, predictor=self.model, overlap=0.25,
                )
                self.dice_metric(
                    y_pred=[self.post_pred(i) for i in decollate_batch(outputs)],
                    y     =[self.post_label(i) for i in decollate_batch(labels)],
                )

        dice      = self.dice_metric.aggregate()
        liver_dice = float(dice[0])
        tumor_dice = float(dice[1])
        mean_dice  = float(dice.mean())
        logger.info(f"[{site}] Dice mean={mean_dice:.4f} liver={liver_dice:.4f} tumor={tumor_dice:.4f}")

        return DXO(
            data_kind=DataKind.METRICS,
            data={"val_mean_dice": mean_dice, "val_liver_dice": liver_dice,
                  "val_tumor_dice": tumor_dice},
        ).to_shareable()

    # ── Model for cross-site validation ───────────────────────────────────────

    def get_model_for_validation(self, model_name: str,
                                  fl_ctx: FLContext) -> Optional[Shareable]:
        weights = {k: v.cpu().numpy() for k, v in self.model.state_dict().items()}
        return DXO(data_kind=DataKind.WEIGHTS, data=weights).to_shareable()
