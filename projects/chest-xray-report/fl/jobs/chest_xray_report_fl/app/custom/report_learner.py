# [警告] 本腳本處理醫療影像資料，執行前請確認資料已完成去識別化。
# WARNING: This script processes medical imaging data.
#          Ensure all data has been de-identified before use.
#
# 用途：ReportLearner — NVFlare client 端 Learner
#
# 每個 FL round 的 train() 流程：
#   1. 從 global weights 分離 densenet.* 和 lora.* 兩組
#   2. load 到各自模型
#   3. DenseNet train 1 epoch（BCE loss，14 labels，AMP FP16）
#   4. DenseNet 對 train images 推論 → sigmoid > 0.5 的 label 名稱 → condition text
#   5. 用 condition text 組成 LoRA training prompt（替換 user 區塊）
#   6. LoRA train 1 epoch（causal LM loss，AMP bfloat16）
#   7. 計算兩組 weight diff，合併後回傳 DXO(WEIGHT_DIFF)

import logging
import os
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torchvision.models import densenet121

from peft import PeftModel, get_peft_model_state_dict, set_peft_model_state_dict
from transformers import AutoModelForCausalLM, AutoTokenizer

from nvflare.apis.dxo import DXO, DataKind, from_shareable
from nvflare.apis.fl_constant import ReturnCode
from nvflare.apis.fl_context import FLContext
from nvflare.apis.shareable import Shareable, make_reply
from nvflare.apis.signal import Signal
from nvflare.app_common.abstract.learner_spec import Learner as _FlareLearner
from nvflare.app_common.app_constant import AppConstants

from data_utils import (
    ChestXrayImageDataset,
    ChestXrayReportDataset,
    LABEL_COLS,
    load_site_splits,
)

logger = logging.getLogger(__name__)

NUM_LABELS = 14


# ─────────────────────────────────────────────────────────────────────────────
# DenseNet-121 建構
# ─────────────────────────────────────────────────────────────────────────────

def _build_densenet() -> nn.Module:
    """建立 DenseNet-121，最後 Linear 輸出 14 個 label（不含 sigmoid）。"""
    model = densenet121(weights=None)
    in_features = model.classifier.in_features
    model.classifier = nn.Linear(in_features, NUM_LABELS)
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Learner
# ─────────────────────────────────────────────────────────────────────────────

class ReportLearner(_FlareLearner):
    """
    NVIDIA FLARE Learner — 胸部 X-ray 雙模型聯邦學習。

    每個 round 執行：
      DenseNet-121 training (BCE, FP16) →
      DenseNet inference → condition text →
      LoRA (Phi-3-mini) training (causal LM, bfloat16)

    Parameters
    ----------
    data_root : str
        資料根目錄（container 內 /data）
    densenet_ckpt : str
        DenseNet-121 checkpoint 路徑（初始化用）
    lora_base_model : str
        HF base model ID（"microsoft/Phi-3-mini-4k-instruct"）
    lora_adapter_dir : str
        HF PEFT adapter 目錄（初始化用）
    densenet_lr : float
        DenseNet optimizer learning rate
    lora_lr : float
        LoRA optimizer learning rate
    train_batch_size : int
        DenseNet 訓練 batch size
    lora_train_batch_size : int
        LoRA 訓練 batch size（記憶體較大，預設較小）
    max_length : int
        LoRA 訓練最大序列長度
    """

    def __init__(
        self,
        data_root: str = "/data",
        densenet_ckpt: str = "/data/models/checkpoints/chest-xray-classifier/best.pt",
        lora_base_model: str = "microsoft/Phi-3-mini-4k-instruct",
        lora_adapter_dir: str = "/data/models/checkpoints/chest-xray-llm-nemo/best",
        densenet_lr: float = 1e-4,
        lora_lr: float = 2e-5,
        train_batch_size: int = 8,
        lora_train_batch_size: int = 2,
        max_length: int = 1024,
        warmup_rounds: int = 5,
        lora_sites: list = None,
        max_lora_samples: int = 150,
    ):
        super().__init__()
        self.data_root            = Path(data_root)
        self.densenet_ckpt        = densenet_ckpt
        self.lora_base_model      = lora_base_model
        self.lora_adapter_dir     = lora_adapter_dir
        self.densenet_lr          = densenet_lr
        self.lora_lr              = lora_lr
        self.train_batch_size     = train_batch_size
        self.lora_train_batch_size = lora_train_batch_size
        self.max_length           = max_length
        self.warmup_rounds        = warmup_rounds  # 前 N rounds 只練 DenseNet
        # 單 GPU 環境：限制哪些 site 實際載入並訓練 LoRA（避免多 pod 共用 GPU 時 VRAM OOM）
        self.lora_sites           = lora_sites if lora_sites is not None else ["site-1"]
        # 每輪 LoRA 使用的 sample 數上限（跨輪順序取樣，確保所有資料都被看到）
        # None = 每輪用完整 dataset；150 × 15 LoRA rounds ≈ 2255 samples 剛好走完一遍
        self.max_lora_samples     = max_lora_samples

        # 以下在 initialize() 建立
        self.device          = None
        self.densenet        = None
        self.lora_model      = None  # PeftModel（含 frozen base）
        self.tokenizer       = None
        self.densenet_optim  = None
        self.lora_optim      = None
        self.densenet_scaler = None  # FP16 AMP
        self.train_uids      = []
        self.val_uids        = []
        self.labels_csv      = None
        self.images_dir      = None
        self.report_jsonl    = None
        # 跨輪記錄 LoRA 訓練進度（確保所有 samples 都被看到）
        self._lora_shuffled_indices = None  # 當前 pass 的 shuffle 順序
        self._lora_sample_offset    = 0     # 下一輪從哪個位置開始

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def initialize(self, parts: dict, fl_ctx: FLContext) -> None:
        """載入模型、tokenizer、資料集（只執行一次）。"""
        self.device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        site_name     = fl_ctx.get_identity_name()
        logger.info(f"[{site_name}] Device: {self.device}")

        # ── 路徑設定 ────────────────────────────────────────────────────────
        self.labels_csv   = str(self.data_root / "data/openi/processed/labels.csv")
        self.images_dir   = str(self.data_root / "data/openi/images")
        self.report_jsonl = str(self.data_root / "data/openi/processed/nemo/train.jsonl")
        fl_splits_path    = os.environ.get(
            "FL_SPLITS_JSON",
            str(self.data_root / "data/openi/processed/fl_splits.json"),
        )

        # ── 讀取 site splits ─────────────────────────────────────────────────
        self.train_uids, self.val_uids = load_site_splits(fl_splits_path, site_name)
        logger.info(f"[{site_name}] {len(self.train_uids)} train / {len(self.val_uids)} val UIDs")

        # ── DenseNet-121 ─────────────────────────────────────────────────────
        self.densenet = _build_densenet().to(self.device)
        dn_state = torch.load(self.densenet_ckpt, map_location=self.device)
        if isinstance(dn_state, dict) and "model_state_dict" in dn_state:
            dn_state = dn_state["model_state_dict"]
        self.densenet.load_state_dict(dn_state, strict=True)
        logger.info(f"[{site_name}] DenseNet loaded from {self.densenet_ckpt}")

        self.densenet_optim  = torch.optim.Adam(self.densenet.parameters(), lr=self.densenet_lr)
        # FP16 AMP：RTX 3060 Ampere 完整支援 Tensor Core FP16
        self.densenet_scaler = GradScaler(enabled=(self.device.type == "cuda"))

        # LoRA（Phi-3-mini）採 lazy loading：只在實際需要訓練時才載入
        # 避免多 pod 共用單一 GPU 時同時載入 7.6GB 模型導致 VRAM OOM
        logger.info(f"[{site_name}] LoRA will be lazy-loaded when needed (site in lora_sites: {site_name in self.lora_sites})")

    def _ensure_lora_loaded(self, site_name: str) -> None:
        """Lazy-load Phi-3-mini + LoRA adapter（只在第一次呼叫時執行）。
        若模型已載入但被 offload 到 CPU，則移回 GPU。"""
        if self.lora_model is not None:
            # 已載入：確保在 GPU（上輪 LoRA 結束後可能被 offload 到 CPU）
            if next(self.lora_model.parameters()).device.type == "cpu":
                logger.info(f"[{site_name}] Moving Phi-3-mini back to GPU...")
                self.lora_model.to(self.device)
                torch.cuda.empty_cache()
                logger.info(f"[{site_name}] Phi-3-mini back on GPU")
            return
        logger.info(f"[{site_name}] Lazy-loading Phi-3-mini base model (first LoRA round)...")
        base_model = AutoModelForCausalLM.from_pretrained(
            self.lora_base_model,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            device_map={"": self.device},
        )
        self.lora_model = PeftModel.from_pretrained(
            base_model,
            self.lora_adapter_dir,
            is_trainable=True,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.lora_base_model,
            trust_remote_code=True,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        adapter_params = [p for p in self.lora_model.parameters() if p.requires_grad]
        self.lora_optim = torch.optim.AdamW(adapter_params, lr=self.lora_lr)
        logger.info(f"[{site_name}] LoRA loaded, trainable params: {len(adapter_params)}")

    def finalize(self, fl_ctx: FLContext) -> None:
        pass

    # ── Train ─────────────────────────────────────────────────────────────────

    def train(self, shareable: Shareable, fl_ctx: FLContext,
              abort_signal: Signal) -> Shareable:
        site          = fl_ctx.get_identity_name()
        current_round = shareable.get_header(AppConstants.CURRENT_ROUND)
        logger.info(f"[{site}] Round {current_round}: start training")

        # ── 1. 取得 global weights ───────────────────────────────────────────
        dxo = from_shareable(shareable)
        if dxo.data_kind != DataKind.WEIGHTS:
            logger.error(f"[{site}] Expected WEIGHTS, got {dxo.data_kind}")
            return make_reply(ReturnCode.BAD_TASK_DATA)

        global_weights = dxo.data  # Dict[str, np.ndarray]，含 densenet.* 和 lora.* prefix

        # ── 2. 分離並載入兩組 weights ────────────────────────────────────────
        self._load_densenet_from_global(global_weights)
        self._load_lora_from_global(global_weights)

        if abort_signal.triggered:
            return make_reply(ReturnCode.TASK_ABORTED)

        # ── 3. DenseNet train 1 epoch ────────────────────────────────────────
        dn_loss, num_samples = self._train_densenet(abort_signal)
        logger.info(f"[{site}] Round {current_round}: DenseNet loss={dn_loss:.4f}")

        if abort_signal.triggered:
            return make_reply(ReturnCode.TASK_ABORTED)

        lora_loss = 0.0
        in_warmup    = (current_round < self.warmup_rounds)
        is_lora_site = (site in self.lora_sites)  # 單 GPU 環境：只有指定 site 訓練 LoRA
        do_lora      = (not in_warmup) and is_lora_site

        if in_warmup:
            logger.info(f"[{site}] Round {current_round}: warm-up ({current_round+1}/{self.warmup_rounds}), skipping LoRA")
        elif not is_lora_site:
            logger.info(f"[{site}] Round {current_round}: not in lora_sites {self.lora_sites}, skipping LoRA")
        else:
            # ── 4. Lazy-load Phi-3 → DenseNet 推論 → condition texts ────────
            self._ensure_lora_loaded(site)
            condition_texts = self._infer_condition_texts()
            logger.info(f"[{site}] Generated condition texts for {len(condition_texts)} images")

            # ── 5-6. LoRA train 1 epoch（使用 condition texts）──────────────
            lora_loss = self._train_lora(condition_texts, abort_signal)
            logger.info(f"[{site}] Round {current_round}: LoRA loss={lora_loss:.4f}")

            # LoRA 訓練完畢後 offload Phi-3 到 CPU，釋放 VRAM 給 DenseNet validate
            # 下輪 _ensure_lora_loaded() 會自動偵測並移回 GPU
            self.lora_model.cpu()
            torch.cuda.empty_cache()
            logger.info(f"[{site}] Phi-3-mini offloaded to CPU (VRAM freed for DenseNet)")

            if abort_signal.triggered:
                return make_reply(ReturnCode.TASK_ABORTED)

        # ── 7. 計算 weight diff，合併回傳 ───────────────────────────────────
        weight_diff = {}

        # DenseNet weight diff
        # 跳過 BatchNorm running statistics（num_batches_tracked 是 0-d int tensor）
        # aggregator 中 int tensor + float diff = numpy scalar → DXO 拒絕
        # running_mean/var 聯邦平均語義上無意義；各 site 自行維護即可
        _SKIP_KEYS = ("num_batches_tracked", "running_mean", "running_var")
        local_dn = self.densenet.state_dict()
        for k, v in local_dn.items():
            if any(s in k for s in _SKIP_KEYS):
                continue
            global_key = f"densenet.{k}"
            if global_key in global_weights:
                g = torch.tensor(np.asarray(global_weights[global_key]), dtype=torch.float32).to(self.device)
                diff = (v.float() - g).cpu().numpy()
            else:
                diff = v.float().cpu().numpy()
            weight_diff[f"densenet.{k}"] = diff

        # LoRA adapter weight diff
        # - warmup 階段 or 非 lora_site：送 zero diff（server 聚合後 global LoRA 不變）
        # - lora_site 且 post-warmup：送實際 diff
        if not do_lora:
            # 從 global_weights 中的 lora.* key 建 zero diff（不需要 lora_model）
            # 用 np.atleast_1d 確保結果是 ndarray 而非 scalar（DXO 要求 ndarray）
            for global_key, g_val in global_weights.items():
                if global_key.startswith("lora."):
                    weight_diff[global_key] = np.zeros_like(
                        np.atleast_1d(np.asarray(g_val, dtype=np.float32))
                    )
        else:
            local_lora = get_peft_model_state_dict(self.lora_model)
            for k, v in local_lora.items():
                global_key = f"lora.{k}"
                v_float = v.float()
                if global_key in global_weights:
                    g = torch.from_numpy(global_weights[global_key]).to(self.device)
                    weight_diff[f"lora.{k}"] = (v_float - g).cpu().numpy()
                else:
                    weight_diff[f"lora.{k}"] = v_float.cpu().numpy()

        return DXO(
            data_kind=DataKind.WEIGHT_DIFF,
            data=weight_diff,
            meta={
                AppConstants.NUM_EPOCHS_CURRENT_ROUND: 1,
                "NUM_STEPS_CURRENT_ROUND": num_samples,
                "num_samples": num_samples,
                "densenet_loss": dn_loss,
                "lora_loss": lora_loss,
            },
        ).to_shareable()

    # ── 內部方法 ──────────────────────────────────────────────────────────────

    def _load_densenet_from_global(self, global_weights: Dict) -> None:
        """從 global flat dict 提取 densenet.* 並載入模型（跳過 running statistics）。"""
        _SKIP_KEYS = ("num_batches_tracked", "running_mean", "running_var")
        dn_state = {}
        for k, v in global_weights.items():
            if k.startswith("densenet."):
                param_name = k[len("densenet."):]
                if any(s in param_name for s in _SKIP_KEYS):
                    continue  # 這些 keys 不納入 global 同步，各 site 自行維護
                dn_state[param_name] = torch.tensor(
                    np.asarray(v, dtype=np.float32)
                ).to(self.device)
        if dn_state:
            self.densenet.load_state_dict(dn_state, strict=False)  # strict=False：允許缺少 running stats

    def _load_lora_from_global(self, global_weights: Dict) -> None:
        """從 global flat dict 提取 lora.* 並載入 PEFT adapter（僅 lora_model 已載入時）。"""
        if self.lora_model is None:
            return  # lazy loading：尚未載入時跳過（非 lora_site 或 warmup 階段）
        lora_state = {}
        for k, v in global_weights.items():
            if k.startswith("lora."):
                param_name = k[len("lora."):]
                lora_state[param_name] = torch.tensor(np.asarray(v)).to(self.device).to(torch.bfloat16)
        if lora_state:
            set_peft_model_state_dict(self.lora_model, lora_state)


    def _train_densenet(self, abort_signal: Signal):
        """
        DenseNet-121 訓練一 epoch。

        Returns
        -------
        avg_loss : float
        num_samples : int
        """
        dataset = ChestXrayImageDataset(
            uids=self.train_uids,
            labels_csv=self.labels_csv,
            images_dir=self.images_dir,
            augment=True,
        )
        loader = DataLoader(
            dataset,
            batch_size=self.train_batch_size,
            shuffle=True,
            num_workers=2,
            pin_memory=(self.device.type == "cuda"),
        )

        loss_fn = nn.BCEWithLogitsLoss()
        self.densenet.train()
        total_loss, steps = 0.0, 0

        for batch in loader:
            if abort_signal.triggered:
                break
            images = batch["image"].to(self.device)
            labels = batch["label"].to(self.device)

            self.densenet_optim.zero_grad()
            # FP16 AMP：使用 Tensor Core 加速
            with autocast(enabled=(self.device.type == "cuda"), dtype=torch.float16):
                outputs = self.densenet(images)  # [B, 14]
                loss    = loss_fn(outputs, labels)

            self.densenet_scaler.scale(loss).backward()
            self.densenet_scaler.step(self.densenet_optim)
            self.densenet_scaler.update()

            total_loss += loss.item()
            steps += 1

        return total_loss / max(steps, 1), len(dataset)

    def _infer_condition_texts(self) -> Dict[str, str]:
        """
        用訓練後的 DenseNet 對全部 train images 推論，
        回傳 UID → condition text（sigmoid > 0.5 的 label 名稱）。

        Returns
        -------
        Dict[str, str] : e.g. {"CXR1": "Atelectasis, Cardiomegaly"}
        """
        dataset = ChestXrayImageDataset(
            uids=self.train_uids,
            labels_csv=self.labels_csv,
            images_dir=self.images_dir,
            augment=False,  # 推論不做增強
        )
        loader = DataLoader(
            dataset,
            batch_size=32,
            shuffle=False,
            num_workers=2,
            pin_memory=(self.device.type == "cuda"),
        )

        self.densenet.eval()
        condition_texts = {}

        with torch.no_grad(), autocast(enabled=(self.device.type == "cuda"), dtype=torch.float16):
            for batch in loader:
                images = batch["image"].to(self.device)
                uids   = batch["uid"]
                logits = self.densenet(images)         # [B, 14]
                probs  = torch.sigmoid(logits)         # [B, 14]
                preds  = (probs > 0.5).cpu().numpy()   # [B, 14] bool

                for i, uid in enumerate(uids):
                    # 找出 sigmoid > 0.5 的 label
                    active = [LABEL_COLS[j] for j in range(NUM_LABELS) if preds[i][j]]
                    condition_texts[uid] = ", ".join(active) if active else "No Finding"

        return condition_texts

    def _train_lora(self, condition_texts: Dict[str, str],
                    abort_signal: Signal) -> float:
        """
        LoRA 訓練一 epoch，使用 DenseNet 推論的 condition text 作為 user prompt。

        Parameters
        ----------
        condition_texts : Dict[str, str]
            UID → condition text
        abort_signal : Signal

        Returns
        -------
        avg_loss : float
        """
        dataset = ChestXrayReportDataset(
            uids=self.train_uids,
            report_jsonl=self.report_jsonl,
            tokenizer=self.tokenizer,
            max_length=self.max_length,
            condition_texts=condition_texts,
        )
        n = len(dataset)

        # 跨輪順序取樣：確保每筆資料在 ceil(n/max_lora_samples) 輪內都被看到
        if self.max_lora_samples is not None and self.max_lora_samples < n:
            if self._lora_shuffled_indices is None:
                # 第一次：建立 shuffle 順序（固定 pass 的 random 順序）
                self._lora_shuffled_indices = torch.randperm(n).tolist()
                self._lora_sample_offset = 0

            start = self._lora_sample_offset
            end   = start + self.max_lora_samples

            if end <= n:
                indices = self._lora_shuffled_indices[start:end]
                self._lora_sample_offset = end
            else:
                # 本 pass 剩餘不足 max_lora_samples：取到底，再 reshuffle 補足
                indices = self._lora_shuffled_indices[start:]
                remaining = self.max_lora_samples - len(indices)
                self._lora_shuffled_indices = torch.randperm(n).tolist()
                self._lora_sample_offset = remaining
                indices = indices + self._lora_shuffled_indices[:remaining]

            if self._lora_sample_offset >= n:
                # 剛好走完一遍：下次從頭 reshuffle
                self._lora_shuffled_indices = torch.randperm(n).tolist()
                self._lora_sample_offset = 0

            from torch.utils.data import Subset
            subset = Subset(dataset, indices)
            logger.info(f"LoRA subset: {len(indices)}/{n} samples "
                        f"(offset {start}→{self._lora_sample_offset})")
        else:
            subset = dataset

        loader = DataLoader(
            subset,
            batch_size=self.lora_train_batch_size,
            shuffle=False,  # 順序已由 _lora_shuffled_indices 決定
            num_workers=0,  # tokenizer 不支援多進程
        )

        self.lora_model.train()
        total_loss, steps = 0.0, 0

        for batch in loader:
            if abort_signal.triggered:
                break

            input_ids      = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels         = batch["labels"].to(self.device)

            self.lora_optim.zero_grad()
            # bfloat16 AMP：Phi-3-mini 本身是 bfloat16，autocast 保持一致
            with autocast(enabled=(self.device.type == "cuda"), dtype=torch.bfloat16):
                outputs = self.lora_model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                loss = outputs.loss  # causal LM loss（只算 output token）

            loss.backward()
            # gradient clipping：防止 LLM 訓練梯度爆炸
            torch.nn.utils.clip_grad_norm_(
                [p for p in self.lora_model.parameters() if p.requires_grad],
                max_norm=1.0,
            )
            self.lora_optim.step()

            total_loss += loss.item()
            steps += 1

        return total_loss / max(steps, 1)

    # ── Validate（簡單回傳 DenseNet AUC 估算）────────────────────────────────

    def validate(self, shareable: Shareable, fl_ctx: FLContext,
                 abort_signal: Signal) -> Shareable:
        """
        驗證：計算 DenseNet 在 val set 的 macro-AUC。
        LoRA validation 略過（需要 text generation，成本高）。
        """
        site = fl_ctx.get_identity_name()
        logger.info(f"[{site}] Validation")

        dxo = from_shareable(shareable)
        if dxo.data_kind not in (DataKind.WEIGHTS, DataKind.WEIGHT_DIFF):
            return make_reply(ReturnCode.BAD_TASK_DATA)

        # 載入 global weights 的 DenseNet 部分
        self._load_densenet_from_global(dxo.data)
        self.densenet.eval()

        if len(self.val_uids) == 0:
            logger.warning(f"[{site}] No val UIDs, skipping validation")
            return DXO(
                data_kind=DataKind.METRICS,
                data={"val_auc": 0.0},
            ).to_shareable()

        dataset = ChestXrayImageDataset(
            uids=self.val_uids,
            labels_csv=self.labels_csv,
            images_dir=self.images_dir,
            augment=False,
        )
        loader = DataLoader(
            dataset, batch_size=16, shuffle=False, num_workers=2
        )

        all_probs  = []
        all_labels = []

        with torch.no_grad(), autocast(enabled=(self.device.type == "cuda"), dtype=torch.float16):
            for batch in loader:
                if abort_signal.triggered:
                    return make_reply(ReturnCode.TASK_ABORTED)
                images = batch["image"].to(self.device)
                labels = batch["label"]
                logits = self.densenet(images)
                probs  = torch.sigmoid(logits).cpu().numpy()
                all_probs.append(probs)
                all_labels.append(labels.numpy())

        all_probs  = np.concatenate(all_probs,  axis=0)  # [N, 14]
        all_labels = np.concatenate(all_labels, axis=0)  # [N, 14]

        # 計算每個 label 的 AUC，取 macro 平均
        try:
            from sklearn.metrics import roc_auc_score
            aucs = []
            for i in range(NUM_LABELS):
                if all_labels[:, i].sum() > 0:  # 至少有一個正例才計算
                    auc = roc_auc_score(all_labels[:, i], all_probs[:, i])
                    aucs.append(auc)
            macro_auc = float(np.mean(aucs)) if aucs else 0.0
        except Exception as e:
            logger.warning(f"[{site}] AUC calculation failed: {e}")
            macro_auc = 0.0

        logger.info(f"[{site}] val macro-AUC: {macro_auc:.4f}")

        return DXO(
            data_kind=DataKind.METRICS,
            data={"val_auc": macro_auc},
        ).to_shareable()

    def get_model_for_validation(self, model_name: str,
                                  fl_ctx: FLContext) -> Optional[Shareable]:
        """回傳目前 DenseNet weights（供 cross-site validation）。"""
        weights = {}
        for k, v in self.densenet.state_dict().items():
            weights[f"densenet.{k}"] = v.cpu().numpy()
        lora_sd = get_peft_model_state_dict(self.lora_model)
        for k, v in lora_sd.items():
            weights[f"lora.{k}"] = v.float().cpu().numpy()
        return DXO(data_kind=DataKind.WEIGHTS, data=weights).to_shareable()
