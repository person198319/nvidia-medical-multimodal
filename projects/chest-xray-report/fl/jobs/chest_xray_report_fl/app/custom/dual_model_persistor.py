# [警告] 本腳本處理醫療影像資料，執行前請確認資料已完成去識別化。
# WARNING: This script processes medical imaging data.
#          Ensure all data has been de-identified before use.
#
# 用途：DualModelPersistor — NVFlare server 端 ModelPersistor
#
# 設計：
#   global weights 用 prefixed flat dict 同時儲存兩個模型：
#     densenet.{k}  →  DenseNet-121 權重
#     lora.{k}      →  LoRA adapter 權重（不含 frozen base model）
#
#   - load_model()：從 checkpoints 讀取兩個模型並合併成 flat dict
#   - save_model()：把 flat dict 拆回兩個模型分別儲存
#
# 繼承 nvflare.app_common.abstract.model_persistor.ModelPersistor（同 PTFileModelPersistor 介面）

import logging
import os
from pathlib import Path
from typing import Dict

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from torchvision.models import densenet121

from nvflare.apis.fl_context import FLContext
from nvflare.app_common.abstract.model_persistor import ModelPersistor
from nvflare.app_common.abstract.model import ModelLearnable, ModelLearnableKey

logger = logging.getLogger(__name__)

NUM_LABELS = 14  # Atelectasis ~ Hernia


def _build_densenet() -> torch.nn.Module:
    """
    建立 DenseNet-121（out_features=14, sigmoid 已移除，由 loss 自行處理）。
    使用 torchvision 原生結構，與 Phase 1 checkpoints 相容。
    """
    model = densenet121(weights=None)
    # 替換 classifier：1024 → 14
    in_features = model.classifier.in_features
    model.classifier = torch.nn.Linear(in_features, NUM_LABELS)
    return model


def _load_densenet_weights(model: torch.nn.Module, ckpt_path: str) -> torch.nn.Module:
    """從 best.pt 載入 DenseNet-121 權重。"""
    state = torch.load(ckpt_path, map_location="cpu")
    # 支援 {"model_state_dict": ...} 或直接是 state_dict
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state, strict=True)
    return model


def _load_lora_adapter_weights(adapter_dir: str) -> Dict[str, torch.Tensor]:
    """
    從 HF PEFT adapter 目錄讀取 adapter_model.safetensors（或 .bin），
    只回傳 adapter 層的參數（不含 frozen base model）。

    Returns
    -------
    Dict[str, Tensor] : adapter 參數的 state dict
    """
    # 嘗試 safetensors 格式
    safetensors_path = Path(adapter_dir) / "adapter_model.safetensors"
    bin_path         = Path(adapter_dir) / "adapter_model.bin"

    if safetensors_path.exists():
        try:
            from safetensors.torch import load_file
            weights = load_file(str(safetensors_path), device="cpu")
            logger.info(f"Loaded LoRA adapter from {safetensors_path}")
            return weights
        except ImportError:
            logger.warning("safetensors not installed, falling back to .bin")

    if bin_path.exists():
        weights = torch.load(str(bin_path), map_location="cpu")
        logger.info(f"Loaded LoRA adapter from {bin_path}")
        return weights

    # fallback：用 PEFT 載整個模型再抽 adapter 參數
    logger.info(f"Loading LoRA via PEFT from {adapter_dir}")
    base_model = AutoModelForCausalLM.from_pretrained(
        "microsoft/Phi-3-mini-4k-instruct",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    peft_model  = PeftModel.from_pretrained(base_model, adapter_dir)
    # 只取 adapter 參數（名稱含 "lora_"）
    adapter_sd  = {
        k: v for k, v in peft_model.state_dict().items()
        if "lora_" in k or "modules_to_save" in k
    }
    del peft_model, base_model
    return adapter_sd


def build_global_weights(densenet_ckpt: str, lora_adapter_dir: str) -> Dict:
    """
    讀取兩個 checkpoint，合併成 prefixed flat dict。

    Returns
    -------
    Dict[str, np.ndarray] : 合併後的 global weights
    """
    import numpy as np

    # 1) DenseNet（跳過 running statistics：num_batches_tracked/running_mean/running_var）
    # 這些 keys 是 0-d int tensor，聯邦平均語義上無意義且會在 aggregator 中變 scalar
    _SKIP_KEYS = ("num_batches_tracked", "running_mean", "running_var")
    densenet   = _build_densenet()
    densenet   = _load_densenet_weights(densenet, densenet_ckpt)
    densenet_sd = {
        f"densenet.{k}": v.cpu().float().numpy()
        for k, v in densenet.state_dict().items()
        if not any(s in k for s in _SKIP_KEYS)
    }

    # 2) LoRA adapter
    lora_sd = _load_lora_adapter_weights(lora_adapter_dir)
    lora_sd_np = {
        f"lora.{k}": v.cpu().float().numpy()
        for k, v in lora_sd.items()
    }

    merged = {**densenet_sd, **lora_sd_np}
    logger.info(f"Global weights: {len(densenet_sd)} densenet keys + {len(lora_sd_np)} lora keys")
    return merged


class DualModelPersistor(ModelPersistor):
    """
    NVFlare server 端 ModelPersistor，管理 DenseNet + LoRA 雙模型的 global weights。

    global weights 格式：prefixed flat dict（numpy arrays）
        densenet.{k}  →  DenseNet-121 全部參數
        lora.{k}      →  LoRA adapter 參數

    Parameters
    ----------
    densenet_ckpt : str
        DenseNet-121 checkpoint 路徑
    lora_adapter_dir : str
        LoRA adapter 目錄（HF PEFT 格式）
    save_dir : str
        server 儲存 global model 的目錄（每個 round 更新）
    """

    def __init__(
        self,
        densenet_ckpt: str,
        lora_adapter_dir: str,
        save_dir: str = "/tmp/fl_global_model",
    ):
        super().__init__()
        self.densenet_ckpt   = densenet_ckpt
        self.lora_adapter_dir = lora_adapter_dir
        self.save_dir        = Path(save_dir)
        self._global_weights = None  # 第一次 load 後快取

    # ── ModelPersistor 介面 ──────────────────────────────────────────────────

    def load_model(self, fl_ctx: FLContext):
        """
        載入初始 global model。
        第一次呼叫：從 checkpoint 建立；之後：從 save_dir 讀取更新後的版本。
        """
        from nvflare.app_common.app_constant import AppConstants

        saved_path = self.save_dir / "global_weights.pt"

        if saved_path.exists():
            # Round > 0：讀取上一輪聚合後的 weights
            import torch
            import numpy as np
            data = torch.load(str(saved_path), map_location="cpu")
            logger.info(f"Loaded global weights from {saved_path}")
            # 用 np.asarray 確保 0-d tensor（如 num_batches_tracked）轉成 ndarray 而非 scalar
            self._global_weights = {k: np.asarray(v.numpy() if hasattr(v, "numpy") else v)
                                     for k, v in data.items()}
        else:
            # Round 0：從 checkpoint 初始化
            logger.info("Initializing global weights from checkpoints")
            self._global_weights = build_global_weights(
                self.densenet_ckpt, self.lora_adapter_dir
            )

        # 包裝成 ModelLearnable 回傳（FullModelShareableGenerator 要求）
        ml = ModelLearnable()
        ml[ModelLearnableKey.WEIGHTS] = self._global_weights
        ml[ModelLearnableKey.META] = {}
        return ml

    def save_model(self, model, fl_ctx: FLContext):
        """
        聚合後把新的 global weights 儲存至磁碟。

        Parameters
        ----------
        model : ModelDescriptor
            更新後的 global model
        """
        import torch

        self.save_dir.mkdir(parents=True, exist_ok=True)
        # model 可能是 ModelLearnable 或直接是 dict
        if isinstance(model, dict) and ModelLearnableKey.WEIGHTS in model:
            weights = model[ModelLearnableKey.WEIGHTS]
        else:
            weights = model  # fallback: treat as flat dict

        # 轉成 Tensor 再存（方便下一輪讀取）
        save_dict = {}
        for k, v in weights.items():
            if hasattr(v, "numpy"):
                save_dict[k] = v
            else:
                import numpy as np
                save_dict[k] = torch.from_numpy(np.array(v))

        saved_path = self.save_dir / "global_weights.pt"
        torch.save(save_dict, str(saved_path))
        logger.info(f"Saved global weights to {saved_path} ({len(save_dict)} keys)")

    def get_model_inventory(self, fl_ctx: FLContext):
        return {}
