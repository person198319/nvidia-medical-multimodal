# [警告] 本腳本處理醫療影像資料，執行前請確認資料已完成去識別化。
# WARNING: This script processes medical imaging data.
#          Ensure all data has been de-identified before use.
#
# 用途：Phase 7-b ViT checkpoint → ONNX → TensorRT engine（FP16 / INT8）
#       雙輸出：logits (B,14) + heatmap (B,14,14)
#
# 執行：python export_trt.py --precision fp16
#        python export_trt.py --precision int8
#        python export_trt.py --precision all

import argparse
import logging
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch
import torch.nn as nn

import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

SCRIPT_DIR  = Path(__file__).parent
CONFIG_FILE = SCRIPT_DIR / "config.yaml"
CKPT_PATH   = Path("/workspace/models/checkpoints/chest-xray-vit/best.pt")
EXPORT_DIR  = Path("/workspace/models/exported/chest-xray-vit")
ONNX_PATH   = EXPORT_DIR / "vit_small.onnx"

NUM_CLASSES  = 14
PATCHES_SIDE = 14   # 224 // 16

sys.path.insert(0, str(SCRIPT_DIR))


class _ExportWrapper(nn.Module):
    """
    ONNX 匯出包裝層。

    直接在 forward 內重新計算 attention heatmap，使用 reshape(-1) 確保
    dynamic batch 軸正確，避免 x.shape[0] 被追蹤為靜態常數。

    Parameters
    ----------
    model        : ViTClassifier
    patches_side : int  每側 patch 數（預設 14）

    Returns（forward）
    ------------------
    logits  : Tensor (B, 14)
    heatmap : Tensor (B, 14, 14)  [CLS]→patch attention，heads 平均
    """

    def __init__(self, model, patches_side: int = 14):
        super().__init__()
        self.model       = model
        self.patches_side = patches_side

    def forward(self, x: torch.Tensor):
        logits, _ = self.model.vit(x)

        # att_mat: (B, num_heads, N+1, N+1)，N = patches_side²
        # save_attn=True 確保 MONAI SABlock 在 forward 後存入此屬性
        attn      = self.model.vit.blocks[-1].attn.att_mat
        attn_cls  = attn[:, :, 0, 1:]                              # (B, heads, N)
        attn_map  = attn_cls.mean(dim=1)                           # (B, N)
        heatmap   = attn_map.reshape(-1, self.patches_side, self.patches_side)

        return logits, heatmap


def load_config() -> dict:
    with open(CONFIG_FILE) as f:
        return yaml.safe_load(f)


def load_model(cfg: dict, device: torch.device) -> nn.Module:
    """
    載入 ViTClassifier checkpoint 並凍結。

    Parameters
    ----------
    cfg    : config dict（完整 config.yaml 內容）
    device : torch.device

    Returns
    -------
    ViTClassifier（eval, requires_grad=False）
    """
    from model import build_model

    model = build_model(cfg).to(device)
    ckpt  = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    logger.info(f"Loaded  epoch={ckpt['epoch']}  val_AUC={ckpt['val_mean_auc']:.4f}")
    return model


def export_onnx(model: nn.Module, image_size: int = 224) -> Path:
    """
    ViTClassifier → ONNX（dual output, dynamic batch）。

    使用 _ExportWrapper 確保 att_mat 屬性存取在 ONNX trace 內正確追蹤。

    Parameters
    ----------
    model      : ViTClassifier（eval, no_grad）
    image_size : int

    Returns
    -------
    Path  ONNX 檔案路徑
    """
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)

    dev     = next(model.parameters()).device
    wrapper = _ExportWrapper(model, patches_side=PATCHES_SIDE).to(dev)
    wrapper.eval()

    dummy = torch.randn(1, 1, image_size, image_size, device=dev)

    with torch.no_grad():
        torch.onnx.export(
            wrapper, dummy, str(ONNX_PATH),
            input_names=["input"],
            output_names=["logits", "heatmap"],
            dynamic_axes={
                "input":   {0: "batch"},
                "logits":  {0: "batch"},
                "heatmap": {0: "batch"},
            },
            opset_version=17,
            do_constant_folding=True,
        )

    size_mb = ONNX_PATH.stat().st_size / 1024 ** 2
    logger.info(f"ONNX saved: {ONNX_PATH}  ({size_mb:.1f} MB)")
    return ONNX_PATH


def build_int8_calibrator(trt, cfg: dict):
    """
    TRT INT8 校準器：使用 val set（50 batches × 8 = 400 張）。

    Parameters
    ----------
    trt : tensorrt module
    cfg : config dict

    Returns
    -------
    IInt8EntropyCalibrator2 instance
    """
    from dataset import ChestXrayDataset
    from torch.utils.data import DataLoader

    ds = ChestXrayDataset(
        labels_csv=cfg["data"]["labels_csv"],
        splits_json=cfg["data"]["splits_json"],
        split="val",
        image_size=cfg["data"]["image_size"],
        win_prefix=cfg["data"].get("win_prefix"),
        mnt_prefix=cfg["data"].get("mnt_prefix"),
    )
    loader     = DataLoader(ds, batch_size=8, shuffle=False, num_workers=2)
    cache_file = str(EXPORT_DIR / "int8_calibration.cache")

    class _Calibrator(trt.IInt8EntropyCalibrator2):
        def __init__(self):
            super().__init__()
            self._iter      = iter(loader)
            self._n_done    = 0
            self._max       = 50
            self._cur_batch = None

        def get_batch_size(self):
            return 8

        def get_batch(self, names):
            if self._n_done >= self._max:
                return None
            try:
                imgs, _ = next(self._iter)
            except StopIteration:
                return None
            self._n_done   += 1
            self._cur_batch = imgs.to("cuda", dtype=torch.float32).contiguous()
            torch.cuda.synchronize()
            return [self._cur_batch.data_ptr()]

        def read_calibration_cache(self):
            p = Path(cache_file)
            if p.exists():
                logger.info(f"Using calibration cache: {p}")
                return p.read_bytes()
            return None

        def write_calibration_cache(self, cache):
            Path(cache_file).write_bytes(cache)
            logger.info(f"Calibration cache written: {cache_file}")

    return _Calibrator()


def build_trt_engine(onnx_path: Path, precision: str, cfg: dict,
                     max_batch: int = 32) -> Path:
    """
    ONNX → TRT engine。

    Parameters
    ----------
    onnx_path  : Path
    precision  : "fp16" | "int8"
    cfg        : config dict
    max_batch  : int  optimization profile 最大 batch

    Returns
    -------
    Path  engine 檔案路徑
    """
    import tensorrt as trt

    engine_path = EXPORT_DIR / f"vit_small_{precision}.engine"
    TRT_LOGGER  = trt.Logger(trt.Logger.WARNING)

    logger.info(f"Building TRT engine ({precision.upper()})...")
    t0 = time.time()

    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, TRT_LOGGER)

    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                logger.error(parser.get_error(i))
            raise RuntimeError("ONNX parse failed")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)  # 2 GB

    if precision == "fp16":
        config.set_flag(trt.BuilderFlag.FP16)
    elif precision == "int8":
        config.set_flag(trt.BuilderFlag.FP16)
        config.set_flag(trt.BuilderFlag.INT8)
        config.int8_calibrator = build_int8_calibrator(trt, cfg)

    image_size = cfg["data"]["image_size"]
    profile    = builder.create_optimization_profile()
    profile.set_shape(
        "input",
        min=(1,        1, image_size, image_size),
        opt=(8,        1, image_size, image_size),
        max=(max_batch, 1, image_size, image_size),
    )
    config.add_optimization_profile(profile)

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TRT engine build failed")

    engine_path.write_bytes(bytes(serialized))
    elapsed = time.time() - t0
    size_mb = engine_path.stat().st_size / 1024 ** 2
    logger.info(f"Engine saved: {engine_path}  ({size_mb:.1f} MB, {elapsed:.0f}s)")
    return engine_path


def verify_engine(engine_path: Path, image_size: int = 224) -> None:
    """
    載入 engine，執行一次推論確認 shape 正確。

    Parameters
    ----------
    engine_path : Path
    image_size  : int
    """
    import tensorrt as trt

    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    runtime    = trt.Runtime(TRT_LOGGER)
    engine     = runtime.deserialize_cuda_engine(engine_path.read_bytes())
    context    = engine.create_execution_context()
    context.set_input_shape("input", (1, 1, image_size, image_size))

    d_in      = torch.randn(1, 1, image_size, image_size,
                            dtype=torch.float32, device="cuda")
    d_logits  = torch.zeros(1, NUM_CLASSES,
                            dtype=torch.float32, device="cuda")
    d_heatmap = torch.zeros(1, PATCHES_SIDE, PATCHES_SIDE,
                            dtype=torch.float32, device="cuda")

    context.execute_v2([d_in.data_ptr(), d_logits.data_ptr(), d_heatmap.data_ptr()])
    torch.cuda.synchronize()

    logger.info(
        f"Verify OK  logits={tuple(d_logits.shape)}  "
        f"heatmap={tuple(d_heatmap.shape)}  "
        f"logits[:3]={d_logits[0, :3].cpu().numpy().round(3)}"
    )


def main() -> None:
    """ViT checkpoint → ONNX → TRT engine（FP16 / INT8）主流程。"""
    parser = argparse.ArgumentParser(description="Export ViT-Small to TensorRT")
    parser.add_argument("--precision", choices=["fp16", "int8", "all"], default="fp16")
    args = parser.parse_args()

    cfg    = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    model     = load_model(cfg, device)
    onnx_path = export_onnx(model, cfg["data"]["image_size"])

    precisions = ["fp16", "int8"] if args.precision == "all" else [args.precision]
    for prec in precisions:
        engine_path = build_trt_engine(onnx_path, prec, cfg)
        verify_engine(engine_path, cfg["data"]["image_size"])

    logger.info("Export complete.")


if __name__ == "__main__":
    main()
