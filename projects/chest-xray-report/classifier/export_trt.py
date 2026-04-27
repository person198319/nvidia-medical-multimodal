# 用途：DenseNet-121 checkpoint → ONNX → TensorRT engine（FP16 / INT8）
# 執行：python export_trt.py --precision fp16
#        python export_trt.py --precision int8
#        python export_trt.py --precision all

import argparse
import logging
import os
import sys
import time
from pathlib import Path

# torch 必須在 numpy 之前 import，避免 MKL DLL 與 fbgemm.dll 衝突
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch  # noqa: E402

import numpy as np
import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

CLASSIFIER_DIR = Path(__file__).parent
CONFIG_FILE    = CLASSIFIER_DIR / "config.yaml"
CKPT_PATH      = Path("E:/claude/nvidia-medical-stack/models/checkpoints/chest-xray-classifier/best.pt")
EXPORT_DIR     = Path("E:/claude/nvidia-medical-stack/models/exported/chest-xray-classifier")
ONNX_PATH      = EXPORT_DIR / "densenet121.onnx"


def load_config() -> dict:
    with open(CONFIG_FILE) as f:
        return yaml.safe_load(f)


def load_model(cfg: dict) -> torch.nn.Module:
    sys.path.insert(0, str(CLASSIFIER_DIR))
    from model import build_model

    model = build_model(num_classes=cfg["model"]["num_classes"], pretrained=False)
    ckpt  = torch.load(CKPT_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    logger.info(f"Loaded checkpoint (epoch={ckpt['epoch']}, AUC={ckpt['val_mean_auc']:.4f})")
    return model


def export_onnx(model: torch.nn.Module, image_size: int = 224) -> Path:
    """PyTorch → ONNX（dynamic batch）。"""
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 3, image_size, image_size)
    torch.onnx.export(
        model, dummy, str(ONNX_PATH),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
    )
    logger.info(f"ONNX saved: {ONNX_PATH} ({ONNX_PATH.stat().st_size/1024**2:.1f} MB)")
    return ONNX_PATH


def build_int8_calibrator(trt, cfg: dict):
    """
    TRT IInt8EntropyCalibrator2 實作。
    使用 val set 影像做 calibration（PyTorch CUDA tensor，不需 pycuda）。
    """
    sys.path.insert(0, str(CLASSIFIER_DIR))
    from dataset import ChestXrayDataset
    from torch.utils.data import DataLoader

    ds     = ChestXrayDataset(
        labels_csv=cfg["data"]["labels_csv"],
        splits_json=cfg["data"]["splits_json"],
        split="val",
        image_size=cfg["data"]["image_size"],
    )
    loader = DataLoader(ds, batch_size=8, shuffle=False)
    cache_file = str(EXPORT_DIR / "int8_calibration.cache")

    class _Calibrator(trt.IInt8EntropyCalibrator2):
        def __init__(self):
            super().__init__()
            self._iter       = iter(loader)
            self._n_done     = 0
            self._max        = 50      # 50 batches × 8 = 400 calibration images
            self._cur_batch  = None    # keep reference to prevent GC

        def get_batch_size(self):
            return 8

        def get_batch(self, names):
            if self._n_done >= self._max:
                return None
            try:
                imgs, _ = next(self._iter)
            except StopIteration:
                return None
            self._n_done += 1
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


def build_trt_engine(onnx_path: Path, precision: str, cfg: dict, max_batch: int = 32) -> Path:
    """ONNX → TRT engine。precision: 'fp16' | 'int8'"""
    import tensorrt as trt

    engine_path = EXPORT_DIR / f"densenet121_{precision}.engine"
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
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)

    if precision == "fp16":
        config.set_flag(trt.BuilderFlag.FP16)
    elif precision == "int8":
        config.set_flag(trt.BuilderFlag.FP16)
        config.set_flag(trt.BuilderFlag.INT8)
        config.int8_calibrator = build_int8_calibrator(trt, cfg)

    image_size = cfg["data"]["image_size"]
    profile = builder.create_optimization_profile()
    profile.set_shape("input",
        min=(1, 3, image_size, image_size),
        opt=(8, 3, image_size, image_size),
        max=(max_batch, 3, image_size, image_size),
    )
    config.add_optimization_profile(profile)

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TRT engine build failed")

    engine_path.write_bytes(bytes(serialized))
    elapsed = time.time() - t0
    logger.info(f"Engine saved: {engine_path} ({engine_path.stat().st_size/1024**2:.1f} MB, {elapsed:.0f}s)")
    return engine_path


def verify_engine(engine_path: Path, image_size: int = 224) -> None:
    """載入 engine，跑一次推論確認正確（使用 PyTorch CUDA tensor）。"""
    import tensorrt as trt

    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    runtime    = trt.Runtime(TRT_LOGGER)
    engine     = runtime.deserialize_cuda_engine(engine_path.read_bytes())
    context    = engine.create_execution_context()
    context.set_input_shape("input", (1, 3, image_size, image_size))

    d_in  = torch.randn(1, 3, image_size, image_size, dtype=torch.float32, device="cuda")
    d_out = torch.zeros(1, 14, dtype=torch.float32, device="cuda")
    context.execute_v2([d_in.data_ptr(), d_out.data_ptr()])
    torch.cuda.synchronize()

    logger.info(f"Verify OK  shape={tuple(d_out.shape)}  logits[:3]={d_out[0,:3].cpu().numpy().round(3)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export DenseNet-121 to TensorRT")
    parser.add_argument("--precision", choices=["fp16", "int8", "all"], default="fp16")
    args = parser.parse_args()

    cfg   = load_config()
    model = load_model(cfg)
    onnx_path = export_onnx(model, cfg["data"]["image_size"])

    precisions = ["fp16", "int8"] if args.precision == "all" else [args.precision]
    for prec in precisions:
        engine_path = build_trt_engine(onnx_path, prec, cfg)
        verify_engine(engine_path, cfg["data"]["image_size"])

    logger.info("Export complete.")


if __name__ == "__main__":
    main()
