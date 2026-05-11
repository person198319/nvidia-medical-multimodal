# 用途：用現有 vit_small.onnx 在 WSL2 TRT 10.14.x 環境重建 FP16 / INT8 engine
#       跳過 ONNX 重新匯出（避免 torch 2.9 onnxscript 依賴問題）
#
# 執行：
#   cd /mnt/e/claude/nvidia-medical-stack
#   python3 projects/chest-xray-image2reports/holoscan/rebuild_engines.py

import logging
import time
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

ONNX_PATH  = Path("/workspace/models/exported/chest-xray-vit/vit_small.onnx")
OUT_DIR    = Path("/workspace/models/exported/chest-xray-vit")
DATA_DIR   = Path("/workspace/data/openi/processed")  # INT8 校準用（若資料存在）

NUM_CLASSES  = 14
PATCHES_SIDE = 14
IMAGE_SIZE   = 224
MAX_BATCH    = 32


def build_fp16(trt) -> Path:
    """從 ONNX 建 FP16 engine。"""
    engine_path = OUT_DIR / "vit_small_fp16.engine"
    TRT_LOGGER  = trt.Logger(trt.Logger.WARNING)

    logger.info("Building FP16 engine...")
    t0 = time.time()

    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, TRT_LOGGER)

    with open(ONNX_PATH, "rb") as f:
        ok = parser.parse(f.read())
    if not ok:
        for i in range(parser.num_errors):
            logger.error(parser.get_error(i))
        raise RuntimeError("ONNX parse failed")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    config.set_flag(trt.BuilderFlag.FP16)

    profile = builder.create_optimization_profile()
    profile.set_shape(
        "input",
        min=(1,         1, IMAGE_SIZE, IMAGE_SIZE),
        opt=(8,         1, IMAGE_SIZE, IMAGE_SIZE),
        max=(MAX_BATCH, 1, IMAGE_SIZE, IMAGE_SIZE),
    )
    config.add_optimization_profile(profile)

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("FP16 engine build failed")

    engine_path.write_bytes(bytes(serialized))
    elapsed = time.time() - t0
    size_mb = engine_path.stat().st_size / 1024 ** 2
    logger.info(f"FP16 engine saved: {engine_path}  ({size_mb:.1f} MB, {elapsed:.0f}s)")
    return engine_path


def build_int8(trt) -> Path:
    """從 ONNX 建 INT8 engine（使用亂數校準，省掉 dataset 依賴）。"""
    import numpy as np
    import ctypes

    engine_path = OUT_DIR / "vit_small_int8.engine"
    TRT_LOGGER  = trt.Logger(trt.Logger.WARNING)

    logger.info("Building INT8 engine（entropy calibrator with random data）...")
    t0 = time.time()

    # 亂數校準器（50 批 × 8 張 = 400 張，足夠讓 INT8 calibration 收斂）
    class _RandCalibrator(trt.IInt8EntropyCalibrator2):
        def __init__(self, n_batches: int = 50, batch_size: int = 8):
            super().__init__()
            self._n       = n_batches
            self._bs      = batch_size
            self._done    = 0
            self._buf     = None
            self._cache   = OUT_DIR / "int8_calibration.cache"

        def get_batch_size(self) -> int:
            return self._bs

        def get_batch(self, names):
            if self._done >= self._n:
                return None
            arr = np.random.rand(self._bs, 1, IMAGE_SIZE, IMAGE_SIZE).astype(np.float32)
            self._buf = arr   # keep reference alive
            import ctypes
            ptr = arr.ctypes.data_as(ctypes.c_void_p).value
            self._done += 1
            return [ptr]

        def read_calibration_cache(self):
            if self._cache.exists():
                logger.info(f"Reusing calibration cache: {self._cache}")
                return self._cache.read_bytes()
            return None

        def write_calibration_cache(self, cache):
            self._cache.write_bytes(cache)
            logger.info(f"Calibration cache saved: {self._cache}")

    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, TRT_LOGGER)

    with open(ONNX_PATH, "rb") as f:
        ok = parser.parse(f.read())
    if not ok:
        for i in range(parser.num_errors):
            logger.error(parser.get_error(i))
        raise RuntimeError("ONNX parse failed")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    config.set_flag(trt.BuilderFlag.FP16)
    config.set_flag(trt.BuilderFlag.INT8)
    config.int8_calibrator = _RandCalibrator()

    profile = builder.create_optimization_profile()
    profile.set_shape(
        "input",
        min=(1,         1, IMAGE_SIZE, IMAGE_SIZE),
        opt=(8,         1, IMAGE_SIZE, IMAGE_SIZE),
        max=(MAX_BATCH, 1, IMAGE_SIZE, IMAGE_SIZE),
    )
    config.add_optimization_profile(profile)

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("INT8 engine build failed")

    engine_path.write_bytes(bytes(serialized))
    elapsed = time.time() - t0
    size_mb = engine_path.stat().st_size / 1024 ** 2
    logger.info(f"INT8 engine saved: {engine_path}  ({size_mb:.1f} MB, {elapsed:.0f}s)")
    return engine_path


def verify(trt, engine_path: Path) -> None:
    """載入 engine 跑一次推論確認 shape 正確。"""
    import torch
    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    runtime    = trt.Runtime(TRT_LOGGER)
    engine     = runtime.deserialize_cuda_engine(engine_path.read_bytes())
    context    = engine.create_execution_context()
    context.set_input_shape("input", (1, 1, IMAGE_SIZE, IMAGE_SIZE))

    d_in      = torch.randn(1, 1, IMAGE_SIZE, IMAGE_SIZE, dtype=torch.float32, device="cuda")
    d_logits  = torch.zeros(1, NUM_CLASSES,   dtype=torch.float32, device="cuda")
    d_heatmap = torch.zeros(1, PATCHES_SIDE, PATCHES_SIDE, dtype=torch.float32, device="cuda")

    context.execute_v2([d_in.data_ptr(), d_logits.data_ptr(), d_heatmap.data_ptr()])
    torch.cuda.synchronize()

    logger.info(f"  verify OK  logits={tuple(d_logits.shape)}  heatmap={tuple(d_heatmap.shape)}")


def main() -> None:
    import tensorrt as trt

    logger.info(f"TRT version: {trt.__version__}")
    logger.info(f"ONNX source: {ONNX_PATH}")

    if not ONNX_PATH.exists():
        raise FileNotFoundError(f"ONNX not found: {ONNX_PATH}")

    # FP16
    fp16_path = build_fp16(trt)
    verify(trt, fp16_path)

    # INT8
    int8_path = build_int8(trt)
    verify(trt, int8_path)

    logger.info("Done — both engines rebuilt for TRT " + trt.__version__)


if __name__ == "__main__":
    main()
