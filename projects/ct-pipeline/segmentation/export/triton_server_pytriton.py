# [警告] 本腳本處理醫療影像資料，執行前請確認資料已完成去識別化。
# WARNING: This script processes medical imaging data.
#          Ensure all data has been de-identified before use.
#
# 用途：使用 nvidia-pytriton 在 WSL2 直接啟動 Triton Inference Server
#       無需 Docker — pytriton 內嵌 Triton C++ core
#
# 啟動方式：
#   cd /mnt/e/claude/nvidia-medical-stack
#   python3 projects/ct-segmentation/export/triton_server_pytriton.py
#
# 依賴：
#   pip install nvidia-pytriton onnxruntime-gpu
#
# 說明：
#   本腳本透過 pytriton Python backend 提供兩個模型服務：
#     1. ct_seg_onnx   — ONNX Runtime + CUDA EP（等效 ONNX CUDA）
#     2. ct_seg_pytorch — PyTorch CUDA（等效 PyTorch CUDA FP32）

import logging
import threading
from pathlib import Path

import numpy as np
import torch

# ONNX Runtime
try:
    import onnxruntime as ort
    _ORT_OK = True
except ImportError:
    _ORT_OK = False
    print("[WARNING] onnxruntime not installed. ONNX model won't be served.")

# PyTriton
try:
    from pytriton.model_config import ModelConfig, Tensor
    from pytriton.triton import Triton, TritonConfig
    _PYTRITON_OK = True
except ImportError:
    _PYTRITON_OK = False
    print("[ERROR] pytriton not installed. pip install nvidia-pytriton")

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

_ROOT    = Path("/mnt/e/claude/nvidia-medical-stack")
_ONNX    = _ROOT / "models/exported/ct-seg_segresnet_run3.onnx"
_CKPT    = _ROOT / "models/checkpoints/ct-seg-run3/best.pth"


# ─────────────────────────────────────────────────────────────────────────────
# ONNX Runtime + CUDA EP inference function
# ─────────────────────────────────────────────────────────────────────────────

class OnnxCudaInferer:
    """
    ONNX Runtime CUDA EP inferer — loaded once, called per request.

    Parameters
    ----------
    onnx_path : Path
        Path to ONNX model file
    """
    def __init__(self, onnx_path: Path):
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )
        providers = [
            ("CUDAExecutionProvider", {"device_id": 0}),
            "CPUExecutionProvider",
        ]
        self.session = ort.InferenceSession(
            str(onnx_path), sess_options=sess_opts, providers=providers
        )
        self.input_name  = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        active_ep = self.session.get_providers()[0]
        logger.info(f"ORT session ready. Active EP: {active_ep}")

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.session.run([self.output_name], {self.input_name: x})[0]


# ─────────────────────────────────────────────────────────────────────────────
# PyTorch CUDA inferer
# ─────────────────────────────────────────────────────────────────────────────

class PytorchCudaInferer:
    """
    PyTorch CUDA inferer — SegResNet FP32.

    Parameters
    ----------
    ckpt_path : Path
        Path to checkpoint .pth file
    """
    def __init__(self, ckpt_path: Path):
        from monai.networks.nets import SegResNet
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = SegResNet(
            spatial_dims=3, in_channels=1, out_channels=3,
            init_filters=32, blocks_down=[1,2,2,4], blocks_up=[1,1,1],
        ).to(self.device)
        ckpt = torch.load(str(ckpt_path), map_location=self.device,
                          weights_only=False)
        state = ckpt.get("model_state", ckpt.get("model_state_dict", ckpt))
        model.load_state_dict(state)
        model.eval()
        self.model = model
        logger.info(f"PyTorch model loaded on {self.device}")

    def __call__(self, x: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            tensor = torch.from_numpy(x).to(self.device)
            out = self.model(tensor)
            return out.cpu().numpy()


# ─────────────────────────────────────────────────────────────────────────────
# pytriton binding functions
# ─────────────────────────────────────────────────────────────────────────────

def make_onnx_fn(inferer: OnnxCudaInferer):
    """
    Return inference callback for pytriton binding.
    pytriton passes requests as list[dict] where each dict maps
    tensor name → np.ndarray.

    Returns
    -------
    callable
        infer_fn(requests) → list[dict]
    """
    lock = threading.Lock()

    def infer_fn(**inputs):
        x = inputs["input"].astype(np.float32)
        with lock:
            output = inferer(x)
        return [{"output": output}]

    return infer_fn


def make_pytorch_fn(inferer: PytorchCudaInferer):
    """Return inference callback for pytriton binding (PyTorch backend)."""
    lock = threading.Lock()

    def infer_fn(**inputs):
        x = inputs["input"].astype(np.float32)
        with lock:
            output = inferer(x)
        return [{"output": output}]

    return infer_fn


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    if not _PYTRITON_OK:
        return

    logger.info("Initializing inference backends ...")

    # Load ONNX model
    onnx_inferer = None
    if _ORT_OK and _ONNX.exists():
        try:
            onnx_inferer = OnnxCudaInferer(_ONNX)
        except Exception as e:
            logger.warning(f"Failed to load ONNX model: {e}")

    # Load PyTorch model
    pytorch_inferer = None
    if _CKPT.exists():
        try:
            pytorch_inferer = PytorchCudaInferer(_CKPT)
        except Exception as e:
            logger.warning(f"Failed to load PyTorch model: {e}")

    # Triton configuration
    triton_cfg = TritonConfig(
        grpc_port=8001,
        http_port=8000,
        metrics_port=8002,
        log_verbose=0,
    )

    logger.info("Starting Triton inference server ...")

    with Triton(config=triton_cfg) as triton:
        # max_batch_size=1: pytriton prepends a batch dim automatically.
        # Tensor shape = per-sample shape (no batch).
        # Model input: (batch=1, ch=1, 96, 96, 96).
        # Client sends: (1, 1, 96, 96, 96); infer_fn receives same array.

        # Bind ONNX model
        if onnx_inferer is not None:
            triton.bind(
                model_name="ct_seg_onnx",
                infer_func=make_onnx_fn(onnx_inferer),
                inputs=[Tensor(name="input",  dtype=np.float32,
                               shape=(1, 96, 96, 96))],
                outputs=[Tensor(name="output", dtype=np.float32,
                                shape=(3, 96, 96, 96))],
                config=ModelConfig(max_batch_size=1),
            )
            logger.info("Bound: ct_seg_onnx (ONNX Runtime CUDA)")

        # Bind PyTorch model
        if pytorch_inferer is not None:
            triton.bind(
                model_name="ct_seg_pytorch",
                infer_func=make_pytorch_fn(pytorch_inferer),
                inputs=[Tensor(name="input",  dtype=np.float32,
                               shape=(1, 96, 96, 96))],
                outputs=[Tensor(name="output", dtype=np.float32,
                                shape=(3, 96, 96, 96))],
                config=ModelConfig(max_batch_size=1),
            )
            logger.info("Bound: ct_seg_pytorch (PyTorch CUDA FP32)")

        logger.info("=" * 55)
        logger.info("  Triton server ready!")
        logger.info("  gRPC: localhost:8001")
        logger.info("  HTTP: http://localhost:8000")
        logger.info("  Models: ct_seg_onnx, ct_seg_pytorch")
        logger.info("=" * 55)
        logger.info("  Run benchmark (from Windows):")
        logger.info("  python projects/ct-segmentation/export/triton_benchmark.py")
        logger.info("=" * 55)

        triton.serve()


if __name__ == "__main__":
    main()
