# [警告] 本腳本處理醫療影像資料，執行前請確認資料已完成去識別化。
# WARNING: This script processes medical imaging data.
#          Ensure all data has been de-identified before use.
#
# 用途：Holoscan TRTInferenceOp — 載入 vit_small_fp16/int8.engine
#       輸入 (1,1,224,224)，輸出 logits (1,14) + heatmap (1,14,14)
#       與 export_trt.py 的 verify_engine() 使用相同的 execute_v2 方式

import time
from pathlib import Path

import torch
from holoscan.core import Operator, OperatorSpec

NUM_CLASSES  = 14
PATCHES_SIDE = 14   # 224 // 16


class TRTInferenceOp(Operator):
    """
    TensorRT 推論 Operator（ViT-Small 雙輸出）。

    使用已建好的 vit_small_fp16.engine 或 vit_small_int8.engine，
    pre-allocate GPU 輸出 buffer，避免每次 compute 重複 malloc。

    Parameters
    ----------
    fragment    : Holoscan Application fragment
    engine_path : str | Path
        TRT engine 檔案路徑
    precision   : str
        "fp16" 或 "int8"（僅用於 log 說明）

    Input ports
    -----------
    tensor : dict{"tensor": Tensor(1,1,224,224) cuda, "idx": int, "path": str}

    Output ports
    ------------
    result : dict{
        "logits"     : Tensor(1,14) cuda,
        "heatmap"    : Tensor(1,14,14) cuda,
        "latency_ms" : float,  # TRT execute 時間
        "idx"        : int,
        "path"       : str,
    }

    Examples
    --------
    >>> infer = TRTInferenceOp(app, name="infer",
    ...             engine_path="/workspace/models/exported/chest-xray-vit/vit_small_fp16.engine",
    ...             precision="fp16")
    """

    def __init__(self, fragment, *args,
                 engine_path: str,
                 precision: str = "fp16",
                 **kwargs):
        self.engine_path = Path(engine_path)
        self.precision   = precision
        # TRT objects（initialize() 時才建立）
        self._trt_runtime = None
        self._engine      = None
        self._context     = None
        self._d_logits    = None
        self._d_heatmap   = None
        super().__init__(fragment, *args, **kwargs)

    def initialize(self):
        """載入 TRT engine，pre-allocate 輸出 buffer。"""
        import tensorrt as trt

        trt_logger = trt.Logger(trt.Logger.WARNING)
        self._trt_runtime = trt.Runtime(trt_logger)

        with open(self.engine_path, "rb") as f:
            self._engine = self._trt_runtime.deserialize_cuda_engine(f.read())

        self._context = self._engine.create_execution_context()
        self._context.set_input_shape("input", (1, 1, 224, 224))

        # Pre-allocate 輸出 buffer（固定大小，避免每次 compute malloc）
        self._d_logits  = torch.zeros(1, NUM_CLASSES,
                                      dtype=torch.float32, device="cuda")
        self._d_heatmap = torch.zeros(1, PATCHES_SIDE, PATCHES_SIDE,
                                      dtype=torch.float32, device="cuda")

        print(f"[TRTInferenceOp] Engine loaded: {self.engine_path.name} "
              f"({self.precision.upper()})")

    def setup(self, spec: OperatorSpec):
        spec.input("tensor")
        spec.output("result")

    def compute(self, op_input, op_output, context):
        """執行 TRT 推論，回傳 logits + heatmap + 推論延遲。"""
        data   = op_input.receive("tensor")
        tensor = data["tensor"]   # (1, 1, 224, 224) float32 on CUDA

        t0 = time.perf_counter()
        self._context.execute_v2([
            tensor.data_ptr(),
            self._d_logits.data_ptr(),
            self._d_heatmap.data_ptr(),
        ])
        torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        op_output.emit({
            "logits":      self._d_logits.clone(),
            "heatmap":     self._d_heatmap.clone(),
            "latency_ms":  latency_ms,
            "idx":         data["idx"],
            "path":        data["path"],
        }, "result")
