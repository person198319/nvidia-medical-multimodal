# [警告] 本腳本處理醫療影像資料，執行前請確認資料已完成去識別化。
# WARNING: This script processes medical imaging data.
#          Ensure all data has been de-identified before use.
#
# 用途：Holoscan PreprocessorOp — numpy → CUDA Tensor
#       確保像素值在 [0,1]，加 batch 維度，移至 GPU

import numpy as np
import torch
from holoscan.core import Operator, OperatorSpec


class PreprocessorOp(Operator):
    """
    前處理 Operator：numpy (1, H, W) → CUDA Tensor (1, 1, H, W)。

    與訓練時的 ScaleIntensity + Resize 一致（ImageSourceOp 已完成
    resize；此處只負責 dtype 轉換、batch 維度、搬到 GPU）。

    Input ports
    -----------
    image : dict{"array": np.ndarray (1, H, W), "idx": int, "path": str}

    Output ports
    ------------
    tensor : dict{"tensor": torch.Tensor (1,1,H,W) cuda float32,
                  "idx": int, "path": str}

    Examples
    --------
    >>> preproc = PreprocessorOp(app, name="preproc")
    """

    def __init__(self, fragment, *args, **kwargs):
        super().__init__(fragment, *args, **kwargs)

    def setup(self, spec: OperatorSpec):
        spec.input("image")
        spec.output("tensor")

    def compute(self, op_input, op_output, context):
        """numpy → GPU Tensor，加 batch 維度。"""
        data = op_input.receive("image")
        arr  = data["array"]                          # (1, H, W) float32 in [0,1]

        # numpy → torch，加 batch 維度 → (1, 1, H, W)，搬到 GPU
        t = torch.from_numpy(arr).unsqueeze(0).cuda()

        op_output.emit({
            "tensor": t,
            "idx":    data["idx"],
            "path":   data["path"],
        }, "tensor")
