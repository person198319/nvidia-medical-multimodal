# [警告] 本腳本處理醫療影像資料，執行前請確認資料已完成去識別化。
# WARNING: This script processes medical imaging data.
#          Ensure all data has been de-identified before use.
#
# 用途：Holoscan ImageSourceOp — 模擬連續影像串流
#       benchmark 模式：直接產生亂數 tensor（純速度測試）
#       demo 模式：從目錄載入真實 X 光影像（PNG/JPEG）

from pathlib import Path

import numpy as np
from holoscan.conditions import CountCondition
from holoscan.core import Operator, OperatorSpec


class ImageSourceOp(Operator):
    """
    影像來源 Operator — 模擬感測器串流輸入。

    benchmark 模式（image_dir=None）：每次 compute 產生亂數 numpy array，
    零 I/O 開銷，純粹測試推論 pipeline 速度。

    demo 模式（image_dir 指定）：依序讀取目錄內 PNG/JPEG 檔案，
    模擬 PACS worklist 或連拍篩檢送圖情境。

    Parameters
    ----------
    fragment   : Holoscan Application fragment
    image_dir  : str | None
        影像目錄路徑。None = benchmark 模式（亂數）。
    image_size : int
        目標影像邊長，預設 224
    n_images   : int
        要處理的影像總數（含 warmup），需與 CountCondition 一致

    Output ports
    ------------
    image : dict{"array": np.ndarray (1, H, W) float32, "idx": int, "path": str}

    Examples
    --------
    >>> src = ImageSourceOp(app, CountCondition(app, 110),
    ...                     name="source", n_images=110)
    """

    def __init__(self, fragment, *args, image_dir=None,
                 image_size: int = 224, n_images: int = 100, **kwargs):
        self.image_dir  = Path(image_dir) if image_dir else None
        self.image_size = image_size
        self.n_images   = n_images
        self._paths: list[Path] = []
        self._idx = 0
        super().__init__(fragment, *args, **kwargs)

    def initialize(self):
        """初始化：收集目錄內所有影像路徑（demo 模式）。"""
        if self.image_dir is not None:
            exts = {".png", ".jpg", ".jpeg"}
            self._paths = sorted(
                p for p in self.image_dir.iterdir() if p.suffix.lower() in exts
            )
            if not self._paths:
                raise FileNotFoundError(f"No images found in {self.image_dir}")

    def setup(self, spec: OperatorSpec):
        spec.output("image")

    def compute(self, op_input, op_output, context):
        """每次 tick 發出一張影像（亂數或真實檔案）。"""
        if self.image_dir is None:
            # benchmark 模式：亂數灰階 X 光（[0,1] float32）
            arr  = np.random.rand(1, self.image_size, self.image_size).astype(np.float32)
            path = f"synthetic_{self._idx:04d}"
        else:
            # demo 模式：循環讀取真實影像
            from PIL import Image
            p   = self._paths[self._idx % len(self._paths)]
            img = Image.open(p).convert("L").resize(
                (self.image_size, self.image_size)
            )
            arr  = (np.array(img, dtype=np.float32) / 255.0)[np.newaxis]  # (1, H, W)
            path = str(p)

        op_output.emit({"array": arr, "idx": self._idx, "path": path}, "image")
        self._idx += 1
