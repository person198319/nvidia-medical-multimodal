# [警告] 本腳本處理醫療影像資料，執行前請確認資料已完成去識別化。
# WARNING: This script processes medical imaging data.
#          Ensure all data has been de-identified before use.
#
# 用途：Phase 7-b Holoscan Pipeline — ViT TRT 串流推論
#       架構：ImageSourceOp → PreprocessorOp → TRTInferenceOp → ReporterOp
#
# 執行（WSL2 conda monai 環境）：
#   python pipeline.py --precision fp16
#   python pipeline.py --precision int8
#   python pipeline.py --precision fp16 --image-dir /path/to/xray/images --verbose
#
# 執行（Docker，掛載 /workspace）：
#   docker run --rm --gpus all -v /mnt/e/claude/nvidia-medical-stack:/workspace \
#     holoscan:latest python /workspace/projects/chest-xray-image2reports/holoscan/pipeline.py

import argparse
import os
from pathlib import Path

from holoscan.conditions import CountCondition
from holoscan.core import Application

from operators import ImageSourceOp, PreprocessorOp, ReporterOp, TRTInferenceOp

# 路徑：容器內用 /workspace，WSL2 直接執行用 /mnt/e/claude/nvidia-medical-stack
WORKSPACE = Path(os.environ.get("WORKSPACE_ROOT",
                                "/mnt/e/claude/nvidia-medical-stack"))
ENGINE_DIR = WORKSPACE / "models" / "exported" / "chest-xray-vit"

N_WARMUP  = 10   # 前 N_WARMUP 幀不計入延遲統計


class ChestXrayHoloscanApp(Application):
    """
    胸腔 X 光 ViT 推論 Holoscan Application。

    連接四個 Operator：
    ImageSourceOp → PreprocessorOp → TRTInferenceOp → ReporterOp

    Parameters
    ----------
    precision  : str
        "fp16" 或 "int8"
    n_images   : int
        要推論的影像張數（不含 warmup）
    image_dir  : str | None
        真實影像目錄（None = benchmark 亂數模式）
    verbose    : bool
        True = 每幀印出 Top-3 發現

    Examples
    --------
    >>> app = ChestXrayHoloscanApp(precision="fp16", n_images=100)
    >>> app.run()
    >>> stats = app.reporter.summary()
    """

    def __init__(self, precision: str = "fp16",
                 n_images: int = 100,
                 image_dir: str | None = None,
                 verbose: bool = False):
        super().__init__()
        self.precision  = precision
        self.n_images   = n_images
        self.image_dir  = image_dir
        self.verbose    = verbose
        self.reporter: ReporterOp | None = None

    def compose(self):
        n_total      = self.n_images + N_WARMUP
        engine_path  = ENGINE_DIR / f"vit_small_{self.precision}.engine"

        if not engine_path.exists():
            raise FileNotFoundError(
                f"Engine not found: {engine_path}\n"
                f"請先執行 vit_classifier/export_trt.py --precision {self.precision}"
            )

        source = ImageSourceOp(
            self,
            CountCondition(self, n_total),   # pipeline 在 n_total 幀後自動停止
            name="source",
            image_dir=self.image_dir,
            image_size=224,
            n_images=n_total,
        )
        preproc = PreprocessorOp(self, name="preproc")
        infer   = TRTInferenceOp(
            self,
            name="infer",
            engine_path=str(engine_path),
            precision=self.precision,
        )
        self.reporter = ReporterOp(
            self,
            name="reporter",
            n_warmup=N_WARMUP,
            verbose=self.verbose,
        )

        # 連接 pipeline：source → preproc → infer → reporter
        self.add_flow(source,  preproc,       {("image",  "image")})
        self.add_flow(preproc, infer,          {("tensor", "tensor")})
        self.add_flow(infer,   self.reporter,  {("result", "result")})


def main() -> None:
    """Pipeline CLI 入口。"""
    parser = argparse.ArgumentParser(
        description="Holoscan ViT-Small 胸腔 X 光推論 Pipeline"
    )
    parser.add_argument("--precision",  choices=["fp16", "int8"], default="fp16")
    parser.add_argument("--n-images",   type=int, default=100,
                        help="推論影像張數（不含暖機）")
    parser.add_argument("--image-dir",  default=None,
                        help="真實影像目錄（未指定 = 亂數 benchmark 模式）")
    parser.add_argument("--verbose",    action="store_true",
                        help="每幀印出 Top-3 發現")
    args = parser.parse_args()

    print(f"\n[Pipeline] precision={args.precision}  "
          f"n_images={args.n_images}  "
          f"mode={'demo' if args.image_dir else 'benchmark'}")

    app = ChestXrayHoloscanApp(
        precision=args.precision,
        n_images=args.n_images,
        image_dir=args.image_dir,
        verbose=args.verbose,
    )
    app.run()

    # pipeline 結束後列印統計
    if app.reporter is not None:
        app.reporter.summary()


if __name__ == "__main__":
    main()
