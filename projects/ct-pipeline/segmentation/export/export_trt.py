# [警告] 本腳本處理醫療影像資料，執行前請確認資料已完成去識別化。
# WARNING: This script processes medical imaging data.
#          Ensure all data has been de-identified before use.
#
# 用途：將 ONNX 模型轉換為 TensorRT Engine（FP32 / FP16 / INT8），
#       並執行推論 benchmark
#
# 硬體：RTX 3060（Ampere SM 8.6）
#   TensorRT 10.x 完整支援 FP16 / INT8 Tensor Core 加速
#   FP16 預計比 FP32 快 2-3x，INT8 快 3-5x
#
# 執行範例：
#   python export_trt.py                           # FP32（建構 + benchmark）
#   python export_trt.py --fp16                    # FP16
#   python export_trt.py --int8                    # INT8（需要 calibration）
#   python export_trt.py --all-precisions          # FP32 + FP16 + INT8 全部
#   python export_trt.py --load-only --fp16        # 載入已存在的 FP16 engine

import argparse
import json
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import tensorrt as trt
import torch

# ── 預設路徑 ──────────────────────────────────────────────────────────────────
_ROOT           = Path("E:/claude/nvidia-medical-stack")
_DEFAULT_ONNX   = _ROOT / "models/exported/ct-seg_segresnet.onnx"
_ENGINE_DIR     = _ROOT / "models/exported"
_SPLIT_FILE     = _ROOT / "data/splits/task03_split_v1.json"
_DATA_ROOT_OLD  = Path("D:/claude/nvidia-medical-stack")   # split 檔案中的舊路徑
_DATA_ROOT_NEW  = _ROOT                                  # 實際路徑（E 槽）

# 輸入 shape（與訓練/ONNX 匯出一致）
DEFAULT_INPUT_SHAPE = (1, 1, 96, 96, 96)   # (B, C, D, H, W)
NUM_CLASSES         = 3                     # background / liver / tumor

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)


# ─────────────────────────────────────────────────────────────────────────────
# 0. INT8 Calibrator（使用真實 CT 資料做後訓練量化）
# ─────────────────────────────────────────────────────────────────────────────

def _load_ct_patch(nii_path: Path, patch_size: tuple = (96, 96, 96)) -> np.ndarray:
    """
    載入單張 CT NIfTI 並萃取 96³ patch（與訓練前處理一致）。

    前處理步驟：
    1. HU 窗值裁切（-200 ~ 250，肝臟常用範圍）
    2. 正規化至 [0, 1]
    3. 從體積中心萃取 patch

    Parameters
    ----------
    nii_path : Path
        NIfTI CT 檔案路徑（.nii.gz）
    patch_size : tuple
        (D, H, W)，需與 ONNX 輸入 shape 一致

    Returns
    -------
    np.ndarray
        shape (1, 1, D, H, W)，dtype float32
    """
    img = nib.load(str(nii_path)).get_fdata(dtype=np.float32)  # (H, W, D)
    img = np.transpose(img, (2, 0, 1))                          # → (D, H, W)

    # HU 窗值（肝臟：-200 ~ 250）
    hu_min, hu_max = -200.0, 250.0
    img = np.clip(img, hu_min, hu_max)
    img = (img - hu_min) / (hu_max - hu_min)                    # → [0, 1]

    # 從中心萃取 patch
    d, h, w = img.shape
    pd, ph, pw = patch_size
    d0 = max((d - pd) // 2, 0)
    h0 = max((h - ph) // 2, 0)
    w0 = max((w - pw) // 2, 0)
    patch = img[d0:d0+pd, h0:h0+ph, w0:w0+pw]

    # 若體積小於 patch_size，填補至目標大小
    if patch.shape != patch_size:
        padded = np.zeros(patch_size, dtype=np.float32)
        padded[:patch.shape[0], :patch.shape[1], :patch.shape[2]] = patch
        patch = padded

    return patch[np.newaxis, np.newaxis].astype(np.float32)     # (1,1,D,H,W)


class SegResNetCalibrator(trt.IInt8EntropyCalibrator2):
    """
    INT8 後訓練量化 Calibrator（使用實際 CT 驗證集）。

    TensorRT IInt8EntropyCalibrator2 透過 entropy minimization 計算
    每層最佳 scaling factor，適合醫療影像分割模型。

    Parameters
    ----------
    split_file : Path
        資料集分割 JSON 檔（含 val 清單）
    data_root_old : Path
        split 檔案中的舊路徑前綴（需替換）
    data_root_new : Path
        實際資料路徑前綴
    n_samples : int
        用於 calibration 的 CT 樣本數（8-16 張即可）
    cache_file : str
        calibration cache 路徑（下次可跳過重算）
    """

    def __init__(
        self,
        split_file: Path = _SPLIT_FILE,
        data_root_old: Path = _DATA_ROOT_OLD,
        data_root_new: Path = _DATA_ROOT_NEW,
        n_samples: int = 8,
        cache_file: str = str(_ENGINE_DIR / "int8_calibration.cache"),
    ):
        super().__init__()
        self._cache_file = cache_file
        self._index      = 0
        self._buf        = None   # GPU buffer（pycuda 或 torch）

        # 讀取 val split，修正路徑
        with open(split_file) as f:
            splits = json.load(f)
        val_images = [
            Path(str(item["image"]).replace(str(data_root_old), str(data_root_new)))
            for item in splits["val"]
        ]
        # 只取前 n_samples 張（calibration 不需要太多）
        self._files = [p for p in val_images if p.exists()][:n_samples]
        if not self._files:
            raise RuntimeError(
                f"找不到 calibration 資料。請確認 {split_file} 路徑正確，"
                f"或 CT 檔案存在於 {data_root_new}"
            )
        print(f"  [Calib] 使用 {len(self._files)} 張 CT 進行 INT8 calibration")

        # 預先分配 GPU buffer（固定大小）
        self._input_shape = DEFAULT_INPUT_SHAPE
        nbytes = int(np.prod(self._input_shape)) * 4   # float32 = 4 bytes
        self._buf = torch.zeros(self._input_shape, dtype=torch.float32, device="cuda")
        self._nbytes = nbytes

    def get_batch_size(self) -> int:
        """回傳 calibration batch size（固定為 1）。"""
        return 1

    def get_batch(self, names):
        """
        依序提供每張 CT patch 給 TensorRT calibrator。
        回傳 None 代表 calibration 結束。
        """
        if self._index >= len(self._files):
            return None
        nii_path = self._files[self._index]
        self._index += 1
        print(f"  [Calib] {self._index}/{len(self._files)}: {nii_path.name}")
        patch = _load_ct_patch(nii_path, patch_size=self._input_shape[2:])
        self._buf.copy_(torch.from_numpy(patch))
        return [self._buf.data_ptr()]

    def read_calibration_cache(self):
        """若 cache 存在則直接載入，跳過重新 calibration。"""
        if Path(self._cache_file).exists():
            print(f"  [Calib] 載入既有 cache: {self._cache_file}")
            with open(self._cache_file, "rb") as f:
                return f.read()
        return None

    def write_calibration_cache(self, cache):
        """將 calibration 結果寫入 cache，下次可直接載入。"""
        with open(self._cache_file, "wb") as f:
            f.write(cache)
        print(f"  [Calib] Cache 已儲存: {self._cache_file}")


# ─────────────────────────────────────────────────────────────────────────────
# 1. ONNX → TensorRT Engine 建構
# ─────────────────────────────────────────────────────────────────────────────

def build_engine(
    onnx_path: Path,
    engine_path: Path,
    use_fp16: bool = False,
    use_int8: bool = False,
    workspace_gb: float = 6.0,
    calibrator: trt.IInt8Calibrator = None,
) -> Path:
    """
    將 ONNX 模型建構為 TensorRT Engine，並序列化儲存。

    RTX 3060 (Ampere SM 8.6) 支援：
    - FP32：精度最高，作為基準
    - FP16：Tensor Core 加速，精度損失 < 0.1 Dice，速度約 2-3x
    - INT8：最快，需 calibration，適合高吞吐推論

    Parameters
    ----------
    onnx_path : Path
        輸入的 .onnx 檔案路徑
    engine_path : Path
        輸出的 .trt Engine 路徑
    use_fp16 : bool
        啟用 FP16 Tensor Core 模式
    use_int8 : bool
        啟用 INT8 模式（需搭配 calibrator）
    workspace_gb : float
        builder workspace 大小（GB），RTX 3060 12 GB VRAM 建議 6 GB
    calibrator : trt.IInt8Calibrator, optional
        INT8 calibrator（use_int8=True 時必須提供）

    Returns
    -------
    Path
        序列化後的 .trt 檔案路徑

    Example
    -------
    >>> path = build_engine(Path("ct-seg.onnx"), Path("ct-seg_fp16.trt"), use_fp16=True)
    """
    engine_path = Path(engine_path)
    engine_path.parent.mkdir(parents=True, exist_ok=True)

    precision = "INT8" if use_int8 else ("FP16" if use_fp16 else "FP32")
    print(f"  [Build] ONNX source  : {onnx_path}")
    print(f"  [Build] Precision    : {precision}")
    print(f"  [Build] Workspace    : {workspace_gb} GB")

    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, TRT_LOGGER)

    # 解析 ONNX
    with open(onnx_path, "rb") as f:
        raw = f.read()
    if not parser.parse(raw):
        for i in range(parser.num_errors):
            print(f"  [Error] ONNX parse failed: {parser.get_error(i)}")
        raise RuntimeError("ONNX parse failed. Check ONNX opset and TensorRT version compatibility.")
    print(f"  [Build] ONNX parsed: {network.num_layers} layers")

    # 設定 builder config
    config = builder.create_builder_config()
    config.set_memory_pool_limit(
        trt.MemoryPoolType.WORKSPACE,
        int(workspace_gb * 1024 ** 3),
    )

    # FP16（Ampere Tensor Core 完整支援）
    if use_fp16 or use_int8:
        if builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)
            print(f"  [Build] FP16 Tensor Core enabled (Ampere SM 8.6)")
        else:
            print(f"  [Build] WARNING: platform does not support fast FP16")

    # INT8（需要 calibrator 提供 scaling factors）
    if use_int8:
        if builder.platform_has_fast_int8:
            config.set_flag(trt.BuilderFlag.INT8)
            if calibrator is not None:
                config.int8_calibrator = calibrator
                print(f"  [Build] INT8 enabled with EntropyCalibrator2")
            else:
                print(f"  [Build] WARNING: INT8 enabled but no calibrator provided")
        else:
            print(f"  [Build] WARNING: platform does not support fast INT8, falling back to FP16")

    # 建構並序列化 engine（Ampere 約 1-3 分鐘）
    print(f"  [Build] Optimizing engine ({precision})...")
    t0 = time.time()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"TensorRT engine build failed ({precision})")
    elapsed = time.time() - t0
    print(f"  [Build] Optimization complete: {elapsed:.1f} s")

    with open(engine_path, "wb") as f:
        f.write(serialized)
    size_mb = engine_path.stat().st_size / 1024 ** 2
    print(f"  [Build] Engine saved: {engine_path} ({size_mb:.1f} MB)")

    return engine_path


# ─────────────────────────────────────────────────────────────────────────────
# 2. Engine 載入
# ─────────────────────────────────────────────────────────────────────────────

def load_engine(engine_path: Path) -> trt.ICudaEngine:
    """
    從磁碟載入已序列化的 TensorRT Engine。

    Parameters
    ----------
    engine_path : Path
        .trt 檔案路徑

    Returns
    -------
    trt.ICudaEngine
        反序列化的 TensorRT Engine 物件

    Example
    -------
    >>> engine = load_engine(Path("ct-seg_fp16.trt"))
    """
    runtime = trt.Runtime(TRT_LOGGER)
    with open(engine_path, "rb") as f:
        engine = runtime.deserialize_cuda_engine(f.read())
    if engine is None:
        raise RuntimeError(f"Failed to load engine: {engine_path}")
    print(f"  [Load] Engine loaded: {engine_path}")
    return engine


# ─────────────────────────────────────────────────────────────────────────────
# 3. 推論 benchmark
# ─────────────────────────────────────────────────────────────────────────────

def benchmark_trt(
    engine: trt.ICudaEngine,
    label: str = "TRT",
    input_shape: tuple = DEFAULT_INPUT_SHAPE,
    n_warmup: int = 5,
    n_runs: int = 50,
) -> dict:
    """
    以 TensorRT Engine 執行推論 benchmark。

    Parameters
    ----------
    engine : trt.ICudaEngine
        已載入的 TensorRT Engine
    label : str
        顯示標籤（如 "TRT-FP32", "TRT-FP16", "TRT-INT8"）
    input_shape : tuple
        輸入 shape (B, C, D, H, W)
    n_warmup : int
        暖機次數（不計入計時）
    n_runs : int
        計時次數

    Returns
    -------
    dict
        包含 avg_ms, std_ms, min_ms, max_ms

    Example
    -------
    >>> result = benchmark_trt(engine, label="TRT-FP16")
    >>> print(f"{result['avg_ms']:.1f} ms")
    """
    context = engine.create_execution_context()

    # 配置輸入輸出緩衝區（GPU）
    dummy_input = torch.zeros(input_shape, dtype=torch.float32, device="cuda")
    output_shape = (input_shape[0], NUM_CLASSES, *input_shape[2:])
    output_buf   = torch.zeros(output_shape, dtype=torch.float32, device="cuda")

    # TensorRT 10.x API：用 tensor name 設定位址
    input_name  = engine.get_tensor_name(0)
    output_name = engine.get_tensor_name(1)
    context.set_tensor_address(input_name,  dummy_input.data_ptr())
    context.set_tensor_address(output_name, output_buf.data_ptr())

    stream = torch.cuda.Stream()

    # Warm-up
    for _ in range(n_warmup):
        context.execute_async_v3(stream_handle=stream.cuda_stream)
    torch.cuda.synchronize()

    # 正式計時
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        context.execute_async_v3(stream_handle=stream.cuda_stream)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)

    result = {
        "label":  label,
        "avg_ms": float(np.mean(times)),
        "std_ms": float(np.std(times)),
        "min_ms": float(np.min(times)),
        "max_ms": float(np.max(times)),
    }
    print(f"  [{label}] avg {result['avg_ms']:.1f} ms  "
          f"std {result['std_ms']:.1f}  "
          f"min {result['min_ms']:.1f}  "
          f"max {result['max_ms']:.1f}")
    return result


# ─────────────────────────────────────────────────────────────────────────────
# 4. 主流程
# ─────────────────────────────────────────────────────────────────────────────

def main():
    """
    TensorRT 轉換主流程（支援 FP32 / FP16 / INT8，或一次全部建構）。
    輸出各精度的 engine 檔案與 benchmark 比較表。
    """
    parser = argparse.ArgumentParser(
        description="ONNX → TensorRT Engine (RTX 3060 Ampere SM 8.6)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--onnx", type=Path, default=_DEFAULT_ONNX)
    parser.add_argument("--output-dir", type=Path, default=_ENGINE_DIR)
    parser.add_argument("--fp16", action="store_true", help="建構 FP16 engine")
    parser.add_argument("--int8", action="store_true", help="建構 INT8 engine")
    parser.add_argument("--all-precisions", action="store_true",
                        help="建構 FP32 + FP16 + INT8 全部")
    parser.add_argument("--workspace", type=float, default=6.0,
                        help="TensorRT workspace (GB)")
    parser.add_argument("--benchmark", action="store_true",
                        help="建構後執行 benchmark")
    parser.add_argument("--load-only", action="store_true",
                        help="跳過建構，直接載入已存在的 engine 並 benchmark")
    parser.add_argument("--runs", type=int, default=50, help="Benchmark 次數")
    args = parser.parse_args()

    print("=" * 65)
    print("  ONNX → TensorRT Engine Conversion")
    print(f"  Hardware: RTX 3060 (Ampere SM 8.6, 12 GB VRAM)")
    print("=" * 65)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. TensorRT requires a GPU.")

    gpu_name = torch.cuda.get_device_name(0)
    sm_major, sm_minor = torch.cuda.get_device_capability(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"\n  GPU  : {gpu_name}")
    print(f"  SM   : {sm_major}.{sm_minor}")
    print(f"  VRAM : {vram_gb:.1f} GB")
    print(f"  TRT  : {trt.__version__}\n")

    if sm_major < 7:
        print(f"[ERROR] {gpu_name} (SM {sm_major}.{sm_minor}) is not supported by TensorRT 10.")
        raise SystemExit(1)

    # 決定要建構的精度列表
    if args.all_precisions:
        precisions = [
            ("FP32", False, False),
            ("FP16", True,  False),
            ("INT8", True,  True),
        ]
    else:
        precisions = [(
            "INT8" if args.int8 else ("FP16" if args.fp16 else "FP32"),
            args.fp16 or args.int8,
            args.int8,
        )]

    results = []

    for prec_label, fp16, int8 in precisions:
        engine_path = args.output_dir / f"ct-seg_segresnet_{prec_label.lower()}.trt"
        print(f"\n{'='*40}")
        print(f"  Precision: {prec_label}")
        print(f"{'='*40}")

        if args.load_only:
            if not engine_path.exists():
                print(f"  [Skip] Engine not found: {engine_path}")
                continue
            engine = load_engine(engine_path)
        else:
            # INT8 需要建立 calibrator
            calibrator = None
            if int8:
                calibrator = SegResNetCalibrator(
                    split_file=_SPLIT_FILE,
                    data_root_old=_DATA_ROOT_OLD,
                    data_root_new=_DATA_ROOT_NEW,
                    n_samples=8,
                    cache_file=str(args.output_dir / "int8_calibration.cache"),
                )
            engine_path = build_engine(
                onnx_path=args.onnx,
                engine_path=engine_path,
                use_fp16=fp16,
                use_int8=int8,
                workspace_gb=args.workspace,
                calibrator=calibrator,
            )
            engine = load_engine(engine_path)

        if args.benchmark or args.load_only or args.all_precisions:
            result = benchmark_trt(
                engine,
                label=f"TRT-{prec_label}",
                input_shape=DEFAULT_INPUT_SHAPE,
                n_runs=args.runs,
            )
            result["engine_path"] = str(engine_path)
            result["size_mb"] = engine_path.stat().st_size / 1024**2
            results.append(result)

    # ── 比較摘要 ─────────────────────────────────────────────
    if results:
        # 已知基準（來自 Run 2 集中式訓練）
        baselines = [
            {"label": "PyTorch FP32 (CUDA)",   "avg_ms": 45.5,   "size_mb": None},
            {"label": "ORT CPU (baseline)",      "avg_ms": 1319.0, "size_mb": None},
            {"label": "Triton gRPC (ONNX+CUDA)", "avg_ms": 267.0,  "size_mb": None},
        ]

        print("\n" + "=" * 65)
        print("  Model Format Comparison -- Inference Speed (1 patch, 96^3)")
        print("=" * 65)
        print(f"  {'Format':<30} {'Latency (ms)':>13} {'Speedup vs ORT CPU':>20}")
        print(f"  {'-'*30} {'-'*13} {'-'*20}")
        ort_baseline = 1319.0
        for b in baselines:
            sp = ort_baseline / b["avg_ms"]
            print(f"  {b['label']:<30} {b['avg_ms']:>13.1f} {sp:>18.1f}x")
        print(f"  {'-'*30} {'-'*13} {'-'*20}")
        for r in results:
            sp = ort_baseline / r["avg_ms"]
            print(f"  {r['label']:<30} {r['avg_ms']:>13.1f} {sp:>18.1f}x  [{r['size_mb']:.1f} MB]")
        print("=" * 65)
        print("\n  Run model_format_comparison.py for full analysis with Dice scores.")


if __name__ == "__main__":
    main()
