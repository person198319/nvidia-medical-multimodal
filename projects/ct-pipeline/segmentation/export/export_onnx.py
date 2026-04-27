# [警告] 本腳本處理醫療影像資料，執行前請確認資料已完成去識別化。
# WARNING: This script processes medical imaging data.
#          Ensure all data has been de-identified before use.
#
# 用途：將訓練完成的 SegResNet 匯出為 ONNX 格式，供後續 TensorRT 轉換使用
# 執行範例：
#   python export_onnx.py --checkpoint D:/claude/nvidia-medical-stack/models/checkpoints/ct-seg/best.pth
#   python export_onnx.py --checkpoint best.pth --output ct-seg_v1.onnx --benchmark

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

# 將 training 目錄加入 sys.path，以便 import build_model / load_config
_TRAINING_DIR = Path(__file__).parent.parent / "training"
sys.path.insert(0, str(_TRAINING_DIR))
from model import build_model, load_config  # noqa: E402

# 預設輸出路徑
_DEFAULT_OUTPUT = Path("D:/claude/nvidia-medical-stack/models/exported/ct-seg_segresnet.onnx")

# GTX 1080 Ti 推論時的建議 patch size（與訓練一致）
DEFAULT_INPUT_SHAPE = (1, 1, 96, 96, 96)   # (B, C, D, H, W)


# ─────────────────────────────────────────────────────────────────────────────
# 1. 匯出
# ─────────────────────────────────────────────────────────────────────────────

def export_to_onnx(
    model: torch.nn.Module,
    output_path: Path,
    input_shape: tuple = DEFAULT_INPUT_SHAPE,
    opset_version: int = 17,
    dynamic_axes: dict = None,
) -> Path:
    """
    將 PyTorch 模型匯出為 ONNX 格式。

    Parameters
    ----------
    model : torch.nn.Module
        已載入權重且設為 eval 模式的 SegResNet
    output_path : Path
        輸出 .onnx 檔案路徑
    input_shape : tuple
        虛擬輸入 shape，格式 (B, C, D, H, W)
    opset_version : int
        ONNX opset 版本，建議 17（TensorRT 10 支援）
    dynamic_axes : dict
        動態軸設定，None 表示固定 shape

    Returns
    -------
    Path
        匯出完成的 .onnx 檔案路徑

    Example
    -------
    >>> onnx_path = export_to_onnx(model, Path("models/exported/ct-seg_v1.onnx"))
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 固定 shape 匯出（TensorRT engine 需要固定輸入維度）
    dummy_input = torch.zeros(input_shape, device=next(model.parameters()).device)

    print(f"  [Export] input shape : {input_shape}")
    print(f"  [Export] opset       : {opset_version}")
    print(f"  [Export] output path : {output_path}")

    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        export_params=True,           # 權重內嵌至 ONNX
        opset_version=opset_version,
        do_constant_folding=True,     # 常數折疊優化（減少運算節點）
        input_names=["input"],
        output_names=["output"],
        dynamic_axes=dynamic_axes,    # None = 固定 shape
    )

    size_mb = output_path.stat().st_size / 1024 ** 2
    print(f"  [Export] Done. File size: {size_mb:.1f} MB")
    return output_path


# ─────────────────────────────────────────────────────────────────────────────
# 2. 驗證圖結構
# ─────────────────────────────────────────────────────────────────────────────

def verify_onnx(onnx_path: Path) -> bool:
    """
    驗證 ONNX 模型的圖結構是否合法。

    Parameters
    ----------
    onnx_path : Path
        .onnx 檔案路徑

    Returns
    -------
    bool
        驗證通過回傳 True

    Example
    -------
    >>> ok = verify_onnx(Path("models/exported/ct-seg_v1.onnx"))
    """
    print(f"  [Verify] Loading {onnx_path} ...")
    model_proto = onnx.load(str(onnx_path))
    onnx.checker.check_model(model_proto)   # 失敗時拋出 ValidationError

    # 印出基本 graph 資訊
    graph = model_proto.graph
    print(f"  [Verify] Nodes   : {len(graph.node)}")
    print(f"  [Verify] Inputs  : {[i.name for i in graph.input]}")
    print(f"  [Verify] Outputs : {[o.name for o in graph.output]}")
    print("  [Verify] ONNX graph is valid")
    return True


# ─────────────────────────────────────────────────────────────────────────────
# 3. PyTorch vs OnnxRuntime 數值比對
# ─────────────────────────────────────────────────────────────────────────────

def compare_outputs(
    model: torch.nn.Module,
    onnx_path: Path,
    input_shape: tuple = DEFAULT_INPUT_SHAPE,
    rtol: float = 1e-3,
    atol: float = 1e-5,
) -> bool:
    """
    比較 PyTorch 與 ONNX Runtime 的輸出是否一致（數值誤差驗證）。

    Parameters
    ----------
    model : torch.nn.Module
        PyTorch 原始模型
    onnx_path : Path
        匯出的 ONNX 模型路徑
    input_shape : tuple
        測試輸入 shape
    rtol : float
        相對誤差容忍度
    atol : float
        絕對誤差容忍度

    Returns
    -------
    bool
        兩者輸出誤差在容忍範圍內回傳 True

    Example
    -------
    >>> ok = compare_outputs(model, Path("ct-seg_v1.onnx"))
    >>> print("PyTorch vs ONNX 一致" if ok else "輸出不一致，請檢查")
    """
    device = next(model.parameters()).device

    # 固定隨機種子，確保兩者使用相同輸入
    torch.manual_seed(0)
    np.random.seed(0)
    dummy_np = np.random.randn(*input_shape).astype(np.float32)
    dummy_torch = torch.from_numpy(dummy_np).to(device)

    # PyTorch 推論
    model.eval()
    with torch.no_grad():
        pt_out = model(dummy_torch).cpu().numpy()

    # ONNX Runtime 推論（強制使用 CPU，避免 ORT GPU provider 版本相容問題）
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] \
        if ort.get_device() == "GPU" else ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(onnx_path), providers=providers)
    ort_out = sess.run(None, {"input": dummy_np})[0]

    # 數值比對
    match = np.allclose(pt_out, ort_out, rtol=rtol, atol=atol)
    max_diff = np.abs(pt_out - ort_out).max()
    mean_diff = np.abs(pt_out - ort_out).mean()

    print(f"  [Compare] max  diff : {max_diff:.2e}")
    print(f"  [Compare] mean diff : {mean_diff:.2e}")
    print(f"  [Compare] rtol={rtol}, atol={atol} → {'PASS' if match else 'FAIL'}")

    return match


# ─────────────────────────────────────────────────────────────────────────────
# 4. 推論基準測試
# ─────────────────────────────────────────────────────────────────────────────

def benchmark_onnx(onnx_path: Path, input_shape: tuple, n_runs: int = 50) -> float:
    """
    以 ONNX Runtime 跑推論基準測試，回傳平均推論時間。

    Parameters
    ----------
    onnx_path : Path
        .onnx 模型路徑
    input_shape : tuple
        輸入 shape (B, C, D, H, W)
    n_runs : int
        測試次數，預設 50

    Returns
    -------
    float
        平均推論時間（毫秒）
    """
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] \
        if ort.get_device() == "GPU" else ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(onnx_path), providers=providers)

    dummy = np.random.randn(*input_shape).astype(np.float32)

    # Warm-up：前 5 次不計入
    for _ in range(5):
        sess.run(None, {"input": dummy})

    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        sess.run(None, {"input": dummy})
        times.append((time.perf_counter() - t0) * 1000)  # ms

    avg_ms = float(np.mean(times))
    std_ms = float(np.std(times))
    min_ms = float(np.min(times))
    max_ms = float(np.max(times))

    print(f"  [Benchmark] {n_runs} runs (warm-up 5)")
    print(f"  [Benchmark] avg : {avg_ms:.1f} ms")
    print(f"  [Benchmark] std : {std_ms:.1f} ms")
    print(f"  [Benchmark] min : {min_ms:.1f} ms  /  max : {max_ms:.1f} ms")

    return avg_ms


# ─────────────────────────────────────────────────────────────────────────────
# 5. 主流程
# ─────────────────────────────────────────────────────────────────────────────

def main():
    """
    匯出主流程：載入 checkpoint → 匯出 ONNX → 驗證 → 輸出比對 → （可選）Benchmark。
    """
    parser = argparse.ArgumentParser(
        description="SegResNet → ONNX 匯出工具",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("D:/claude/nvidia-medical-stack/models/checkpoints/ct-seg/best.pth"),
        help="訓練完成的 .pth 檔案路徑",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=_DEFAULT_OUTPUT,
        help="輸出 .onnx 檔案路徑",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=_TRAINING_DIR / "config.yaml",
        help="config.yaml 路徑",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=17,
        help="ONNX opset 版本",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="匯出後跑推論 benchmark（50 次）",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("  SegResNet -> ONNX Export")
    print("=" * 60)

    # ── 1. 載入設定與模型 ──────────────────────────────────────
    print("\n[1/4] Loading model and checkpoint")
    config = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device : {device}")
    if device.type == "cuda":
        print(f"  GPU    : {torch.cuda.get_device_name(0)}")

    model = build_model(config, device)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    epoch = ckpt.get("epoch", "?")
    dice  = ckpt.get("best_dice", "?")
    print(f"  checkpoint : {args.checkpoint.name}  (epoch={epoch}, dice={dice})")

    # ── 2. 匯出 ONNX ───────────────────────────────────────────
    print("\n[2/4] Exporting ONNX")
    onnx_path = export_to_onnx(
        model,
        args.output,
        input_shape=DEFAULT_INPUT_SHAPE,
        opset_version=args.opset,
    )

    # ── 3. 驗證圖結構 ──────────────────────────────────────────
    print("\n[3/4] Verifying ONNX graph")
    verify_onnx(onnx_path)

    # ── 4. PyTorch vs ORT 數值比對 ─────────────────────────────
    print("\n[4/4] PyTorch vs ONNX Runtime output comparison")
    ok = compare_outputs(model, onnx_path, input_shape=DEFAULT_INPUT_SHAPE)
    if not ok:
        print("  [WARNING] Output difference exceeds tolerance. Check model or opset settings.")

    # ── （可選）Benchmark ──────────────────────────────────────
    if args.benchmark:
        print("\n[Extra] ONNX Runtime Benchmark")
        benchmark_onnx(onnx_path, input_shape=DEFAULT_INPUT_SHAPE, n_runs=50)

    print("\n" + "=" * 60)
    print(f"  Done! ONNX model saved to:\n  {onnx_path.resolve()}")
    print("=" * 60)


if __name__ == "__main__":
    main()
