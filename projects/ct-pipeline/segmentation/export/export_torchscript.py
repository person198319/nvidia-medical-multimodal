# [警告] 本腳本處理醫療影像資料，執行前請確認資料已完成去識別化。
# WARNING: This script processes medical imaging data.
#          Ensure all data has been de-identified before use.
#
# 用途：將訓練完成的 SegResNet 匯出為 TorchScript 格式，供 Triton PyTorch backend 使用
#
# Triton PyTorch backend 需要 TorchScript（.pt），不接受一般 state_dict（.pth）
# 使用 torch.jit.trace（固定 input shape 96×96×96，與訓練設定一致）
#
# 匯出後將 model.pt 複製至：
#   models/triton/ct-seg-pytorch/1/model.pt
#
# 執行範例：
#   python export_torchscript.py
#   python export_torchscript.py --checkpoint models/checkpoints/ct-seg-run3/best.pth
#   python export_torchscript.py --verify  # 驗證 TorchScript 與原始 PyTorch 輸出一致

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

_TRAINING_DIR = Path(__file__).parent.parent / "training"
sys.path.insert(0, str(_TRAINING_DIR))
from model import build_model, load_config  # noqa: E402

_ROOT = Path(__file__).parent.parent.parent.parent  # E:/claude/nvidia-medical-stack
_DEFAULT_CKPT   = _ROOT / "models/checkpoints/ct-seg-run3/best.pth"
_DEFAULT_OUTPUT = _ROOT / "models/exported/ct-seg_segresnet_run3.pt"
_TRITON_TARGET  = _ROOT / "models/triton/ct-seg-pytorch/1/model.pt"
_CONFIG_PATH    = _TRAINING_DIR / "config_run3.yaml"

INPUT_SHAPE = (1, 1, 96, 96, 96)   # (B, C, D, H, W)，與訓練及 ONNX/TRT 匯出一致


def export_torchscript(
    model: torch.nn.Module,
    output_path: Path,
    input_shape: tuple = INPUT_SHAPE,
) -> Path:
    """
    使用 torch.jit.trace 將模型匯出為 TorchScript。

    Parameters
    ----------
    model : torch.nn.Module
        已載入權重且設為 eval 模式的 SegResNet
    output_path : Path
        輸出 .pt 檔案路徑
    input_shape : tuple
        虛擬輸入 shape (B, C, D, H, W)

    Returns
    -------
    Path
        匯出完成的 .pt 檔案路徑

    Notes
    -----
    使用 trace 而非 script，因 SegResNet 含有條件分支（訓練/推論模式），
    trace 在固定 eval 模式下可正確捕捉計算圖。

    Example
    -------
    >>> ts_path = export_torchscript(model, Path("models/exported/model.pt"))
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    device = next(model.parameters()).device
    dummy_input = torch.zeros(input_shape, device=device)

    print(f"  [Trace] input shape : {input_shape}")
    print(f"  [Trace] device      : {device}")
    print(f"  [Trace] output      : {output_path}")

    model.eval()
    with torch.no_grad():
        traced = torch.jit.trace(model, dummy_input)

    traced.save(str(output_path))
    size_mb = output_path.stat().st_size / 1024 ** 2
    print(f"  [Trace] Done. File size: {size_mb:.1f} MB")
    return output_path


def verify_torchscript(
    model: torch.nn.Module,
    ts_path: Path,
    input_shape: tuple = INPUT_SHAPE,
    rtol: float = 1e-4,
    atol: float = 1e-5,
) -> bool:
    """
    驗證 TorchScript 輸出與原始 PyTorch 模型的數值一致性。

    Parameters
    ----------
    model : torch.nn.Module
        原始 PyTorch 模型（eval 模式）
    ts_path : Path
        TorchScript .pt 檔案路徑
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
    >>> ok = verify_torchscript(model, Path("models/exported/model.pt"))
    """
    device = next(model.parameters()).device
    torch.manual_seed(42)
    dummy = torch.randn(input_shape, device=device)

    model.eval()
    ts_model = torch.jit.load(str(ts_path), map_location=device)
    ts_model.eval()

    with torch.no_grad():
        pt_out = model(dummy).cpu().numpy()
        ts_out = ts_model(dummy).cpu().numpy()

    max_diff  = float(np.abs(pt_out - ts_out).max())
    mean_diff = float(np.abs(pt_out - ts_out).mean())
    match = np.allclose(pt_out, ts_out, rtol=rtol, atol=atol)

    print(f"  [Verify] max  diff : {max_diff:.2e}")
    print(f"  [Verify] mean diff : {mean_diff:.2e}")
    print(f"  [Verify] rtol={rtol}, atol={atol} → {'PASS' if match else 'FAIL'}")
    return match


def benchmark_torchscript(
    ts_path: Path,
    input_shape: tuple = INPUT_SHAPE,
    n_warmup: int = 5,
    n_runs: int = 50,
) -> float:
    """
    量測 TorchScript 推論延遲（ms）。

    Parameters
    ----------
    ts_path : Path
        TorchScript .pt 檔案路徑
    input_shape : tuple
        輸入 shape
    n_warmup : int
        暖機次數（不計入統計）
    n_runs : int
        測試次數

    Returns
    -------
    float
        平均推論延遲（ms）

    Example
    -------
    >>> avg_ms = benchmark_torchscript(Path("models/exported/model.pt"))
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ts_model = torch.jit.load(str(ts_path), map_location=device)
    ts_model.eval()

    dummy = torch.randn(input_shape, device=device)

    # 暖機
    with torch.no_grad():
        for _ in range(n_warmup):
            _ = ts_model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()

    latencies = []
    with torch.no_grad():
        for _ in range(n_runs):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = ts_model(dummy)
            if device.type == "cuda":
                torch.cuda.synchronize()
            latencies.append((time.perf_counter() - t0) * 1000)

    avg_ms = float(np.mean(latencies))
    std_ms = float(np.std(latencies))
    print(f"  [Benchmark] {n_runs} runs, device={device}")
    print(f"  [Benchmark] avg={avg_ms:.1f} ms  std={std_ms:.1f} ms")
    return avg_ms


def main():
    """
    主流程：載入 checkpoint → TorchScript 匯出 → 驗證 → 複製至 Triton 目錄。
    """
    parser = argparse.ArgumentParser(
        description="SegResNet → TorchScript 匯出（Triton PyTorch backend 用）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", type=Path, default=_DEFAULT_CKPT,
                        help="訓練完成的 .pth 檔案路徑")
    parser.add_argument("--output", type=Path, default=_DEFAULT_OUTPUT,
                        help="輸出 .pt 檔案路徑")
    parser.add_argument("--config", type=Path, default=_CONFIG_PATH,
                        help="config.yaml 路徑")
    parser.add_argument("--verify", action="store_true",
                        help="匯出後驗證 TorchScript 與 PyTorch 輸出一致性")
    parser.add_argument("--benchmark", action="store_true",
                        help="量測 TorchScript 推論延遲")
    parser.add_argument("--copy-to-triton", action="store_true",
                        help=f"匯出後複製至 Triton 目錄 ({_TRITON_TARGET})")
    args = parser.parse_args()

    print("=" * 60)
    print("  SegResNet -> TorchScript Export (Triton PyTorch backend)")
    print("=" * 60)

    # 1. 載入模型
    print("\n[1/3] Loading model and checkpoint")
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
    print(f"  Checkpoint : {args.checkpoint.name}  (epoch={epoch}, dice={dice})")

    # 2. 匯出 TorchScript
    print("\n[2/3] Exporting TorchScript")
    ts_path = export_torchscript(model, args.output)

    # 3. 驗證
    if args.verify:
        print("\n[3/3] Verifying TorchScript output")
        ok = verify_torchscript(model, ts_path)
        if not ok:
            print("  [WARNING] Output mismatch — check model or trace settings.")
    else:
        print("\n[3/3] Skipped (use --verify to enable)")

    # 4. Benchmark（可選）
    if args.benchmark:
        print("\n[Extra] TorchScript Benchmark")
        benchmark_torchscript(ts_path)

    # 5. 複製至 Triton（可選）
    if args.copy_to_triton:
        import shutil
        _TRITON_TARGET.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ts_path, _TRITON_TARGET)
        print(f"\n[Triton] Copied to: {_TRITON_TARGET}")
        print("  Triton model ready. 重啟 Triton 服務以載入 ct-seg-pytorch 模型。")

    print("\n" + "=" * 60)
    print(f"  Done! TorchScript model saved to:\n  {ts_path.resolve()}")
    print("=" * 60)
    print("\n  下一步（部署至 Triton）：")
    print(f"  python export_torchscript.py --verify --copy-to-triton")
    print(f"  或手動複製：")
    print(f"  cp {ts_path}")
    print(f"     {_TRITON_TARGET}")


if __name__ == "__main__":
    main()
