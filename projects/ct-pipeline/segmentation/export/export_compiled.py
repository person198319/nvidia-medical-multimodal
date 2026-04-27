# [警告] 本腳本處理醫療影像資料，執行前請確認資料已完成去識別化。
# WARNING: This script processes medical imaging data.
#          Ensure all data has been de-identified before use.
#
# 用途：以 torch.compile() 對 SegResNet 進行 GPU 推論加速
#       適用於 GTX 1080 Ti (Pascal SM 6.1) 等無法使用 TensorRT 10.x 的環境
#
# torch.compile vs TensorRT 說明：
#   - torch.compile：PyTorch 2.x 內建，透過 Triton/inductor 後端 JIT 編譯
#                    第一次推論時編譯（warmup 較慢），之後加速
#                    Pascal 架構支援，不需額外安裝
#   - TensorRT：NVIDIA 專屬優化，需 Volta (SM 7.0) 以上
#                    最佳化程度通常高於 torch.compile，但硬體門檻較高
#
# 執行範例：
#   python export_compiled.py
#   python export_compiled.py --checkpoint best.pth --n-runs 30

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

# 將 training 目錄加入 sys.path
_TRAINING_DIR = Path(__file__).parent.parent / "training"
sys.path.insert(0, str(_TRAINING_DIR))
from model import build_model, load_config  # noqa: E402

DEFAULT_INPUT_SHAPE = (1, 1, 96, 96, 96)   # (B, C, D, H, W)


# ─────────────────────────────────────────────────────────────────────────────
# 1. 推論速度基準測試（原始 eager mode）
# ─────────────────────────────────────────────────────────────────────────────

def benchmark_eager(
    model: torch.nn.Module,
    input_shape: tuple = DEFAULT_INPUT_SHAPE,
    n_runs: int = 30,
) -> float:
    """
    以原始 PyTorch eager mode 測量推論速度。

    Parameters
    ----------
    model : torch.nn.Module
        eval 模式的模型
    input_shape : tuple
        輸入 shape (B, C, D, H, W)
    n_runs : int
        測試次數

    Returns
    -------
    float
        平均推論時間（毫秒）
    """
    device = next(model.parameters()).device
    dummy  = torch.zeros(input_shape, device=device)

    # Warm-up
    for _ in range(3):
        with torch.no_grad():
            _ = model(dummy)
    torch.cuda.synchronize()

    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model(dummy)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)

    avg = float(np.mean(times))
    print(f"  [Eager] avg={avg:.1f} ms  std={np.std(times):.1f} ms  "
          f"min={np.min(times):.1f}  max={np.max(times):.1f}")
    return avg


# ─────────────────────────────────────────────────────────────────────────────
# 2. torch.compile 加速推論
# ─────────────────────────────────────────────────────────────────────────────

def benchmark_compiled(
    model: torch.nn.Module,
    input_shape: tuple = DEFAULT_INPUT_SHAPE,
    n_runs: int = 30,
    backend: str = "inductor",
) -> float:
    """
    以 torch.compile() 編譯模型後測量推論速度。

    第一次呼叫時 JIT 編譯（warmup 較慢），之後推論有加速效果。
    GTX 1080 Ti 的 Triton 後端在 Pascal 上支援有限，
    改用 backend="eager" 可跳過編譯直接對比。

    Parameters
    ----------
    model : torch.nn.Module
        eval 模式的模型（編譯前）
    input_shape : tuple
        輸入 shape (B, C, D, H, W)
    n_runs : int
        正式計時次數（不含 warmup）
    backend : str
        "inductor"（預設，最佳化最強）/ "eager"（無優化，只測框架開銷）

    Returns
    -------
    float
        平均推論時間（毫秒）
    """
    device = next(model.parameters()).device
    dummy  = torch.zeros(input_shape, device=device)

    print(f"  [Compile] backend={backend}, compiling (first run may be slow)...")
    compiled_model = torch.compile(model, backend=backend)

    # Warm-up（觸發 JIT 編譯）
    for _ in range(3):
        with torch.no_grad():
            _ = compiled_model(dummy)
    torch.cuda.synchronize()
    print("  [Compile] Compilation complete")

    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = compiled_model(dummy)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)

    avg = float(np.mean(times))
    print(f"  [Compile] avg={avg:.1f} ms  std={np.std(times):.1f} ms  "
          f"min={np.min(times):.1f}  max={np.max(times):.1f}")
    return avg


# ─────────────────────────────────────────────────────────────────────────────
# 3. 主流程
# ─────────────────────────────────────────────────────────────────────────────

def main():
    """
    torch.compile 加速主流程：
    載入 checkpoint → eager baseline → torch.compile → 加速比比較。
    """
    parser = argparse.ArgumentParser(
        description="SegResNet torch.compile 推論加速（Pascal GPU 替代方案）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("D:/claude/nvidia-medical-stack/models/checkpoints/ct-seg/best.pth"),
        help="訓練完成的 .pth 檔案路徑",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=_TRAINING_DIR / "config.yaml",
        help="config.yaml 路徑",
    )
    parser.add_argument(
        "--n-runs",
        type=int,
        default=30,
        help="benchmark 計時次數",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="inductor",
        choices=["inductor", "eager", "aot_eager"],
        help="torch.compile backend",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("  SegResNet torch.compile Inference Acceleration")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device : {device}")
    if device.type == "cuda":
        sm = torch.cuda.get_device_capability(0)
        print(f"  GPU    : {torch.cuda.get_device_name(0)}  (SM {sm[0]}.{sm[1]})")
        if sm[0] < 7:
            print(f"  [Note] Pascal (SM {sm[0]}.{sm[1]}): TensorRT not supported; using torch.compile as alternative")

    # 載入模型
    print("\n[1/3] Loading model and checkpoint")
    config = load_config(args.config)
    model  = build_model(config, device)
    ckpt   = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"  checkpoint : {args.checkpoint.name}  (epoch={ckpt.get('epoch', '?')})")

    # Eager baseline
    print("\n[2/3] Eager Mode Baseline")
    eager_ms = benchmark_eager(model, DEFAULT_INPUT_SHAPE, args.n_runs)

    # torch.compile
    print(f"\n[3/3] torch.compile (backend={args.backend})")
    try:
        compiled_ms = benchmark_compiled(model, DEFAULT_INPUT_SHAPE, args.n_runs, args.backend)
        speedup = eager_ms / compiled_ms
        print(f"\n  Eager      : {eager_ms:.1f} ms")
        print(f"  Compiled   : {compiled_ms:.1f} ms")
        print(f"  Speedup    : {speedup:.2f}x")
    except Exception as e:
        print(f"  [WARNING] torch.compile failed ({e}); inductor support is limited on Pascal")
        print("  Try --backend aot_eager instead")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
