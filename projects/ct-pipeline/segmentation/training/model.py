# 用途：定義 SegResNet 模型，針對 GTX 1080 Ti 記憶體做初始化設定
# 執行（smoke test）：python model.py

import sys
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from monai.networks.nets import SegResNet

CONFIG_FILE = Path(__file__).parent / "config.yaml"


def load_config(config_path: Path = CONFIG_FILE) -> dict:
    """
    讀取 YAML 訓練設定檔。

    Parameters
    ----------
    config_path : Path
        config.yaml 路徑

    Returns
    -------
    dict
        完整設定字典
    """
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_model(config: dict, device: torch.device = None) -> nn.Module:
    """
    依據 config.yaml 的 model 區塊建立 SegResNet，並移至指定裝置。

    SegResNet 架構說明：
    - 殘差編解碼器（Residual Encoder-Decoder）
    - 每層透過 ResBlock 堆疊提取特徵，使用跳接連接（skip connection）
    - 相較 UNet 參數量更少，適合 GPU 記憶體有限的環境

    Parameters
    ----------
    config : dict
        完整設定字典，使用 config["model"] 區塊
    device : torch.device, optional
        目標裝置，None 時自動偵測（cuda 優先）

    Returns
    -------
    nn.Module
        初始化完成的 SegResNet

    Example
    -------
    >>> config = load_config()
    >>> model = build_model(config)
    >>> print(next(model.parameters()).device)  # cuda:0
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = config["model"]

    model = SegResNet(
        spatial_dims=3,                          # 3D 體積分割
        init_filters=cfg["init_filters"],        # 初始 feature map 數（16）
        in_channels=cfg["in_channels"],          # CT 單通道輸入（1）
        out_channels=cfg["out_channels"],        # 分割類別數（3：背景/肝臟/腫瘤）
        dropout_prob=cfg["dropout_prob"],        # Dropout 正則化（0.2）
        blocks_down=tuple(cfg["blocks_down"]),   # 編碼器各層 ResBlock 數 [1,2,2,4]
        blocks_up=tuple(cfg["blocks_up"]),       # 解碼器各層 ResBlock 數 [1,1,1]
    )

    return model.to(device)


def count_parameters(model: nn.Module) -> dict:
    """
    統計模型的可訓練與不可訓練參數數量。

    Parameters
    ----------
    model : nn.Module
        PyTorch 模型

    Returns
    -------
    dict
        {"trainable": int, "non_trainable": int, "total": int}

    Example
    -------
    >>> stats = count_parameters(model)
    >>> print(f"可訓練參數：{stats['trainable']:,}")
    """
    trainable     = sum(p.numel() for p in model.parameters() if p.requires_grad)
    non_trainable = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    return {
        "trainable":     trainable,
        "non_trainable": non_trainable,
        "total":         trainable + non_trainable,
    }


def estimate_vram_mb(
    model: nn.Module,
    input_shape: tuple,
    device: torch.device,
) -> float:
    """
    以前向傳播測量實際 VRAM 用量（MB）。

    GTX 1080 Ti 上限 11 GB，需確認 batch_size × patch_size 不超限。
    此函式在測量前後記錄 VRAM，差值即為模型 + 單批次的用量。

    Parameters
    ----------
    model : nn.Module
        已移至 device 的模型
    input_shape : tuple
        輸入 tensor shape (B, C, D, H, W)，例：(2, 1, 96, 96, 96)
    device : torch.device
        必須為 CUDA 裝置

    Returns
    -------
    float
        VRAM 用量估計值（MB）

    Example
    -------
    >>> mb = estimate_vram_mb(model, (2, 1, 96, 96, 96), torch.device("cuda"))
    >>> print(f"預估 VRAM：{mb:.1f} MB")
    """
    if device.type != "cuda":
        return 0.0

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    dummy = torch.zeros(input_shape, device=device)
    with torch.no_grad():
        _ = model(dummy)

    peak_mb = torch.cuda.max_memory_allocated(device) / 1024 ** 2
    del dummy
    torch.cuda.empty_cache()
    return peak_mb


# ══════════════════════════════════════════════════════════
# Smoke Test
# ══════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 55)
    print("  Model Smoke Test")
    print("=" * 55)

    config = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[Device] {device}")
    if device.type == "cuda":
        print(f"         {torch.cuda.get_device_name(0)}")
        total_vram = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        print(f"         VRAM: {total_vram:.1f} GB")

    # 建立模型
    print("\n[Model] Building SegResNet...")
    model = build_model(config, device)

    # 參數量統計
    params = count_parameters(model)
    print(f"\n[Parameters]")
    print(f"  Trainable     : {params['trainable']:>12,}")
    print(f"  Non-trainable : {params['non_trainable']:>12,}")
    print(f"  Total         : {params['total']:>12,}")

    # Forward pass 測試：input [1, 1, 96, 96, 96]
    input_shape = (1, 1, 96, 96, 96)
    print(f"\n[Forward Pass] input shape: {input_shape}")
    dummy_input = torch.zeros(input_shape, device=device)

    model.eval()
    with torch.no_grad():
        output = model(dummy_input)

    print(f"  output shape : {tuple(output.shape)}")
    print(f"  output dtype : {output.dtype}")
    print(f"  output range : [{output.min():.4f}, {output.max():.4f}]  (logits before softmax)")

    # VRAM 用量（batch=2，訓練設定）
    if device.type == "cuda":
        train_shape = (config["training"]["batch_size"], 1, 96, 96, 96)
        vram_mb = estimate_vram_mb(model, train_shape, device)
        print(f"\n[VRAM] batch={train_shape[0]}, patch=96^3 -> approx {vram_mb:.0f} MB "
              f"({vram_mb/1024:.1f} GB)")
        if vram_mb > 9 * 1024:
            print("  [WARNING] Exceeds 9 GB; reduce batch_size to 1 for training")

    print("\n[Result] Model smoke test passed")
    print("=" * 55)
