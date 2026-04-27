# 用途：載入訓練完成的模型，對測試集計算 Dice Score 與其他臨床指標

from pathlib import Path

import torch
import numpy as np
from monai.metrics import DiceMetric, HausdorffDistanceMetric, SurfaceDistanceMetric


def load_checkpoint(checkpoint_path: Path, model: torch.nn.Module) -> torch.nn.Module:
    """
    載入 checkpoint 權重至模型。

    Parameters
    ----------
    checkpoint_path : Path
        .pth checkpoint 檔案路徑
    model : torch.nn.Module
        已初始化但未載入權重的 SegResNet

    Returns
    -------
    torch.nn.Module
        載入權重後的模型（eval 模式）

    Example
    -------
    >>> model = load_checkpoint(Path("models/checkpoints/best.pth"), model)
    """
    # TODO: torch.load, model.load_state_dict, model.eval()
    raise NotImplementedError


def compute_dice_per_case(
    pred: torch.Tensor,
    label: torch.Tensor,
    num_classes: int,
    include_background: bool = False,
) -> dict:
    """
    計算單一案例的各類別 Dice Score。

    Parameters
    ----------
    pred : torch.Tensor
        預測結果（one-hot 或 argmax 後），shape (C, D, H, W)
    label : torch.Tensor
        真實標註，shape (C, D, H, W)
    num_classes : int
        類別數（Task03 = 3：背景、肝臟、腫瘤）
    include_background : bool
        是否計算背景類別，預設 False

    Returns
    -------
    dict
        {"liver_dice": float, "tumor_dice": float}

    Example
    -------
    >>> scores = compute_dice_per_case(pred, label, num_classes=3)
    >>> print(f"肝臟 Dice: {scores['liver_dice']:.4f}")
    """
    # TODO: 用 MONAI DiceMetric 計算各類別 Dice
    raise NotImplementedError


def compute_hausdorff(
    pred: torch.Tensor,
    label: torch.Tensor,
    percentile: float = 95.0,
) -> float:
    """
    計算 95th percentile Hausdorff Distance（臨床分割邊界評估）。

    Parameters
    ----------
    pred : torch.Tensor
        預測結果（one-hot），shape (C, D, H, W)
    label : torch.Tensor
        真實標註，shape (C, D, H, W)
    percentile : float
        Hausdorff 百分位，預設 95.0

    Returns
    -------
    float
        HD95 距離（mm）
    """
    # TODO: 用 MONAI HausdorffDistanceMetric
    raise NotImplementedError


def run_evaluation(checkpoint_path: Path, config: dict) -> dict:
    """
    對測試集執行完整評估，輸出指標摘要並儲存至 CSV。

    Parameters
    ----------
    checkpoint_path : Path
        最佳 checkpoint 路徑
    config : dict
        完整設定字典

    Returns
    -------
    dict
        {"mean_liver_dice", "mean_tumor_dice", "mean_hd95", "inference_time_s"}
        同時將逐案例結果存至 experiments/ 下的 CSV

    Example
    -------
    >>> results = run_evaluation(Path("models/checkpoints/best.pth"), config)
    >>> print(results)
    """
    # TODO: 載入 checkpoint，遍歷測試集，彙整並儲存結果
    raise NotImplementedError


def main():
    """
    評估主流程：載入最佳 checkpoint → 跑測試集 → 輸出報告。
    """
    # TODO: argparse 接收 checkpoint_path 與 config_path
    pass


if __name__ == "__main__":
    main()
