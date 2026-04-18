# [警告] 本腳本處理醫療影像資料，執行前請確認資料已完成去識別化。
# WARNING: This script processes medical imaging data.
#          Ensure all data has been de-identified before use.
#
# 用途：探索 Task03_Liver 資料集的統計資訊與視覺化

import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import nibabel as nib


def load_dataset_json(dataset_root: Path) -> dict:
    """
    讀取 Decathlon 格式的 dataset.json，取得資料集清單與 metadata。

    Parameters
    ----------
    dataset_root : Path
        Task03_Liver 資料集根目錄

    Returns
    -------
    dict
        dataset.json 的完整內容

    Example
    -------
    >>> meta = load_dataset_json(Path("data/raw/Task03_Liver"))
    >>> print(meta["numTraining"])
    """
    # TODO: 讀取並回傳 dataset.json
    raise NotImplementedError


def print_dataset_summary(meta: dict) -> None:
    """
    印出資料集基本統計：案例數、影像大小、voxel spacing 等。

    Parameters
    ----------
    meta : dict
        load_dataset_json() 的回傳值

    Returns
    -------
    None
    """
    # TODO: 印出 numTraining、modality、labels 等資訊
    raise NotImplementedError


def analyze_volume_stats(nifti_paths: list[Path]) -> dict:
    """
    分析一批 NIfTI 影像的體積統計（shape、spacing、intensity 範圍）。

    Parameters
    ----------
    nifti_paths : list[Path]
        NIfTI 檔案路徑清單

    Returns
    -------
    dict
        包含 shape、spacing、min/max intensity 的統計摘要

    Example
    -------
    >>> stats = analyze_volume_stats(list(Path("data/raw").glob("*.nii.gz")))
    """
    # TODO: 用 nibabel 讀取並統計 shape / affine / intensity
    raise NotImplementedError


def visualize_sample(image_path: Path, label_path: Path, slice_idx: int = None) -> None:
    """
    顯示單一 CT 影像與對應標註的三平面切片（axial / coronal / sagittal）。

    Parameters
    ----------
    image_path : Path
        CT 影像 NIfTI 路徑
    label_path : Path
        標註 NIfTI 路徑
    slice_idx : int, optional
        指定切片編號，None 則自動取中間切片

    Returns
    -------
    None

    Example
    -------
    >>> visualize_sample(Path("imagesTr/liver_001.nii.gz"),
    ...                  Path("labelsTr/liver_001.nii.gz"))
    """
    # TODO: 用 matplotlib 繪製三平面疊圖（影像 + 標註 overlay）
    raise NotImplementedError


def plot_intensity_histogram(nifti_path: Path, bins: int = 100) -> None:
    """
    繪製 CT 影像的 Hounsfield Unit 強度分佈直方圖。

    Parameters
    ----------
    nifti_path : Path
        CT 影像 NIfTI 路徑
    bins : int
        直方圖 bin 數量，預設 100

    Returns
    -------
    None
    """
    # TODO: 讀取影像，繪製 HU 值分佈
    raise NotImplementedError


def main():
    """
    主流程：載入資料集 → 印出摘要 → 視覺化抽樣案例。
    """
    # TODO: 整合上述函式
    pass


if __name__ == "__main__":
    main()
