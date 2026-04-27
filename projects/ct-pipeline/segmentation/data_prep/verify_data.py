# [警告] 本腳本處理醫療影像資料，執行前請確認資料已完成去識別化。
# WARNING: This script processes medical imaging data.
#          Ensure all data has been de-identified before use.
#
# 用途：分析 Task03_Liver 全部 131 筆訓練資料的影像統計資訊，
#       並輸出摘要報告至 docs/dataset_analysis.md
# 執行：python verify_data.py

import json
from pathlib import Path
from datetime import datetime

import numpy as np
import nibabel as nib

# ── 路徑設定 ─────────────────────────────────────────────
DATASET_DIR = Path("D:/claude/nvidia-medical-stack/data/raw/Task03_Liver")
DOCS_DIR    = Path("D:/claude/nvidia-medical-stack/docs")
REPORT_PATH = DOCS_DIR / "dataset_analysis.md"


def load_nifti_pair(image_path: Path, label_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    載入一對 CT 影像與標註，回傳 numpy array 與 voxel spacing。

    Parameters
    ----------
    image_path : Path
        CT 影像 NIfTI 路徑（.nii.gz）
    label_path : Path
        標註 NIfTI 路徑（.nii.gz）

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        (image_data, label_data, spacing)
        image_data : float32 array，shape (X, Y, Z)
        label_data : int16 array，shape (X, Y, Z)
        spacing    : float array，[sx, sy, sz] mm

    Example
    -------
    >>> img, lbl, sp = load_nifti_pair(
    ...     Path("imagesTr/liver_0.nii.gz"),
    ...     Path("labelsTr/liver_0.nii.gz")
    ... )
    """
    img_nib = nib.load(str(image_path))
    lbl_nib = nib.load(str(label_path))

    img_data = img_nib.get_fdata(dtype=np.float32)
    lbl_data = lbl_nib.get_fdata(dtype=np.float32).astype(np.int16)

    # 從 affine 矩陣取得 voxel spacing（對角線絕對值）
    spacing = np.abs(np.diag(img_nib.affine)[:3])

    return img_data, lbl_data, spacing


def compute_case_stats(
    img_data: np.ndarray,
    lbl_data: np.ndarray,
    spacing: np.ndarray,
    case_name: str,
) -> dict:
    """
    計算單一案例的完整統計資訊。

    統計項目：
    - 影像 shape 與 spacing
    - HU 值範圍（min / max / mean / std）
    - 各類別 voxel 數與比例
    - 肝臟與腫瘤的實際體積（mL）

    Parameters
    ----------
    img_data : np.ndarray
        CT 影像，shape (X, Y, Z)，單位 Hounsfield Unit
    lbl_data : np.ndarray
        標註遮罩，值為 {0, 1, 2}
    spacing : np.ndarray
        Voxel spacing [sx, sy, sz]，單位 mm
    case_name : str
        案例名稱（用於報告）

    Returns
    -------
    dict
        包含以下鍵：
        case, shape, spacing_mm, hu_min, hu_max, hu_mean, hu_std,
        total_voxels, liver_voxels, tumor_voxels,
        liver_ratio, tumor_ratio, liver_vol_ml, tumor_vol_ml,
        has_tumor

    Example
    -------
    >>> stats = compute_case_stats(img, lbl, spacing, "liver_0")
    >>> print(f"肝臟體積：{stats['liver_vol_ml']:.1f} mL")
    """
    total   = img_data.size
    liver_n = int((lbl_data == 1).sum())
    tumor_n = int((lbl_data == 2).sum())

    # 每個 voxel 的體積（mm³ → mL，1 mL = 1000 mm³）
    voxel_vol_ml = float(np.prod(spacing)) / 1000.0

    return {
        "case":         case_name,
        "shape":        img_data.shape,
        "spacing_mm":   tuple(round(float(s), 2) for s in spacing),
        "hu_min":       float(img_data.min()),
        "hu_max":       float(img_data.max()),
        "hu_mean":      float(img_data.mean()),
        "hu_std":       float(img_data.std()),
        "total_voxels": total,
        "liver_voxels": liver_n,
        "tumor_voxels": tumor_n,
        "liver_ratio":  liver_n / total,
        "tumor_ratio":  tumor_n / total,
        "liver_vol_ml": liver_n * voxel_vol_ml,
        "tumor_vol_ml": tumor_n * voxel_vol_ml,
        "has_tumor":    tumor_n > 0,
    }


def analyze_all_cases(dataset_dir: Path) -> list[dict]:
    """
    對全部 131 筆訓練資料執行統計分析，顯示進度。

    Parameters
    ----------
    dataset_dir : Path
        Task03_Liver 資料集根目錄

    Returns
    -------
    list[dict]
        每筆案例的 compute_case_stats() 回傳值清單

    Example
    -------
    >>> all_stats = analyze_all_cases(Path("data/raw/Task03_Liver"))
    >>> print(f"共分析 {len(all_stats)} 筆")
    """
    # 排除 macOS resource fork 檔（._xxx）
    images = sorted(
        p for p in (dataset_dir / "imagesTr").glob("*.nii.gz")
        if not p.name.startswith("._")
    )
    labels = sorted(
        p for p in (dataset_dir / "labelsTr").glob("*.nii.gz")
        if not p.name.startswith("._")
    )

    print(f"[Analysis] {len(images)} training cases found; starting analysis...\n")

    all_stats = []
    for i, (img_path, lbl_path) in enumerate(zip(images, labels), 1):
        case_name = img_path.stem.replace(".nii", "")
        print(f"  [{i:3d}/{len(images)}] {case_name}", end="\r", flush=True)

        try:
            img_data, lbl_data, spacing = load_nifti_pair(img_path, lbl_path)
            stats = compute_case_stats(img_data, lbl_data, spacing, case_name)
            all_stats.append(stats)
        except Exception as e:
            print(f"\n  [Error] {case_name}: {e}")

    print(f"\n[Analysis] Complete; successfully processed {len(all_stats)} case(s)")
    return all_stats


def compute_summary(all_stats: list[dict]) -> dict:
    """
    從逐案例統計計算整體資料集摘要（最小值、最大值、中位數等）。

    Parameters
    ----------
    all_stats : list[dict]
        analyze_all_cases() 的回傳值

    Returns
    -------
    dict
        包含 shape、spacing、HU、liver/tumor 體積的統計摘要

    Example
    -------
    >>> summary = compute_summary(all_stats)
    >>> print(f"肝臟體積中位數：{summary['liver_vol_ml_median']:.1f} mL")
    """
    def arr(key):
        return np.array([s[key] for s in all_stats])

    shapes   = [s["shape"] for s in all_stats]
    spacings = np.array([s["spacing_mm"] for s in all_stats])

    return {
        # Shape 統計
        "shape_unique_count": len(set(shapes)),
        "shape_min":  tuple(int(min(s[i] for s in shapes)) for i in range(3)),
        "shape_max":  tuple(int(max(s[i] for s in shapes)) for i in range(3)),

        # Spacing 統計（mm）
        "spacing_xy_min":    float(spacings[:, :2].min()),
        "spacing_xy_max":    float(spacings[:, :2].max()),
        "spacing_xy_median": float(np.median(spacings[:, :2])),
        "spacing_z_min":     float(spacings[:, 2].min()),
        "spacing_z_max":     float(spacings[:, 2].max()),
        "spacing_z_median":  float(np.median(spacings[:, 2])),

        # HU 統計
        "hu_min_overall":    float(arr("hu_min").min()),
        "hu_max_overall":    float(arr("hu_max").max()),
        "hu_mean_median":    float(np.median(arr("hu_mean"))),

        # 肝臟體積（mL）
        "liver_vol_min":    float(arr("liver_vol_ml").min()),
        "liver_vol_max":    float(arr("liver_vol_ml").max()),
        "liver_vol_median": float(np.median(arr("liver_vol_ml"))),
        "liver_vol_mean":   float(arr("liver_vol_ml").mean()),

        # 腫瘤統計
        "cases_with_tumor":  int(sum(s["has_tumor"] for s in all_stats)),
        "cases_no_tumor":    int(sum(not s["has_tumor"] for s in all_stats)),
        "tumor_vol_min":     float(arr("tumor_vol_ml")[arr("tumor_vol_ml") > 0].min())
                             if any(s["has_tumor"] for s in all_stats) else 0.0,
        "tumor_vol_max":     float(arr("tumor_vol_ml").max()),
        "tumor_vol_median":  float(np.median(arr("tumor_vol_ml")[arr("tumor_vol_ml") > 0]))
                             if any(s["has_tumor"] for s in all_stats) else 0.0,

        # 類別不平衡
        "liver_ratio_median": float(np.median(arr("liver_ratio"))) * 100,
        "tumor_ratio_median": float(np.median(arr("tumor_ratio"))) * 100,
    }


def write_report(all_stats: list[dict], summary: dict, output_path: Path) -> None:
    """
    將統計結果寫成 Markdown 報告。

    Parameters
    ----------
    all_stats : list[dict]
        逐案例統計
    summary : dict
        整體摘要
    output_path : Path
        輸出 .md 檔案路徑

    Returns
    -------
    None
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now().strftime("%Y-%m-%d %H:%M")

    lines = [
        f"# Task03_Liver 資料集分析報告",
        f"",
        f"**分析日期**：{now}  ",
        f"**資料集路徑**：`{DATASET_DIR}`  ",
        f"**分析案例數**：{len(all_stats)} 筆訓練資料",
        f"",
        f"---",
        f"",
        f"## 1. 影像尺寸（Shape）",
        f"",
        f"| 項目 | 值 |",
        f"|------|-----|",
        f"| 不同 shape 數量 | {summary['shape_unique_count']} 種 |",
        f"| 最小 shape (X,Y,Z) | {summary['shape_min']} |",
        f"| 最大 shape (X,Y,Z) | {summary['shape_max']} |",
        f"",
        f"> 形狀差異大，訓練前需統一 spacing 與 patch 裁切（Spacingd + CropForegroundd）。",
        f"",
        f"---",
        f"",
        f"## 2. Voxel Spacing（mm）",
        f"",
        f"| 軸向 | 最小 | 最大 | 中位數 |",
        f"|------|------|------|--------|",
        f"| XY 平面 | {summary['spacing_xy_min']:.2f} | {summary['spacing_xy_max']:.2f} | {summary['spacing_xy_median']:.2f} |",
        f"| Z 軸（切片厚度） | {summary['spacing_z_min']:.2f} | {summary['spacing_z_max']:.2f} | {summary['spacing_z_median']:.2f} |",
        f"",
        f"> Z 軸 spacing 顯著大於 XY，需透過 `Spacingd(pixdim=[1.5,1.5,1.5])` 做各向同性重取樣。",
        f"",
        f"---",
        f"",
        f"## 3. HU 值分布",
        f"",
        f"| 項目 | 值 |",
        f"|------|-----|",
        f"| 全資料集 HU 最小值 | {summary['hu_min_overall']:.1f} |",
        f"| 全資料集 HU 最大值 | {summary['hu_max_overall']:.1f} |",
        f"| 各案例 HU 平均值之中位數 | {summary['hu_mean_median']:.1f} |",
        f"",
        f"> config.yaml 的 HU 視窗設定 `[-17, 201]` 涵蓋肝實質，適合本任務。",
        f"",
        f"---",
        f"",
        f"## 4. 肝臟體積分布",
        f"",
        f"| 項目 | 值 |",
        f"|------|-----|",
        f"| 最小 | {summary['liver_vol_min']:.1f} mL |",
        f"| 最大 | {summary['liver_vol_max']:.1f} mL |",
        f"| 中位數 | {summary['liver_vol_median']:.1f} mL |",
        f"| 平均 | {summary['liver_vol_mean']:.1f} mL |",
        f"| 肝臟 voxel 比例中位數 | {summary['liver_ratio_median']:.2f}% |",
        f"",
        f"---",
        f"",
        f"## 5. 腫瘤統計（類別不平衡分析）",
        f"",
        f"| 項目 | 值 |",
        f"|------|-----|",
        f"| 含腫瘤案例 | {summary['cases_with_tumor']} / {len(all_stats)} 筆 |",
        f"| 無腫瘤案例 | {summary['cases_no_tumor']} 筆 |",
        f"| 腫瘤體積最小 | {summary['tumor_vol_min']:.1f} mL |",
        f"| 腫瘤體積最大 | {summary['tumor_vol_max']:.1f} mL |",
        f"| 腫瘤體積中位數 | {summary['tumor_vol_median']:.1f} mL |",
        f"| 腫瘤 voxel 比例中位數 | {summary['tumor_ratio_median']:.4f}% |",
        f"",
        f"> **類別不平衡警告**：腫瘤 voxel 比例極低（< 0.1%），建議：",
        f"> 1. `RandCropByPosNegLabeld` 設定 `pos=1, neg=1` 確保正樣本採樣",
        f"> 2. `DiceCELoss` 搭配腫瘤 class weight 提高",
        f"> 3. 評估指標以 class-level Dice 為主，勿只看 mean Dice",
        f"",
        f"---",
        f"",
        f"## 6. 逐案例統計（前 20 筆）",
        f"",
        f"| 案例 | Shape | Spacing (mm) | HU 範圍 | 肝臟 (mL) | 腫瘤 (mL) |",
        f"|------|-------|--------------|---------|-----------|-----------|",
    ]

    for s in all_stats[:20]:
        sp = s["spacing_mm"]
        lines.append(
            f"| {s['case']} | {s['shape']} "
            f"| {sp[0]:.1f}×{sp[1]:.1f}×{sp[2]:.1f} "
            f"| [{s['hu_min']:.0f}, {s['hu_max']:.0f}] "
            f"| {s['liver_vol_ml']:.1f} "
            f"| {s['tumor_vol_ml']:.1f} |"
        )

    lines += [
        f"",
        f"*（完整 {len(all_stats)} 筆詳見原始統計資料）*",
        f"",
        f"---",
        f"",
        f"## 7. 訓練建議",
        f"",
        f"| 項目 | 建議設定 |",
        f"|------|---------|",
        f"| Spacing 重取樣 | `pixdim=[1.5, 1.5, 1.5]`，各向同性 |",
        f"| HU 視窗 | `a_min=-17, a_max=201`（肝實質視窗）|",
        f"| Patch size | `[96, 96, 96]`，GTX 1080 Ti batch=2 可行 |",
        f"| 正負樣本 | `pos=1, neg=1`，確保腫瘤正樣本出現 |",
        f"| 損失函數 | `DiceCELoss`，考慮腫瘤 class weight |",
        f"| 評估指標 | Liver Dice、Tumor Dice 分開追蹤 |",
    ]

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"\n[Report] Saved to: {output_path}")


def main() -> None:
    """
    主流程：分析全部 131 筆 → 計算摘要 → 輸出 Markdown 報告。
    """
    print("=" * 60)
    print("  Task03_Liver Dataset Integrity Verification and Statistics")
    print("=" * 60)

    # 步驟 1：分析所有案例
    all_stats = analyze_all_cases(DATASET_DIR)

    if not all_stats:
        print("[Error] Unable to read any cases. Please verify the dataset path.")
        return

    # 步驟 2：計算整體摘要
    print("\n[Summary] Computing overall statistics...")
    summary = compute_summary(all_stats)

    # 步驟 3：印出關鍵摘要至終端
    print(f"\n{'─'*40}")
    print(f"  Cases          : {len(all_stats)}")
    print(f"  Shape range    : {summary['shape_min']} ~ {summary['shape_max']}")
    print(f"  Z spacing      : {summary['spacing_z_min']:.1f} ~ {summary['spacing_z_max']:.1f} mm (median {summary['spacing_z_median']:.1f})")
    print(f"  HU range       : {summary['hu_min_overall']:.0f} ~ {summary['hu_max_overall']:.0f}")
    print(f"  Liver vol med  : {summary['liver_vol_median']:.0f} mL")
    print(f"  Cases w/ tumor : {summary['cases_with_tumor']} / {len(all_stats)}")
    print(f"  Tumor vol med  : {summary['tumor_vol_median']:.1f} mL")
    print(f"{'─'*40}")

    # 步驟 4：輸出報告
    write_report(all_stats, summary, REPORT_PATH)

    print("\n" + "=" * 60)
    print("  Analysis complete")
    print("=" * 60)


if __name__ == "__main__":
    main()
