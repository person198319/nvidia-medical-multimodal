"""
compare_fl_ab.py
比較 FL Option A vs FL Option B vs 集中式訓練的收斂曲線

FL Option A：local_epochs=5,  rounds=20  → 等效 ~100 完整 epochs（多本地訓練，少聚合）
FL Option B：local_epochs=1,  rounds=100 → 等效 ~100 完整 epochs（少本地訓練，多聚合）
集中式     ：100 epochs，全資料，單機

X 軸統一為「等效完整資料集 epochs」，方便直接比較：
  - FL-A round k 的驗證點 = k × 5 equiv epochs（每 round 3 clients × 5 local epochs × 1/3 data）
  - FL-B round k 的驗證點 = k × 1 equiv epoch

執行範例：
  python scripts/compare_fl_ab.py
  python scripts/compare_fl_ab.py --ws_a simulator_workspace_a --ws_b simulator_workspace_b
"""

import argparse
import json
import logging
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

# ── 集中式訓練基準（Run 3，SegResNet init_filters=8，epoch 79 最佳）──────────
CENTRALIZED = {
    "mean_dice":  0.7382,
    "liver_dice": 0.9313,
    "tumor_dice": 0.5450,
}

VAL_DICE_RE = re.compile(
    r"\[(?P<site>site-\d+)\] Val Dice.*?mean:\s*(?P<mean>\d+\.\d+)"
    r".*?liver:\s*(?P<liver>\d+\.\d+)"
    r".*?tumor:\s*(?P<tumor>\d+\.\d+)"
)


def load_fl_metrics(workspace: Path, label: str = "") -> dict[str, list[float]]:
    """
    從 NVFLARE simulator workspace 讀取各 round 的驗證指標。

    Parameters
    ----------
    workspace : Path
        nvflare simulator --workspace 指定的目錄
    label : str
        顯示於 log 的識別名稱

    Returns
    -------
    dict，keys 為 "mean_dice"/"liver_dice"/"tumor_dice"，
    values 為 list[float]，每個元素為一個驗證 checkpoint 的三站平均值。
    index 0 = 初始模型（round 0 開始前），index k = round k 聚合後。
    """
    prefix = f"[{label}] " if label else ""

    # 優先從各 site 的 log.txt 解析
    site_logs = list(workspace.glob("site-*/log.txt"))
    if site_logs:
        site_data: dict[str, list[tuple[float, float, float]]] = {}
        for log_path in sorted(site_logs):
            site_name = log_path.parent.name
            checkpoints: list[tuple[float, float, float]] = []
            with open(log_path, encoding="utf-8", errors="replace") as f:
                for line in f:
                    m = VAL_DICE_RE.search(line)
                    if m:
                        checkpoints.append((
                            float(m.group("mean")),
                            float(m.group("liver")),
                            float(m.group("tumor")),
                        ))
            if checkpoints:
                site_data[site_name] = checkpoints
                logger.info(
                    f"{prefix}{site_name}: {len(checkpoints)} checkpoints"
                    f"（最終 mean Dice = {checkpoints[-1][0]:.4f}）"
                )

        if site_data:
            n = min(len(v) for v in site_data.values())
            metrics: dict[str, list[float]] = {
                "mean_dice": [], "liver_dice": [], "tumor_dice": []
            }
            for i in range(n):
                vals = [site_data[s][i] for s in site_data]
                metrics["mean_dice"].append(float(np.mean([v[0] for v in vals])))
                metrics["liver_dice"].append(float(np.mean([v[1] for v in vals])))
                metrics["tumor_dice"].append(float(np.mean([v[2] for v in vals])))
            logger.info(f"{prefix}共 {n} 個驗證 checkpoints（{len(site_data)} sites）")
            return metrics

    logger.warning(f"{prefix}找不到 log 檔案，workspace 可能尚未執行完畢。")
    return {"mean_dice": [], "liver_dice": [], "tumor_dice": []}


def plot_ab_comparison(
    metrics_a: dict[str, list[float]],
    metrics_b: dict[str, list[float]],
    local_epochs_a: int,
    local_epochs_b: int,
    output_path: Path,
) -> None:
    """
    繪製 FL-A vs FL-B vs 集中式三方收斂曲線比較圖。

    X 軸統一為「等效完整資料集 epochs」：
      FL-A round k → x = k × local_epochs_a
      FL-B round k → x = k × local_epochs_b

    Parameters
    ----------
    metrics_a : dict
        FL Option A 的各 round 驗證指標
    metrics_b : dict
        FL Option B 的各 round 驗證指標
    local_epochs_a : int
        Option A 的 local_epochs（預設 5）
    local_epochs_b : int
        Option B 的 local_epochs（預設 1）
    output_path : Path
        輸出 PNG 路徑
    """
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(
        "FL Option A vs B vs Centralized — CT Liver & Tumor Segmentation\n"
        f"A: local_epochs={local_epochs_a} × rounds={len(metrics_a.get('mean_dice', []))-1 if metrics_a.get('mean_dice') else '?'}   "
        f"B: local_epochs={local_epochs_b} × rounds={len(metrics_b.get('mean_dice', []))-1 if metrics_b.get('mean_dice') else '?'}   "
        f"(X axis: equivalent full-dataset epochs)",
        fontsize=11,
        fontweight="bold",
    )

    metrics_cfg = [
        ("mean_dice",  "Mean Dice",  CENTRALIZED["mean_dice"]),
        ("liver_dice", "Liver Dice", CENTRALIZED["liver_dice"]),
        ("tumor_dice", "Tumor Dice", CENTRALIZED["tumor_dice"]),
    ]

    for ax, (key, title, central_val) in zip(axes, metrics_cfg):
        # FL-A 曲線
        if metrics_a.get(key):
            vals_a = metrics_a[key]
            x_a = [i * local_epochs_a for i in range(len(vals_a))]
            ax.plot(x_a, vals_a, color="steelblue", marker="o", linewidth=2,
                    markersize=4, label=f"FL-A (ep={local_epochs_a}×r{len(vals_a)-1})")
            ax.scatter([x_a[-1]], [vals_a[-1]], color="steelblue", s=80, zorder=5)
            ax.annotate(
                f"A: {vals_a[-1]:.4f}",
                xy=(x_a[-1], vals_a[-1]),
                xytext=(5, 5), textcoords="offset points",
                fontsize=8, color="steelblue",
            )

        # FL-B 曲線
        if metrics_b.get(key):
            vals_b = metrics_b[key]
            x_b = [i * local_epochs_b for i in range(len(vals_b))]
            ax.plot(x_b, vals_b, color="darkorange", marker="s", linewidth=2,
                    markersize=3, alpha=0.8, label=f"FL-B (ep={local_epochs_b}×r{len(vals_b)-1})")
            ax.scatter([x_b[-1]], [vals_b[-1]], color="darkorange", s=80, zorder=5)
            ax.annotate(
                f"B: {vals_b[-1]:.4f}",
                xy=(x_b[-1], vals_b[-1]),
                xytext=(5, -12), textcoords="offset points",
                fontsize=8, color="darkorange",
            )

        # 集中式基準線
        ax.axhline(central_val, color="gray", linestyle="--", linewidth=1.5,
                   label=f"Centralized ({central_val:.4f})")

        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Equivalent Full-Dataset Epochs")
        ax.set_ylabel("Dice Score")
        ax.set_ylim(0, 1)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    logger.info(f"比較圖已儲存：{output_path}")


def print_summary(
    metrics_a: dict[str, list[float]],
    metrics_b: dict[str, list[float]],
) -> None:
    """輸出數值比較表。"""
    print("\n" + "=" * 72)
    print("  FL-A vs FL-B vs Centralized — 最終 Round 數值摘要")
    print("=" * 72)
    print(f"  {'Metric':<14} {'Centralized':>12} {'FL-A (final)':>13} {'Gap-A':>7} {'FL-B (final)':>13} {'Gap-B':>7}")
    print(f"  {'-'*14} {'-'*12} {'-'*13} {'-'*7} {'-'*13} {'-'*7}")

    for key, label in [
        ("mean_dice",  "Mean Dice"),
        ("liver_dice", "Liver Dice"),
        ("tumor_dice", "Tumor Dice"),
    ]:
        central = CENTRALIZED[key]
        a_final = metrics_a[key][-1] if metrics_a.get(key) else float("nan")
        b_final = metrics_b[key][-1] if metrics_b.get(key) else float("nan")
        gap_a = a_final - central
        gap_b = b_final - central
        print(
            f"  {label:<14} {central:>12.4f} {a_final:>13.4f} {gap_a:>+7.4f}"
            f" {b_final:>13.4f} {gap_b:>+7.4f}"
        )

    print("=" * 72)
    print(
        "\n  FL-A：local_epochs=5 × rounds=20（多本地訓練，較易 client drift）"
        "\n  FL-B：local_epochs=1 × rounds=100（多全局聚合，理論收斂更穩定）"
        "\n  Gap 為負值代表 FL 尚未追上集中式基準。"
    )


def main():
    fl_root = Path(__file__).parent.parent

    parser = argparse.ArgumentParser(
        description="比較 FL-A / FL-B / 集中式 CT 分割成果",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--ws_a", type=Path,
        default=fl_root / "simulator_workspace_a",
        help="FL Option A 的 simulator workspace 路徑",
    )
    parser.add_argument(
        "--ws_b", type=Path,
        default=fl_root / "simulator_workspace_b",
        help="FL Option B 的 simulator workspace 路徑",
    )
    parser.add_argument(
        "--local_epochs_a", type=int, default=5,
        help="Option A 的 local_epochs",
    )
    parser.add_argument(
        "--local_epochs_b", type=int, default=1,
        help="Option B 的 local_epochs",
    )
    parser.add_argument(
        "--output", type=Path,
        default=fl_root.parent.parent / "results" / "fl_ab_comparison.png",
        help="輸出圖片路徑",
    )
    args = parser.parse_args()

    logger.info(f"讀取 FL-A workspace：{args.ws_a}")
    metrics_a = load_fl_metrics(args.ws_a, label="FL-A")

    logger.info(f"讀取 FL-B workspace：{args.ws_b}")
    metrics_b = load_fl_metrics(args.ws_b, label="FL-B")

    print_summary(metrics_a, metrics_b)
    plot_ab_comparison(
        metrics_a, metrics_b,
        args.local_epochs_a, args.local_epochs_b,
        args.output,
    )


if __name__ == "__main__":
    main()
