# 用途：比較集中式訓練 vs 聯合學習的 Dice 結果
#       讀取 simulator workspace 的各 round 驗證指標，繪製收斂曲線
#
# 執行範例（單一策略）：
#   python scripts/compare_results.py --workspace simulator_workspace_stratB
#
# 執行範例（A vs B vs Centralized 三線比較）：
#   python scripts/compare_results.py \
#       --workspace-a simulator_workspace_stratA \
#       --workspace-b simulator_workspace_stratB \
#       --output results/fl_strategy_comparison.png

import argparse
import json
import logging
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # non-interactive backend for server environments
import matplotlib.pyplot as plt
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


# 集中式訓練基準 — Run 3（SegResNet init_filters=32，epoch 79 best）
# 來源：ct-seg-run3/best.pth checkpoint 指標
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


def load_fl_metrics(workspace: Path) -> dict[str, list[float]]:
    """
    Parse NVFLARE simulator workspace for per-round validation metrics.

    Primary source: per-site log.txt files containing lines like:
        [site-1] Val Dice — mean: 0.2014 | liver: 0.4007 | tumor: 0.0021
    Each such line appears at the start of each FL round (before local training),
    so N rounds produce N validation checkpoints.

    Fallback: cross_val_results.json (if present), then mock data.

    Parameters
    ----------
    workspace : Path
        Simulator workspace root (passed to nvflare simulator --workspace)

    Returns
    -------
    dict with keys: "mean_dice", "liver_dice", "tumor_dice"
        Each value is a list of floats averaged across sites, one entry per
        validation checkpoint (length = num_rounds run by the simulator)

    Example
    -------
    >>> metrics = load_fl_metrics(Path("simulator_workspace_stratB"))
    >>> print(metrics["mean_dice"])   # [0.001, 0.08, 0.15, ...]
    """
    # --- Primary: parse per-site log.txt files ---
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
                    f"  {site_name}: {len(checkpoints)} checkpoints "
                    f"(final mean Dice = {checkpoints[-1][0]:.4f})"
                )

        if site_data:
            n_checkpoints = min(len(v) for v in site_data.values())
            metrics: dict[str, list[float]] = {
                "mean_dice": [], "liver_dice": [], "tumor_dice": []
            }
            for i in range(n_checkpoints):
                vals = [site_data[s][i] for s in site_data]
                metrics["mean_dice"].append(float(np.mean([v[0] for v in vals])))
                metrics["liver_dice"].append(float(np.mean([v[1] for v in vals])))
                metrics["tumor_dice"].append(float(np.mean([v[2] for v in vals])))
            logger.info(
                f"Loaded {n_checkpoints} checkpoints from {len(site_data)} sites."
            )
            return metrics

    # --- Fallback: cross_site_val JSON ---
    job_dirs = list(workspace.glob("simulate_job/*/cross_site_val"))
    if not job_dirs:
        job_dirs = list(workspace.glob("*/cross_site_val"))

    if job_dirs:
        val_dir = job_dirs[0]
        result_files = sorted(val_dir.glob("cross_val_results*.json"))
        if result_files:
            metrics = {"mean_dice": [], "liver_dice": [], "tumor_dice": []}
            for result_file in result_files:
                with open(result_file) as f:
                    data = json.load(f)
                round_mean, round_liver, round_tumor = [], [], []
                for site_results in data.values():
                    if "val_mean_dice"  in site_results:
                        round_mean.append(site_results["val_mean_dice"])
                    if "val_liver_dice" in site_results:
                        round_liver.append(site_results["val_liver_dice"])
                    if "val_tumor_dice" in site_results:
                        round_tumor.append(site_results["val_tumor_dice"])
                if round_mean:
                    metrics["mean_dice"].append(float(np.mean(round_mean)))
                if round_liver:
                    metrics["liver_dice"].append(float(np.mean(round_liver)))
                if round_tumor:
                    metrics["tumor_dice"].append(float(np.mean(round_tumor)))
            if metrics["mean_dice"]:
                return metrics

    logger.warning(
        "No log files or cross_site_val results found. "
        "Using mock convergence data for demonstration."
    )
    return _mock_fl_metrics(n_rounds=10)


def _mock_fl_metrics(n_rounds: int = 10) -> dict[str, list[float]]:
    """
    Generate plausible mock FL convergence curves for demonstration.
    """
    np.random.seed(0)
    rounds = np.arange(1, n_rounds + 1)

    def converge(final, start_ratio=0.5, noise=0.02):
        curve = final * (1 - np.exp(-0.4 * rounds)) * (1 / (1 - np.exp(-0.4 * n_rounds)))
        curve = curve * (1 - start_ratio) + final * start_ratio
        curve += np.random.normal(0, noise, n_rounds)
        return np.clip(curve, 0, 1).tolist()

    return {
        "mean_dice":  converge(CENTRALIZED["mean_dice"]  * 0.95),
        "liver_dice": converge(CENTRALIZED["liver_dice"] * 0.97),
        "tumor_dice": converge(CENTRALIZED["tumor_dice"] * 0.92),
    }


def plot_single(
    fl_metrics: dict[str, list[float]],
    output_path: Path,
    label: str = "FL (3 sites, avg)",
) -> None:
    """
    Plot single FL strategy convergence vs centralized baseline.

    Parameters
    ----------
    fl_metrics : dict
        Per-round FL validation metrics (keys: mean_dice, liver_dice, tumor_dice)
    output_path : Path
        Output PNG path
    label : str
        Legend label for the FL curve
    """
    n_checkpoints = len(fl_metrics["mean_dice"])
    rounds = list(range(n_checkpoints))

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(
        "Federated Learning vs Centralized Training\n"
        "CT Liver & Tumor Segmentation (Task03_Liver, SegResNet)",
        fontsize=13, fontweight="bold",
    )

    metrics_cfg = [
        ("mean_dice",  "Mean Dice",  "steelblue", CENTRALIZED["mean_dice"]),
        ("liver_dice", "Liver Dice", "seagreen",  CENTRALIZED["liver_dice"]),
        ("tumor_dice", "Tumor Dice", "tomato",    CENTRALIZED["tumor_dice"]),
    ]

    for ax, (key, title, color, central_val) in zip(axes, metrics_cfg):
        values = fl_metrics[key]
        ax.plot(rounds, values, color=color, marker="o", linewidth=2,
                markersize=4, label=label)
        ax.axhline(central_val, color="gray", linestyle="--", linewidth=1.5,
                   label=f"Centralized ({central_val:.4f})")
        if values:
            final_fl = values[-1]
            gap = central_val - final_fl
            ax.scatter([rounds[-1]], [final_fl], color=color, s=80, zorder=5)
            ax.annotate(
                f"FL final: {final_fl:.4f}\ngap: {gap:+.4f}",
                xy=(rounds[-1], final_fl),
                xytext=(-45, 12),
                textcoords="offset points",
                fontsize=8, color=color,
            )
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("FedAvg Round (0 = initial)")
        ax.set_ylabel("Dice Score")
        ax.set_ylim(0, 1)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    logger.info(f"Plot saved to {output_path}")


def plot_ab_comparison(
    metrics_a: dict[str, list[float]],
    metrics_b: dict[str, list[float]],
    output_path: Path,
    label_a: str = "Strategy A: 5 epochs × 20 rounds",
    label_b: str = "Strategy B: 1 epoch × 100 rounds",
) -> None:
    """
    Plot Strategy A vs Strategy B vs Centralized baseline (3 curves per metric).

    X-axis uses total local epochs (comparable scale across strategies).

    Parameters
    ----------
    metrics_a : dict
        Per-round FL metrics for Strategy A (5 epochs × 20 rounds)
    metrics_b : dict
        Per-round FL metrics for Strategy B (1 epoch × 100 rounds)
    output_path : Path
        Output PNG path
    label_a, label_b : str
        Legend labels
    """
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(
        "FL Strategy Comparison vs Centralized Training\n"
        "CT Liver & Tumor Segmentation (Task03_Liver, SegResNet)",
        fontsize=13, fontweight="bold",
    )

    metrics_cfg = [
        ("mean_dice",  "Mean Dice",  "steelblue", "cornflowerblue", CENTRALIZED["mean_dice"]),
        ("liver_dice", "Liver Dice", "seagreen",  "mediumseagreen",  CENTRALIZED["liver_dice"]),
        ("tumor_dice", "Tumor Dice", "tomato",    "lightsalmon",     CENTRALIZED["tumor_dice"]),
    ]

    for ax, (key, title, color_a, color_b, central_val) in zip(axes, metrics_cfg):
        vals_a = metrics_a.get(key, [])
        vals_b = metrics_b.get(key, [])

        # X 軸：總 local epochs（Strategy A: 每 checkpoint = 5 epochs）
        epochs_a = [i * 5 for i in range(len(vals_a))]
        epochs_b = list(range(len(vals_b)))

        if vals_a:
            ax.plot(epochs_a, vals_a, color=color_a, marker="^", linewidth=2,
                    markersize=5, label=label_a, zorder=3)
        if vals_b:
            ax.plot(epochs_b, vals_b, color=color_b, marker="o", linewidth=2,
                    markersize=4, label=label_b, alpha=0.85, zorder=2)

        ax.axhline(central_val, color="gray", linestyle="--", linewidth=1.5,
                   label=f"Centralized ({central_val:.4f})")

        # Final values annotation
        for vals, epochs, color, offset in [
            (vals_a, epochs_a, color_a, (+10,  8)),
            (vals_b, epochs_b, color_b, (+10, -18)),
        ]:
            if vals:
                ax.scatter([epochs[-1]], [vals[-1]], color=color, s=80, zorder=5)
                gap = central_val - vals[-1]
                ax.annotate(
                    f"{vals[-1]:.4f} (gap {gap:+.4f})",
                    xy=(epochs[-1], vals[-1]),
                    xytext=offset,
                    textcoords="offset points",
                    fontsize=7.5, color=color,
                )

        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Total Local Epochs per Site")
        ax.set_ylabel("Dice Score")
        ax.set_ylim(0, 1)
        ax.legend(fontsize=7.5)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    logger.info(f"Plot saved to {output_path}")


def print_summary(
    fl_metrics: dict[str, list[float]],
    label: str = "FL (final)",
) -> None:
    """Print numeric comparison table to stdout."""
    print("\n" + "=" * 65)
    print(f"  FL vs Centralized - Final Round Summary  [{label}]")
    print("=" * 65)
    print(f"  {'Metric':<15} {'Centralized':>13} {label:>18} {'Gap':>8}")
    print(f"  {'-'*15} {'-'*13} {'-'*18} {'-'*8}")

    for key, lbl in [
        ("mean_dice",  "Mean Dice"),
        ("liver_dice", "Liver Dice"),
        ("tumor_dice", "Tumor Dice"),
    ]:
        central  = CENTRALIZED[key]
        fl_vals  = fl_metrics.get(key, [])
        fl_final = fl_vals[-1] if fl_vals else float("nan")
        gap      = fl_final - central
        print(f"  {lbl:<15} {central:>13.4f} {fl_final:>18.4f} {gap:>+8.4f}")

    print("=" * 65)


def main():
    parser = argparse.ArgumentParser(
        description="Compare FL strategies vs centralized CT segmentation results",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # 模式 1：單一 workspace（向下相容）
    parser.add_argument(
        "--workspace",
        type=Path,
        default=None,
        help="Single FL workspace（Strategy B 預設）",
    )
    # 模式 2：A vs B 雙策略比較
    parser.add_argument(
        "--workspace-a",
        type=Path,
        default=None,
        help="Strategy A workspace（5 epochs × 20 rounds）",
    )
    parser.add_argument(
        "--workspace-b",
        type=Path,
        default=None,
        help="Strategy B workspace（1 epoch × 100 rounds）",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output plot path（預設依模式自動決定）",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use mock data（跑 simulator 前先看圖）",
    )
    args = parser.parse_args()

    # ── 模式 2：A vs B 比較 ───────────────────────────────────────
    if args.workspace_a or args.workspace_b:
        logger.info("=== A vs B 雙策略比較模式 ===")

        if args.mock:
            metrics_a = _mock_fl_metrics(n_rounds=20)
            metrics_b = _mock_fl_metrics(n_rounds=100)
        else:
            if not args.workspace_a or not args.workspace_b:
                parser.error("--workspace-a 和 --workspace-b 必須同時指定")
            logger.info(f"Loading Strategy A from: {args.workspace_a}")
            metrics_a = load_fl_metrics(args.workspace_a)
            logger.info(f"Loading Strategy B from: {args.workspace_b}")
            metrics_b = load_fl_metrics(args.workspace_b)

        print_summary(metrics_a, label="Strat-A (5ep×20r)")
        print_summary(metrics_b, label="Strat-B (1ep×100r)")

        output = args.output or (
            Path(__file__).parent.parent / "results" / "fl_strategy_comparison.png"
        )
        plot_ab_comparison(metrics_a, metrics_b, output)

    # ── 模式 1：單一 workspace ────────────────────────────────────
    else:
        workspace = args.workspace or (
            Path(__file__).parent.parent / "simulator_workspace_stratB"
        )
        output = args.output or (
            Path(__file__).parent.parent / "results" / "fl_vs_centralized.png"
        )

        if args.mock:
            logger.info("Using mock convergence data.")
            fl_metrics = _mock_fl_metrics(n_rounds=10)
        else:
            logger.info(f"Loading FL metrics from: {workspace}")
            fl_metrics = load_fl_metrics(workspace)

        print_summary(fl_metrics)
        plot_single(fl_metrics, output)


if __name__ == "__main__":
    main()
