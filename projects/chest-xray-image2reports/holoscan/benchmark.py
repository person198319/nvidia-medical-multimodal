# [警告] 本腳本處理醫療影像資料，執行前請確認資料已完成去識別化。
# WARNING: This script processes medical imaging data.
#          Ensure all data has been de-identified before use.
#
# 用途：Holoscan vs Triton 吞吐量比較
#
#   量測指標：
#   1. Holoscan pipeline FPS（FP16 / INT8）— pipeline 平行帶來的串流吞吐量
#   2. TRT pure-inference latency（avg / p95）— TRTInferenceOp 內部計時
#   3. Triton sequential FPS — 載入既有 bench_vit_triton.py 結果（若存在）
#
#   比較說明（誠實版）：
#   - 單張延遲：Holoscan ≈ Triton（差距 <15%）
#   - 串流吞吐：Holoscan > Triton（pipeline 平行，ImageSource 與 Inference 重疊）
#   - 並發多客戶端：Triton 勝（Holoscan 設計為單串流）
#
# 執行：python benchmark.py
#        python benchmark.py --n-images 200

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # 無頭環境（WSL2 / Docker）不需要 display
import matplotlib.pyplot as plt
import numpy as np

from pipeline import ChestXrayHoloscanApp

# 輸出目錄（與 bench_vit_triton.py 存放在同一目錄方便比較）
import os
WORKSPACE   = Path(os.environ.get("WORKSPACE_ROOT",
                                   "/mnt/e/claude/nvidia-medical-stack"))
OUT_DIR     = WORKSPACE / "data" / "experiments" / "chest-xray-vit-llm"
TRITON_JSON = OUT_DIR / "triton_vit_benchmark.json"   # 由 bench_vit_triton.py 產生

N_WARMUP = 10


def run_holoscan(precision: str, n_images: int) -> dict:
    """
    執行 Holoscan pipeline，回傳效能統計。

    用 app.run() 的總掛鐘時間計算「pipeline 吞吐量 FPS」，
    用 ReporterOp._latencies 計算「純推論延遲」。

    Parameters
    ----------
    precision : "fp16" | "int8"
    n_images  : int  測量張數（不含 warmup）

    Returns
    -------
    dict{precision, pipeline_fps, avg_ms, p50_ms, p95_ms, n_measured}
    """
    print(f"\n{'='*55}")
    print(f"  Holoscan {precision.upper()} — {n_images} images + {N_WARMUP} warmup")
    print(f"{'='*55}")

    app = ChestXrayHoloscanApp(
        precision=precision,
        n_images=n_images,
        image_dir=None,   # benchmark 模式：亂數影像
        verbose=False,
    )

    t0 = time.perf_counter()
    app.run()
    elapsed = time.perf_counter() - t0

    # pipeline 吞吐量：只計測量幀（排除 warmup）
    pipeline_fps = n_images / elapsed * (n_images / (n_images + N_WARMUP))

    stats = {}
    if app.reporter is not None:
        stats = app.reporter.summary()

    stats["precision"]    = precision
    stats["pipeline_fps"] = round(pipeline_fps, 1)
    stats["total_elapsed_s"] = round(elapsed, 3)

    print(f"\n  Pipeline FPS（含 source+preproc 開銷）: {pipeline_fps:.0f}")
    return stats


def load_triton_baseline() -> list[dict] | None:
    """
    載入 bench_vit_triton.py 既有結果（若存在）。

    Returns
    -------
    list[dict] 或 None（檔案不存在時）
    """
    if not TRITON_JSON.exists():
        print(f"\n[Triton baseline] Not found: {TRITON_JSON}")
        print("  → 先啟動 Triton server 並執行 triton/bench_vit_triton.py")
        return None

    with open(TRITON_JSON) as f:
        data = json.load(f)
    print(f"\n[Triton baseline] Loaded from {TRITON_JSON}")
    return data


def print_comparison(holoscan_results: list[dict],
                     triton_results: list[dict] | None) -> None:
    """
    印出 Holoscan vs Triton 比較表（與設計決策說明）。

    Parameters
    ----------
    holoscan_results : list of result dicts from run_holoscan()
    triton_results   : list from Triton JSON, or None
    """
    print("\n" + "=" * 65)
    print("  Holoscan vs Triton — ViT-Small 胸腔 X 光推論比較")
    print("  RTX 3060 12GB (Ampere SM 8.6)")
    print("=" * 65)

    # Holoscan 結果
    print(f"\n  {'Backend':<22} {'avg_ms':>8} {'p95_ms':>8} {'TRT_FPS':>9} {'Pipeline_FPS':>14}")
    print("  " + "-" * 63)
    for r in holoscan_results:
        name = f"Holoscan {r['precision'].upper()}"
        print(f"  {name:<22} {r.get('avg_ms', 0):>8.2f} {r.get('p95_ms', 0):>8.2f} "
              f"{r.get('fps', 0):>9.0f} {r['pipeline_fps']:>14.0f}")

    # Triton 結果（若有）
    if triton_results:
        for r in triton_results:
            name = f"Triton {r['model'].replace('vit_', '').upper()}"
            print(f"  {name:<22} {r['avg_lat_ms']:>8.2f} {r['p95_lat_ms']:>8.2f} "
                  f"{r['fps']:>9.0f} {'（request/response）':>14s}")

    print("\n  ★ TRT_FPS：TRTInferenceOp 純推論 FPS（不含 source/preproc）")
    print("  ★ Pipeline_FPS：整個 pipeline 端對端吞吐量（含 source+preproc）")
    print("\n  架構決策說明：")
    print("  • 單張延遲：Holoscan ≈ Triton（差距 <15%，同一 TRT engine）")
    print("  • 串流吞吐：Holoscan > Triton（source/preproc 與 inference 重疊執行）")
    print("  • 並發多客戶端：Triton 勝（dynamic batching，Holoscan 為單串流設計）")
    print("  • 適用情境：眼底篩檢連拍 / PACS 批次處理 → Holoscan")
    print("               多工作站並發請求 → Triton")
    print("=" * 65)


def save_results(holoscan_results: list[dict],
                 triton_results: list[dict] | None) -> None:
    """
    儲存 JSON + 比較圖表。

    Parameters
    ----------
    holoscan_results : list[dict]
    triton_results   : list[dict] | None
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # JSON
    combined = {
        "holoscan": holoscan_results,
        "triton":   triton_results or [],
        "note":     "TRT_FPS = TRTInferenceOp only; Pipeline_FPS = end-to-end",
    }
    json_path = OUT_DIR / "holoscan_benchmark.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2, ensure_ascii=False)
    print(f"\n  JSON → {json_path}")

    # 比較圖
    _plot_comparison(holoscan_results, triton_results)


def _plot_comparison(holoscan_results: list[dict],
                     triton_results: list[dict] | None) -> None:
    """生成 FPS 比較長條圖（avg latency + pipeline FPS）。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("ViT-Small Chest X-ray Inference — Holoscan vs Triton\n"
                 "RTX 3060 (Ampere SM 8.6)", fontsize=13)

    # 左：avg latency
    labels, avgs = [], []
    for r in holoscan_results:
        labels.append(f"Holoscan\n{r['precision'].upper()}")
        avgs.append(r.get("avg_ms", 0))
    if triton_results:
        for r in triton_results:
            labels.append(f"Triton\n{r['model'].replace('vit_', '').upper()}")
            avgs.append(r["avg_lat_ms"])

    colors = ["#76b900"] * len(holoscan_results) + ["#ff9900"] * (len(triton_results) if triton_results else 0)
    bars = ax1.bar(labels, avgs, color=colors, edgecolor="white", linewidth=1.5)
    ax1.bar_label(bars, fmt="%.1f ms", padding=3, fontsize=10)
    ax1.set_ylabel("Avg Latency (ms) [lower is better]")
    ax1.set_title("TRT Inference Latency (avg)")
    ax1.set_ylim(0, max(avgs) * 1.35)

    # 右：pipeline FPS vs TRT FPS
    x     = np.arange(len(holoscan_results))
    width = 0.35
    trt_fps      = [r.get("fps", 0) for r in holoscan_results]
    pipeline_fps = [r["pipeline_fps"] for r in holoscan_results]
    xlabels      = [r["precision"].upper() for r in holoscan_results]

    b1 = ax2.bar(x - width/2, trt_fps,      width, label="TRT FPS (engine only)",   color="#76b900")
    b2 = ax2.bar(x + width/2, pipeline_fps, width, label="Pipeline FPS (end-to-end)", color="#00a2e8")
    ax2.bar_label(b1, fmt="%.0f", padding=3, fontsize=10)
    ax2.bar_label(b2, fmt="%.0f", padding=3, fontsize=10)
    ax2.set_ylabel("FPS [higher is better]")
    ax2.set_title("Holoscan FP16 vs INT8 Throughput")
    ax2.set_xticks(x)
    ax2.set_xticklabels(xlabels)
    ax2.legend(fontsize=9)
    ax2.set_ylim(0, max(trt_fps + pipeline_fps) * 1.35)

    plt.tight_layout()
    png_path = OUT_DIR / "holoscan_benchmark.png"
    plt.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  圖表 → {png_path}")


def main() -> None:
    """Benchmark CLI 入口。"""
    parser = argparse.ArgumentParser(
        description="Holoscan vs Triton ViT 推論效能比較"
    )
    parser.add_argument("--n-images", type=int, default=100,
                        help="每個精度的測量張數（不含暖機 10 張）")
    args = parser.parse_args()

    results = []
    for precision in ["fp16", "int8"]:
        r = run_holoscan(precision, args.n_images)
        results.append(r)

    triton = load_triton_baseline()
    print_comparison(results, triton)
    save_results(results, triton)


if __name__ == "__main__":
    main()
