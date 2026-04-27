"""合併三方 benchmark 結果並產出比較圖"""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path("E:/claude/nvidia-medical-stack/experiments/chest-xray-llm")

r1 = json.loads((RESULTS_DIR / "llm_benchmark.json").read_text())
r2 = json.loads((RESULTS_DIR / "llm_benchmark_container.json").read_text())
all_results = r1 + r2
order = {"HF_baseline": 0, "vLLM": 1, "TRT-LLM": 2}
all_results.sort(key=lambda r: order.get(r["backend"], 9))

(RESULTS_DIR / "llm_benchmark_all.json").write_text(json.dumps(all_results, indent=2))
print("Merged JSON saved.")

names  = [r["backend"] for r in all_results]
lats   = [r["avg_lat_ms"] for r in all_results]
p95s   = [r["p95_lat_ms"] for r in all_results]
tps    = [r["tok_per_sec"] for r in all_results]
colors = ["#4C72B0", "#DD8452", "#55A868"]
x = np.arange(len(names))

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle(
    "Chest X-Ray LLM Serving Backend Comparison\n"
    "(Phi-3-mini-4k LoRA fine-tuned, RTX 3060 12GB, N=20, max_new_tokens=256)",
    fontsize=12,
)

for ax, vals, title, ylabel, lower_better in [
    (axes[0], lats, "Avg Latency (lower is better)", "ms", True),
    (axes[1], p95s, "P95 Latency (lower is better)", "ms", True),
    (axes[2], tps,  "Throughput (higher is better)", "tokens/sec", False),
]:
    bars = ax.bar(x, vals, color=colors, width=0.55)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=11)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_ylim(0, max(vals) * 1.25)
    for bar, v in zip(bars, vals):
        label = f"{v:.0f}ms" if ylabel == "ms" else f"{v:.1f}"
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(vals) * 0.02,
                label, ha="center", fontsize=10, fontweight="bold")

# Speedup vs HF baseline annotations on latency chart
hf_lat = next(r["avg_lat_ms"] for r in all_results if r["backend"] == "HF_baseline")
for i, (name, v) in enumerate(zip(names, lats)):
    if name != "HF_baseline" and v < hf_lat:
        speedup = hf_lat / v
        axes[0].text(i, max(lats) * 0.05, f"{speedup:.1f}x faster",
                     ha="center", fontsize=9, color="green", fontweight="bold")

plt.tight_layout()
out = RESULTS_DIR / "llm_backend_comparison.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
print(f"Plot saved → {out}")

print("\n=== Summary ===")
for r in all_results:
    print(f"  {r['backend']:12s}  avg={r['avg_lat_ms']:7.0f}ms  "
          f"p95={r['p95_lat_ms']:7.0f}ms  tok/s={r['tok_per_sec']:5.1f}")
hf_tps  = next(r["tok_per_sec"] for r in all_results if r["backend"] == "HF_baseline")
trt_tps = next(r["tok_per_sec"] for r in all_results if r["backend"] == "TRT-LLM")
hf_lat2 = next(r["avg_lat_ms"] for r in all_results if r["backend"] == "HF_baseline")
trt_lat = next(r["avg_lat_ms"] for r in all_results if r["backend"] == "TRT-LLM")
print(f"\n  TRT-LLM vs HF_baseline: {trt_tps/hf_tps:.1f}x throughput, {hf_lat2/trt_lat:.1f}x latency")
