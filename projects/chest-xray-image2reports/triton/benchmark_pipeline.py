# [警告] 本腳本處理醫療影像資料，執行前請確認資料已完成去識別化。
# WARNING: This script processes medical imaging data.
#          Ensure all data has been de-identified before use.
#
# 用途：Phase 7-b Step 6 — 5-combo 端對端 pipeline 比較表
#
#   ┌──────────────────────────────────────────────────────────────┐
#   │  Combo │ ViT backend       │ LLM backend          │          │
#   ├──────────────────────────────────────────────────────────────┤
#   │  A     │ PyTorch（直接）   │ HF Transformers      │ baseline │
#   │  B     │ Triton TRT FP16  │ HF Transformers      │          │
#   │  C     │ Triton TRT INT8  │ HF Transformers      │          │
#   │  D     │ Triton TRT FP16  │ TRT-LLM bf16         │          │
#   │  E     │ Triton TRT INT8  │ TRT-LLM bf16         │          │
#   └──────────────────────────────────────────────────────────────┘
#
#   端對端延遲 = ViT latency + LLM latency（串行推論）
#
# 資料來源：
#   - ViT PyTorch：benchmark_all.py 測量值（mean_ms, batch=1）
#   - ViT Triton FP16/INT8：bench_vit_triton.py 測量值
#   - LLM HF：benchmark_llm.py（llm_benchmark_hf.json）
#   - LLM TRT-LLM：benchmark_llm.py（llm_benchmark_trtllm.json）
#
# 執行：python benchmark_pipeline.py

import json
from pathlib import Path

RESULTS_DIR = Path("/workspace/data/experiments/chest-xray-vit-llm")


def load_json(path: Path):
    """JSON 結果檔讀取。"""
    with open(path) as f:
        return json.load(f)


def main() -> None:
    """5-combo pipeline 比較表。"""

    # ── 讀取已測量的 latency ─────────────────────────────────────────────
    # ViT PyTorch（來自 benchmark_all.py 的已知結果）
    vit_pt_ms = 26.46   # mean batch=1, PyTorch, RTX 3060

    # ViT Triton（bench_vit_triton.py 輸出）
    triton_path = RESULTS_DIR / "triton_vit_benchmark.json"
    if triton_path.exists():
        triton_data = {r["model"]: r for r in load_json(triton_path)}
        vit_fp16_ms = triton_data["vit_fp16"]["avg_lat_ms"]
        vit_int8_ms = triton_data["vit_int8"]["avg_lat_ms"]
    else:
        # 使用 benchmark_all.py 的直接 TRT 結果（Triton 通常只多 ~0.5ms HTTP overhead）
        print("[WARN] Triton ViT results not found, using direct TRT measurements")
        vit_fp16_ms = 2.73
        vit_int8_ms = 2.44

    # LLM HF（benchmark_llm.py 輸出）
    hf_path = RESULTS_DIR / "llm_benchmark_hf.json"
    hf_data = load_json(hf_path)
    llm_hf_ms = hf_data["avg_lat_ms"] if isinstance(hf_data, dict) else hf_data[0]["avg_lat_ms"]

    # LLM TRT-LLM（benchmark_llm.py 輸出）
    trtllm_path = RESULTS_DIR / "llm_benchmark_trtllm.json"
    trtllm_data = load_json(trtllm_path)
    llm_trt_ms = trtllm_data["avg_lat_ms"] if isinstance(trtllm_data, dict) else trtllm_data[0]["avg_lat_ms"]

    # ── 5-combo 計算 ─────────────────────────────────────────────────────
    combos = [
        {"name": "A  PyTorch  + HF",       "vit_ms": vit_pt_ms,   "llm_ms": llm_hf_ms},
        {"name": "B  TRT FP16 + HF",       "vit_ms": vit_fp16_ms, "llm_ms": llm_hf_ms},
        {"name": "C  TRT INT8 + HF",       "vit_ms": vit_int8_ms, "llm_ms": llm_hf_ms},
        {"name": "D  TRT FP16 + TRT-LLM",  "vit_ms": vit_fp16_ms, "llm_ms": llm_trt_ms},
        {"name": "E  TRT INT8 + TRT-LLM",  "vit_ms": vit_int8_ms, "llm_ms": llm_trt_ms},
    ]

    baseline_ms = combos[0]["vit_ms"] + combos[0]["llm_ms"]

    results = []
    for c in combos:
        total_ms = c["vit_ms"] + c["llm_ms"]
        speedup  = baseline_ms / total_ms
        results.append({
            "combo":       c["name"],
            "vit_ms":      round(c["vit_ms"], 2),
            "llm_ms":      round(c["llm_ms"], 1),
            "total_ms":    round(total_ms, 1),
            "speedup":     round(speedup, 2),
        })

    # ── 比較表 ───────────────────────────────────────────────────────────
    print("\n" + "=" * 72)
    print("  Phase 7-b 5-Combo Pipeline Comparison（RTX 3060, batch=1）")
    print("=" * 72)
    print(f"{'Combo':<30} {'ViT ms':>7} {'LLM ms':>8} {'Total ms':>9} {'Speedup':>8}")
    print("-" * 72)
    for r in results:
        print(f"{r['combo']:<30} {r['vit_ms']:>7.2f} {r['llm_ms']:>8.0f} "
              f"{r['total_ms']:>9.0f} {r['speedup']:>7.2f}x")

    print("\nNote: End-to-end latency = ViT inference + LLM generation (serial pipeline)")
    print("      ViT PyTorch: direct measurement  |  ViT TRT: Triton HTTP inference")
    print(f"      LLM HF avg: {llm_hf_ms:.0f}ms  |  LLM TRT-LLM avg: {llm_trt_ms:.0f}ms")
    print(f"      Best combo (E): {results[-1]['speedup']:.2f}x speedup vs baseline (A)")

    # ── 儲存 ────────────────────────────────────────────────────────────
    out_path = RESULTS_DIR / "pipeline_5combo.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nResults → {out_path}")


if __name__ == "__main__":
    main()
