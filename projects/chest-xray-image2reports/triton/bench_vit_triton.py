# [警告] 本腳本處理醫療影像資料，執行前請確認資料已完成去識別化。
# WARNING: This script processes medical imaging data.
#          Ensure all data has been de-identified before use.
#
# 用途：Phase 7-b Step 6 — Triton ViT 推論速度 benchmark
#       透過 HTTP 呼叫 Triton server 的 vit_fp16 / vit_int8 模型
#       使用亂數影像（只測速度，不關心正確性）
#
# 執行：python bench_vit_triton.py [--url host.docker.internal:8000]

import argparse
import statistics
import time

import numpy as np

MODELS    = ["vit_fp16", "vit_int8"]
N_WARMUP  = 10
N_RUNS    = 100
IMG_SHAPE = (1, 1, 224, 224)   # batch=1, channel=1, H=224, W=224


def bench_model(client, model_name: str, n_warmup: int, n_runs: int) -> dict:
    """
    單一 Triton 模型推論速度測試（batch=1，亂數影像）。

    Parameters
    ----------
    client     : tritonclientutils InferenceServerClient
    model_name : str
    n_warmup   : int
    n_runs     : int

    Returns
    -------
    dict  avg/p50/p95 latency（ms）與 FPS
    """
    import tritonclient.http as httpclient

    img = np.random.rand(*IMG_SHAPE).astype(np.float32)
    inp = httpclient.InferInput("input", IMG_SHAPE, "FP32")
    inp.set_data_from_numpy(img)
    out_logits  = httpclient.InferRequestedOutput("logits")
    out_heatmap = httpclient.InferRequestedOutput("heatmap")

    # 暖機
    for _ in range(n_warmup):
        client.infer(model_name=model_name, inputs=[inp], outputs=[out_logits, out_heatmap])

    latencies = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        client.infer(model_name=model_name, inputs=[inp], outputs=[out_logits, out_heatmap])
        latencies.append((time.perf_counter() - t0) * 1000)

    avg = statistics.mean(latencies)
    p50 = statistics.median(latencies)
    p95 = sorted(latencies)[int(len(latencies) * 0.95)]
    fps = 1000 / avg

    result = {
        "model":      model_name,
        "n_runs":     n_runs,
        "avg_lat_ms": round(avg, 2),
        "p50_lat_ms": round(p50, 2),
        "p95_lat_ms": round(p95, 2),
        "fps":        round(fps, 1),
    }
    print(f"  [{model_name}]  avg={avg:.2f}ms  p50={p50:.2f}ms  p95={p95:.2f}ms  FPS={fps:.0f}")
    return result


def main() -> None:
    """Triton ViT FP16/INT8 推論速度比較。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="localhost:8000", help="Triton HTTP server URL")
    args = parser.parse_args()

    import json
    import tritonclient.http as httpclient
    from pathlib import Path

    print(f"Connecting to Triton at {args.url} ...")
    client = httpclient.InferenceServerClient(url=args.url)

    if not client.is_server_ready():
        raise RuntimeError("Triton server is not ready!")

    results = []
    for model in MODELS:
        if client.is_model_ready(model):
            print(f"Benchmarking {model} (warm={N_WARMUP}, runs={N_RUNS}) ...")
            results.append(bench_model(client, model, N_WARMUP, N_RUNS))
        else:
            print(f"[WARN] Model {model} not ready, skip.")

    # ── 比較表 ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 55)
    print("  Triton ViT Benchmark（Phase 7-b, RTX 3060）")
    print("=" * 55)
    print(f"{'Model':<12} {'avg_ms':>8} {'p50_ms':>8} {'p95_ms':>8} {'FPS':>7}")
    print("-" * 50)
    for r in results:
        print(f"{r['model']:<12} {r['avg_lat_ms']:>8.2f} {r['p50_lat_ms']:>8.2f} "
              f"{r['p95_lat_ms']:>8.2f} {r['fps']:>7.0f}")

    # ── 儲存 ────────────────────────────────────────────────────────────────
    out_dir = Path("/workspace/data/experiments/chest-xray-vit-llm")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "triton_vit_benchmark.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nResults → {out_path}")


if __name__ == "__main__":
    main()
