"""
Phase 5 — LLM benchmark: HF baseline / vLLM / TRT-LLM 三方效能比較
執行環境：本機（vLLM via HTTP, TRT-LLM via NeMo container）
執行：conda run -n monai python benchmark_llm.py

測試集：data/openi/processed/nemo/test.jsonl（前 N 筆）
指標：latency (ms per sample), throughput (tokens/sec), output tokens
"""
# [警告] 本腳本處理醫療影像資料，執行前請確認資料已完成去識別化。
import json, os, time, statistics
from pathlib import Path

os.environ.setdefault("HF_HOME", "E:/claude/hf_cache")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import requests

PROJECT_DIR = Path(__file__).parents[4]   # v2_nemo→llm→chest-xray-report→projects→nvidia-medical-stack
TEST_JSONL  = PROJECT_DIR / "data/openi/processed/nemo/test.jsonl"
RESULTS_DIR = PROJECT_DIR / "experiments/chest-xray-llm"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

N_SAMPLES   = 20     # test 集前 20 筆
MAX_NEW_TOK = 256
VLLM_URL    = "http://localhost:8080/v1/chat/completions"
VLLM_MODEL  = "chest-xray-phi3"


def load_samples(n: int) -> list[dict]:
    samples = []
    with open(TEST_JSONL) as f:
        for line in f:
            if len(samples) >= n:
                break
            samples.append(json.loads(line))
    return samples


# ── vLLM benchmark ────────────────────────────────────────────────────────────

def bench_vllm(samples: list[dict]) -> dict:
    print(f"\n[vLLM] Benchmarking {len(samples)} samples via {VLLM_URL}")
    latencies, out_tokens = [], []

    for i, s in enumerate(samples):
        prompt = s["input"]
        payload = {
            "model": VLLM_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": MAX_NEW_TOK,
            "temperature": 0.0,
        }
        t0 = time.perf_counter()
        resp = requests.post(VLLM_URL, json=payload, timeout=120)
        t1 = time.perf_counter()
        resp.raise_for_status()
        data = resp.json()
        n_tok = data["usage"]["completion_tokens"]
        lat_ms = (t1 - t0) * 1000
        latencies.append(lat_ms)
        out_tokens.append(n_tok)
        if (i + 1) % 5 == 0:
            print(f"  [{i+1}/{len(samples)}] lat={lat_ms:.0f}ms tok={n_tok}")

    return _stats("vLLM", latencies, out_tokens)


# ── HF baseline benchmark ─────────────────────────────────────────────────────

def bench_hf(samples: list[dict]) -> dict:
    print(f"\n[HF baseline] Loading merged model...")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

    merged = str(PROJECT_DIR / "models/checkpoints/chest-xray-llm-nemo/merged")
    tok = AutoTokenizer.from_pretrained(merged, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        merged, torch_dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True
    )
    model.eval()

    latencies, out_tokens = [], []
    for i, s in enumerate(samples):
        enc = tok(s["input"], return_tensors="pt").to("cuda")
        with torch.no_grad():
            t0 = time.perf_counter()
            out = model.generate(
                **enc, max_new_tokens=MAX_NEW_TOK, do_sample=False, pad_token_id=tok.eos_token_id
            )
            torch.cuda.synchronize()
            t1 = time.perf_counter()
        n_tok = out.shape[1] - enc["input_ids"].shape[1]
        lat_ms = (t1 - t0) * 1000
        latencies.append(lat_ms)
        out_tokens.append(n_tok)
        if (i + 1) % 5 == 0:
            print(f"  [{i+1}/{len(samples)}] lat={lat_ms:.0f}ms tok={n_tok}")

    del model
    torch.cuda.empty_cache()
    return _stats("HF_baseline", latencies, out_tokens)


# ── TRT-LLM benchmark (via Python API) ───────────────────────────────────────

def bench_trtllm(samples: list[dict]) -> dict:
    engine_dir = str(PROJECT_DIR / "models/checkpoints/chest-xray-llm-nemo/trtllm_engine")
    if not Path(engine_dir).exists():
        print("[TRT-LLM] Engine not found, skipping.")
        return {}

    print(f"\n[TRT-LLM] Loading engine from {engine_dir}")
    from tensorrt_llm import LLM, SamplingParams
    from transformers import AutoTokenizer

    merged = str(PROJECT_DIR / "models/checkpoints/chest-xray-llm-nemo/merged")
    llm = LLM(model=engine_dir, tokenizer=merged)
    sp  = SamplingParams(max_tokens=MAX_NEW_TOK, temperature=0.0)

    prompts = [s["input"] for s in samples]
    latencies, out_tokens = [], []

    for i, prompt in enumerate(prompts):
        t0 = time.perf_counter()
        result = llm.generate([prompt], sampling_params=sp)
        t1 = time.perf_counter()
        n_tok = len(result[0].outputs[0].token_ids)
        lat_ms = (t1 - t0) * 1000
        latencies.append(lat_ms)
        out_tokens.append(n_tok)
        if (i + 1) % 5 == 0:
            print(f"  [{i+1}/{len(samples)}] lat={lat_ms:.0f}ms tok={n_tok}")

    del llm
    return _stats("TRT-LLM", latencies, out_tokens)


# ── helpers ───────────────────────────────────────────────────────────────────

def _stats(name: str, latencies: list, out_tokens: list) -> dict:
    avg_lat  = statistics.mean(latencies)
    p50      = statistics.median(latencies)
    p95      = sorted(latencies)[int(len(latencies) * 0.95)]
    avg_tok  = statistics.mean(out_tokens)
    tps      = avg_tok / (avg_lat / 1000)   # tokens/sec per sample
    result = {
        "backend":      name,
        "n_samples":    len(latencies),
        "avg_lat_ms":   round(avg_lat, 1),
        "p50_lat_ms":   round(p50, 1),
        "p95_lat_ms":   round(p95, 1),
        "avg_out_tok":  round(avg_tok, 1),
        "tok_per_sec":  round(tps, 1),
    }
    print(f"\n  {name} results:")
    for k, v in result.items():
        print(f"    {k}: {v}")
    return result


def plot(results: list[dict]):
    import matplotlib.pyplot as plt
    import numpy as np

    names  = [r["backend"] for r in results]
    lats   = [r["avg_lat_ms"] for r in results]
    tps    = [r["tok_per_sec"] for r in results]
    x = np.arange(len(names))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Chest X-Ray LLM Backend Comparison\n(Phi-3-mini-4k LoRA, RTX 3060 12GB)", fontsize=13)

    bars1 = ax1.bar(x, lats, color=["#4C72B0", "#DD8452", "#55A868"])
    ax1.set_xticks(x); ax1.set_xticklabels(names, fontsize=12)
    ax1.set_ylabel("Avg Latency (ms)"); ax1.set_title("Latency (lower is better)")
    for bar, v in zip(bars1, lats):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5, f"{v:.0f}ms", ha="center", fontsize=11)

    bars2 = ax2.bar(x, tps, color=["#4C72B0", "#DD8452", "#55A868"])
    ax2.set_xticks(x); ax2.set_xticklabels(names, fontsize=12)
    ax2.set_ylabel("Tokens / sec"); ax2.set_title("Throughput (higher is better)")
    for bar, v in zip(bars2, tps):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, f"{v:.0f}", ha="center", fontsize=11)

    plt.tight_layout()
    out = RESULTS_DIR / "llm_backend_comparison.png"
    plt.savefig(out, dpi=150)
    print(f"\nPlot saved → {out}")


def main():
    samples = load_samples(N_SAMPLES)
    print(f"Loaded {len(samples)} test samples")

    results = []

    # vLLM
    try:
        r = bench_vllm(samples)
        if r: results.append(r)
    except Exception as e:
        print(f"[vLLM] Failed: {e}")

    # TRT-LLM (runs inside container separately; benchmark via Python API if available)
    try:
        r = bench_trtllm(samples)
        if r: results.append(r)
    except Exception as e:
        print(f"[TRT-LLM] {e}")

    # HF baseline (GPU, loads merged model)
    try:
        r = bench_hf(samples)
        if r: results.append(r)
    except Exception as e:
        print(f"[HF] Failed: {e}")

    if not results:
        print("No results to save.")
        return

    out_json = RESULTS_DIR / "llm_benchmark.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved → {out_json}")

    if len(results) >= 2:
        plot(results)


if __name__ == "__main__":
    main()
