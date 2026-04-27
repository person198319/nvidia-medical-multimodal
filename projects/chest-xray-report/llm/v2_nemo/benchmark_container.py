"""
Phase 5 — HF baseline + TRT-LLM benchmark (NeMo container 內執行)
產出：/workspace/data/experiments/chest-xray-llm/llm_benchmark_container.json
"""
import json, os, time, statistics
from pathlib import Path

os.environ.setdefault("HF_HOME", "/root/.cache/huggingface")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch

MERGED      = "/workspace/data/models/checkpoints/chest-xray-llm-nemo/merged"
ENGINE_DIR  = "/workspace/data/models/checkpoints/chest-xray-llm-nemo/trtllm_engine"
TEST_JSONL  = "/workspace/data/data/openi/processed/nemo/test.jsonl"
RESULTS_DIR = "/workspace/data/experiments/chest-xray-llm"
N_SAMPLES   = 20
MAX_NEW_TOK = 256


def load_samples():
    samples = []
    with open(TEST_JSONL) as f:
        for line in f:
            if len(samples) >= N_SAMPLES:
                break
            samples.append(json.loads(line))
    return samples


def bench_hf(samples):
    print("\n" + "="*50)
    print("[HF baseline] Loading merged model on GPU...")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MERGED, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MERGED, torch_dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True
    )
    model.eval()

    # Warmup
    dummy = tok("warm", return_tensors="pt").to("cuda")
    with torch.no_grad():
        model.generate(**dummy, max_new_tokens=5, pad_token_id=tok.eos_token_id)
    torch.cuda.synchronize()
    print("Warmup done.")

    latencies, out_tokens = [], []
    for i, s in enumerate(samples):
        enc = tok(s["input"], return_tensors="pt", truncation=True, max_length=2048).to("cuda")
        with torch.no_grad():
            t0 = time.perf_counter()
            out = model.generate(
                **enc, max_new_tokens=MAX_NEW_TOK, do_sample=False,
                pad_token_id=tok.eos_token_id
            )
            torch.cuda.synchronize()
            t1 = time.perf_counter()
        n_tok = out.shape[1] - enc["input_ids"].shape[1]
        latencies.append((t1 - t0) * 1000)
        out_tokens.append(n_tok)
        if (i + 1) % 5 == 0:
            print(f"  [{i+1}/{N_SAMPLES}] lat={latencies[-1]:.0f}ms tok={n_tok}")

    del model
    torch.cuda.empty_cache()
    return _stats("HF_baseline", latencies, out_tokens)


def bench_trtllm(samples):
    print("\n" + "="*50)
    print(f"[TRT-LLM] Loading engine from {ENGINE_DIR}")
    from tensorrt_llm import LLM, SamplingParams

    llm = LLM(model=ENGINE_DIR, tokenizer=MERGED)
    sp  = SamplingParams(max_tokens=MAX_NEW_TOK, temperature=0.0)

    # Warmup
    llm.generate(["warm"], sampling_params=sp)
    print("Warmup done.")

    prompts = [s["input"] for s in samples]
    latencies, out_tokens = [], []
    for i, prompt in enumerate(prompts):
        t0 = time.perf_counter()
        result = llm.generate([prompt], sampling_params=sp)
        t1 = time.perf_counter()
        n_tok = len(result[0].outputs[0].token_ids)
        latencies.append((t1 - t0) * 1000)
        out_tokens.append(n_tok)
        if (i + 1) % 5 == 0:
            print(f"  [{i+1}/{N_SAMPLES}] lat={latencies[-1]:.0f}ms tok={n_tok}")

    del llm
    torch.cuda.empty_cache()
    return _stats("TRT-LLM", latencies, out_tokens)


def _stats(name, latencies, out_tokens):
    avg_lat = statistics.mean(latencies)
    avg_tok = statistics.mean(out_tokens)
    result = {
        "backend":     name,
        "n_samples":   len(latencies),
        "avg_lat_ms":  round(avg_lat, 1),
        "p50_lat_ms":  round(statistics.median(latencies), 1),
        "p95_lat_ms":  round(sorted(latencies)[int(len(latencies) * 0.95)], 1),
        "avg_out_tok": round(avg_tok, 1),
        "tok_per_sec": round(avg_tok / (avg_lat / 1000), 1),
    }
    print(f"\n  {name}: avg={result['avg_lat_ms']}ms  tok/s={result['tok_per_sec']}")
    return result


def main():
    Path(RESULTS_DIR).mkdir(parents=True, exist_ok=True)
    samples = load_samples()
    print(f"Loaded {len(samples)} test samples")

    results = []

    try:
        results.append(bench_hf(samples))
    except Exception as e:
        print(f"[HF] Error: {e}")

    try:
        results.append(bench_trtllm(samples))
    except Exception as e:
        print(f"[TRT-LLM] Error: {e}")

    if results:
        out = Path(RESULTS_DIR) / "llm_benchmark_container.json"
        with open(out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved → {out}")


if __name__ == "__main__":
    main()
