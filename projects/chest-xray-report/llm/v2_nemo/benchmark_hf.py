"""
Phase 5 — HF baseline benchmark (NeMo container 執行)
測量 merged Phi-3-mini 原生 HF transformers 推論速度
執行：docker run ... python /workspace/scripts/benchmark_hf.py
"""
import json, os, time, statistics
from pathlib import Path

os.environ.setdefault("HF_HOME", "/root/.cache/huggingface")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch

MERGED     = "/workspace/data/models/checkpoints/chest-xray-llm-nemo/merged"
TEST_JSONL = "/workspace/data/data/openi/processed/nemo/test.jsonl"
RESULTS    = "/workspace/data/experiments/chest-xray-llm"
N_SAMPLES  = 20
MAX_NEW    = 256


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    Path(RESULTS).mkdir(parents=True, exist_ok=True)

    print("Loading tokenizer...")
    tok = AutoTokenizer.from_pretrained(MERGED, trust_remote_code=True)

    print("Loading model (bfloat16, cuda)...")
    model = AutoModelForCausalLM.from_pretrained(
        MERGED, torch_dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True
    )
    model.eval()

    # Warmup
    dummy = tok("warmup", return_tensors="pt").to("cuda")
    with torch.no_grad():
        model.generate(**dummy, max_new_tokens=5, pad_token_id=tok.eos_token_id)
    torch.cuda.synchronize()
    print("Warmup done.")

    samples = []
    with open(TEST_JSONL) as f:
        for line in f:
            if len(samples) >= N_SAMPLES:
                break
            samples.append(json.loads(line))

    latencies, out_tokens = [], []
    for i, s in enumerate(samples):
        enc = tok(s["input"], return_tensors="pt", truncation=True, max_length=2048).to("cuda")
        with torch.no_grad():
            t0 = time.perf_counter()
            out = model.generate(
                **enc, max_new_tokens=MAX_NEW, do_sample=False, pad_token_id=tok.eos_token_id
            )
            torch.cuda.synchronize()
            t1 = time.perf_counter()
        n_tok = out.shape[1] - enc["input_ids"].shape[1]
        lat_ms = (t1 - t0) * 1000
        latencies.append(lat_ms)
        out_tokens.append(n_tok)
        if (i + 1) % 5 == 0:
            print(f"  [{i+1}/{N_SAMPLES}] lat={lat_ms:.0f}ms tok={n_tok}")

    avg_lat = statistics.mean(latencies)
    avg_tok = statistics.mean(out_tokens)
    result = {
        "backend":     "HF_baseline",
        "n_samples":   len(latencies),
        "avg_lat_ms":  round(avg_lat, 1),
        "p50_lat_ms":  round(statistics.median(latencies), 1),
        "p95_lat_ms":  round(sorted(latencies)[int(len(latencies) * 0.95)], 1),
        "avg_out_tok": round(avg_tok, 1),
        "tok_per_sec": round(avg_tok / (avg_lat / 1000), 1),
    }
    print("\nHF_baseline results:")
    for k, v in result.items():
        print(f"  {k}: {v}")

    out_path = Path(RESULTS) / "llm_benchmark_hf.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
