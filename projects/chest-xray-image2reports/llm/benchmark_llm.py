# [警告] 本腳本處理醫療影像資料，執行前請確認資料已完成去識別化。
# WARNING: This script processes medical imaging data.
#          Ensure all data has been de-identified before use.
#
# 用途：Phase 7-b Step 5c — LLM 推論速度比較
#       HF baseline（bf16）vs TRT-LLM（bf16）
#       指標：avg/p50/p95 latency（ms）、tokens/sec、speedup
#
# 執行：
#   # Step 1：HF baseline（獨立容器，乾淨 VRAM）
#   python benchmark_llm.py --backend hf
#
#   # Step 2：TRT-LLM（獨立容器，乾淨 VRAM）
#   python benchmark_llm.py --backend trtllm
#
#   # Step 3：合併結果、印出比較表
#   python benchmark_llm.py --compare

import argparse
import json
import os
import statistics
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

MERGED_PATH   = "/workspace/data/models/checkpoints/chest-xray-vit-llm/merged"
ENGINE_PATH   = "/workspace/data/models/checkpoints/chest-xray-vit-llm/trtllm_engine"
TEST_JSONL    = "/workspace/data/data/openi/processed/phase7b/llm_test.jsonl"
RESULTS_DIR   = Path("/workspace/data/experiments/chest-xray-vit-llm")

N_SAMPLES     = 20
MAX_NEW_TOK   = 256

# 各 backend 分開儲存，避免互相覆蓋
HF_JSON       = RESULTS_DIR / "llm_benchmark_hf.json"
TRTLLM_JSON   = RESULTS_DIR / "llm_benchmark_trtllm.json"
COMBINED_JSON = RESULTS_DIR / "llm_benchmark.json"


def load_samples(n: int) -> list[dict]:
    """
    test JSONL 前 N 筆 messages 記錄。

    Parameters
    ----------
    n : int

    Returns
    -------
    list[dict]  各含 "messages" key
    """
    samples = []
    with open(TEST_JSONL) as f:
        for line in f:
            if len(samples) >= n:
                break
            samples.append(json.loads(line))
    return samples


def messages_to_prompt(msgs: list[dict], tokenizer) -> str:
    """
    messages（system/user/assistant）→ Phi-3 chat template prompt text。

    Parameters
    ----------
    msgs      : list[dict]  含 role/content
    tokenizer : Phi-3 tokenizer

    Returns
    -------
    str  prompt（不含 assistant 回應）
    """
    prompt_msgs = [m for m in msgs if m["role"] != "assistant"]
    return tokenizer.apply_chat_template(
        prompt_msgs, tokenize=False, add_generation_prompt=True
    )


def bench_hf(samples: list[dict]) -> dict:
    """
    HF baseline 推論速度（merged model，bf16，GPU）。

    Parameters
    ----------
    samples : list[dict]  含 "messages" key

    Returns
    -------
    dict  latency / throughput 統計
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"\n[HF baseline] Loading {MERGED_PATH} ...")
    tok   = AutoTokenizer.from_pretrained(MERGED_PATH, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MERGED_PATH, torch_dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True
    )
    model.eval()

    latencies, out_tokens = [], []
    for i, s in enumerate(samples):
        prompt = messages_to_prompt(s["messages"], tok)
        enc    = tok(prompt, return_tensors="pt").to("cuda")
        with torch.no_grad():
            t0  = time.perf_counter()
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
            print(f"  [{i+1}/{len(samples)}] lat={latencies[-1]:.0f}ms  tok={n_tok}")

    return _stats("HF_baseline", latencies, out_tokens)


def bench_trtllm(samples: list[dict]) -> dict:
    """
    TRT-LLM 推論速度（bf16 engine）。

    Parameters
    ----------
    samples : list[dict]  含 "messages" key

    Returns
    -------
    dict  latency / throughput 統計
    """
    if not Path(ENGINE_PATH).exists():
        print(f"[TRT-LLM] Engine not found: {ENGINE_PATH}  (skip)")
        return {}

    from tensorrt_llm import LLM, SamplingParams
    from tensorrt_llm.llmapi import KvCacheConfig
    from transformers import AutoTokenizer

    print(f"\n[TRT-LLM] Loading engine {ENGINE_PATH} ...")
    tok = AutoTokenizer.from_pretrained(MERGED_PATH, trust_remote_code=True)
    # max_tokens=512：明確指定 KV cache token 數，繞過 Windows WDDM cuMemGetInfo 低報問題
    llm = LLM(
        model=ENGINE_PATH,
        tokenizer=MERGED_PATH,
        kv_cache_config=KvCacheConfig(max_tokens=512),
    )
    sp  = SamplingParams(max_tokens=MAX_NEW_TOK, temperature=0.0)

    latencies, out_tokens = [], []
    for i, s in enumerate(samples):
        prompt = messages_to_prompt(s["messages"], tok)
        t0     = time.perf_counter()
        result = llm.generate([prompt], sampling_params=sp)
        t1     = time.perf_counter()
        n_tok  = len(result[0].outputs[0].token_ids)
        latencies.append((t1 - t0) * 1000)
        out_tokens.append(n_tok)
        if (i + 1) % 5 == 0:
            print(f"  [{i+1}/{len(samples)}] lat={latencies[-1]:.0f}ms  tok={n_tok}")

    del llm
    return _stats("TRT-LLM_bf16", latencies, out_tokens)


def _stats(name: str, latencies: list, out_tokens: list) -> dict:
    """
    延遲列表 → 統計指標。

    Parameters
    ----------
    name       : str
    latencies  : list[float]  ms per sample
    out_tokens : list[int]

    Returns
    -------
    dict
    """
    avg_lat = statistics.mean(latencies)
    p50     = statistics.median(latencies)
    p95     = sorted(latencies)[int(len(latencies) * 0.95)]
    avg_tok = statistics.mean(out_tokens)
    tps     = avg_tok / (avg_lat / 1000)
    result  = {
        "backend":     name,
        "n_samples":   len(latencies),
        "avg_lat_ms":  round(avg_lat, 1),
        "p50_lat_ms":  round(p50, 1),
        "p95_lat_ms":  round(p95, 1),
        "avg_out_tok": round(avg_tok, 1),
        "tok_per_sec": round(tps, 1),
    }
    print(f"\n  [{name}] avg={avg_lat:.0f}ms  p50={p50:.0f}ms  p95={p95:.0f}ms  "
          f"tok/s={tps:.1f}  avg_tokens={avg_tok:.0f}")
    return result


def print_table(results: list[dict]) -> None:
    """
    比較表輸出。

    Parameters
    ----------
    results : list[dict]
    """
    print("\n" + "=" * 60)
    print("  LLM Backend Comparison（Phase 7-b, Phi-3-mini LoRA）")
    print("=" * 60)
    print(f"{'Backend':<16} {'avg_ms':>8} {'p50_ms':>8} {'p95_ms':>8} {'tok/s':>7}")
    print("-" * 50)
    hf_ms = None
    for r in results:
        print(f"{r['backend']:<16} {r['avg_lat_ms']:>8.0f} {r['p50_lat_ms']:>8.0f} "
              f"{r['p95_lat_ms']:>8.0f} {r['tok_per_sec']:>7.1f}")
        if "HF" in r["backend"]:
            hf_ms = r["avg_lat_ms"]

    if hf_ms and len(results) > 1:
        print("-" * 50)
        for r in results[1:]:
            speedup = hf_ms / r["avg_lat_ms"]
            print(f"  {r['backend']} speedup vs HF: {speedup:.2f}x")


def main() -> None:
    """HF baseline vs TRT-LLM 推論速度比較（支援分批執行）。"""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--backend", choices=["hf", "trtllm", "compare"], default="hf",
        help="hf: 只跑 HF baseline；trtllm: 只跑 TRT-LLM；compare: 讀取已有 JSON 合併比較"
    )
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.backend == "compare":
        # ── 讀取已有 JSON 合併顯示 ────────────────────────────────────────────
        results = []
        for fp in [HF_JSON, TRTLLM_JSON]:
            if fp.exists():
                with open(fp) as f:
                    results.append(json.load(f))
            else:
                print(f"[compare] {fp.name} not found, skip")
        if results:
            print_table(results)
            with open(COMBINED_JSON, "w") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            print(f"\nCombined results → {COMBINED_JSON}")
        return

    samples = load_samples(N_SAMPLES)
    print(f"Test samples : {len(samples)}")
    print(f"max_new_tok  : {MAX_NEW_TOK}")

    if args.backend == "hf":
        try:
            r = bench_hf(samples)
            with open(HF_JSON, "w") as f:
                json.dump(r, f, indent=2, ensure_ascii=False)
            print(f"\nHF results → {HF_JSON}")
        except Exception as e:
            print(f"[HF] ERROR: {e}")
            raise

    elif args.backend == "trtllm":
        try:
            r = bench_trtllm(samples)
            if r:
                with open(TRTLLM_JSON, "w") as f:
                    json.dump(r, f, indent=2, ensure_ascii=False)
                print(f"\nTRT-LLM results → {TRTLLM_JSON}")
        except Exception as e:
            print(f"[TRT-LLM] ERROR: {e}")
            raise


if __name__ == "__main__":
    main()
