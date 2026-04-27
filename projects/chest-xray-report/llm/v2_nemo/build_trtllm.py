"""
Phase 5 — TRT-LLM engine build: Phi-3-mini-4k-instruct (merged LoRA) → TRT-LLM engine
執行環境：NeMo container (TRT-LLM 0.17.0 built-in)
執行指令見 run_trtllm_build.ps1

Steps:
  1. Convert HF checkpoint → TRT-LLM checkpoint (bf16)
  2. trtllm-build → TRT engine (bf16, paged KV cache)
"""
from pathlib import Path

HF_MODEL      = "/workspace/data/models/checkpoints/chest-xray-llm-nemo/merged"
TRTLLM_ENGINE = "/workspace/data/models/checkpoints/chest-xray-llm-nemo/trtllm_engine"

MAX_INPUT_LEN  = 2048
MAX_SEQ_LEN    = 4096
MAX_BATCH_SIZE = 4


def build():
    """TRT-LLM 0.17.0 high-level API: HF → engine in one step."""
    from tensorrt_llm import LLM, BuildConfig

    print(f"=== Build TRT-LLM engine: {HF_MODEL} ===")
    print(f"    max_batch={MAX_BATCH_SIZE}  max_input={MAX_INPUT_LEN}  max_seq={MAX_SEQ_LEN}")

    llm = LLM(
        model=HF_MODEL,
        build_config=BuildConfig(
            max_batch_size=MAX_BATCH_SIZE,
            max_input_len=MAX_INPUT_LEN,
            max_seq_len=MAX_SEQ_LEN,
            strongly_typed=True,    # faster build: skip type inference loops
        ),
        dtype="bfloat16",
        load_format="auto",
    )

    Path(TRTLLM_ENGINE).mkdir(parents=True, exist_ok=True)
    llm.save(TRTLLM_ENGINE)
    print(f"\nEngine saved → {TRTLLM_ENGINE}")


if __name__ == "__main__":
    build()
    print("Done. Engine ready for benchmarking.")
