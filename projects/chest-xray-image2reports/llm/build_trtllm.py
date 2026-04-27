# [警告] 本腳本處理醫療影像資料，執行前請確認資料已完成去識別化。
# WARNING: This script processes medical imaging data.
#          Ensure all data has been de-identified before use.
#
# 用途：Phase 7-b Step 5b — Phi-3-mini merged → TRT-LLM engine（bf16）
#       使用 TRT-LLM 0.17.0 high-level API（NeMo container 內建）
#
# 執行：python /workspace/scripts/build_trtllm.py（容器內）

from pathlib import Path

HF_MODEL      = "/workspace/data/models/checkpoints/chest-xray-vit-llm/merged"
TRTLLM_ENGINE = "/workspace/data/models/checkpoints/chest-xray-vit-llm/trtllm_engine"

MAX_INPUT_LEN  = 1024
MAX_SEQ_LEN    = 2048
MAX_BATCH_SIZE = 4


def build() -> None:
    """
    HF merged model → TRT-LLM engine（bf16，paged KV cache）。

    Parameters
    ----------
    （無，所有設定使用模組頂部常數）
    """
    from tensorrt_llm import LLM, BuildConfig

    print(f"=== Build TRT-LLM engine ===")
    print(f"  Input  : {HF_MODEL}")
    print(f"  Output : {TRTLLM_ENGINE}")
    print(f"  max_batch={MAX_BATCH_SIZE}  max_input={MAX_INPUT_LEN}  max_seq={MAX_SEQ_LEN}")

    llm = LLM(
        model=HF_MODEL,
        build_config=BuildConfig(
            max_batch_size=MAX_BATCH_SIZE,
            max_input_len=MAX_INPUT_LEN,
            max_seq_len=MAX_SEQ_LEN,
        ),
        dtype="bfloat16",
        load_format="auto",
    )

    Path(TRTLLM_ENGINE).mkdir(parents=True, exist_ok=True)
    llm.save(TRTLLM_ENGINE)
    print(f"\nEngine saved → {TRTLLM_ENGINE}")


if __name__ == "__main__":
    build()
    print("Done.")
