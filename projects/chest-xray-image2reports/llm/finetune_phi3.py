# [警告] 本腳本處理醫療影像資料，執行前請確認資料已完成去識別化。
# WARNING: This script processes medical imaging data.
#          Ensure all data has been de-identified before use.
#
# 用途：Phase 7-b Step 4 — Phi-3-mini-4k-instruct LoRA 微調
#       輸入：ViT 生成的結構化 prompt（[FINDINGS] + [KEY REGIONS]）
#       輸出：放射科報告文字
#
#       在 nvcr.io/nvidia/nemo:25.02 容器內執行（HF PEFT fallback，
#       因 WSL2 + MegatronStrategy 不相容）
#
# 執行：python /workspace/scripts/finetune_phi3.py（容器內）

import json
import os
from pathlib import Path

import yaml

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

SCRIPT_DIR = Path(__file__).parent
CFG_PATH   = SCRIPT_DIR / "config.yaml"
with open(CFG_PATH) as f:
    cfg = yaml.safe_load(f)

MAX_LENGTH = cfg["data"]["max_length"]
MODEL_NAME = cfg["model"]["name"]
CKPT_DIR   = Path(cfg["checkpoint"]["dir"])


def load_jsonl(path: Path) -> Dataset:
    """
    messages 格式 JSONL → HuggingFace Dataset。

    Parameters
    ----------
    path : Path
        llm_{train,val,test}.jsonl 路徑

    Returns
    -------
    Dataset  含 "messages" 欄位
    """
    records = []
    with open(path) as f:
        for line in f:
            records.append(json.loads(line))
    return Dataset.from_list(records)


def tokenize(examples: dict, tokenizer) -> dict:
    """
    messages（system/user/assistant）→ input_ids / attention_mask / labels。

    使用 Phi-3 chat template 格式化，只對 assistant 回應計算 loss。

    Parameters
    ----------
    examples  : batch dict，含 "messages" key（list[list[dict]]）
    tokenizer : Phi-3 tokenizer

    Returns
    -------
    dict  {"input_ids", "attention_mask", "labels"}
    """
    all_input_ids, all_attention_mask, all_labels = [], [], []

    for msgs in examples["messages"]:
        # 完整對話（含 assistant 回應）
        full_text = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=False
        )
        # 僅 system + user（用來定位 prompt 長度）
        prompt_msgs = [m for m in msgs if m["role"] != "assistant"]
        prompt_text = tokenizer.apply_chat_template(
            prompt_msgs, tokenize=False, add_generation_prompt=True
        )

        full_enc   = tokenizer(full_text,   truncation=True, max_length=MAX_LENGTH)
        prompt_enc = tokenizer(prompt_text, truncation=True, max_length=MAX_LENGTH)
        prompt_len = len(prompt_enc["input_ids"])

        ids = full_enc["input_ids"]
        # prompt token 的 loss 設為 -100（ignore）
        lbl = [-100] * prompt_len + ids[prompt_len:]

        all_input_ids.append(ids)
        all_labels.append(lbl)

    # 手動 padding（DataCollatorForSeq2Seq 也會處理，這裡先統一長度）
    max_len = max(len(i) for i in all_input_ids)
    pad_id  = tokenizer.pad_token_id or tokenizer.eos_token_id

    input_ids_padded      = [i + [pad_id] * (max_len - len(i)) for i in all_input_ids]
    attention_mask_padded = [[1] * len(i) + [0] * (max_len - len(i)) for i in all_input_ids]
    labels_padded         = [l + [-100]  * (max_len - len(l)) for l in all_labels]

    return {
        "input_ids":      input_ids_padded,
        "attention_mask": attention_mask_padded,
        "labels":         labels_padded,
    }


def main() -> None:
    """Phi-3-mini LoRA 微調主流程。"""
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Model      : {MODEL_NAME}")
    print(f"Train data : {cfg['data']['train_jsonl']}")
    print(f"Val data   : {cfg['data']['val_jsonl']}")
    print(f"Output     : {CKPT_DIR}")
    print(f"Device     : {'cuda' if torch.cuda.is_available() else 'cpu'}")

    # ── Tokenizer ────────────────────────────────────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ── Base model（bfloat16，RTX 3060 12 GB 足夠）────────────────────────────
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        trust_remote_code=True,
    )
    model.config.use_cache = False

    # Gradient checkpointing 必須在 PEFT 包裝前啟用，大幅降低 activation 記憶體
    model.gradient_checkpointing_enable()

    # ── LoRA ─────────────────────────────────────────────────────────────────
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=cfg["lora"]["dim"],
        lora_alpha=cfg["lora"]["alpha"],
        lora_dropout=cfg["lora"]["dropout"],
        target_modules=cfg["lora"]["target_modules"],
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    # PEFT + gradient checkpointing 必須呼叫此方法，否則梯度無法回傳
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    torch.cuda.empty_cache()

    # ── Dataset ──────────────────────────────────────────────────────────────
    train_ds = load_jsonl(Path(cfg["data"]["train_jsonl"]))
    val_ds   = load_jsonl(Path(cfg["data"]["val_jsonl"]))

    tok_fn   = lambda ex: tokenize(ex, tokenizer)
    train_ds = train_ds.map(tok_fn, batched=True, remove_columns=train_ds.column_names)
    val_ds   = val_ds.map(tok_fn, batched=True, remove_columns=val_ds.column_names)

    print(f"Train samples : {len(train_ds)}")
    print(f"Val samples   : {len(val_ds)}")

    # ── Scheduler warmup ─────────────────────────────────────────────────────
    steps_per_epoch = len(train_ds) // cfg["data"]["global_batch_size"]
    warmup_steps    = int(
        steps_per_epoch * cfg["training"]["max_epochs"] * cfg["training"]["warmup_ratio"]
    )

    # ── TrainingArguments ────────────────────────────────────────────────────
    training_args = TrainingArguments(
        output_dir=str(CKPT_DIR),
        num_train_epochs=cfg["training"]["max_epochs"],
        per_device_train_batch_size=cfg["data"]["micro_batch_size"],
        per_device_eval_batch_size=cfg["data"]["micro_batch_size"],
        gradient_accumulation_steps=max(
            1, cfg["data"]["global_batch_size"] // cfg["data"]["micro_batch_size"]
        ),
        learning_rate=cfg["training"]["lr"],
        weight_decay=cfg["training"]["weight_decay"],
        warmup_steps=warmup_steps,
        lr_scheduler_type="cosine",
        max_grad_norm=cfg["training"]["grad_clip"],
        bf16=True,
        fp16=False,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=20,
        report_to="none",
        dataloader_num_workers=0,
    )

    # ── Trainer ──────────────────────────────────────────────────────────────
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8),
    )

    trainer.train()

    # 儲存最佳 checkpoint
    best_dir = CKPT_DIR / "best"
    model.save_pretrained(str(best_dir))
    tokenizer.save_pretrained(str(best_dir))
    print(f"\nBest checkpoint saved → {best_dir}")


if __name__ == "__main__":
    main()
