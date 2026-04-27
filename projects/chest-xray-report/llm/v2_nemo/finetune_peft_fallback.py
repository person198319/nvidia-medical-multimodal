"""
Phase 4 v2 — Fallback: HF PEFT LoRA fine-tuning on Phi-3-mini-4k-instruct.
Runs inside nvcr.io/nvidia/nemo:25.02 container but bypasses MegatronStrategy.
NeMo Curator cleaned data is used directly.

Usage:
    python finetune_peft_fallback.py
"""
# [警告] 本腳本處理醫療影像資料，執行前請確認資料已完成去識別化。
# WARNING: This script processes medical imaging data.
#          Ensure all data has been de-identified before use.

import json
import os
from pathlib import Path

import yaml

os.environ.setdefault("HF_HOME", "/mnt/e/claude/hf_cache")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

_script_dir = Path(__file__).parent
_container_cfg = _script_dir / "config_container.yaml"
_local_cfg     = _script_dir / "config.yaml"
CFG_PATH = _container_cfg if Path("/workspace/data").exists() else _local_cfg
with open(CFG_PATH) as f:
    cfg = yaml.safe_load(f)
print(f"Config : {CFG_PATH}")

MAX_LENGTH = cfg["data"]["max_length"]
MODEL_NAME = cfg["model"]["name"]
CKPT_DIR   = Path(cfg["checkpoint"]["dir"])
NEMO_DIR   = Path(cfg["data"]["nemo_dir"])


def load_jsonl(path: Path) -> Dataset:
    """NeMo SFT JSONL → HuggingFace Dataset."""
    records = []
    with open(path) as f:
        for line in f:
            records.append(json.loads(line))
    return Dataset.from_list(records)


def tokenize(examples, tokenizer):
    """Tokenise prompt+response; mask loss on prompt tokens."""
    inputs, labels = [], []
    for prompt, response in zip(examples["input"], examples["output"]):
        full = prompt + response + tokenizer.eos_token
        enc = tokenizer(full, truncation=True, max_length=MAX_LENGTH)
        prompt_enc = tokenizer(prompt, truncation=True, max_length=MAX_LENGTH)
        prompt_len = len(prompt_enc["input_ids"])

        ids = enc["input_ids"]
        lbl = [-100] * prompt_len + ids[prompt_len:]
        inputs.append(ids)
        labels.append(lbl)

    max_len = max(len(i) for i in inputs)
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    input_ids = [i + [pad_id] * (max_len - len(i)) for i in inputs]
    attention_mask = [[1] * len(i) + [0] * (max_len - len(i)) for i in inputs]
    label_ids = [l + [-100] * (max_len - len(l)) for l in labels]

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": label_ids,
    }


def main():
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Model  : {MODEL_NAME}")
    print(f"Data   : {NEMO_DIR}")
    print(f"Output : {CKPT_DIR}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # BF16 base model — no quantization needed for 12 GB VRAM with LoRA
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        trust_remote_code=True,
    )
    model.config.use_cache = False

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=cfg["lora"]["dim"],
        lora_alpha=cfg["lora"]["alpha"],
        lora_dropout=cfg["lora"]["dropout"],
        target_modules=cfg["lora"]["target_modules"],
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # Load and tokenise data
    train_ds = load_jsonl(NEMO_DIR / "train.jsonl")
    val_ds   = load_jsonl(NEMO_DIR / "val.jsonl")

    tok_fn = lambda ex: tokenize(ex, tokenizer)
    train_ds = train_ds.map(tok_fn, batched=True, remove_columns=train_ds.column_names)
    val_ds   = val_ds.map(tok_fn, batched=True, remove_columns=val_ds.column_names)

    steps_per_epoch = len(train_ds) // cfg["data"]["global_batch_size"]
    warmup_steps = int(
        steps_per_epoch * cfg["training"]["max_epochs"] * cfg["training"]["warmup_ratio"]
    )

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
        bf16=True,
        fp16=False,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=10,
        report_to="none",
        dataloader_num_workers=0,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8),
    )

    trainer.train()

    best_dir = CKPT_DIR / "best"
    model.save_pretrained(str(best_dir))
    tokenizer.save_pretrained(str(best_dir))
    print(f"Best checkpoint saved → {best_dir}")


if __name__ == "__main__":
    main()
