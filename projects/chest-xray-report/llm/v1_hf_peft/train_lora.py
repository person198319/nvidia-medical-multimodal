# 用途：Phi-3.5-mini-instruct LoRA fine-tuning on OpenI chest X-ray reports
# 執行：python train_lora.py
#       python train_lora.py --resume

import argparse
import logging
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("HF_HOME", "E:/claude/hf_cache")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

LLM_DIR = Path(__file__).parent


def load_config() -> dict:
    import yaml
    with open(LLM_DIR / "config.yaml") as f:
        return yaml.safe_load(f)


def setup_mlflow(cfg: dict):
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "5")
    try:
        import mlflow
        mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
        mlflow.set_experiment(cfg["mlflow"]["experiment"])
        return mlflow
    except Exception as e:
        logger.warning(f"MLflow unavailable ({e}), logging disabled")
        return None


def build_model_and_tokenizer(cfg: dict):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model, TaskType

    model_name = cfg["model"]["name"]
    dtype = getattr(torch, cfg["model"]["torch_dtype"])

    logger.info(f"Loading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    logger.info(f"Loading model: {model_name}  dtype={dtype}")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map=cfg["model"]["device_map"],
        trust_remote_code=False,
    )

    if cfg["training"]["gradient_checkpointing"]:
        model.gradient_checkpointing_enable()

    lora_cfg = cfg["lora"]
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        target_modules=lora_cfg["target_modules"],
        lora_dropout=lora_cfg["lora_dropout"],
        bias=lora_cfg["bias"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    return model, tokenizer


def build_dataloaders(cfg: dict, tokenizer):
    from torch.utils.data import DataLoader
    sys.path.insert(0, str(LLM_DIR))
    from dataset import OpenIReportDataset, DataCollatorForReport

    collator = DataCollatorForReport(tokenizer.pad_token_id)
    loaders = {}
    for split in ("train", "val"):
        ds = OpenIReportDataset(
            reports_jsonl=cfg["data"]["reports_jsonl"],
            splits_json=cfg["data"]["splits_json"],
            split=split,
            tokenizer=tokenizer,
            max_length=cfg["data"]["max_length"],
        )
        loaders[split] = DataLoader(
            ds,
            batch_size=cfg["training"]["batch_size"],
            shuffle=(split == "train"),
            collate_fn=collator,
            num_workers=0,
            pin_memory=True,
        )
        logger.info(f"  {split}: {len(ds)} samples")
    return loaders


def build_optimizer_scheduler(model, cfg: dict, n_train_steps: int):
    from transformers import get_cosine_schedule_with_warmup

    tc = cfg["training"]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=tc["lr"],
        weight_decay=tc["weight_decay"],
    )
    warmup_steps = int(n_train_steps * tc["warmup_ratio"])
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=n_train_steps,
    )
    return optimizer, scheduler


def save_checkpoint(model, tokenizer, cfg: dict, epoch: int, val_loss: float, best: bool):
    ckpt_dir = Path(cfg["checkpoint"]["dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tag = "best" if best else f"epoch{epoch:02d}"
    save_path = ckpt_dir / tag
    model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)
    logger.info(f"Saved checkpoint → {save_path}  (val_loss={val_loss:.4f})")


def train_epoch(model, loader, optimizer, scheduler, scaler, cfg, epoch, mlflow_run):
    model.train()
    tc = cfg["training"]
    total_loss, n_steps = 0.0, 0
    optimizer.zero_grad()

    for step, batch in enumerate(loader):
        batch = {k: v.cuda() for k, v in batch.items()}

        with torch.amp.autocast("cuda", enabled=tc["bf16"], dtype=torch.bfloat16):
            outputs = model(**batch)
            loss = outputs.loss / tc["grad_accum"]

        scaler.scale(loss).backward()

        if (step + 1) % tc["grad_accum"] == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()

        total_loss += loss.item() * tc["grad_accum"]
        n_steps += 1

        if (step + 1) % 20 == 0:
            avg = total_loss / n_steps
            lr  = scheduler.get_last_lr()[0]
            logger.info(f"  Epoch {epoch}  step {step+1}/{len(loader)}"
                        f"  loss={avg:.4f}  lr={lr:.2e}")
            if mlflow_run:
                try:
                    import mlflow
                    global_step = (epoch - 1) * len(loader) + step + 1
                    mlflow.log_metrics({"train/loss": avg, "train/lr": lr},
                                       step=global_step)
                except Exception:
                    pass

    return total_loss / max(n_steps, 1)


@torch.no_grad()
def eval_epoch(model, loader, cfg):
    model.eval()
    total_loss, n_steps = 0.0, 0
    tc = cfg["training"]

    for batch in loader:
        batch = {k: v.cuda() for k, v in batch.items()}
        with torch.amp.autocast("cuda", enabled=tc["bf16"], dtype=torch.bfloat16):
            outputs = model(**batch)
        total_loss += outputs.loss.item()
        n_steps += 1

    return total_loss / max(n_steps, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true",
                        help="Resume from best checkpoint if it exists")
    args = parser.parse_args()

    cfg = load_config()
    mlflow = setup_mlflow(cfg)

    model, tokenizer = build_model_and_tokenizer(cfg)
    loaders = build_dataloaders(cfg, tokenizer)

    tc = cfg["training"]
    n_train_steps = (len(loaders["train"]) // tc["grad_accum"]) * tc["epochs"]
    optimizer, scheduler = build_optimizer_scheduler(model, cfg, n_train_steps)

    scaler = torch.amp.GradScaler("cuda", enabled=tc["bf16"])

    best_val_loss = float("inf")
    start_epoch = 1

    if args.resume:
        best_path = Path(cfg["checkpoint"]["dir"]) / "best"
        if best_path.exists():
            from peft import PeftModel
            logger.info(f"Resuming from {best_path}")
            model.load_adapter(str(best_path), adapter_name="default")

    mlflow_run = None
    if mlflow:
        try:
            mlflow_run = mlflow.start_run()
            mlflow.log_params({
                "model": cfg["model"]["name"],
                "lora_r": cfg["lora"]["r"],
                "lora_alpha": cfg["lora"]["lora_alpha"],
                "epochs": tc["epochs"],
                "batch_size": tc["batch_size"],
                "grad_accum": tc["grad_accum"],
                "lr": tc["lr"],
                "max_length": cfg["data"]["max_length"],
            })
        except Exception:
            mlflow_run = None

    logger.info("=" * 60)
    logger.info("Starting Phi-3.5-mini LoRA fine-tuning")
    logger.info(f"  Epochs={tc['epochs']}  BS={tc['batch_size']}"
                f"  GradAccum={tc['grad_accum']}  LR={tc['lr']}")
    logger.info("=" * 60)

    for epoch in range(start_epoch, tc["epochs"] + 1):
        train_loss = train_epoch(
            model, loaders["train"], optimizer, scheduler, scaler, cfg, epoch, mlflow_run
        )
        val_loss = eval_epoch(model, loaders["val"], cfg)

        logger.info(f"Epoch {epoch}/{tc['epochs']}  "
                    f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}")

        if mlflow_run:
            try:
                mlflow.log_metrics(
                    {"epoch/train_loss": train_loss, "epoch/val_loss": val_loss},
                    step=epoch,
                )
            except Exception:
                pass

        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss

        save_checkpoint(model, tokenizer, cfg, epoch, val_loss, best=is_best)

    if mlflow_run:
        try:
            mlflow.log_metric("best_val_loss", best_val_loss)
            mlflow.end_run()
        except Exception:
            pass

    logger.info(f"Training complete. Best val_loss={best_val_loss:.4f}")
    logger.info(f"Best model saved to: {cfg['checkpoint']['dir']}/best")


if __name__ == "__main__":
    main()
