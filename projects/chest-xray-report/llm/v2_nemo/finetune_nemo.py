"""
Phase 4 v2 — Step 3: NeMo 2.x LoRA fine-tuning on Phi-3-mini-4k-instruct.
NVIDIA official path: NeMo → modelopt → TRT-LLM

Usage:
    python finetune_nemo.py
"""
import os
from pathlib import Path

import yaml

os.environ.setdefault("HF_HOME", "/mnt/e/claude/hf_cache")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
if torch.cuda.is_available():
    torch.cuda.init()
    torch.cuda.set_device(0)

from nemo import lightning as nl
from nemo.collections import llm
from nemo.collections.common.tokenizers import AutoTokenizer
from nemo.collections.llm.gpt.data import FineTuningDataModule
from nemo.collections.llm.peft import LoRA
from megatron.core.optimizer import OptimizerConfig
from nemo.lightning.pytorch.optim import MegatronOptimizerModule
from nemo.lightning.pytorch.optim.lr_scheduler import CosineAnnealingScheduler

from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec

import torch.nn as nn


class MegatronRMSNorm(nn.Module):
    """APEX FusedRMSNorm wrapped to match Megatron FusedLayerNorm interface.

    WSL2 workaround: local spec uses FusedLayerNorm which asserts LayerNorm only.
    Phi-3-mini uses RMSNorm, so we swap in APEX FusedRMSNorm here.
    """

    def __init__(self, config, hidden_size, eps=1e-5, **kwargs):
        super().__init__()
        from apex.normalization import FusedRMSNorm
        self.norm = FusedRMSNorm(hidden_size, eps=eps)

    def forward(self, x):
        return self.norm(x)


def _get_phi3_local_spec():
    """get_gpt_layer_local_spec() with FusedLayerNorm replaced by MegatronRMSNorm."""
    spec = get_gpt_layer_local_spec()
    spec.submodules.input_layernorm = MegatronRMSNorm
    spec.submodules.pre_mlp_layernorm = MegatronRMSNorm
    return spec


_script_dir = Path(__file__).parent
_container_cfg = _script_dir / "config_container.yaml"
_local_cfg     = _script_dir / "config.yaml"
CFG_PATH = _container_cfg if Path("/workspace/data").exists() else _local_cfg
with open(CFG_PATH) as f:
    cfg = yaml.safe_load(f)
print(f"Config : {CFG_PATH}")


def make_data_module() -> FineTuningDataModule:
    nemo_dir = Path(cfg["data"]["nemo_dir"])
    return FineTuningDataModule(
        dataset_root=str(nemo_dir),
        seq_length=cfg["data"]["max_length"],
        micro_batch_size=cfg["data"]["micro_batch_size"],
        global_batch_size=cfg["data"]["global_batch_size"],
        tokenizer=AutoTokenizer(cfg["model"]["name"]),
        dataset_kwargs={"train_file": "train.jsonl", "validation_file": "val.jsonl"},
    )


def make_lora() -> LoRA:
    return LoRA(
        target_modules=cfg["lora"]["target_modules"],
        dim=cfg["lora"]["dim"],
        alpha=cfg["lora"]["alpha"],
        dropout=cfg["lora"]["dropout"],
    )


def main():
    ckpt_dir = Path(cfg["checkpoint"]["dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    nemo_dir = Path(cfg["data"]["nemo_dir"])
    train_lines = sum(1 for _ in open(nemo_dir / "train.jsonl"))
    steps_per_epoch = train_lines // cfg["data"]["global_batch_size"]
    total_steps = steps_per_epoch * cfg["training"]["max_epochs"]
    warmup_steps = int(total_steps * cfg["training"]["warmup_ratio"])

    print(f"Model : {cfg['model']['name']}")
    print(f"Steps : {total_steps} ({steps_per_epoch}/epoch × {cfg['training']['max_epochs']} epochs)")

    # WSL2 Docker: TE fails in full NeMo Lightning stack; local spec + RMSNorm wrapper as fix.
    _phi3_cfg = llm.Phi3ConfigMini()
    _phi3_cfg.transformer_layer_spec = _get_phi3_local_spec()
    model = llm.Phi3Model(_phi3_cfg)

    # Import HF weights to NeMo format (cached after first run)
    hf_import_path = ckpt_dir / "hf_import"
    if not (hf_import_path / "weights").exists():
        print("Importing HuggingFace weights to NeMo format...")
        llm.import_ckpt(
            model=model,
            source=f"hf://{cfg['model']['name']}",
            output_path=str(hf_import_path),
            overwrite=False,
        )
    nemo_ckpt_path = hf_import_path
    print(f"NeMo base checkpoint: {nemo_ckpt_path}")

    data  = make_data_module()
    lora  = make_lora()

    trainer = nl.Trainer(
        accelerator="gpu",
        devices=1,
        num_nodes=1,
        max_epochs=cfg["training"]["max_epochs"],
        gradient_clip_val=cfg["training"]["grad_clip"],
        strategy=nl.MegatronStrategy(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            ckpt_load_optimizer=False,
            gradient_as_bucket_view=True,
        ),
        plugins=nl.MegatronMixedPrecision(precision=cfg["model"]["precision"]),
        callbacks=[
            nl.ModelCheckpoint(
                monitor="val_loss",
                mode="min",
                save_top_k=1,
                dirpath=str(ckpt_dir),
                filename="best",
            )
        ],
    )

    optim = MegatronOptimizerModule(
        config=OptimizerConfig(
            optimizer="adam",
            lr=cfg["training"]["lr"],
            weight_decay=cfg["training"]["weight_decay"],
            adam_beta2=0.95,
            bf16=True,
            clip_grad=cfg["training"]["grad_clip"],
            use_distributed_optimizer=True,
        ),
        lr_scheduler=CosineAnnealingScheduler(
            warmup_steps=warmup_steps,
            constant_steps=0,
            min_lr=cfg["training"]["lr"] * 0.1,
        ),
    )

    nemo_logger = nl.NeMoLogger(
        log_dir=str(ckpt_dir / "logs"),
        name="chest-xray-phi3-lora",
        wandb=None,
    )

    llm.finetune(
        model=model,
        data=data,
        trainer=trainer,
        peft=lora,
        optim=optim,
        log=nemo_logger,
        resume=nl.AutoResume(
            restore_config=nl.RestoreConfig(path=f"nemo://{str(nemo_ckpt_path)}"),
        ),
    )
    print(f"Checkpoint saved → {ckpt_dir}")


if __name__ == "__main__":
    main()
