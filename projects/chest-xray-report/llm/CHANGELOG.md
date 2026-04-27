# LLM Fine-tuning Changelog

## v2 — NeMo 2.x + Phi-3-mini (current)

| 項目 | v1 | v2 |
|------|----|----|
| 模型 | microsoft/Phi-3.5-mini-instruct | microsoft/Phi-3-mini-4k-instruct |
| LoRA 框架 | HuggingFace PEFT | NeMo 2.x (nemo.collections.llm) |
| 量化工具 | autoawq | NVIDIA modelopt |
| TRT-LLM export | 手動 convert_checkpoint.py | NeMo 原生 export |
| vLLM serving | AWQ HF format | modelopt AWQ format |
| 訓練後端 | PyTorch + Trainer | Megatron-LM (MegatronStrategy) |
| 資料格式 | 自訂 Dataset class | NeMo FineTuningDataModule JSONL |
| 資料前處理 | 自訂 XML parser | NeMo Curator pipeline |

### 變更原因
Phi-3.5-mini 不在 NeMo 官方支援清單；改用 Phi-3-mini-4k-instruct（NeMo Phi3ConfigMini）
走完整 NVIDIA 工具鏈：NeMo Curator → NeMo LoRA → modelopt → TRT-LLM。

---

## v1 — HuggingFace PEFT + Phi-3.5-mini

- 路徑：`v1_hf_peft/`
- 模型：microsoft/Phi-3.5-mini-instruct
- LoRA：r=16, alpha=32, target=[o_proj, qkv_proj, gate_up_proj, down_proj]
- 訓練：3 epochs, batch=2, grad_accum=4, lr=2e-4, cosine scheduler
- checkpoint：models/checkpoints/chest-xray-llm/
- merged：models/checkpoints/chest-xray-llm/merged/
