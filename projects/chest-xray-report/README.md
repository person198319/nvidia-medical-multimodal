# Chest X-ray Report Generation Pipeline

End-to-end pipeline: OpenI chest X-ray → DenseNet-121 multi-label classification → Phi-3.5-mini LoRA report generation.

## Architecture

```
Chest X-ray (DICOM/PNG)
    │
    ▼
MONAI Transforms (resize 224×224, normalize)
    │
    ▼
DenseNet-121 (14-label multi-label classifier)
    ├── TRT INT8 engine (inference <5ms)
    │
    ├── Immediate output: 14 clinical labels + confidence  ──→ Triage (<5ms)
    │
    └── Async / Batch
            │
            ▼
        Phi-3.5-mini-instruct + LoRA (fine-tuned on OpenI reports)
            ├── TRT-LLM INT4 AWQ (offline batch ~5s/report)
            └── vLLM + AWQ (online API ~0.6s effective)
                    │
                    ▼
            Structured Radiology Report
```

## Dataset

- **OpenI (Indiana University)**: 3,955 chest X-ray reports + MeSH labels
- **14 CheXNet labels**: Cardiomegaly, Effusion, Infiltration, Mass, Nodule,
  Atelectasis, Consolidation, Pleural Thickening, Fibrosis, Edema,
  Emphysema, Pneumothorax, Hernia, No Finding

## NVIDIA Tools Coverage

| Tool | Usage |
|------|-------|
| MONAI | Image preprocessing & augmentation |
| TensorRT INT8 | DenseNet-121 inference engine |
| Triton Inference Server | Model serving with perf_analyzer |
| HuggingFace / peft | Phi-3.5-mini LoRA fine-tuning |
| TRT-LLM INT4 AWQ | LLM batch inference |
| vLLM + PagedAttention | LLM online API serving |

## Structure

```
chest-xray-report/
├── data/           Phase 1: OpenI parsing, label extraction, splits
├── classifier/     Phase 2-3: DenseNet-121 + TRT export + Triton config
├── llm/            Phase 4-5: LoRA training on real OpenI reports
├── serving/        Phase 6: TRT-LLM + vLLM serving scripts
├── pipeline/       Phase 7: immediate_output.py, async_report.py, demo.py
└── docs/           Architecture notes, latency benchmarks
```

## Hardware

- GPU: NVIDIA RTX 3060 12GB
- VRAM budget: DenseNet-121 TRT <200MB + Phi-3.5-mini INT4 ~4GB
