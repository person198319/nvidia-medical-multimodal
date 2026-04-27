# Demo: Chest X-ray Image-to-Report Pipeline

Sample output demonstrating the end-to-end pipeline on the
[OpenI Chest X-ray Dataset](https://openi.nlm.nih.gov/) (public domain, Indiana University).

---

## Example 1 — Cardiomegaly with Effusion

**Input image** (`sample_cxr1000.png`):

![Chest X-ray](sample_cxr1000.png)

**Step 1 — MONAI ViT-Small output** (risk probabilities + attention regions):

```
[FINDINGS]
High risk (>=0.50): Cardiomegaly (0.51), Effusion (0.60), Nodule (0.63),
                    Edema (0.67), Emphysema (0.71), Pleural Thickening (0.64)
Moderate risk (0.20–0.49): Atelectasis (0.49), Infiltration (0.32), Pneumonia (0.39)
Low/Absent (<0.20): Mass (0.00), Pneumothorax (0.19), Consolidation (0.13),
                    Fibrosis (0.10), Hernia (0.00)

[KEY REGIONS]
left upper zone (high)
left middle zone (high)
cardiac region (high)
```

**Step 2 — Phi-3-mini LoRA generated report:**

> The heart is again mildly enlarged. Mediastinal contours are stable. Patient
> is somewhat rotated. The lungs are hypoinflated with elevated left
> hemidiaphragm. Opacities compatible with atelectasis. No large effusion is
> seen. There is no focal consolidation. Pulmonary vascularity is mildly
> accentuated.
>
> **Impression:**
> 1. Mild stable cardiomegaly and central vascular congestion.
> 2. Low lung volumes with elevated left hemidiaphragm and basilar subsegmental
>    atelectasis.
> 3. Extensive bilateral shoulder degenerative changes with subluxation/dislocation
>    left shoulder, possibly chronic. Suggest clinical correlation.

---

## Example 2 — Pneumothorax

**Step 1 — MONAI ViT-Small output:**

```
[FINDINGS]
High risk (>=0.50): Emphysema (0.74), Pleural Thickening (0.61), Pneumonia (0.52)
Moderate risk (0.20–0.49): Effusion (0.30), Nodule (0.47), Cardiomegaly (0.25),
                            Atelectasis (0.24), Edema (0.23), Infiltration (0.22)
Low/Absent (<0.20): Mass (0.01), Pneumothorax (0.05), Consolidation (0.05),
                    Fibrosis (0.04), Hernia (0.00)

[KEY REGIONS]
left middle zone (high)
left upper zone (high)
left lower zone (high)
```

**Step 2 — Phi-3-mini LoRA generated report:**

> Recurrent right pneumothorax, complete collapse of the right lung, near
> 100%. Right-to-left mediastinal shift is present, suggesting tension
> physiology.

---

## Pipeline Flow

```
Chest X-ray (224×224 PNG)
        │
        ▼
  MONAI ViT-Small                 ← TensorRT FP16: 2.73 ms (9.34× speedup)
  (save_attn=True)
        │
        ├── risk probabilities (14 labels)
        └── attention heatmap (14×14 → anatomical regions)
        │
        ▼
  Structured Prompt
  [FINDINGS] + [KEY REGIONS]
        │
        ▼
  Phi-3-mini LoRA                 ← TRT-LLM bf16: 1,349 ms (3.80× speedup)
  (fine-tuned on OpenI reports)
        │
        ▼
  Radiology Report (free text)
```

**End-to-end latency (RTX 3060, batch=1):**
- Baseline (PyTorch + HF): 5,150 ms
- Optimized (TRT INT8 + TRT-LLM): **1,362 ms — 3.78× faster**
