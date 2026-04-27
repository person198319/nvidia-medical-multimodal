# CT Segmentation — Liver & Tumor (Task03_Liver)

3D CT liver and tumor segmentation using MONAI SegResNet on Medical Segmentation Decathlon Task03_Liver.  
Full pipeline: Training → ONNX Export → Triton Inference Server.

---

## Results

### Training (SegResNet, 50 epochs)

| Run | Config Change | mean Dice | Liver Dice | Tumor Dice |
|-----|---------------|-----------|------------|------------|
| Run 1 | Baseline | 0.6771 | ~0.85 | ~0.07 |
| Run 2 | class_weights[2]=5.0, lambda_ce=3.0, pos_ratio=3 | 0.6690 | **0.9116** | **0.4265** |

> Run 2 sacrifices a small amount of mean Dice for a 6x improvement on tumor Dice (0.07 → 0.43).

### Inference Speed

| Method | Latency | Notes |
|--------|---------|-------|
| ORT CPU (baseline) | 1319 ms/patch | No GPU required |
| Triton gRPC (ORT + CUDA EP) | 267 ms/patch | Production serving |
| PyTorch CUDA eager | 45.5 ms/patch | Local inference |
| TensorRT | N/A on Pascal | Requires RTX 20xx+ (SM 7.0+) |

---

## Dataset

| Field | Value |
|-------|-------|
| Name | Medical Segmentation Decathlon — Task03_Liver |
| Modality | CT (Portal Venous Phase) |
| Cases | 131 training, 70 test |
| Labels | 0=background, 1=liver, 2=tumor |
| Format | NIfTI (.nii.gz) |
| Source | http://medicaldecathlon.com/ |

> All data must be de-identified before use.

---

## Model

- **Architecture**: SegResNet (MONAI built-in)
- **Input**: single-channel 3D CT patch, 96×96×96 voxels
- **Output**: 3-class logits → softmax probability maps
- **Parameters**: ~4.7M

---

## Quick Start

### 1. Download Dataset
```bash
python data_prep/download_dataset.py
```

### 2. Train (Run 2 config — best tumor results)
```bash
conda run -n monai --no-capture-output python \
  training/train.py \
  --config training/config_run2.yaml \
  >> train_run2.log 2>&1
```

### 3. Evaluate
```bash
python training/evaluate.py \
  --checkpoint ../../models/checkpoints/ct-seg-run2/best.pth \
  --config training/config_run2.yaml
```

### 4. Export ONNX
```bash
python export/export_onnx.py \
  --checkpoint ../../models/checkpoints/ct-seg-run2/best.pth \
  --benchmark
```

### 5. Deploy Triton
```bash
cd inference
docker compose up -d
python triton_client.py --benchmark
```

---

## Configs

| File | Description |
|------|-------------|
| `training/config.yaml` | Run 1 — baseline |
| `training/config_run2.yaml` | Run 2 — tumor-focused (higher class weight, CE weight, pos ratio) |

**Run 2 changes vs Run 1:**
```yaml
# config_run2.yaml differences
class_weights: [0.2, 1.0, 5.0]   # was [0.2, 1.0, 3.0]
lambda_ce: 3.0                     # was 2.0
pos_sample_ratio: 3                # was 2
```

---

## File Structure

```
ct-segmentation/
├── data_prep/
│   ├── download_dataset.py     # Download Task03_Liver
│   ├── explore_dataset.py      # Data exploration and visualization
│   ├── verify_data.py          # Integrity check
│   └── diagnose_spacingd.py    # Diagnose Spacingd transform issues
├── training/
│   ├── config.yaml             # Run 1 config
│   ├── config_run2.yaml        # Run 2 config (tumor-focused)
│   ├── dataset.py              # CacheDataset + DataLoader
│   ├── model.py                # SegResNet builder
│   ├── transforms.py           # Train/Val/Post transform pipelines
│   ├── train.py                # Training entrypoint (resume supported)
│   └── evaluate.py             # Dice + HD95 evaluation
├── export/
│   ├── export_onnx.py          # PyTorch → ONNX (opset 17)
│   ├── export_trt.py           # ONNX → TensorRT (RTX 20xx+ only)
│   └── export_compiled.py      # torch.compile benchmark (Pascal fallback)
├── inference/
│   ├── docker-compose.yml      # Triton Inference Server
│   ├── triton_client.py        # gRPC client + benchmark
│   └── README.md               # Deployment guide
└── README.md
```

---

## Known Issues

### Windows: DataLoader worker crash (num_workers > 0)
MONAI's `Spacingd` triggers CUDA context conflicts in multiprocessing workers on Windows.  
**Fix**: `num_workers: 0` in all config YAML files.

### Pascal GPU: TensorRT not supported
TRT 9+/10+ requires Volta (SM 7.0+). GTX 1080 Ti is Pascal (SM 6.1).  
`export_trt.py` is correct — runs on RTX 20xx+ without changes.  
**Pascal best**: PyTorch CUDA eager at 45.5 ms/patch.

### MLflow: 5-minute retry delay
Training delays 5 minutes if MLflow server is not running.  
**Fix**: Run `mlflow ui` first, or wait — training auto-falls back to local file store.

---

## Experiment Tracking

```bash
mlflow ui --backend-store-uri D:/claude/nvidia-medical-stack/experiments/ct-seg
# Open http://localhost:5000
```
