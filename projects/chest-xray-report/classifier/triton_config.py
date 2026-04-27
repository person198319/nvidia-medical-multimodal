# 用途：為 DenseNet-121 TRT engine 生成 Triton Inference Server model repository
# 執行：python triton_config.py --precision fp16
#        python triton_config.py --precision int8
#
# 生成結構：
#   E:/claude/nvidia-medical-stack/triton_models/chest-xray-classifier/
#   ├── config.pbtxt
#   ├── labels.txt
#   └── 1/
#       └── model.plan

import argparse
import shutil
from pathlib import Path

LABELS_14 = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration",
    "Mass", "Nodule", "Pneumonia", "Pneumothorax",
    "Consolidation", "Edema", "Emphysema", "Fibrosis",
    "Pleural Thickening", "Hernia",
]

ENGINE_DIR  = Path("E:/claude/nvidia-medical-stack/models/exported/chest-xray-classifier")
TRITON_ROOT = Path("E:/claude/nvidia-medical-stack/triton_models")
MODEL_NAME  = "chest-xray-classifier"


def generate_config(precision: str, max_batch: int = 32) -> str:
    """
    生成 Triton config.pbtxt。

    input:  INPUT__0  [3, 224, 224]  TYPE_FP32
    output: OUTPUT__0 [14]           TYPE_FP32
    """
    dtype_map = {"fp16": "TYPE_FP16", "int8": "TYPE_INT8"}
    # TRT engine 輸入輸出永遠是 FP32（TRT 內部做轉換）
    return f"""\
name: "{MODEL_NAME}"
backend: "tensorrt"
max_batch_size: {max_batch}

input [
  {{
    name: "input"
    data_type: TYPE_FP32
    dims: [ 3, 224, 224 ]
  }}
]

output [
  {{
    name: "logits"
    data_type: TYPE_FP32
    dims: [ 14 ]
    label_filename: "labels.txt"
  }}
]

dynamic_batching {{
  preferred_batch_size: [ 1, 8, 16 ]
  max_queue_delay_microseconds: 5000
}}

instance_group [
  {{
    kind: KIND_GPU
    count: 1
    gpus: [ 0 ]
  }}
]

model_warmup [
  {{
    name: "warmup"
    batch_size: 1
    inputs {{
      key: "input"
      value {{
        data_type: TYPE_FP32
        dims: [ 3, 224, 224 ]
        zero_data: true
      }}
    }}
  }}
]
"""


def setup_model_repo(precision: str) -> None:
    engine_path = ENGINE_DIR / f"densenet121_{precision}.engine"
    if not engine_path.exists():
        print(f"[ERROR] Engine not found: {engine_path}")
        print(f"  Run: python export_trt.py --precision {precision}")
        return

    model_dir = TRITON_ROOT / MODEL_NAME
    version_dir = model_dir / "1"
    version_dir.mkdir(parents=True, exist_ok=True)

    # config.pbtxt
    config_path = model_dir / "config.pbtxt"
    config_path.write_text(generate_config(precision), encoding="utf-8")
    print(f"Written: {config_path}")

    # labels.txt
    labels_path = model_dir / "labels.txt"
    labels_path.write_text("\n".join(LABELS_14) + "\n", encoding="utf-8")
    print(f"Written: {labels_path}")

    # model.plan (copy engine)
    plan_path = version_dir / "model.plan"
    shutil.copy2(engine_path, plan_path)
    size_mb = plan_path.stat().st_size / 1024 ** 2
    print(f"Copied:  {plan_path} ({size_mb:.1f} MB)")

    print(f"\nTriton model repo ready: {model_dir}")
    print(f"\nStart Triton:")
    print(f"  docker run --gpus all --rm -p 8000:8000 -p 8001:8001 -p 8002:8002 \\")
    print(f"    -v {TRITON_ROOT}:/models \\")
    print(f"    nvcr.io/nvidia/tritonserver:24.12-py3 \\")
    print(f"    tritonserver --model-repository=/models")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--precision", choices=["fp16", "int8"], default="fp16")
    args = parser.parse_args()
    setup_model_repo(args.precision)


if __name__ == "__main__":
    main()
