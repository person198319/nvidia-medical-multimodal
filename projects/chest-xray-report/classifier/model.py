# 用途：DenseNet-121 多標籤分類器（ImageNet pretrained + 14 輸出頭）
# 執行（smoke test）：python model.py

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import DenseNet121_Weights


def build_model(num_classes: int = 14, pretrained: bool = True) -> nn.Module:
    """
    DenseNet-121，最後分類層換成 num_classes 輸出。

    原始 classifier：Linear(1024, 1000)
    替換為：         Linear(1024, num_classes)

    損失函數請用 BCEWithLogitsLoss（模型輸出 logits，不含 sigmoid）。

    Parameters
    ----------
    num_classes : int
    pretrained : bool

    Returns
    -------
    nn.Module
    """
    weights = DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.densenet121(weights=weights)
    in_features = model.classifier.in_features   # 1024
    model.classifier = nn.Linear(in_features, num_classes)
    return model


def count_parameters(model: nn.Module) -> dict:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    return {"trainable": trainable, "total": total,
            "trainable_pct": trainable / total * 100}


# ── Smoke Test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = build_model(num_classes=14, pretrained=True).to(device)
    params = count_parameters(model)
    print(f"Parameters: {params['total']:,}  trainable: {params['trainable_pct']:.1f}%")

    # Forward pass: batch=2, 3-channel, 224×224
    x = torch.randn(2, 3, 224, 224, device=device)
    with torch.no_grad():
        out = model(x)
    print(f"Output shape: {out.shape}  (expected [2, 14])")

    if device.type == "cuda":
        mb = torch.cuda.memory_allocated() / 1024 ** 2
        print(f"VRAM allocated: {mb:.0f} MB")

    print("Model smoke test passed.")
