# [警告] 本腳本處理醫療影像資料，執行前請確認資料已完成去識別化。
# WARNING: This script processes medical imaging data.
#          Ensure all data has been de-identified before use.
#
# 用途：MONAI ViT 多標籤分類器，支援 attention heatmap 輸出
# 架構：ViT-Small（hidden=384, layers=12, heads=6）
#       save_attn=True → 最後一層 attention 可提取為 14x14 heatmap

import torch
import torch.nn as nn
from monai.networks.nets import ViT


class ViTClassifier(nn.Module):
    """
    MONAI ViT 多標籤分類器。

    訓練時呼叫 forward()，只回傳 logits（省記憶體）。
    推論/匯出時呼叫 forward_with_attn()，同時回傳 logits + heatmap。

    Parameters
    ----------
    cfg : dict
        config.yaml 中的完整 config（取用 model 區塊）

    Examples
    --------
    >>> model = ViTClassifier(cfg)
    >>> logits = model(x)                        # 訓練用
    >>> logits, heatmap = model.forward_with_attn(x)  # 推論用
    """

    def __init__(self, cfg: dict):
        super().__init__()
        m = cfg["model"]
        self.num_patches_side = m["img_size"] // m["patch_size"]  # 224//16 = 14

        self.vit = ViT(
            in_channels=m["in_channels"],
            img_size=(m["img_size"], m["img_size"]),
            patch_size=m["patch_size"],
            hidden_size=m["hidden_size"],
            mlp_dim=m["mlp_dim"],
            num_layers=m["num_layers"],
            num_heads=m["num_heads"],
            pos_embed_type="learnable",
            classification=True,
            num_classes=m["num_classes"],
            dropout_rate=m["dropout_rate"],
            spatial_dims=2,
            post_activation="None",  # 直接輸出 logits，供 BCEWithLogitsLoss 使用
            save_attn=True,          # 訓練後可取最後一層 attention weights
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        訓練用 forward：只回傳 logits。

        Parameters
        ----------
        x : Tensor (B, 1, H, W)

        Returns
        -------
        logits : Tensor (B, num_classes)
        """
        logits, _ = self.vit(x)
        return logits

    def forward_with_attn(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        推論用 forward：同時回傳 logits 和 attention heatmap。

        使用最後一個 transformer block 的 [CLS]→patch attention，
        對所有 heads 取平均後 reshape 為 (H, W) 空間圖。

        Parameters
        ----------
        x : Tensor (B, 1, H, W)

        Returns
        -------
        logits : Tensor (B, num_classes)
        heatmap : Tensor (B, num_patches_side, num_patches_side)
            例如 224x224 輸入 → (B, 14, 14)
        """
        logits, _ = self.vit(x)

        # att_mat shape: (B, num_heads, num_patches+1, num_patches+1)
        # +1 是因為 [CLS] token
        attn = self.vit.blocks[-1].attn.att_mat

        # 取 [CLS] token 對每個 patch 的注意力 → (B, num_heads, num_patches)
        attn_cls = attn[:, :, 0, 1:]

        # 對 heads 取平均 → (B, num_patches)
        attn_map = attn_cls.mean(dim=1)

        # reshape 回空間維度 → (B, 14, 14)
        heatmap = attn_map.reshape(x.shape[0], self.num_patches_side, self.num_patches_side)

        return logits, heatmap


def build_model(cfg: dict) -> ViTClassifier:
    """
    從 config 建立 ViTClassifier。

    Parameters
    ----------
    cfg : dict
        config.yaml 完整內容

    Returns
    -------
    ViTClassifier

    Examples
    --------
    >>> model = build_model(cfg)
    >>> print(sum(p.numel() for p in model.parameters()) / 1e6, "M params")
    """
    return ViTClassifier(cfg)


if __name__ == "__main__":
    import yaml
    from pathlib import Path

    cfg_path = Path(__file__).parent / "config.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    model = build_model(cfg)
    total = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"ViT params: {total:.1f}M")

    # forward smoke test
    x = torch.randn(2, 1, 224, 224)
    logits = model(x)
    print(f"forward()           logits: {logits.shape}")

    model.eval()
    with torch.no_grad():
        logits, heatmap = model.forward_with_attn(x)
    print(f"forward_with_attn() logits: {logits.shape}  heatmap: {heatmap.shape}")
