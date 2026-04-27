# 用途：定義訓練、驗證、推論階段的 MONAI Transform Pipeline
# 資料集：Task03_Liver（CT，3 類別：背景/肝臟/腫瘤）

from pathlib import Path

from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    Spacingd,
    Orientationd,
    ScaleIntensityRanged,
    CropForegroundd,
    SpatialPadd,
    RandCropByPosNegLabeld,
    RandFlipd,
    RandRotate90d,
    RandScaleIntensityd,
    RandShiftIntensityd,
    ToTensord,
    Activationsd,
    AsDiscreted,
)

# ── HU 視窗設定（肝實質視窗） ─────────────────────────────
# 臨床意義：-17 ~ 201 HU 涵蓋正常肝實質（50-70 HU）與腫瘤對比，
# 過濾骨骼（>400 HU）與空氣（<-200 HU）等干擾組織
HU_MIN = -17
HU_MAX = 201


def get_train_transforms(
    roi_size: list[int] = [96, 96, 96],
    num_samples: int = 4,
    pos: float = 2,
    neg: float = 1,
) -> Compose:
    """
    建立訓練階段的 MONAI Transform Pipeline（含資料增強）。

    Pipeline 共 12 步驟，設計原則：
    - 前 6 步（確定性）：標準化影像格式、空間解析度、視窗化
    - 後 6 步（隨機性）：資料增強，提高模型泛化能力

    Parameters
    ----------
    roi_size : list[int]
        3D patch 大小，預設 [96, 96, 96]
        GTX 1080 Ti (11GB) 下 batch=2 約佔 8-9 GB VRAM
    num_samples : int
        每個 volume 隨機採樣的 patch 數量，預設 4
    pos : float
        包含正樣本（標註前景）的 patch 採樣比例，預設 1
    neg : float
        包含負樣本（僅背景）的 patch 採樣比例，預設 1

    Returns
    -------
    Compose
        訓練用 Transform Pipeline

    Example
    -------
    >>> train_tf = get_train_transforms()
    >>> data = train_tf({"image": "liver_0.nii.gz", "label": "liver_0.nii.gz"})
    >>> print(data[0]["image"].shape)  # (1, 96, 96, 96)
    """
    return Compose([
        # ── Step 1：載入 NIfTI 影像與標註 ──────────────────
        # 臨床意義：NIfTI 格式保留空間方向與 spacing 資訊，
        # 是醫療影像分析的標準中間格式
        LoadImaged(keys=["image", "label"]),

        # ── Step 2：確保 channel 維度在最前 ────────────────
        # CT 為單通道灰階影像，shape 轉換：(X,Y,Z) → (1,X,Y,Z)
        EnsureChannelFirstd(keys=["image", "label"]),

        # ── Step 3：統一方向為 RAS ──────────────────────────
        # 臨床意義：不同 CT 掃描儀可能產生不同方向的影像（LAS/RAS/PIL等），
        # 統一為 RAS（Right-Anterior-Superior）確保方向一致性，
        # 避免模型學到錯誤的解剖位置關係
        Orientationd(keys=["image", "label"], axcodes="RAS"),

        # ── Step 4：重取樣至 1.5mm isotropic ────────────────
        # 臨床意義：Task03_Liver 的 Z 軸切片厚度差異大（2~8mm），
        # 重取樣至各向同性使 3D 卷積核在各方向具有相同感受野。
        # 選用 2.0mm（而非 1.5mm）：部分 CT 體積在 1.5mm 重取樣後達 ~90M voxels，
        # affine_grid 需分配 ~1GB 連續 CPU RAM，GTX 1080 Ti 系統（24GB）無法穩定負擔。
        # 2.0mm 下同一體積縮為 (1.5/2.0)³≈42%，grid 記憶體降至 ~420MB。
        # 肝臟直徑 15-20cm，2mm 解析度（誤差 1.3%）對器官分割完全足夠。
        # mode="bilinear" 用於影像，"nearest" 保持標註的整數標籤值
        Spacingd(
            keys=["image", "label"],
            pixdim=(2.0, 2.0, 2.0),
            mode=("bilinear", "nearest"),
        ),

        # ── Step 5：HU 視窗化並正規化至 [0, 1] ─────────────
        # 臨床意義：肝臟 CT 使用 [-17, 201] HU 視窗
        # 排除骨骼（>400 HU）、鈣化斑塊與空氣（<-200 HU）干擾，
        # 增強肝實質（50-70 HU）與腫瘤（20-45 HU）的對比
        # b_min=0, b_max=1 將值域映射至神經網路友善的範圍
        ScaleIntensityRanged(
            keys=["image"],
            a_min=HU_MIN,
            a_max=HU_MAX,
            b_min=0.0,
            b_max=1.0,
            clip=True,  # 超出範圍的 HU 值截斷，避免極端值影響訓練
        ),

        # ── Step 6：裁切前景，去除大量空白背景 ─────────────
        # 臨床意義：CT 影像邊緣有大量空氣（HU ≈ -1000），
        # 裁切前景可大幅縮小有效體積，減少記憶體用量，
        # 並讓 patch 採樣更集中在有意義的解剖區域
        CropForegroundd(keys=["image", "label"], source_key="image"),

        # ── Step 6.5：補零至最小 roi_size ───────────────────
        # 臨床意義：部分切片較少的 CT（Z 軸薄），經 1.5mm 重取樣後
        # 可能出現 Z < 96 的情況，直接 RandCropByPosNegLabeld 會報錯。
        # SpatialPadd 以 0 補邊（空氣正規化後為 0），不影響肝臟學習。
        SpatialPadd(keys=["image", "label"], spatial_size=roi_size),

        # ── Step 7：隨機採樣 3D patch ────────────────────────
        # 臨床意義：3D CT 體積過大（512×512×Z），無法整個送入 GPU，
        # 以滑動窗口隨機採樣 [96,96,96] 的 3D patch 進行訓練
        # pos=1, neg=1 確保正負樣本各半，保證腫瘤小目標有足夠出現頻率
        RandCropByPosNegLabeld(
            keys=["image", "label"],
            label_key="label",
            spatial_size=roi_size,
            pos=pos,
            neg=neg,
            num_samples=num_samples,
            image_key="image",
            image_threshold=0,
        ),

        # ── Step 8：隨機三軸翻轉 ─────────────────────────────
        # 臨床意義：肝臟在 axial / coronal 方向有左右對稱性，
        # 翻轉增強可有效提升訓練資料多樣性
        RandFlipd(keys=["image", "label"], spatial_axis=0, prob=0.5),
        RandFlipd(keys=["image", "label"], spatial_axis=1, prob=0.5),
        RandFlipd(keys=["image", "label"], spatial_axis=2, prob=0.5),

        # ── Step 9：隨機旋轉 90 度 ───────────────────────────
        # 進一步提升空間不變性，模擬不同掃描方向
        RandRotate90d(keys=["image", "label"], prob=0.5, max_k=3),

        # ── Step 10：隨機縮放強度 ────────────────────────────
        # 模擬不同 CT 掃描儀的影像亮度差異（contrast variation）
        RandScaleIntensityd(keys=["image"], factors=0.1, prob=0.1),

        # ── Step 11：隨機位移強度 ────────────────────────────
        # 模擬 CT 值的系統性偏移（不同掃描協議間的 HU 偏移）
        RandShiftIntensityd(keys=["image"], offsets=0.1, prob=0.1),

        # ── Step 12：轉換為 PyTorch Tensor ──────────────────
        ToTensord(keys=["image", "label"]),
    ])


def get_val_transforms() -> Compose:
    """
    建立驗證/測試階段的 MONAI Transform Pipeline（無隨機增強）。

    前 6 步與訓練集相同（標準化）；不包含隨機採樣與增強，
    確保驗證結果的可重現性與評估公正性。

    Parameters
    ----------
    無

    Returns
    -------
    Compose
        驗證用 Transform Pipeline（Steps 1-6 + ToTensord）

    Example
    -------
    >>> val_tf = get_val_transforms()
    >>> data = val_tf({"image": "liver_0.nii.gz", "label": "liver_0.nii.gz"})
    >>> print(data["image"].shape)  # (1, X, Y, Z)，全體積不裁切
    """
    return Compose([
        # Steps 1-6：與訓練集相同的確定性前處理
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        Spacingd(
            keys=["image", "label"],
            pixdim=(2.0, 2.0, 2.0),
            mode=("bilinear", "nearest"),
        ),
        ScaleIntensityRanged(
            keys=["image"],
            a_min=HU_MIN,
            a_max=HU_MAX,
            b_min=0.0,
            b_max=1.0,
            clip=True,
        ),
        CropForegroundd(keys=["image", "label"], source_key="image"),

        # 驗證時保留全體積（不裁 patch），搭配 sliding window 推論
        ToTensord(keys=["image", "label"]),
    ])


def get_post_transforms(num_classes: int = 3) -> Compose:
    """
    建立推論後處理 Pipeline（模型輸出 → 評估用格式）。

    Pipeline：softmax 機率圖 → argmax 類別標籤 → one-hot 編碼

    Parameters
    ----------
    num_classes : int
        分割類別數，Task03_Liver = 3（背景/肝臟/腫瘤）

    Returns
    -------
    Compose
        後處理 Pipeline

    Example
    -------
    >>> post_tf = get_post_transforms()
    >>> result = post_tf({"pred": model_output})  # model_output shape: (B,3,D,H,W)
    """
    return Compose([
        # softmax：將 logits 轉換為各類別機率
        Activationsd(keys="pred", softmax=True),
        # argmax + one-hot：取機率最高的類別，轉為 one-hot 供 DiceMetric 計算
        AsDiscreted(keys=["pred", "label"],
                    argmax=[True, False],
                    to_onehot=[num_classes, num_classes]),
    ])


# ══════════════════════════════════════════════════════════
# Smoke Test：載入一筆資料跑 val_transforms，確認 pipeline 正常
# ══════════════════════════════════════════════════════════
if __name__ == "__main__":
    import sys

    DATASET_DIR = Path("D:/claude/nvidia-medical-stack/data/raw/Task03_Liver")

    print("=" * 55)
    print("  Transforms Pipeline Smoke Test")
    print("=" * 55)

    # 找第一筆有效資料（排除 macOS resource fork）
    images = sorted(
        p for p in (DATASET_DIR / "imagesTr").glob("*.nii.gz")
        if not p.name.startswith("._")
    )
    labels = sorted(
        p for p in (DATASET_DIR / "labelsTr").glob("*.nii.gz")
        if not p.name.startswith("._")
    )

    if not images:
        print("[Error] No data found. Please verify DATASET_DIR is correct.")
        sys.exit(1)

    test_case = {"image": str(images[0]), "label": str(labels[0])}
    print(f"\n[Input] {images[0].name}")

    # ── val_transforms smoke test ───────────────────
    print("\n--- val_transforms ---")
    val_tf = get_val_transforms()
    val_out = val_tf(test_case)

    img_shape = val_out["image"].shape
    lbl_shape = val_out["label"].shape
    print(f"  image shape : {tuple(img_shape)}  (C, X, Y, Z)")
    print(f"  label shape : {tuple(lbl_shape)}")
    print(f"  image dtype : {val_out['image'].dtype}")
    print(f"  image range : [{val_out['image'].min():.3f}, {val_out['image'].max():.3f}]  (expected 0~1)")
    print(f"  label unique: {val_out['label'].unique().tolist()}  (expected 0,1,2)")

    # ── train_transforms smoke test ─────────────────
    print("\n--- train_transforms (num_samples=4) ---")
    train_tf = get_train_transforms(roi_size=[96, 96, 96], num_samples=4)
    train_out = train_tf(test_case)  # 回傳 list of 4 dicts

    print(f"  patch count : {len(train_out)}")
    for i, patch in enumerate(train_out):
        print(f"  patch[{i}] image: {tuple(patch['image'].shape)}  label: {tuple(patch['label'].shape)}")

    print("\n[Result] Smoke test passed")
    print("=" * 55)
