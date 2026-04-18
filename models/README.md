# models/

存放所有訓練產出的模型檔案。

## 子資料夾說明

### checkpoints/
訓練過程中儲存的中間權重檔（`.pth`、`.ckpt`）。
- 命名規則：`{專案名}_{epoch}_{val_loss}.pth`（例：`ct-seg_ep050_loss0.123.pth`）
- 定期清理，只保留 best N 個 checkpoint

### exported/
匯出為推論格式的最終模型。
- ONNX 格式：`{專案名}_v{版本}.onnx`
- TensorRT Engine：`{專案名}_v{版本}_fp16.engine`
- 每個模型需附上 `model_card.md`（說明精度、訓練資料版本、適用場景）

## 使用規範
- 大型模型檔案（> 100 MB）不納入 Git 版控，使用 DVC 或手動管理
- 部署至臨床環境前，須通過 `experiments/` 中的驗證紀錄
