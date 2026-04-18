# experiments/

存放所有實驗紀錄，確保訓練結果可追溯、可重現。

## 結構建議
```
experiments/
└── {專案名}/
    └── {YYYY-MM-DD}_{實驗描述}/
        ├── config.yaml       # 訓練超參數
        ├── metrics.csv       # 各 epoch 指標
        ├── notes.md          # 實驗觀察與結論
        └── (MLflow run ID)   # 若使用 MLflow
```

## 使用規範
- 每次實驗開始前先建立對應資料夾並填寫 `config.yaml`
- 實驗結束後在 `notes.md` 記錄：結果摘要、異常觀察、後續方向
- 若使用 MLflow，伺服器預設位置：`http://localhost:5000`

## 重要指標記錄
臨床相關模型需額外記錄：
- Dice Score（分割任務）
- 敏感度 / 特異度（偵測任務）
- 推論時間（臨床適用性評估）
