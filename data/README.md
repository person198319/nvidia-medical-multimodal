# data/

存放練習與開發用資料集。

## 重要聲明
**所有資料必須完成去識別化（de-identification）後才可存放於此。**
請遵循醫院個資政策與個人資料保護法相關規定。

## 子資料夾說明

### raw/
原始 DICOM 檔案，未經任何處理。
- 保持原始檔案結構，不修改原始檔
- 命名建議：`{案例ID}/{series}/`

### processed/
前處理後的 NIfTI 格式（`.nii.gz`），可直接送入訓練流程。
- 已完成：重取樣、視窗化、方向正規化
- 對應的前處理腳本位於 `../scripts/utils/`

### splits/
train / val / test 資料集分割清單（`.json` 或 `.csv`）。
- 確保分割固定（設定 random seed），保證實驗可重現
- 命名：`{專案名}_split_v{版本}.json`

## 使用規範
- 此目錄不納入 Git 版控（已加入 `.gitignore`）
- 資料版本用手動 `data_manifest.csv` 紀錄（欄位：檔名、來源、去識別化日期、處理人員）
