# Steam HW3｜Cold Logistic Regression

## 資料與方法

- 評估使用 New EDA 的 `valid_cold_questions.csv` 與 `test_cold_questions.csv`，每份 5,000 題、每題 100 款候選。程式核對官方 SHA-256，並驗證所有候選在各期截止日前都沒有歷史評論。
- 評論來自原始 `dataset/recommendations.csv`，對齊 New EDA 的 `train.csv` 和 `valid.csv`。驗證特徵使用 2022-01-01 前的評論，測試特徵使用 2022-07-01 前的評論。遊戲資料來自原始 `games.csv`、`games_metadata.json` 和 New EDA 補充標籤。
- 發售年齡為 `log1p(max(答題日期 − 正式發售日, 0))`。原始遊戲表及 Cold 考題都沒有缺發售日，缺值指示欄全為 0。程式保留同題已知年齡中位數的備援處理。
- 完整模型輸入 58 欄，其中 25 欄在驗證資料中有變化。Cold 候選沒有評論，因此熱門度、協同相似度及推薦轉移等欄位沒有排序訊號。消融版移除 `tag_similarity` 和 `genres`，包含玩家與候選的類型相符度，共有 4 欄在驗證資料中有變化。Newest 由發售年齡最小排到最大，同分時以固定亂數排序。
- 以 3,000 題擬合、1,000 題評分選擇共用 L2 係數 0.001。五折驗證每折用 4,000 題訓練、1,000 題評分，再以全部 5,000 道驗證題重訓，鎖定後評估正式測試題。

## 正式測試結果

| 方法 | HR@10 | NDCG@10 | MRR |
|---|---:|---:|---:|
| Newest | 0.7958 | 0.5120 | 0.4343 |
| Logistic Regression 移除標籤與類型 | 0.7960 | 0.5141 | 0.4370 |
| **完整 Logistic Regression** | **0.8924** | **0.6711** | **0.6074** |

完整模型相較 Newest 的 NDCG@10 提升 **0.1591**，同題配對 bootstrap 的 95% CI 為 **[0.1502, 0.1685]**，新命中 606 題、失去 123 題。相較移除標籤與類型的版本，完整模型提升 **0.1570**，95% CI 為 **[0.1479, 0.1664]**。在這份考題上，移除兩組內容訊號後，分數接近 Newest。

## 發售日期與資料限制

New EDA 的候選資格採正式發售日與最早評論日取較早者。Cold 測試中，314 筆正解與 2,588 筆陪考的正式發售日仍晚於答題日，依年齡公式截為 0。另以同一批題目直接按原始發售日降冪排序，HR@10 為 0.7958、NDCG@10 為 0.5058、MRR 為 0.4259，記錄於 `audit.json`。

本實驗把已知答題日期當成推薦查詢時間。標籤含 2026 年補抓的 SteamSpy 資料，可能反映原評估期之後的資訊。分數適用於這份固定的回溯考題。

## 重跑

從 `HW3/` 執行。程式會讀取 `dataset/` 和 `New EDA/seanlin/`。

```powershell
python -m pip install -r model/logistic_cold/requirements.txt
python model/logistic_cold/run.py --cold
```

`results_cold/` 包含各期指標、逐題名次、配對比較、鎖定模型設定與資料稽核。
