# Steam HW3 遊戲推薦實驗

目前實驗使用 `eda_new/` 的新版切分。主結果是 warm 測試題，由 ItemKNN 和 HistGradientBoosting 重排器比較。補標籤的實驗用同一批 warm、cold 考題，比較 Kaggle 原始標籤和 SteamSpy 補標籤。

## 重跑指令

將組內共用的 `eda_new` 放在解壓後的專案目錄內，再從該目錄執行。ZIP 附上完整結果與程式，共用資料請沿用 EDA 組的提供版本。資料需含 `eda_new/splits/` 的 `train.csv`、`valid.csv`、四份考題，以及 `eda_new/processed/` 的遊戲與標籤表。

```sh
python -m pip install -r steam_itemknn/requirements.txt

output=outputs/steam_hw3_eda_new
OMP_NUM_THREADS=4 python steam_itemknn/train_reranker.py \
  --eda-dir eda_new --output-dir "$output/temporal" --device cpu

for phase in valid test; do
  python steam_itemknn/compare_tag_sources.py \
    --eda-dir eda_new --temporal-dir "$output/temporal" \
    --output-dir "$output/tags" --phase "$phase"
done
```

若有可用的 CUDA，主方法可改用 `--device cuda`。CPU 跑法會把 ItemKNN 相似度矩陣放在暫存檔，建議預留約 10 GB 空間。

## Warm 主方法

先用 `train.csv` 裡 2021 年 7 月以前的玩過並推薦遊戲，以及累積與近期評論統計，對 2021 年下半年另外抽出的 10,000 道訓練題建特徵。原本的 10,000 道 validation 題用 NDCG@10 選參數。定案後，再從 `train.csv + valid.csv` 產生另一批 10,000 道訓練題，一起重訓。正式 test 的歷史統計截止於 2022-07-01，測試答案只用於評估。

固定參數的消融保留 ItemKNN 與累積評論特徵，樹的迭代次數和葉節點上限與主方法相同。結果寫入 `temporal/metrics.csv`，設定、逐題名次和計時也在同一個目錄。

## 標籤來源對照

兩版共用遊戲清單、切分、候選、ItemKNN 分數與排序規則。名次先由 ItemKNN 決定，再以玩家歷史好評遊戲的標籤向量與候選標籤向量的 cosine 相似度重排有標籤的候選。缺標籤候選保留原本名次。每個切片用兩版的平均 validation NDCG@10 選一個共用權重，test 讀取已鎖定的權重。

SteamSpy 是額外資料來源。這次資料中 SteamSpy 標籤採自 2026 年，可能反映 2022 年測試期之後的玩家看法。Cold test 的候選都沒有歷史評論，ItemKNN 同分時沿用考題已打亂的候選順序。

## 交付檔案

- `results_val.xlsx` 和 `results_test.xlsx` 分別列出正式驗證與測試結果，含 warm 主實驗和兩版標籤的 warm／cold 對照。
- `summary.json` 收錄完整精度指標、配對信賴區間、鎖定設定和資料檢查。
- `results/` 包含驗證調參表、逐題名次、兩批產生的訓練題、分群、案例、基準結果、計時和跑分紀錄。ItemKNN 的中間快取會在重跑時產生。
- `steam_itemknn/` 包含兩組實驗的重跑程式與依賴。

驗證與測試各有 10,000 道 warm 題、5,000 道 cold 題。每題排序 100 個固定候選。新版考題的 SHA-256 記在 `results/eda_audit.json`。所有數值來自新版 `eda_new`，這批在本機 CPU 完成。EDA 組用全期間評論排除玩家曾評過的遊戲來做候選抽樣，這條出題規則由比較中的所有方法共用。

## Cold 上架日期與標籤

沿用同一批 cold 題及 SteamSpy 補標籤的 cosine 相似度，先比較只看標籤與只按 `date_release` 由新到舊。混合方法把距上架日的天數轉成 `-log1p(max(days, 0))` 再加上標籤分數。遇到正式上架日晚於考題日期的遊戲，混合方法一律當成上架 0 天。缺標籤的候選保留只用同一個新鮮度分數的名次。只用 cold validation 的 NDCG@10 選標籤權重，測試讀取鎖定設定。

```sh
output=outputs/steam_hw3_eda_new
for phase in valid test; do
  python steam_itemknn/compare_cold_recency.py \
    --eda-dir eda_new --output-dir "$output/cold_recency" --phase "$phase"
done
```

結果與配對信賴區間見 `results/cold_recency/RESULTS.md`，同目錄附上驗證選權重的紀錄、完整數值及逐題名次。
