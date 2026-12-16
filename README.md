# 2026 NYCU Data Mining HW3 — Group 06：Steam 遊戲推薦

給一位使用者過去的 Steam 評論紀錄，從 **100 款候選遊戲**中排出順序，看他下一款會推薦的遊戲有沒有排進前 10 名。

- **warm 考題**：答案與候選在歷史期至少有 10 則評論（主要結果，valid/test 各 10,000 題）
- **cold 考題**：答案與候選在歷史期沒有任何評論，也就是新遊戲（valid/test 各 5,000 題）
- 指標：HR@10、NDCG@10、MRR；兩個方法的差距用配對 bootstrap（1,000 次）算 95% CI

- 報告：[`eda/report/G06_HW3_report.pdf`](eda/report/G06_HW3_report.pdf)（匿名版：[`G06_HW3_report_anonymous.pdf`](eda/report/G06_HW3_report_anonymous.pdf)）
- 簡報：[`eda/report/G06_HW3_presentation.pptx`](eda/report/G06_HW3_presentation.pptx)（2026-12-15 課堂報告用）
- Kaggle notebook（LightGCN 10 個 seed 重訓，含完整執行紀錄與輸出）：<https://www.kaggle.com/code/lin076/notebook5b923aa156>

## 主要結果（test，NDCG@10）

| 方法 | warm | cold |
|---|---:|---:|
| Random | ≈0.045 | ≈0.045 |
| MostPop（只用歷史期熱門度） | 0.128 | 0.045 |
| Newest（cold：上架日由新到舊） | – | 0.512 |
| A｜LightGBM 重排（LightGCN 分數＋互動特徵） | **0.475** | 0.594 |
| B｜ItemKNN＋HistGradientBoosting／cold 上架日＋標籤公式 | 0.407 | 0.666 |
| C｜Logistic Regression（**報告主方法**） | 0.393 | **0.671** |

各組完整數字與 CI：`lightGCN/MODEL_RESULTS.md`、`steam_hw3_eda_new/README.md`、`logistic_warm/logistic_warm/README.md`、`logistic_cold/logistic_cold/README.md`，總整理在 `summary/成果整理.md`。

有訓練隨機性的方法（LightGCN、HGB、LightGBM）另外用 10 個 seed（2026–2035）重訓，NDCG@10 的標準差都只有 0.001–0.002，見下面的[第 7 步](#7-多種子重訓10-個-seed)。

## 資料夾

| 資料夾 | 內容 |
|---|---|
| `eda/scripts/` | 資料清理、SteamSpy 補標籤、時間切分與出題（`10_make_splits.py`）、評估（`11_evaluate.py`／`evaluate.py`） |
| `eda/processed/steamspy_tags.json` | 補抓的 SteamSpy 標籤（2026 年抓的快照，直接用這份才能重現同一批考題） |
| `eda/splits/` | 四份考題（`{valid,test}_questions.csv`、`{valid,test}_cold_questions.csv`）、切分統計、Random／MostPop 分數。`train/valid/test.csv` 太大不放，用腳本重新產生 |
| `eda/eda/`、`eda/HANDOFF.md` | EDA 報告與圖、資料與切分規則說明 |
| `lightGCN/` | A 組：LightGCN／MF、LightGBM 重排（warm + cold） |
| `steam_hw3_eda_new/` | B 組：ItemKNN、HistGradientBoosting 重排、標籤來源對照、cold 上架日＋標籤 |
| `logistic_warm/`、`logistic_cold/` | C 組：Logistic Regression 重排 |
| `summary/` | 報告用統計、切片分析、配對 CI、案例（只讀各組已存的逐題名次，不重訓），以及標籤洩漏上界、warm 標籤消融 |
| `eda/report/` | 報告 PDF（署名版、匿名版）與簡報 PDF；LaTeX 原始檔不上傳 |

各組的 `results*/` 都附上已跑好的結果（指標、鎖定設定、逐題名次），不重跑也能檢查報告裡的數字。

## 復現步驟

以下指令都在 repo 根目錄執行（`lightGCN/` 除外）。`.sh` 腳本需要 bash（Linux、macOS，或 Windows 的 WSL／Git Bash）。

### 0. 環境

- Python 3.12
- EDA、B 組、C 組、`summary/`：

  ```bash
  python -m pip install numpy pandas scipy scikit-learn matplotlib threadpoolctl torch
  ```

- A 組另外用 `uv` 管環境（鎖定版本在 `lightGCN/uv.lock`，Linux 會裝 CUDA 版 torch）：

  ```bash
  cd lightGCN && uv sync && cd ..
  ```

### 1. 下載原始資料

Kaggle：[Game Recommendations on Steam](https://www.kaggle.com/datasets/antonkozyriev/game-recommendations-on-steam)。把四個檔案放到 `eda/archive/`：

```
eda/archive/games.csv
eda/archive/games_metadata.json
eda/archive/recommendations.csv
eda/archive/users.csv
```

### 2. 清理、補標籤、切分與出題

```bash
python eda/scripts/01_convert_recommendations.py eda/archive/recommendations.csv eda/rec_npy
python eda/scripts/02_clean_games.py eda/archive eda/rec_npy eda/processed
python eda/scripts/03_clean_recommendations.py eda/rec_npy eda/processed/recommendations_clean.csv
python eda/scripts/12_backfill_tags.py eda/processed eda/processed/steamspy_tags.json
python eda/scripts/10_make_splits.py eda/processed eda/splits
python eda/scripts/11_evaluate.py --baselines eda/splits
```

- `12_backfill_tags.py` 會把 Kaggle 原始標籤表存到 `eda/processed/kaggle_only/`（標籤來源對照實驗用），再把 `eda/processed/` 換成補完標籤的版本。
- `10_make_splits.py` 的設定都在檔案最上面的 `CFG`（期間、門檻、題數、`seed=2026`）。中斷後重跑會接續。產生的四份考題應該和 repo 裡的完全相同，SHA-256 記在 `steam_hw3_eda_new/results/eda_audit.json`。
- 不要重新抓 SteamSpy 標籤（`12a_fetch_steamspy_tags.py`）：現在抓到的標籤和當時不同，考題會變。
- EDA 圖（可略過）：`04_users_and_figures.py`、`07`–`09`，用法寫在各檔第一行。

切分規則：歷史 2014-01-01～2021-12-31，valid 2022 上半年，test 2022 下半年。valid 考題只能用 `train.csv`，test 考題用 `train.csv + valid.csv`。細節見 `eda/HANDOFF.md`。

### 3. C 組：Logistic Regression（主方法）

```bash
python logistic_warm/logistic_warm/run.py --dataset-dir eda/archive --eda-dir eda --output-dir outputs/logistic_warm
python logistic_cold/logistic_cold/run.py --cold --dataset-dir eda/archive --eda-dir eda --output-dir outputs/logistic_cold
```

程式會先核對考題的 SHA-256。不給 `--output-dir` 時會覆蓋 repo 裡的 `results_warm/`、`results_cold/`。

### 4. B 組：ItemKNN／HistGradientBoosting

```bash
OMP_NUM_THREADS=4 python steam_hw3_eda_new/steam_itemknn/train_reranker.py \
  --eda-dir eda --output-dir outputs/itemknn/temporal --device cpu      # 有 GPU 可改 --device cuda

for phase in valid test; do
  python steam_hw3_eda_new/steam_itemknn/compare_tag_sources.py \
    --eda-dir eda --temporal-dir outputs/itemknn/temporal --output-dir outputs/itemknn/tags --phase $phase
  python steam_hw3_eda_new/steam_itemknn/compare_cold_recency.py \
    --eda-dir eda --output-dir outputs/itemknn/cold_recency --phase $phase
done
```

CPU 跑法會把 ItemKNN 相似度矩陣寫到暫存檔，請預留約 10 GB 硬碟空間。

### 5. A 組：LightGCN＋LightGBM

```bash
cd lightGCN
./run_new.sh     # warm：過濾評論快取 → valid 調 lr → test 訓練 → LightGBM 重排、消融、案例
./run_cold.sh    # cold：沿用 run_new.sh 的 LightGCN embedding，加上架天數與標籤特徵
```

- 預設讀 `../eda`，結果寫到 `lightGCN/results_new/`（會覆蓋 repo 裡的版本）。
- LightGCN 訓練建議用 GPU（CUDA 或 Apple MPS），LightGBM 只用 CPU。

### 6. 報告用的統計與切片

只讀上面各組存下的逐題名次，不重訓：

```bash
python summary/report_stats.py eda          # 報告中的資料統計 → summary/report_stats.json
python summary/slices.py .                  # warm/cold 切片與配對 CI → summary/slices/
python summary/cases.py .                   # 案例 → summary/slices/cases.txt
python summary/tag_count_check.py .         # 「候選標籤數」捷徑的來源檢查
```

下面兩支會重新訓練 Logistic（C 組），需要 `eda/archive/` 的原始資料：

```bash
python summary/tag_leakage_bounds.py        # cold：拿掉 9 個口碑標籤、只用 Kaggle 原始標籤 → summary/slices/tag_leakage_bounds.json
python summary/warm_tag_ablation.py         # warm：Ours vs. 不用標籤、IDF 改用 45,970 款的檢查 → summary/slices/warm_tag_ablation.json
```

### 7. 多種子重訓（10 個 seed）

報告 Table 3 的 ± 是下面這組重訓的標準差（樣本標準差）。考題和候選固定用 seed 2026 出的那一份，只換訓練時的 seed，所以量到的是訓練隨機性；表裡的主數字仍是原本 seed 2026 那次。Logistic（C 組）和 ItemKNN 的結果不受 seed 影響，沒有重跑。

**結果（test NDCG@10，10 個 seed）**

| 方法 | 平均 ± 標準差 | 範圍 | 原本 seed 2026 |
|---|---:|---:|---:|
| LightGCN（報告用的 S 版本） | 0.315 ± 0.001 | 0.313–0.316 | 0.315 |
| B｜HGB（ItemKNN＋近期熱度） | 0.407 ± 0.002 | 0.403–0.410 | 0.4075 |
| A｜LightGBM（warm，互動特徵） | 0.473 ± 0.001 | 0.471–0.475 | 0.475 |
| A｜LightGBM + 標籤（cold，不含上架天數） | 0.188 ± 0.001 | 0.186–0.190 | 0.188 |
| A｜LightGBM + 上架天數（cold） | 0.517 ± 0.001 | 0.515–0.520 | 0.519 |
| A｜LightGBM + 上架天數 + 標籤（cold） | 0.593 ± 0.001 | 0.591–0.594 | 0.594 |

完整表格（含 HR@10、LightGCN L0/H、消融）：`lightGCN/results_seeds/seed_summary.md`、`steam_hw3_eda_new/results/temporal_seeds/seed_summary.md`；每個 seed 一列的原始數字在同資料夾的 `seed_runs.csv`。

重訓的平均和原本的數字差 0.002 以內，這是換機器（不同 CPU／GPU、套件版本）造成的數值差。例如 HGB 的 seed 2026 用同一份訓練題（內容逐列相同）在這台電腦重跑得到 0.404，原本是 0.4075。所以同一組比較的 10 個 seed 都要在同一台機器上跑。

**A 組：LightGCN 在 Kaggle 上訓練，LightGBM 在本機重排**

1. 本機準備 Kaggle 要用的資料包（122 MB：過濾後的評論快取、`valid/test_data.npz`、考題、訓練程式），上傳成 Kaggle Dataset：

   ```bash
   cd lightGCN
   python src/filter_cache.py ../eda data_new/cache
   python src/prep_valid.py data_new/cache ../eda/splits data_new/valid_data.npz 300000 valid
   python src/prep_valid.py data_new/cache ../eda/splits data_new/test_data.npz 300000 test
   python src/make_kaggle_bundle.py ../eda data_new data_kaggle/hw3-lgcn-seeds
   ```

2. 在 Kaggle 開 `kaggle/lgcn_seeds.ipynb`，加速器選 **GPU T4 ×2**，掛上第 1 步的 Dataset，按 **Save Version → Save & Run All (Commit)** 讓它在背景跑（關掉瀏覽器也會繼續，上限 12 小時）。notebook 會執行 `kaggle/run_seeds_kaggle.py`：
   - 共 60 個工作：10 個 seed × valid/test × 三個 LightGCN 版本（L0 80 epoch、S 35 epoch、H 80 epoch，lr 1e-2、batch 65,536，沿用 seed 2026 在 valid 上選到的設定）。
   - 兩張 T4 各同時跑 2 個工作（共 4 個並行），每個 epoch 8–12 秒。每個工作含載入與評估的時間：S 6.5–7.2 分鐘、L0 10.8–11.8 分鐘、H 11.7–15.2 分鐘；60 個工作合計 655 分鐘（約 10.9 小時）。
   - 實際整個 notebook 跑了 **2.81 小時**（10,124 秒），60 個工作全部完成、沒有失敗。完整輸出在 `lightGCN/results_seeds/logs/kaggle_notebook.log`（每個工作的開始／結束時間、在哪張 GPU、花幾分鐘）。Kaggle 上的原始執行版本（每個 cell 的輸出與執行時間）：<https://www.kaggle.com/code/lin076/notebook5b923aa156>。
   - 超過 `MAX_HOURS`（預設 11 小時）就不再開新工作；把上一版的輸出加成 Input 再 Commit 一次，會跳過已完成的工作接著跑。
   - 輸出約 5.6 GB（主要是 60 個 87 MB 的 embedding），下載後解壓到 `lightGCN/data_kaggle_out/`。

3. 本機（CPU）跑 LightGBM 重排並彙整：

   ```bash
   python src/seed_rerank.py --emb_root data_kaggle_out/seeds --feat features_seeds --res results_seeds
   python src/seed_summary.py --emb_root data_kaggle_out/seeds --res results_seeds
   ```

   `features_seeds/*_noemb.parquet`（和 seed 無關的特徵）要先用 `rerank_features.py`（不加 `--emb`）和 `cold_features.py --K 3` 建好，指令寫在 `src/seed_summary.py` 開頭。`seed_rerank.py` 對每個 seed 補上該 seed 的 embedding 特徵，再用同一個 seed 重跑 5 個 LightGBM 模型（warm：final、final_no_pop；cold：cold_final、cold_no_tag、cold_no_age）。10 個 seed 在 Ryzen 7 9700X 上共 19.3 分鐘。

**B 組：HGB 全部在本機（CPU）**

```bash
cd steam_hw3_eda_new/steam_itemknn
for s in $(seq 2026 2035); do
  python train_reranker.py --eda-dir ../../eda --output-dir ../../outputs/itemknn_seeds/seed$s --device cpu --seed $s \
    > ../../outputs/itemknn_seeds/seed$s.log 2>&1
done
python seed_summary.py ../../outputs/itemknn_seeds ../results/temporal/metrics.csv
```

`--seed` 只影響訓練題的抽樣（2021 下半年用 seed、2022 上半年 refit 用 seed+1）；樹本身沒有隨機性（不抽樣、不 early stopping）。不加 `--seed` 時預設 2026，和原本的指令相同。10 個 seed 在同一台 CPU 上共約 26 分鐘（每個約 2.6 分鐘）。

**repo 裡附的結果與執行紀錄**

| 路徑 | 內容 |
|---|---|
| `lightGCN/results_seeds/lgcn/seed*/{valid,test}/` | Kaggle 上 LightGCN 的指標與設定（`lgcn_*.json`）、逐題名次（`*_ranks.npy`）。embedding 太大沒放 |
| `lightGCN/results_seeds/lgcn/lgcn_test_metrics.csv` | 60 個工作中 test 那 30 個的 HR@10／NDCG@10／MRR |
| `lightGCN/results_seeds/logs/kaggle_notebook.log` | Kaggle notebook 的完整執行紀錄（GPU 型號、工作排程、每個工作的耗時、總時間 2.81 小時） |
| `lightGCN/results_seeds/logs/kaggle/` | Kaggle 上 60 個工作各自的訓練 log（每個 epoch 的 loss 與秒數、最後的指標） |
| `lightGCN/results_seeds/seed*/{warm,cold}_{valid,test}/` | 每個 seed 的 LightGBM 結果與逐題名次 |
| `lightGCN/results_seeds/logs/seed_rerank.log` | 本機 LightGBM 重排的執行紀錄（每個模型完成的時間點） |
| `steam_hw3_eda_new/results/temporal_seeds/seed*/` | 每個 seed 的 HGB 指標、選到的樹設定、調參表、逐題名次（抽樣出的訓練題可用 `--seed` 重新產生，沒放） |
| `steam_hw3_eda_new/results/temporal_seeds/logs/` | 每個 seed 的 HGB 執行 log（含時間戳） |

不重跑也能從附的結果重做彙整表：`python src/seed_summary.py --emb_root results_seeds/lgcn --res results_seeds`（在 `lightGCN/`）、`python seed_summary.py ../results/temporal_seeds ../results/temporal/metrics.csv`（在 `steam_hw3_eda_new/steam_itemknn/`）。

## 已知限制

- `hours` 是資料抓取時的累計遊玩時數，含未來資訊，所有方法都沒有用。
- SteamSpy 標籤是 2026 年的快照，對 2022 年的測試期是輕微的未來資訊。
- cold 考題裡「候選有幾個標籤」本身就能預測答案（主要因為候選抽到很多舊的冷門遊戲和沒濾掉的 DLC）；DLC 過濾只看標題關鍵字。
- 考題只抽一次（seed 2026）。訓練隨機性用 10 個 seed 量過（第 7 步），但換一批考題的變動沒有量，CI 只反映同一批考題內的抽樣誤差。
