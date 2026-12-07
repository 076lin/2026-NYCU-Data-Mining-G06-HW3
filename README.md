# 2026 NYCU Data Mining HW3 — Group 06：Steam 遊戲推薦

給一位使用者過去的 Steam 評論紀錄，從 **100 款候選遊戲**中排出順序，看他下一款會推薦的遊戲有沒有排進前 10 名。

- **warm 考題**：答案與候選在歷史期至少有 10 則評論（主要結果，valid/test 各 10,000 題）
- **cold 考題**：答案與候選在歷史期沒有任何評論，也就是新遊戲（valid/test 各 5,000 題）
- 指標：HR@10、NDCG@10、MRR；兩個方法的差距用配對 bootstrap（1,000 次）算 95% CI

報告：[`eda/report/G06_HW3_report.pdf`](eda/report/G06_HW3_report.pdf)（LaTeX 原始檔 `eda/report/main.tex`）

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
| `summary/` | 報告用統計、切片分析、配對 CI、案例（只讀各組已存的逐題名次，不重訓） |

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

## 已知限制

- `hours` 是資料抓取時的累計遊玩時數，含未來資訊，所有方法都沒有用。
- SteamSpy 標籤是 2026 年的快照，對 2022 年的測試期是輕微的未來資訊。
- cold 考題裡「候選有幾個標籤」本身就能預測答案（主要因為候選抽到很多舊的冷門遊戲和沒濾掉的 DLC）；DLC 過濾只看標題關鍵字。
- 所有實驗都只用一個隨機種子（2026）。
