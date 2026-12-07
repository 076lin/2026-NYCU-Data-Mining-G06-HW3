# HW3 Steam 推薦：資料切分交接文件

> 給模型組：讀完這份就可以直接開始訓練和評估。資料清理細節見 `eda/EDA_report.md`。

## 1. 任務一句話
給一位使用者過去的 Steam 評論紀錄，從 **100 款候選遊戲**中排出順序，看他**下一款會推薦的遊戲**有沒有排進前 10 名。

## 2. 資料夾結構
```
dataminig_hw3/
├── archive/                 # Kaggle 原始資料（不要改）
├── processed/               # 清理後的資料（已補 SteamSpy 標籤）：games_clean.csv, game_tags.csv, tag_vocab.csv, steamspy_tags.json
│   └── kaggle_only/         # 只用 Kaggle 標籤的原始版本（做「補 vs 不補」對照用）
├── splits/                  # ★ 模型組主要用這裡
│   ├── train.csv  valid.csv  test.csv
│   ├── valid_questions.csv  valid_cold_questions.csv
│   ├── test_questions.csv   test_cold_questions.csv
│   ├── baseline_results.csv # Random / MostPop 參考分數
│   └── split_stats.json     # 切分設定與統計
├── scripts/                 # 01~12 所有處理程式；evaluate.py = 11_evaluate.py 的複本（方便 import）
└── eda/                     # EDA 報告與圖
```

## 3. 切分方式（照時間切）

| 檔案 | 期間 | 筆數 | 用途 |
|---|---|---|---|
| train.csv | 2014-01-01 ~ 2021-12-31 | 30,751,932 | 訓練、建特徵 |
| valid.csv | 2022-01-01 ~ 2022-06-30 | 4,328,940 | 驗證期的互動 |
| test.csv | 2022-07-01 ~ 2022-12-31 | 5,158,111 | 測試期的互動（**只用來對答案，不要拿來訓練**） |

欄位：`user_id, app_id, date, is_recommended, hours`

**已經先過濾掉**：
- 2014 年以前的評論（量少、幾乎全是推薦）
- 軟體（`is_software`）和 DLC／原聲帶（`is_dlc_like`）共 4,902 款「遊戲」的評論（`is_software` 已用補完的標籤重新判斷，例如 Wallpaper Engine）
- 重複的（使用者, 遊戲）

## 4. 考題檔（questions）

每一列 = 一位使用者的一道題：

| 欄位 | 意思 |
|---|---|
| user_id | 使用者 |
| answer_app_id | 正確答案：他在該期間**第一款「推薦」的遊戲** |
| answer_date | 答案的日期 |
| candidates | 100 個 app_id，用 `\|` 分隔，**已經打亂**，答案混在裡面 |
| n_hist_pos | 這個人在歷史期間有幾筆推薦 |
| answer_hist_count | 答案遊戲在歷史期間有幾則評論 |

**出題規則**
- 使用者：歷史期間至少 10 筆推薦，且在目標期間至少 1 筆推薦；隨機抽人（seed = 2026）
- 正樣本：`is_recommended = True`
- 99 個陪考遊戲：
  - 使用者**從來沒評過**（含所有期間）
  - 在答案日期**之前就已上架**（用 `first_available_date`）
  - 機率 ∝ √(歷史期間評論數 + 1)：熱門遊戲比較常被抽到，但不會全是大作

**兩種考題**

| 考題 | 題數 | 答案遊戲 | 陪考遊戲 | 用途 |
|---|---|---|---|---|
| `*_questions.csv`（warm） | 10,000 | 歷史期間 ≥ 10 則評論 | 也都是 ≥ 10 則 | **主要結果** |
| `*_cold_questions.csv`（cold） | 5,000 | 歷史期間 **0 則評論**（新遊戲） | 也都是 0 則 | 冷啟動分析；CF 在這裡會失效，要靠標籤等內容資訊 |

（歷史評論數 1–9 的遊戲不出現在任何考題。）

## 5. ⚠️ 歷史期間怎麼用（防止資料洩漏）

| 評估哪份考題 | 可以用的資料（歷史） | 不能用 |
|---|---|---|
| valid_*_questions | **train.csv** | valid.csv、test.csv |
| test_*_questions | **train.csv + valid.csv** | test.csv |

流程：
1. 只用 train 訓練 → 在 **valid 考題**上調參數、比較設計
2. 設定全部定案後，用 train + valid **重新訓練一次** → 在 **test 考題上只跑一次**

其他規則：
- 熱門度、好評率等統計量**只能從歷史期間的檔案自己算**
- `processed/games_clean.csv` 裡的 `positive_ratio`, `user_reviews`, `rating_level`, `n_interactions` 用到了全期間的評論，**不能當特徵**
- 可以安全使用的遊戲資訊：`tags`、`genre_*`、`game_tags.csv`、`price_*`、`win/mac/linux`、`date_release`

## 6. 評估方式（所有方法都用這個）

指標：**HR@10**（答案有沒有在前 10 名）、**NDCG@10**（排越前面分數越高）、MRR（答案名次的倒數平均）

**方式 A：命令列**
準備一個預測檔，欄位 `user_id, ranking`，`ranking` 是 100 個候選依分數由高到低，用 `|` 分隔：
```bash
python scripts/11_evaluate.py splits/valid_questions.csv my_valid_predictions.csv
```

**方式 B：Python**
```python
import sys; sys.path.append('scripts')
import pandas as pd
from evaluate import evaluate_rankings, rank_of_answer, bootstrap_diff

q = pd.read_csv('splits/valid_questions.csv')
rankings = {}                                   # user_id -> 100 個 app_id，最好的排第一
for r in q.itertuples():
    cands = list(map(int, r.candidates.split('|')))
    scores = my_model.score(r.user_id, cands)   # ← 換成你們的模型
    rankings[r.user_id] = [c for _, c in sorted(zip(scores, cands), reverse=True)]
print(evaluate_rankings(q, rankings))           # {'HR@10': ..., 'NDCG@10': ..., 'MRR': ..., 'n': ...}

# 兩個方法的差距是不是運氣？（報告 §7 要用）
mean_diff, ci = bootstrap_diff(rank_of_answer(q, rk_A), rank_of_answer(q, rk_B))
```

## 7. 參考分數（baseline_results.csv）

| 考題 | Random HR@10 | MostPop HR@10 | MostPop NDCG@10 |
|---|---|---|---|
| valid（warm） | 0.104 | 0.270 | 0.119 |
| test（warm） | 0.098 | 0.286 | 0.128 |
| valid_cold | 0.100 | 0.101 | 0.047 |
| test_cold | 0.099 | 0.099 | 0.045 |

- 亂猜大約是 0.10（100 個選 10 個）
- MostPop 的熱門度只用歷史期間計算；在 cold 考題上，所有遊戲的熱門度都是 0，所以跟亂猜一樣（設計如此）
- **你們的方法至少要明顯贏過 MostPop（約 0.27–0.29）**

## 7.5 遊戲標籤：缺值與補抓（2026-11-29 更新）

**問題**：Kaggle 的 `games_metadata.json` 有 1,244 款遊戲沒有標籤，而且集中在熱門大作（TF2、CS:GO、Dota 2、Cyberpunk 2077…），合計約佔一半的評論。舊版考題中，**答案約一半沒標籤，陪考遊戲只有約 15%（warm）、1%（cold）沒標籤**，等於「沒標籤」本身就能洩漏答案。

**處理**：用 SteamSpy 公開 API（`steamspy.com/api.php?request=appdetails`）補抓這 1,244 款的標籤（依票數取前 20 個，格式與 Kaggle 相同），並用補完的標籤重新判斷 `is_software`，再重新切分與出題。
- 854 款補到標籤；390 款 SteamSpy 也沒有標籤，幾乎都是原聲帶、DLC、美術集，其中只有 12 款有評論（例如 Yu-Gi-Oh! Master Duel、MARVEL SNAP），維持無標籤
- 新增欄位 `tag_source` = `kaggle` / `steamspy` / `none`（`games_clean.csv` 與 `game_tags.csv` 都有）
- SteamSpy 有 20 個 Kaggle 沒有的新標籤（例如 Boomer Shooter、Extraction Shooter），拼法不同的（Rogue-like → Roguelike 等）已統一成 Kaggle 拼法

**補完後的缺標籤比例（新考題）**

| 考題 | 答案沒標籤 | 陪考沒標籤 | （只用 Kaggle 標籤時：答案／陪考） |
|---|---|---|---|
| valid（warm） | 0.1% | 0.1% | 48.1% / 15.2% |
| test（warm） | 0.2% | 0.1% | 51.1% / 15.6% |
| valid_cold | 2.9% | 0.6% | 59.0% / 0.9% |
| test_cold | 2.3% | 0.7% | 55.0% / 1.2% |

**「補 vs 不補」對照實驗怎麼做**：考題只有一份（就是 `splits/` 這份），只把標籤來源換成 `processed/kaggle_only/game_tags.csv` 再跑一次即可。用 Kaggle-only 標籤時，**不能讓模型用到「沒有標籤」這件事**（例如 `n_tags`、缺值指示變數），沒標籤的遊戲一律給中性分數，否則會吃到上表的洩漏。

**限制（報告要寫）**：SteamSpy 是額外資料來源；補抓的是 2026 年的標籤，可能反映 2022 年之後的玩家看法，對測試期是輕微的資訊洩漏。

## 8. 重跑方式
```bash
python scripts/12a_fetch_steamspy_tags.py processed processed/steamspy_tags.json   # 補抓標籤（約 25 分鐘，可略過，直接用現成的 json）
python scripts/12_backfill_tags.py processed processed/steamspy_tags.json         # 補標籤、重判 is_software
python scripts/10_make_splits.py processed splits     # 切分 + 出題（可中斷後重跑，會接續）
python scripts/11_evaluate.py --baselines splits       # 重算參考分數
```
所有設定集中在 `10_make_splits.py` 最上面的 `CFG`（期間、門檻、題數、seed）。同樣的 seed 每次產生的考題完全一樣。

## 9. 模型組待決定事項
- [ ] 正樣本要不要加時數門檻（例如推薦且 ≥ 5 小時）？在 valid 上比較
- [ ] 「不推薦」的評論要不要當負樣本或特徵
- [ ] 使用者歷史要用全部還是最近 N 筆
- [ ] 至少 2 個 baseline（建議：MostPop + BPR-MF 或 ItemKNN），加上主方法（例如用標籤建 KG／特徵）
- [ ] 主結果 = warm 考題；cold 考題當作 slice 分析
