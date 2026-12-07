# Steam 遊戲推薦資料集 EDA 報告

資料來源：Kaggle「Game Recommendations on Steam」（antonkozyriev）。所有數字都由 `scripts/` 裡的程式算出。

## 1. 資料規模

| 檔案 | 內容 | 規模 |
|---|---|---|
| games.csv | 遊戲基本資料 | 50,872 款 |
| games_metadata.json | 描述 + 標籤（tags） | 50,872 款，與 games.csv 的 app_id 完全一致 |
| users.csv | 使用者擁有遊戲數、評論數 | 14,306,064 人 |
| recommendations.csv | 使用者對遊戲的推薦／不推薦 | 41,154,794 筆，評論日期 2010-10-15 ~ 2022-12-31 |

- 有評論的遊戲：37,610 款；有評論的使用者：13,781,059 人
- 稀疏度 99.992%（使用者 × 遊戲的表格裡，幾乎全是空格）
- 一個人對同一款遊戲只能評一次（Steam 的規則），所以這是「下一款遊戲」的推薦，不會重複推薦

## 2. 發現的奇怪之處

| # | 問題 | 規模 | 處理方式 |
|---|---|---|---|
| 1 | **評論早於發售日**：date_release 是「正式版」日期，搶先體驗（Early Access）期間的評論就會比它早 | 3,816 款遊戲、約 285 萬筆評論比發售日早 30 天以上（例：Baldur's Gate 3、Factorio、Rust） | 新增 `first_available_date = min(發售日, 第一筆評論日)`，抽候選時用這個日期 |
| 2 | **遊玩時數上限 1000 小時** | 3,024 筆剛好是 999~1000；17.6 萬筆是 0 小時 | 保留，但時數只能當「大概」用 |
| 3 | **正面比例很高** | 85.8% 是「推薦」 | 跟食譜一樣偏向正面，但這裡有 14% 明確的「不推薦」，比食譜好 |
| 4 | **2010–2013 幾乎都是推薦（93~97%）** | 早期資料很少 | 建議只用 2014 年以後的資料 |
| 5 | **重複的（使用者, 遊戲）** | 21 筆 | 保留最新一筆 |
| 6 | **steam_deck 欄位幾乎是常數** | 50,872 款裡 50,870 款是 True | 刪除 |
| 7 | **price_original 缺值寫成 0** | 985 款原價 0 但售價 > 0、且沒有折扣 | 原價改成等於售價 |
| 8 | **不是遊戲的軟體** | 833 款（例：3DMark、RPG Maker 素材包、FaceRig） | 標記 `is_software`（前兩個標籤是軟體類），由你們決定要不要排除 |
| 9 | **DLC／原聲帶** | 4,102 款名稱含 DLC、Soundtrack、Pack…，共 41,005 筆評論 | 標記 `is_dlc_like`，建議排除 |
| 10 | **同名遊戲** | 121 個名稱重複（不同 app_id） | 標記 `title_duplicated`，一律用 app_id 當 ID |
| 11 | **沒有標籤的遊戲**（2026-11-29 更正） | 1,244 款，集中在熱門大作，合計約佔一半評論；會讓「沒標籤」洩漏考題答案 | 用 SteamSpy 補抓：854 款補到，390 款（多為原聲帶／DLC）仍無；詳見 HANDOFF.md §7.5 |
| 12 | **users.csv 的 products 不可靠** | 139,318 人 products = 0（可能是私人資料），129,803 人擁有數比評論數少 | 標記；不建議當特徵 |
| 13 | **13,262 款遊戲在這份互動資料裡沒有任何評論** | 其中 3,263 款是 2023 年發售（評論只到 2022 年底），其餘是資料集收錄的使用者剛好沒評過 | 這些不會出現在測試題，可以不放進候選 |

## 3. 資料特性（圖在 `figures/`）

- **01 每年評論數**：2019 年以後暴增，2022 年有 959 萬筆，所以時間切分的測試期資料很充足
- **02 使用者活躍度**：中位數只有 1 則評論；至少 10 則的使用者有 68 萬人，至少 20 則的有 21 萬人
- **03 長尾**：前 1% 的遊戲拿走 56% 的評論，前 5% 拿走 84%，有 20,633 款遊戲評論少於 50 則
- **04 時數 vs 推薦**：玩不到 1 小時的評論只有約 59% 推薦，玩 20~100 小時的約 90% 推薦，所以時數可以當作「喜歡程度」的補充訊號
- **05 熱門標籤**：共 441 種標籤，每款遊戲最多 20 個，平均 11.5 個；標籤混合了類型（Action、RPG）、風格（Pixel Graphics、Atmospheric）和功能（Singleplayer）
- **06 時數 vs 評價**（`scripts/07_fig_hours_vs_rating.py`）：
  - 左圖（每則評論）：「推薦」評論的時數中位數 30.3 小時，「不推薦」只有 11.1 小時；不推薦的評論有 18% 玩不到 1 小時（推薦的只有 4%）
  - 右圖（每款遊戲，至少 20 則評論）：Steam 評價越好，遊戲的時數中位數越高（Overwhelmingly Positive 約 9.8 小時，Negative 約 0.7 小時）
  - 例外：「Positive」比「Mostly Positive」還低，因為 Steam 的評價等級也跟評論數有關，「Positive」大多是評論數少的小遊戲（user_reviews 中位數只有 18），不代表比較不好玩
- **07 評分 vs is_recommended**（`scripts/08_fig_rating_vs_recommended.py`）：
  - 左圖（每則評論）：遊戲的 Steam 評價越好，評論越可能是推薦（Overwhelmingly Negative 10% → Overwhelmingly Positive 96%）；57% 的評論集中在 Very Positive 的遊戲
  - 右圖（每款遊戲，至少 20 則評論，24,617 款）：Steam 的 positive_ratio 和本資料集的推薦率相關係數 r = 0.92，平均只差 4.2 個百分點
  - 注意：兩者高度相關，一部分原因是本資料集的評論本身就是 Steam 好評率的來源之一，所以這不是獨立的驗證；positive_ratio 也含有測試期資訊，不能當特徵
- **08 時數 vs is_recommended（細分版）**（`scripts/09_fig_hours_vs_recommended_detail.py`）：玩不到 0.5 小時的推薦率只有 50–57%；之後隨時數上升，約 10 小時達 88%，50–100 小時最高（約 90.5%）；超過 100 小時後緩慢下降，接近 1000 小時時降到約 86%。0 小時的推薦率約 60%，反而比 0.1–0.5 小時高（可能是在其他平台玩過，或時數紀錄缺失）

## 4. 結果會不會很難看？

模擬設定：歷史 < 2022-01-01、驗證 2022 上半年、測試 2022 下半年；每人 1 個答案（測試期第一筆「推薦」）+ 99 個候選，抽 20,000 人試算。

**可出題的使用者**（歷史期 ≥ N 筆推薦，且測試期至少 1 筆推薦）：
N ≥ 5 → 449,773 人；N ≥ 10 → 198,378 人；N ≥ 20 → 71,399 人。人數非常充足。

**最大的陷阱：36.8% 的答案是「歷史期間沒人評過的新遊戲」（冷啟動）**。CF 類的方法對這些遊戲完全沒辦法推。

**候選怎麼抽，會讓 MostPop（只推熱門）的分數差非常多**（只看答案在歷史期至少有 10 則評論的題目）：

| 99 個候選的抽法 | MostPop HR@10 | 解讀 |
|---|---|---|
| 完全隨機 | 0.821 | 太簡單，只推熱門就贏，看不出個人化的效果 |
| 依熱門度抽 | 0.059 | 比亂猜（0.10）還差，太偏向熱門遊戲 |
| 一半隨機、一半依熱門度 | 0.125 | 接近亂猜 |
| **依 √熱門度 抽** | **0.291** | **建議**：熱門度有用但不會壓倒一切 |

結論：**不會像食譜那樣分數接近 0**（因為改用 100 個候選的考卷），但一定要注意兩件事：
1. 冷啟動的題目要分開處理：(a) 只出「歷史期已有評論」的題目，冷啟動另外當一個 slice 分析；或 (b) 主方法用標籤（內容）來處理新遊戲，這也能成為你們的賣點
2. 候選抽樣方式會大幅影響結果，報告要寫清楚用哪一種、為什麼

## 5. 處理後的檔案（`processed/`）

| 檔案 | 欄位 |
|---|---|
| games_clean.csv | app_id, title, date_release, first_review_date, first_available_date, reviewed_before_release, win/mac/linux, rating_level（0=Overwhelmingly Negative … 8=Overwhelmingly Positive）, positive_ratio, user_reviews, price_final, price_original, discount, is_free, price_anomaly, title_duplicated, is_software, is_dlc_like, n_interactions, n_tags, tags（用 `|` 分隔）, genre_*（12 個 Steam 主類型的 True/False） |
| game_tags.csv | app_id, tag, tag_rank（在 Steam 標籤清單中的位置，1 = 第一個） |
| tag_vocab.csv | tag, n_games, is_steam_genre, is_software_tag |
| recommendations_clean.csv | user_id, app_id, date, is_recommended, hours（41,154,773 筆） |
| users_clean.csv | user_id, products, n_reviews, private_library, products_lt_reviews |

**刪除的欄位與理由**（不使用 LLM）：
- `description`：長篇自然語言，沒有 LLM 或 NLP 模型很難用
- `review_id`：只是流水號
- `helpful`, `funny`：其他人對這則評論的投票，不代表評論者本人的喜好
- `steam_deck`：幾乎全是 True
- `rating`（文字）：改成數字 `rating_level`
- users.csv 的 `reviews`：跟從互動資料重算的 `n_reviews` 完全相同

**注意 leakage**：games_clean 裡的 `positive_ratio`, `user_reviews`, `rating_level`, `n_interactions` 是用「整個資料期間」（甚至 2023 年）的評論算的，**含有測試期資訊，不能直接當模型特徵**。要用熱門度或好評率，請只用歷史期間的互動自己重算。

## 6. 重跑方式

```
python scripts/01_convert_recommendations.py archive/recommendations.csv <npy_dir>
python scripts/02_clean_games.py archive <npy_dir> processed
python scripts/03_clean_recommendations.py <npy_dir> processed/recommendations_clean.csv   # 第一次：算出要去掉的重複
python scripts/03_clean_recommendations.py <npy_dir> processed/recommendations_clean.csv 0 41154794
python scripts/04_users_and_figures.py archive <npy_dir> processed eda/figures
python scripts/06_check_candidates_warm_answers.py archive <npy_dir>
```
