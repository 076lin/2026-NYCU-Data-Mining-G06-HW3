"""Markdown tables for the cold-question runs (run_cold.sh). NDCG@10 differences vs newest-first, paired bootstrap 95% CI.
Also the same comparison on the questions whose answer has its ORIGINAL Kaggle tags (tag_source == kaggle): there the
answer and the candidates come from the same tag source, so the tag source can't give the answer away.
Usage: cold_summary.py <results_dir> <eda dir> K [K ...]"""
import json, os, sys
import numpy as np
import pandas as pd
R, E, KS = sys.argv[1], sys.argv[2], sys.argv[3:]
sys.path.append(f"{E}/scripts")
from evaluate import bootstrap_diff

ROWS = [("random", "Random"), ("newest", "由新到舊（date_release）"), ("tag_alone", "標籤相似度"),
        ("mix_tau7", "標籤相似度 × 新舊權重（τ=7 天）"), ("mix_tau30", "標籤相似度 × 新舊權重（τ=30 天）"),
        ("mix_tau90", "標籤相似度 × 新舊權重（τ=90 天）"), ("mix_tau365", "標籤相似度 × 新舊權重（τ=365 天）"),
        ("cold_warm_only", "熱考題模型原樣（56 個特徵）"), ("cold_no_tag", "熱考題模型 + 距上架天數"),
        ("cold_no_age", "熱考題模型 + 標籤相似度"), ("cold_no_user", "最終模型，拿掉使用者活躍度"),
        ("cold_final", "**熱考題模型 + 距上架天數 + 標籤相似度**"),
        ("probe_ntags_k", "（捷徑檢查）候選標籤數，前 K 個"), ("probe_ntags_full", "（捷徑檢查）候選標籤數，全部")]
nd = lambda r: np.where(r <= 10, 1 / np.log2(r + 1), 0)
g = pd.read_csv(f"{E}/processed/games_clean.csv", usecols=["app_id", "tag_source"]).set_index("app_id").tag_source

def load(d, n):
    if not os.path.exists(f"{d}/{n}.json"): return None
    return json.load(open(f"{d}/{n}.json")), np.load(f"{d}/{n}_ranks.npy")

def ci(a, b):
    m, (lo, hi) = bootstrap_diff(a, b); return f"{m:+.4f} [{lo:+.4f}, {hi:+.4f}]"

out = []
for K in KS:
    O = f"{R}/cold_K{K}"
    out += [f"## 冷啟動考題，候選遊戲取前 {K} 個標籤", "",
            "| 方法 | 驗證 HR@10 | 驗證 NDCG@10 | 驗證 MRR | 驗證 NDCG vs 由新到舊（95% CI） | 測試 HR@10 | 測試 NDCG@10 | 測試 MRR | 測試 NDCG vs 由新到舊（95% CI） |",
            "|---|---|---|---|---|---|---|---|---|"]
    for n, label in ROWS:
        cells = []
        for s in ("valid", "test"):
            x, b = load(f"{O}/{s}", n), load(f"{O}/{s}", "newest")
            if not x: cells += ["–"] * 4; continue
            cells += [f"{x[0][k]:.4f}" for k in ("HR@10", "NDCG@10", "MRR")] + ["" if n == "newest" else ci(x[1], b[1])]
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    f = load(f"{O}/valid", "cold_final"); t = load(f"{O}/test", "cold_final")
    if f: out += ["", f"最終模型：{f[0]['n_features']} 個特徵；驗證期 5 折（依答案遊戲分折）最佳樹數 {f[0]['best_iters']}；"
                      f"測試期 {t[0]['rounds'] if t else '?'} 棵樹；最重要特徵（gain）：{f[0]['importance_top15'][:8]}"]
    out += ["", f"**只看答案是 Kaggle 原始標籤的題目**（前 {K} 個標籤）", "",
            "| 方法 | 驗證題數 | 驗證 NDCG@10 | 驗證 vs 由新到舊 | 測試題數 | 測試 NDCG@10 | 測試 vs 由新到舊 |", "|---|---|---|---|---|---|---|"]
    for n, label in [("newest", "由新到舊"), ("mix_tau7", "標籤相似度 × 新舊權重（τ=7 天）"), ("cold_warm_only", "熱考題模型原樣"),
                     ("cold_no_tag", "熱考題模型 + 距上架天數"), ("cold_final", "熱考題模型 + 距上架天數 + 標籤相似度")]:
        cells = []
        for s in ("valid", "test"):
            q = pd.read_csv(f"{E}/splits/{s}_cold_questions.csv", usecols=["answer_app_id"])
            m = g.reindex(q.answer_app_id).values == "kaggle"
            x, b = load(f"{O}/{s}", n), load(f"{O}/{s}", "newest")
            cells += [str(m.sum()), f"{nd(x[1][m]).mean():.4f}", "" if n == "newest" else ci(x[1][m], b[1][m])]
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    out.append("")
print("\n".join(out))
