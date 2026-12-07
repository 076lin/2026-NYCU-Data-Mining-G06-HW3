"""Markdown tables for the reranker results (valid = 5-fold out-of-fold, test = single run).
NDCG@10 differences use the paired bootstrap from eda/scripts/evaluate.py (1,000 resamples of questions, 95% CI).
Usage: rerank_summary.py <results_dir> <evaluate.py dir>"""
import json, os, sys
import numpy as np

R, EV = sys.argv[1], sys.argv[2]
sys.path.append(EV)
from evaluate import bootstrap_diff

BASE = [("random", "Random"), ("mostpop", "MostPop"), ("recent180", "最近 180 天熱門"), ("recent30", "最近 30 天熱門"),
        ("itemknn_top20", "ItemKNN"), ("lgcn_std_alone", "LightGCN（標準做法）"), ("lgcn_disliked_alone", "LightGCN（+ 別人的負評）"),
        ("final_no_emb", "最終模型，不含 LightGCN 分數"), ("final", "**最終模型**")]
ABL = [("final_no_pop", "熱門度與趨勢"), ("final_no_emb", "全部 LightGCN 分數"), ("final_no_lgcn_disliked", "LightGCN（+ 別人的負評）"),
       ("final_no_lgcn_std", "LightGCN（標準做法）"), ("final_no_lgcn_own", "LightGCN（+ 自己的負評）"), ("final_no_knn", "ItemKNN"),
       ("final_no_seq", "順序轉移"), ("final_no_neg", "負評相似度"), ("final_no_knnr", "最近一年 ItemKNN"), ("final_no_user", "使用者活躍度")]

def load(split, n):
    d = f"{R}/rerank_{split}"
    if not os.path.exists(f"{d}/{n}.json"): return None
    return json.load(open(f"{d}/{n}.json")), np.load(f"{d}/{n}_ranks.npy")

def ci(a, b):
    m, (lo, hi) = bootstrap_diff(a, b); return f"{m:+.4f} [{lo:+.4f}, {hi:+.4f}]"

out = ["## 主要結果", "", "| 方法 | 驗證 HR@10 | 驗證 NDCG@10 | 驗證 MRR | 測試 HR@10 | 測試 NDCG@10 | 測試 MRR |", "|---|---|---|---|---|---|---|"]
for n, label in BASE:
    cells = []
    for split in ("valid", "test"):
        x = load(split, n)
        cells += [f"{x[0][k]:.4f}" for k in ("HR@10", "NDCG@10", "MRR")] if x else ["–"] * 3
    out.append(f"| {label} | " + " | ".join(cells) + " |")

out += ["", "## 最終模型 vs baseline（NDCG@10 差距，95% CI）", "", "| 比較對象 | 驗證期 | 測試期 |", "|---|---|---|"]
for n, label in BASE[:-1]:
    cells = []
    for split in ("valid", "test"):
        f, x = load(split, "final"), load(split, n)
        cells.append(ci(f[1], x[1]) if f and x else "–")
    out.append(f"| {label} | " + " | ".join(cells) + " |")

out += ["", "## 消融（拿掉一組特徵；NDCG 變化 = 拿掉後 − 完整模型）", "",
        "| 拿掉 | 驗證 HR@10 | 驗證 NDCG@10 | 驗證 MRR | 驗證 NDCG 變化（95% CI） | 測試 HR@10 | 測試 NDCG@10 | 測試 MRR | 測試 NDCG 變化（95% CI） |",
        "|---|---|---|---|---|---|---|---|---|"]
for n, label in [("final", "（完整模型）")] + ABL:
    cells = []
    for split in ("valid", "test"):
        f, x = load(split, "final"), load(split, n)
        if not x: cells += ["–"] * 4; continue
        cells += [f"{x[0][k]:.4f}" for k in ("HR@10", "NDCG@10", "MRR")] + ["" if n == "final" else ci(x[1], f[1])]
    out.append(f"| {label} | " + " | ".join(cells) + " |")

f = load("valid", "final")
if f: out += ["", f"最終模型：{f[0].get('n_features')} 個特徵；驗證期 5 折最佳樹數 {f[0].get('best_iters')}"]
t = load("test", "final")
if t: out += [f"測試期：用全部驗證期考題訓練，{t[0].get('rounds')} 棵樹"]
print("\n".join(out))
