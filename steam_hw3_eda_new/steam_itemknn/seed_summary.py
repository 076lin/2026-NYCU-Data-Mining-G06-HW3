"""Mean +/- std over seeds for the HGB reranker (train_reranker.py --seed S, one output folder per seed).
The seed only changes which 2021 H2 / 2022 H1 training questions are sampled (and so the selected tree
settings); the test questions, candidates and the trees' fitting procedure are fixed.
Usage: seed_summary.py <dir with seed<S>/metrics.csv> [original metrics.csv]"""
import glob, re, sys
import pandas as pd

root = sys.argv[1]
orig = pd.read_csv(sys.argv[2] if len(sys.argv) > 2 else "../results/temporal/metrics.csv")
rows = []
for f in sorted(glob.glob(f"{root}/seed*/metrics.csv")):
    s = int(re.search(r"seed(\d+)", f).group(1))
    m = pd.read_csv(f); m = m[m.phase == "test"]
    rows += [dict(seed=s, method=r.method, **{k: r[k] for k in ("HR@10", "NDCG@10", "MRR")}) for _, r in m.iterrows()]
per = pd.DataFrame(rows); per.to_csv(f"{root}/seed_runs.csv", index=False)
NAMES = {"itemknn": "ItemKNN", "itemknn_temporal": "HGB (ItemKNN + recent counts)", "itemknn_all_time": "HGB (ItemKNN only)",
         "itemknn_all_time_matched": "HGB (ItemKNN only, matched trees)", "activity_only": "HGB (recent counts only)"}
lines = ["| Method | seeds | NDCG@10 mean ± std | min–max | HR@10 mean ± std | original seed 2026 |", "|---|---:|---:|---:|---:|---:|"]
for meth, name in NAMES.items():
    g = per[per.method == meth]
    if not len(g): continue
    o = orig[(orig.phase == "test") & (orig.method == meth)]["NDCG@10"].iloc[0]
    n, h = g["NDCG@10"], g["HR@10"]
    sd = lambda x: x.std(ddof=1) if len(x) > 1 else float("nan")
    lines.append(f"| {name} | {len(g)} | {n.mean():.3f} ± {sd(n):.3f} | {n.min():.3f}–{n.max():.3f} | {h.mean():.3f} ± {sd(h):.3f} | {o:.3f} |")
open(f"{root}/seed_summary.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))
