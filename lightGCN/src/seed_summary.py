"""Collect the multi-seed test results into mean +/- std over seeds (sample std, ddof=1).

Full multi-seed pipeline (run from lightGCN/):
  0. once, seed-independent inputs (.venv python):
       src/filter_cache.py ../eda data_new/cache
       src/prep_valid.py data_new/cache ../eda/splits data_new/valid_data.npz 300000 valid   (same for test)
       src/make_kaggle_bundle.py ../eda data_new data_kaggle/hw3-lgcn-seeds    -> upload as a Kaggle dataset
       rerank_features.py (no --emb) for warm/cold valid/test and cold_features.py --K 3 -> features_seeds/*_noemb.parquet
  1. Kaggle (GPU T4 x2): kaggle/run_seeds_kaggle.py -> seeds/seed<S>/{valid,test}/lgcn_{L0,S,H}_emb.npz
  2. local: src/seed_rerank.py --emb_root <downloaded>/seeds
  3. local: src/seed_summary.py --emb_root <downloaded>/seeds --res results_seeds
Usage: seed_summary.py --emb_root DIR --res results_seeds"""
import argparse, glob, json, os, re
import numpy as np
import pandas as pd

p = argparse.ArgumentParser(); p.add_argument("--emb_root"); p.add_argument("--res", default="results_seeds")
args = p.parse_args()
L = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROWS = [  # (regime, report row, file under each seed, file of the original seed-2026 run)
    ("warm", "LightGCN (S)", "{E}/seed{s}/test/lgcn_S.json", "results_new/lgcn_test/lgcn_S.json"),
    ("warm", "LightGCN (L0)", "{E}/seed{s}/test/lgcn_L0.json", "results_new/lgcn_test/lgcn_L0.json"),
    ("warm", "LightGCN (H)", "{E}/seed{s}/test/lgcn_H.json", "results_new/lgcn_test/lgcn_H.json"),
    ("warm", "LightGBM (interactions)", "{R}/seed{s}/warm_test/final.json", "results_new/rerank_test/final.json"),
    ("warm", "LightGBM w/o popularity trends", "{R}/seed{s}/warm_test/final_no_pop.json", "results_new/rerank_test/final_no_pop.json"),
    ("cold", "LightGBM + tags (no age)", "{R}/seed{s}/cold_test/cold_no_age.json", "results_new/cold_K3/test/cold_no_age.json"),
    ("cold", "LightGBM + age", "{R}/seed{s}/cold_test/cold_no_tag.json", "results_new/cold_K3/test/cold_no_tag.json"),
    ("cold", "LightGBM + age + tags", "{R}/seed{s}/cold_test/cold_final.json", "results_new/cold_K3/test/cold_final.json"),
]
OURS = {"warm": ("../logistic_warm/logistic_warm/results_warm/metrics.csv", "Selected_Logistic"),
        "cold": ("../logistic_cold/logistic_cold/results_cold/metrics.csv", "Full_Logistic")}
ours = {}
for rg, (f, m) in OURS.items():
    t = pd.read_csv(os.path.join(L, f)); ours[rg] = float(t[(t.split == "test") & (t.method == m)]["NDCG@10"].iloc[0])

seeds = sorted(int(re.search(r"seed(\d+)$", d).group(1)) for d in glob.glob(f"{args.emb_root}/seed*") if re.search(r"seed(\d+)$", d))
recs = []
for s in seeds:
    for rg, name, pat, _ in ROWS:
        f = pat.format(E=args.emb_root, R=args.res, s=s)
        if os.path.exists(f):
            r = json.load(open(f)); recs.append(dict(seed=s, regime=rg, method=name, **{k: r[k] for k in ("HR@10", "NDCG@10", "MRR")}))
per = pd.DataFrame(recs)
os.makedirs(args.res, exist_ok=True); per.to_csv(f"{args.res}/seed_runs.csv", index=False)

lines = ["| Regime | Method | seeds | NDCG@10 mean ± std | min–max | HR@10 mean ± std | original seed 2026 | gap to Ours (mean ± std) |",
         "|---|---|---:|---:|---:|---:|---:|---:|"]
for rg, name, _, orig in ROWS:
    g = per[(per.regime == rg) & (per.method == name)] if len(per) else per
    if not len(g): continue
    n = g["NDCG@10"]; h = g["HR@10"]; o = json.load(open(os.path.join(L, orig)))["NDCG@10"]
    sd = lambda x: x.std(ddof=1) if len(x) > 1 else float("nan")
    lines.append(f"| {rg} | {name} | {len(g)} | {n.mean():.3f} ± {sd(n):.3f} | {n.min():.3f}–{n.max():.3f} | "
                 f"{h.mean():.3f} ± {sd(h):.3f} | {o:.3f} | {n.mean() - ours[rg]:+.3f} ± {sd(n):.3f} |")
lines.append(f"\nOurs (logistic, deterministic fit): warm {ours['warm']:.3f}, cold {ours['cold']:.3f} NDCG@10. "
             "Std is the sample std over seeds (training randomness only; questions and candidates are fixed).")
open(f"{args.res}/seed_summary.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))
