"""Local half of the multi-seed run: for every seed whose LightGCN embeddings came back from Kaggle
(run_seeds_kaggle.py), add the embedding features to the seed-independent feature tables and rerun the
LightGBM rerankers with that seed (CV folds, bagging, feature subsampling, tie-breaks), exactly as
run_rerank.sh / run_cold.sh do for seed 2026:
  warm: final (all 56 features), final_no_pop (popularity-trend ablation, R4)
  cold (K=3, folds grouped by answer game): cold_final (LightGBM + age + tags), cold_no_tag (+ age), cold_no_age (+ tags)
Needs the *_noemb.parquet tables (see the header of seed_summary.py for the commands that build them).
Usage: seed_rerank.py --emb_root <Kaggle output>/seeds --feat features_seeds --res results_seeds [--seeds 2026 2027 ...]"""
import argparse, glob, os, re, subprocess, sys, time

p = argparse.ArgumentParser()
p.add_argument("--emb_root"); p.add_argument("--feat", default="features_seeds"); p.add_argument("--res", default="results_seeds")
p.add_argument("--seeds", nargs="*", type=int); p.add_argument("--keep_features", action="store_true")
args = p.parse_args()
SRC = os.path.dirname(os.path.abspath(__file__)); PY = sys.executable
NAMES = {"lgcn_std": "L0", "lgcn_disliked": "S", "lgcn_own": "H"}
T = time.time()
def log(*a): print(f"[{(time.time() - T) / 60:6.1f} min]", *a, flush=True)
def run(*cmd): subprocess.run([PY, *cmd], check=True, stdout=subprocess.DEVNULL)

def emb_ready(s): return all(os.path.exists(f"{args.emb_root}/seed{s}/{st}/lgcn_{v}_emb.npz") for st in ("valid", "test") for v in NAMES.values())
seeds = args.seeds or sorted(int(re.search(r"seed(\d+)$", d).group(1)) for d in glob.glob(f"{args.emb_root}/seed*") if re.search(r"seed(\d+)$", d))
for s in seeds:
    if not emb_ready(s): log(f"seed {s}: embeddings incomplete, skipped"); continue
    R = f"{args.res}/seed{s}"; F = f"{args.feat}/seed{s}"; os.makedirs(F, exist_ok=True)
    emb = lambda st: [f"{n}={args.emb_root}/seed{s}/{st}/lgcn_{v}_emb.npz" for n, v in NAMES.items()]
    jobs = {"warm": [("final", []), ("final_no_pop", ["pop_"])],
            "cold": [("cold_final", []), ("cold_no_tag", ["tag_"]), ("cold_no_age", ["age_days"])]}
    for regime, abls in jobs.items():
        if all(os.path.exists(f"{R}/{regime}_test/{n}.json") for n, _ in abls): continue
        V, Te = f"{F}/{regime}_valid.parquet", f"{F}/{regime}_test.parquet"
        for st, out in (("valid", V), ("test", Te)):
            if not os.path.exists(out): run(f"{SRC}/add_emb.py", "--base", f"{args.feat}/{regime}_{st}_noemb.parquet", "--out", out, "--emb", *emb(st))
        for n, drop in abls:
            if os.path.exists(f"{R}/{regime}_test/{n}.json"): continue
            extra = ["--group_answer", "--drop", "only_", *drop] if regime == "cold" else (["--drop", *drop] if drop else [])
            run(f"{SRC}/rerank_train.py", "--features", V, "--out", f"{R}/{regime}_valid", "--name", n, "--seed", str(s), *extra)
            run(f"{SRC}/rerank_test.py", "--train_features", V, "--test_features", Te, "--out", f"{R}/{regime}_test", "--name", n,
                "--cv_json", f"{R}/{regime}_valid/{n}.json", "--seed", str(s))
            log(f"seed {s} {regime} {n} done")
        if not args.keep_features:
            for f in (V, Te): os.remove(f)
log("all seeds done")
