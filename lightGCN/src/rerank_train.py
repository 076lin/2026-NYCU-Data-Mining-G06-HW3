"""LightGBM LambdaRank reranker, 5-fold cross-validation over the VALID questions.
Every question's ranking comes from a model that never saw that question (out-of-fold).
Early stopping uses a 10% slice of the training folds, never the held-out fold.

  --drop PREFIX ...   remove feature groups (ablation), e.g. --drop neg_ emb_
  --only NAME         rank by a single feature instead of training (e.g. knn_top20_sum = ItemKNN)
Writes <out>/<name>.json (HR@10, NDCG@10, MRR) and <out>/<name>_ranks.npy (answer rank per question)."""
import argparse, json, os, sys, time
import numpy as np
import pandas as pd
import lightgbm as lgb

p = argparse.ArgumentParser()
p.add_argument("--features"); p.add_argument("--out"); p.add_argument("--name")
p.add_argument("--drop", nargs="*", default=[]); p.add_argument("--only", default=None)
p.add_argument("--folds", type=int, default=5); p.add_argument("--seed", type=int, default=2026)
p.add_argument("--leaves", type=int, default=31); p.add_argument("--lr", type=float, default=0.05)
p.add_argument("--min_leaf", type=int, default=100); p.add_argument("--rounds", type=int, default=3000)
p.add_argument("--group_answer", action="store_true",
               help="assign folds (and the early-stopping slice) by answer game, so the same answer game is never in both "
                    "training and held-out questions (needed for cold questions, where a few new games are most answers)")
args = p.parse_args()
rng = np.random.default_rng(args.seed)

df = pd.read_parquet(args.features)
Q = df.qid.max() + 1
assert (df.qid.values == np.repeat(np.arange(Q), 100)).all()
label = df.label.values.reshape(Q, 100)
cols = [c for c in df.columns if c not in ("qid", "user_id", "app_id", "label")
        and not any(c.startswith(pref) for pref in args.drop)]

def ranks_from_scores(sc):
    sc = sc + rng.random(sc.shape) * 1e-9 * (np.abs(sc).max() + 1)          # random tie-break
    ans = sc[label == 1]
    return (sc > ans[:, None]).sum(1) + 1

def metrics(r):
    hit = r <= 10
    return {"HR@10": float(hit.mean()), "NDCG@10": float(np.where(hit, 1 / np.log2(r + 1), 0).mean()),
            "MRR": float((1 / r).mean()), "n": int(len(r))}

t = time.time()
if args.only:
    ranks = ranks_from_scores(df[args.only].values.reshape(Q, 100).astype(np.float64))
    info = {"feature": args.only}
else:
    X = df[cols].values.astype(np.float32).reshape(Q, 100, -1)
    if args.group_answer:
        ans_app = df.app_id.values.reshape(Q, 100)[label == 1]
        ug, gi = np.unique(ans_app, return_inverse=True)
        gperm = rng.permutation(len(ug)); fold = (gperm % args.folds)[gi]; es_grp = (gperm // args.folds) % 10 == 0
    else:
        fold = rng.permutation(Q) % args.folds
    oof = np.zeros((Q, 100)); best_iters = []; imp = np.zeros(len(cols))
    params = dict(objective="lambdarank", metric="ndcg", ndcg_eval_at=[10], learning_rate=args.lr,
                  num_leaves=args.leaves, min_data_in_leaf=args.min_leaf, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=args.seed, num_threads=0)
    for f in range(args.folds):
        tr = np.where(fold != f)[0]; te = np.where(fold == f)[0]
        if args.group_answer: es, tr = tr[es_grp[gi[tr]]], tr[~es_grp[gi[tr]]]
        else: rng.shuffle(tr); es, tr = tr[: len(tr) // 10], tr[len(tr) // 10:]
        mk = lambda idx: lgb.Dataset(X[idx].reshape(-1, len(cols)), label[idx].ravel(), group=[100] * len(idx),
                                     feature_name=cols, free_raw_data=False)
        dtr = mk(tr); des = mk(es)
        m = lgb.train(params, dtr, args.rounds, valid_sets=[des], callbacks=[lgb.early_stopping(100, verbose=False)])
        oof[te] = m.predict(X[te].reshape(-1, len(cols)), num_iteration=m.best_iteration).reshape(len(te), 100)
        best_iters.append(m.best_iteration); imp += m.feature_importance("gain")
        sc = oof[te] + rng.random((len(te), 100)) * 1e-9
        r = (sc > sc[label[te] == 1][:, None]).sum(1) + 1
        print(f"fold {f}: best_iter {m.best_iteration}  NDCG@10 {metrics(r)['NDCG@10']:.4f}", flush=True)
    ranks = ranks_from_scores(oof)
    top = sorted(zip(imp, cols), reverse=True)
    info = {"n_features": len(cols), "best_iters": best_iters, "dropped": args.drop, "group_answer": args.group_answer,
            "importance_top15": [(c, round(v / imp.sum(), 4)) for v, c in top[:15]], "params": params}

res = {**metrics(ranks), **info, "seconds": round(time.time() - t)}
os.makedirs(args.out, exist_ok=True)
np.save(f"{args.out}/{args.name}_ranks.npy", ranks)
json.dump(res, open(f"{args.out}/{args.name}.json", "w"), indent=1)
print(args.name, {k: round(v, 4) if isinstance(v, float) else v for k, v in res.items() if k in ("HR@10", "NDCG@10", "MRR", "n_features", "best_iters", "seconds")})
if "importance_top15" in info: print("top features by gain:", info["importance_top15"])
