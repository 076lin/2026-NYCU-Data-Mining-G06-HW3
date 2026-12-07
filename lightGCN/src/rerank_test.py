"""TEST stage, run once: fit the reranker on ALL valid questions (features as of 2022-01-01),
predict the test questions (features recomputed as of 2022-07-01). Number of boosting rounds = mean of the
5-fold best iterations found on valid (no early stopping on test).
  --only NAME   rank test questions by a single feature (baselines), no training
Writes <out>/<name>.json and <out>/<name>_ranks.npy."""
import argparse, json, os
import numpy as np
import pandas as pd
import lightgbm as lgb

p = argparse.ArgumentParser()
p.add_argument("--train_features"); p.add_argument("--test_features"); p.add_argument("--out"); p.add_argument("--name")
p.add_argument("--cv_json", help="rerank_train.py output for the same feature set (gives params + best iterations)")
p.add_argument("--only", default=None); p.add_argument("--save_model", default=None, help="path to save the fitted LightGBM model (.txt)"); p.add_argument("--seed", type=int, default=2026)
args = p.parse_args()
rng = np.random.default_rng(args.seed)

te = pd.read_parquet(args.test_features); Qt = te.qid.max() + 1
lab_t = te.label.values.reshape(Qt, 100)

def metrics(sc):
    sc = sc + rng.random(sc.shape) * 1e-9 * (np.abs(sc).max() + 1)          # random tie-break
    r = (sc > sc[lab_t == 1][:, None]).sum(1) + 1
    hit = r <= 10
    return r, {"HR@10": float(hit.mean()), "NDCG@10": float(np.where(hit, 1 / np.log2(r + 1), 0).mean()),
               "MRR": float((1 / r).mean()), "n": int(len(r))}

if args.only:
    ranks, res = metrics(te[args.only].values.reshape(Qt, 100).astype(np.float64)); res["feature"] = args.only
else:
    cv = json.load(open(args.cv_json))
    tr = pd.read_parquet(args.train_features)
    drop = cv.get("dropped", [])
    cols = [c for c in tr.columns if c not in ("qid", "user_id", "app_id", "label") and not any(c.startswith(x) for x in drop)]
    assert len(cols) == cv["n_features"], (len(cols), cv["n_features"])
    missing = [c for c in cols if c not in te.columns]; assert not missing, missing
    rounds = int(round(np.mean(cv["best_iters"])))
    Qv = tr.qid.max() + 1
    d = lgb.Dataset(tr[cols].values.astype(np.float32), tr.label.values, group=[100] * Qv, feature_name=cols)
    m = lgb.train(cv["params"], d, rounds)
    if args.save_model:
        os.makedirs(os.path.dirname(args.save_model) or ".", exist_ok=True); m.save_model(args.save_model)
        json.dump(cols, open(args.save_model.rsplit(".", 1)[0] + "_features.json", "w"), indent=1)
    sc = m.predict(te[cols].values.astype(np.float32)).reshape(Qt, 100)
    ranks, res = metrics(sc)
    res.update(n_features=len(cols), rounds=rounds, dropped=drop)

os.makedirs(args.out, exist_ok=True)
np.save(f"{args.out}/{args.name}_ranks.npy", ranks)
json.dump(res, open(f"{args.out}/{args.name}.json", "w"), indent=1)
print(args.name, {k: round(v, 4) if isinstance(v, float) else v for k, v in res.items()})
