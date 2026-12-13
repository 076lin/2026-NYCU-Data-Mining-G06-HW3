"""Add LightGCN embedding features to a feature table built WITHOUT --emb (rerank_features.py, optionally
followed by cold_features.py), so the seed-independent features are computed once and only the emb_ columns
change per seed. The emb_ values, their within-question ranks and the column order are exactly what
rerank_features.py --emb produces: emb_<name> after seq_last5_norm, emb_<name>_rank after seq_last5_norm_rank.
Usage: add_emb.py --base noemb.parquet --out with_emb.parquet --emb lgcn_std=a.npz lgcn_disliked=b.npz lgcn_own=c.npz"""
import argparse
import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--base"); p.add_argument("--out"); p.add_argument("--emb", nargs="+")
args = p.parse_args()

df = pd.read_parquet(args.base)
Q = df.qid.max() + 1
assert (df.qid.values == np.repeat(np.arange(Q), 100)).all()
qu = df.user_id.values.reshape(Q, 100)[:, 0]
cands = df.app_id.values.reshape(Q, 100)
def rank_in_q(x): return (np.argsort(np.argsort(-x, axis=1), axis=1) + 1).astype(np.float32)   # as in rerank_features.py

new, new_rank = {}, {}
for spec in args.emb:
    nm, path = spec.split("=")
    E = np.load(path)
    eu_idx = np.searchsorted(E["users"], qu); ok_u = (eu_idx < len(E["users"])) & (E["users"][np.minimum(eu_idx, len(E["users"]) - 1)] == qu)
    ei_idx = np.searchsorted(E["items"], cands); ei_idx = np.minimum(ei_idx, len(E["items"]) - 1)
    ok_i = E["items"][ei_idx] == cands
    s = np.einsum("qd,qkd->qk", E["eu"][np.minimum(eu_idx, len(E["users"]) - 1)], E["ei"][ei_idx])
    s[~ok_u] = np.nan; s[~ok_i] = np.nan
    s = s.astype(np.float32)
    new[f"emb_{nm}"] = s.ravel(); new_rank[f"emb_{nm}_rank"] = rank_in_q(np.nan_to_num(s, nan=-1e9)).ravel()
    print(f"embedding feature {nm}: users found {ok_u.mean()*100:.1f}%, items found {ok_i.mean()*100:.1f}%")

cols = list(df.columns)
assert not any(c.startswith("emb_") for c in cols), "base table already has emb_ columns"
i = cols.index("seq_last5_norm") + 1; cols[i:i] = list(new)
j = cols.index("seq_last5_norm_rank") + 1; cols[j:j] = list(new_rank)
out = pd.concat([df, pd.DataFrame({**new, **new_rank}, index=df.index)], axis=1)[cols]
out.to_parquet(args.out, index=False)
print(f"saved {args.out}: {out.shape[1] - 4} columns")
