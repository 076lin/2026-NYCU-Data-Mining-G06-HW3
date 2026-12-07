"""Build the training set for one stage and print coverage stats.
  valid stage (default): history = date < 2022-01-01, users = valid question users + random others
  test  stage          : history = date < 2022-07-01, users = test  question users + random others
Usage: prep_valid.py <cache> <splits> <out.npz> [n_other] [valid|test]
Output: npz with a user subsample (all valid question users + random others), item index, liked/disliked pairs."""
import sys
import numpy as np
import pandas as pd

C, S, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
N_OTHER = int(sys.argv[4]) if len(sys.argv) > 4 else 300_000
STAGE = sys.argv[5] if len(sys.argv) > 5 else "valid"
T0 = {"valid": "2022-01-01", "test": "2022-07-01"}[STAGE]
VALID_START = (pd.Timestamp(T0) - pd.Timestamp("1970-01-01")).days   # = start of the evaluated period
rng = np.random.default_rng(2026)

u = np.load(f"{C}/user_id.npy"); a = np.load(f"{C}/app_id.npy")
d = np.load(f"{C}/date.npy"); y = np.load(f"{C}/is_recommended.npy")
h = d < VALID_START
u, a, d, y = u[h], a[h], d[h], y[h]
print(f"history rows {len(u):,}, liked {y.mean()*100:.1f}%")

q = pd.read_csv(f"{S}/{STAGE}_questions.csv")
qu = q.user_id.values
pos_cnt = np.bincount(u[y], minlength=u.max() + 1)
neg_cnt = np.bincount(u[~y], minlength=u.max() + 1)

# coverage of not-recommended reviews
for name, users in [("valid question users", qu), ("all users with >=10 liked", np.where(pos_cnt >= 10)[0])]:
    nc = neg_cnt[users]
    print(f"{name.replace('valid', STAGE)}: n={len(users):,}  has>=1 disliked {np.mean(nc>=1)*100:.1f}%  >=3 {np.mean(nc>=3)*100:.1f}%  "
          f"median disliked {np.median(nc):.0f}  mean {nc.mean():.2f}  disliked share of reviews {nc.sum()/(nc.sum()+pos_cnt[users].sum())*100:.1f}%")

# user subsample: question users + random users with >=5 liked
cand = np.setdiff1d(np.where(pos_cnt >= 5)[0], qu)
others = rng.choice(cand, min(N_OTHER, len(cand)), replace=False)
keep_u = np.union1d(qu, others)
m = np.isin(u, keep_u)
u, a, d, y = u[m], a[m], d[m], y[m]
# items: every game seen in history by the subsample + every valid candidate
cands = np.unique(np.concatenate([np.array(c.split("|"), dtype=np.int64) for c in q.candidates]))
items = np.union1d(np.unique(a), cands)
uidx = np.searchsorted(keep_u, u); iidx = np.searchsorted(items, a)
print(f"subsample: users {len(keep_u):,}, items {len(items):,}, rows {len(u):,} (liked {y.sum():,}, disliked {(~y).sum():,})")
print(f"{STAGE} candidates missing from subsample history: {np.mean(~np.isin(cands, a))*100:.1f}% of {len(cands):,}")

# popularity baselines from FULL history (not the subsample)
fu = np.load(f"{C}/date.npy") < VALID_START
fa = np.load(f"{C}/app_id.npy")[fu]; fd = np.load(f"{C}/date.npy")[fu]
pop_all = pd.Series(fa).value_counts()
recent = fd >= VALID_START - 184        # last ~6 months before the period start
pop_recent = pd.Series(fa[recent]).value_counts()

np.savez(OUT, users=keep_u, items=items, uidx=uidx.astype(np.int32), iidx=iidx.astype(np.int32),
         date=d, liked=y, pop_all_id=pop_all.index.values, pop_all=pop_all.values,
         pop_recent_id=pop_recent.index.values, pop_recent=pop_recent.values)
print("saved", OUT)
