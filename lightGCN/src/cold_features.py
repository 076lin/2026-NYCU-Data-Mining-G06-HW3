"""COLD questions (answer and all 99 candidates have 0 reviews before the period start t0): add two feature groups
to the warm feature table built by rerank_features.py (--base) for the same questions:
  age_days  answer date (= the moment of recommending) - date_release (games_clean). The release date is public at that
            time. NOT first_available_date (it uses the first review, which can fall after t0 for cold games).
  tag_      cosine similarity between the candidate's tags and the user's tag profile (games he reviewed before t0):
            all liked, liked in the last 365 days, last 5 liked, disliked, liked - disliked
Helper columns (prefix only_, never fed to LightGBM; ranked alone as baselines / checks):
  only_newest         newest first (-age_days)
  only_mix_tau<N>     tag similarity x newness weight exp(-age / N days)
  only_probe_ntags_*  number of tags of the candidate (shortcut check: SteamSpy-backfilled games carry up to 20
                      player-voted tags, so tag count tracks later popularity)
Candidate tags are truncated to the top --K tags (tag_rank) and restricted to the Kaggle tag vocabulary, so that
"how many tags" can't leak through the similarity scores. User profiles use all tags of the history games.
Usage: cold_features.py --base warm_features.parquet --cache C --eda E --questions Q --t0 YYYY-MM-DD --K 3 --out F.parquet"""
import argparse
import numpy as np
import pandas as pd
import scipy.sparse as sp

p = argparse.ArgumentParser()
p.add_argument("--cache"); p.add_argument("--eda"); p.add_argument("--questions"); p.add_argument("--t0")
p.add_argument("--K", type=int, default=3); p.add_argument("--out"); p.add_argument("--base")
args = p.parse_args()
EPOCH = pd.Timestamp("1970-01-01")
t0 = (pd.Timestamp(args.t0) - EPOCH).days

# ---- questions -> long table (qid, user, app, label, answer day)
q = pd.read_csv(args.questions)
cand = np.array([np.array(c.split("|"), dtype=np.int64) for c in q.candidates])          # Q x 100
Q = len(q)
df = pd.DataFrame({"qid": np.repeat(np.arange(Q), 100), "user_id": np.repeat(q.user_id.values, 100),
                   "app_id": cand.ravel()})
df["label"] = (df.app_id.values == np.repeat(q.answer_app_id.values, 100)).astype(np.int8)
ans_day = np.repeat(((pd.to_datetime(q.answer_date) - EPOCH).dt.days).values, 100)

# ---- games, tags
g = pd.read_csv(f"{args.eda}/processed/games_clean.csv", usecols=["app_id", "date_release"])
rel = (pd.to_datetime(g.date_release) - EPOCH).dt.days
rel = pd.Series(rel.values, index=g.app_id.values)
vocab = pd.read_csv(f"{args.eda}/processed/tag_vocab.csv")
vocab = vocab[vocab.in_kaggle_vocab].tag.tolist(); tix = {t: i for i, t in enumerate(vocab)}; T = len(vocab)
gt = pd.read_csv(f"{args.eda}/processed/game_tags.csv")
gt = gt[gt.tag.isin(tix)].copy(); gt["t"] = gt.tag.map(tix)
gt["r"] = gt.groupby("app_id").tag_rank.rank(method="first")                             # rank within Kaggle-vocab tags
apps = np.union1d(g.app_id.values, gt.app_id.unique()); aix = pd.Series(np.arange(len(apps)), index=apps)
def tagmat(sub):
    return sp.csr_matrix((np.ones(len(sub)), (aix[sub.app_id].values, sub.t.values)), shape=(len(apps), T))
G_full = tagmat(gt); G_k = tagmat(gt[gt.r <= args.K])
idf = np.log(len(apps) / (np.asarray(G_full.sum(0)).ravel() + 1)) + 1
def l2(M):
    n = np.sqrt(np.asarray(M.multiply(M).sum(1)).ravel()); n[n == 0] = 1
    return sp.diags(1 / n) @ M
Gf = l2(G_full @ sp.diags(idf)); Gk = l2(G_k @ sp.diags(idf))

# ---- reviews before t0
u = np.load(f"{args.cache}/user_id.npy"); a = np.load(f"{args.cache}/app_id.npy")
d = np.load(f"{args.cache}/date.npy"); y = np.load(f"{args.cache}/is_recommended.npy")
h = d < t0
ha, hd, hy, hu = a[h], d[h], y[h], u[h]
inA = np.isin(ha, apps)

# user profiles (question users only)
us = np.unique(q.user_id.values); uix = pd.Series(np.arange(len(us)), index=us)
qm = np.isin(hu, us) & inA
def prof(mask):
    m = qm & mask
    M = sp.csr_matrix((np.ones(m.sum()), (uix[hu[m]].values, aix[ha[m]].values)), shape=(len(us), len(apps)))
    return l2(M @ Gf)
P_like = prof(hy); P_dis = prof(~hy); P_365 = prof(hy & (hd >= t0 - 365))
# last 5 liked games
lk = pd.DataFrame({"u": hu[qm & hy], "a": ha[qm & hy], "d": hd[qm & hy]}).sort_values(["u", "d"])
lk5 = lk.groupby("u").tail(5)
P_last5 = l2(sp.csr_matrix((np.ones(len(lk5)), (uix[lk5.u].values, aix[lk5.a].values)), shape=(len(us), len(apps))) @ Gf)

ui = uix[df.user_id].values
ci = aix.reindex(df.app_id.values).fillna(-1).astype(int).values
assert (ci >= 0).all()
C = Gk[ci]
cos = lambda P: np.asarray(P[ui].multiply(C).sum(1)).ravel()
df["tag_cos_all"] = cos(P_like); df["tag_cos_365"] = cos(P_365); df["tag_cos_last5"] = cos(P_last5)
df["tag_cos_disliked"] = cos(P_dis); df["tag_cos_diff"] = df.tag_cos_all - df.tag_cos_disliked
nk = np.asarray(G_k[ci].sum(1)).ravel()

# age: answer date - release date
r = rel.reindex(df.app_id.values).values
df["age_days"] = ans_day - r
df["only_newest"] = -df.age_days.fillna(1e5)
for tau in (7, 30, 90, 365):
    df[f"only_mix_tau{tau}"] = df.tag_cos_all * np.exp(-np.clip(df.age_days.fillna(1e5), 0, None) / tau)
df["only_probe_ntags_k"] = nk; df["only_probe_ntags_full"] = np.asarray(G_full[ci].sum(1)).ravel()

base = pd.read_parquet(args.base)
assert (base.qid.values == df.qid.values).all() and (base.app_id.values == df.app_id.values).all() and (base.label.values == df.label.values).all()
df = pd.concat([base, df.drop(columns=["qid", "user_id", "app_id", "label"])], axis=1)
df.to_parquet(args.out, index=False)
A = df[df.label == 1]; N = df[df.label == 0]
print(f"{args.out}: {Q} questions, {sum(not c.startswith('only_') for c in df.columns) - 4} features (+ helper columns), K={args.K}")
print(f"  answers: age<0 {np.mean(A.age_days < 0):.1%}, age<=30 {np.mean(A.age_days <= 30):.1%}; negatives age<=30 {np.mean(N.age_days <= 30):.1%}")
print(f"  top-K tag count: answers {A.only_probe_ntags_k.mean():.2f}, negatives {N.only_probe_ntags_k.mean():.2f}; "
      f"zero tags answers {np.mean(A.only_probe_ntags_k == 0):.1%}, negatives {np.mean(N.only_probe_ntags_k == 0):.1%}")
