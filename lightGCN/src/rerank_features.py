"""Build reranking features for every (question, candidate) pair.

Everything is computed from reviews dated BEFORE t0 (period start) only:
  valid stage: t0 = 2022-01-01, questions = valid_questions.csv
  test  stage: t0 = 2022-07-01, questions = test_questions.csv
Output: parquet with one row per (question, candidate): qid, user_id, app_id, label, features...

Feature groups (prefix = group name, used for ablations):
  pop_   game popularity: review counts in the last 7/30/90/180/365 days and all history, trends, game age
  user_  user activity: number of liked / disliked reviews, selectivity, days since last review
  knn_   ItemKNN: cosine similarity (co-liked by the same users) between the candidate and the user's liked games
  neg_   negative reviews: similarity between the candidate and the games the USER did NOT recommend,
         and the candidate's own not-recommended rate
  emb_   (optional) dot products from saved LightGCN / MF embeddings
"""
import argparse, time
import numpy as np
import pandas as pd
import scipy.sparse as sp

p = argparse.ArgumentParser()
p.add_argument("--cache"); p.add_argument("--questions"); p.add_argument("--t0"); p.add_argument("--out")
p.add_argument("--emb", nargs="*", default=[], help="name=path.npz (users, items, eu, ei) from train_eval.py --save_emb")
args = p.parse_args()
T = time.time()
def log(*a): print(f"[{time.time()-T:6.0f}s]", *a, flush=True)

EPOCH = pd.Timestamp("1970-01-01")
t0 = (pd.Timestamp(args.t0) - EPOCH).days
u = np.load(f"{args.cache}/user_id.npy"); a = np.load(f"{args.cache}/app_id.npy")
d = np.load(f"{args.cache}/date.npy"); y = np.load(f"{args.cache}/is_recommended.npy")
h = d < t0
u, a, d, y = u[h], a[h], d[h], y[h]
log(f"history rows {len(u):,}")

q = pd.read_csv(args.questions)
Q = len(q)
cands = np.array([np.array(c.split("|"), dtype=np.int64) for c in q.candidates])      # Q x 100
items = np.union1d(np.unique(a), np.unique(cands))
I = len(items)
ai = np.searchsorted(items, a); ci = np.searchsorted(items, cands)

# ---------------- pop_: game statistics (history only, windows end at t0) ----------------
feat = {}
def per_item(mask): return np.bincount(ai[mask], minlength=I).astype(np.float32)
cnt_all = per_item(np.ones(len(a), bool)); neg_all = per_item(~y)
for w in [7, 30, 90, 180, 365]:
    feat[f"pop_cnt{w}"] = per_item(d >= t0 - w)
feat["pop_cnt_all"] = cnt_all
feat["pop_pos365"] = per_item((d >= t0 - 365) & y)
feat["pop_trend30_365"] = feat["pop_cnt30"] / (feat["pop_cnt365"] / 12 + 1)
feat["pop_trend90_365"] = feat["pop_cnt90"] / (feat["pop_cnt365"] / 4 + 1)
feat["pop_trend365_all"] = feat["pop_cnt365"] / (cnt_all + 1)
first = np.full(I, t0, np.int64); np.minimum.at(first, ai, d)
last = np.full(I, -10**6, np.int64); np.maximum.at(last, ai, d)
feat["pop_age_days"] = (t0 - first).astype(np.float32)
feat["pop_days_since_last"] = (t0 - last).astype(np.float32)
feat["neg_item_rate"] = (neg_all + 1) / (cnt_all + 7)               # smoothed not-recommended rate
feat["neg_item_rate365"] = (per_item((d >= t0 - 365) & ~y) + 1) / (feat["pop_cnt365"] + 7)
item_feats = {k: v[ci] for k, v in feat.items()}                     # Q x 100 each
log("pop features done")

# ---------------- user_: question users' histories ----------------
qu = q.user_id.values
order = np.argsort(qu); qus = qu[order]
mu = np.isin(u, qu)
hu, ha, hd, hy = u[mu], ai[mu], d[mu], y[mu]
pos_of = np.searchsorted(qus, hu); qidx_of_row = order[pos_of]     # question index of every history row
user = pd.DataFrame({"q": qidx_of_row, "i": ha, "d": hd, "y": hy})
g = user.groupby("q")
uf = pd.DataFrame(index=np.arange(Q))
uf["user_n_liked"] = g.y.sum()
uf["user_n_disliked"] = g.y.apply(lambda s: (~s).sum())
uf["user_dis_rate"] = (uf.user_n_disliked + 0.15) / (uf.user_n_liked + uf.user_n_disliked + 1)
uf["user_days_since_last"] = t0 - g.d.max()
uf["user_days_since_first"] = t0 - g.d.min()
uf["user_n_365"] = g.d.apply(lambda s: (s >= t0 - 365).sum())
uf = uf.fillna(0).astype(np.float32)
liked = user[user.y].sort_values(["q", "d"]); disliked = user[~user.y]
L = liked.groupby("q").i.apply(np.array).reindex(range(Q))
Ld = liked.groupby("q").d.apply(np.array).reindex(range(Q))
Dz = disliked.groupby("q").i.apply(np.array).reindex(range(Q))
log("user features done")

# ---------------- knn_ / neg_: item-item cosine on co-liked users (all history users) ----------------
need = np.unique(ci)                                                   # candidate items only
row_of = np.full(I, -1, np.int64); row_of[need] = np.arange(len(need))

def cosine_rows(mask, tag):
    """rows = candidate items, cols = all items: cosine similarity over users who liked both (reviews in mask)"""
    users_m, lu_idx = np.unique(u[mask], return_inverse=True)
    X = sp.csr_matrix((np.ones(mask.sum(), np.float32), (lu_idx, ai[mask])), shape=(len(users_m), I))
    X.sum_duplicates(); X.data[:] = 1
    norm = np.sqrt(np.asarray(X.sum(0)).ravel()) + 1e-6
    Xc = X.tocsc(); G = np.zeros((len(need), I), np.float16); CH = 1000
    for s in range(0, len(need), CH):
        ch = need[s:s + CH]
        R = (Xc[:, ch].T @ X).toarray(); R /= norm[ch][:, None] * norm[None, :]
        R[np.arange(len(ch)), ch] = 0; G[s:s + CH] = R
    log(f"similarity matrix ({tag}) done")
    return G

G = cosine_rows(y, "all history")
Gr = cosine_rows(y & (d >= t0 - 365), "last 365 days")

# seq_: transitions "liked j, and the user's NEXT liked game was c" (all history users, time order)
o = np.lexsort((d[y], u[y])); su, si = u[y][o], ai[y][o]
nx = su[1:] == su[:-1]
Tm = sp.csr_matrix((np.ones(nx.sum(), np.float32), (si[:-1][nx], si[1:][nx])), shape=(I, I)); Tm.sum_duplicates()
outdeg = np.asarray(Tm.sum(1)).ravel() + 1
log("transition matrix done")
kth = {k: -np.sort(-G.astype(np.float32), axis=1)[:, k - 1] for k in (20, 100)}   # k-th neighbour similarity per candidate

names = ["knn_sum", "knn_mean", "knn_max", "knn_top20_sum", "knn_top100_sum", "knn_last10_sum", "knn_last10_max",
         "knn_decay_sum", "neg_sum", "neg_mean", "neg_max", "neg_top20_sum", "neg_diff_mean",
         "knnr_sum", "knnr_max", "knnr_last10_sum", "seq_last1", "seq_last5_sum", "seq_last5_max", "seq_last5_norm"]
UI = {n: np.zeros((Q, 100), np.float32) for n in names}
for k in range(Q):
    r = row_of[ci[k]]
    l = L[k] if isinstance(L[k], np.ndarray) else np.array([], np.int64)
    if len(l):
        Sr = Gr[r][:, l].astype(np.float32)
        UI["knnr_sum"][k] = Sr.sum(1); UI["knnr_max"][k] = Sr.max(1); UI["knnr_last10_sum"][k] = Sr[:, -10:].sum(1)
        l5 = l[-5:]
        Tq = Tm[l5][:, ci[k]].toarray()                                     # 5 x 100 transition counts
        UI["seq_last1"][k] = Tq[-1]; UI["seq_last5_sum"][k] = Tq.sum(0); UI["seq_last5_max"][k] = Tq.max(0)
        UI["seq_last5_norm"][k] = (Tq / outdeg[l5][:, None]).sum(0)
        S = G[r][:, l].astype(np.float32)                                  # 100 x n_liked
        UI["knn_sum"][k] = S.sum(1); UI["knn_mean"][k] = S.mean(1); UI["knn_max"][k] = S.max(1)
        for kk in (20, 100):
            UI[f"knn_top{kk}_sum"][k] = (S * (S >= kth[kk][r][:, None])).sum(1)
        S10 = S[:, -10:]; UI["knn_last10_sum"][k] = S10.sum(1); UI["knn_last10_max"][k] = S10.max(1)
        w = np.exp(-(t0 - Ld[k]) / 365.0); UI["knn_decay_sum"][k] = S @ w
    dz = Dz[k] if isinstance(Dz[k], np.ndarray) else np.array([], np.int64)
    if len(dz):
        N = G[r][:, dz].astype(np.float32)
        UI["neg_sum"][k] = N.sum(1); UI["neg_mean"][k] = N.mean(1); UI["neg_max"][k] = N.max(1)
        UI["neg_top20_sum"][k] = (N * (N >= kth[20][r][:, None])).sum(1)
    UI["neg_diff_mean"][k] = UI["knn_mean"][k] - UI["neg_mean"][k]
log("knn / negative-review features done")

# ---------------- emb_: optional saved embeddings ----------------
for spec in args.emb:
    nm, path = spec.split("=")
    E = np.load(path)
    eu_idx = np.searchsorted(E["users"], qu); ok_u = (eu_idx < len(E["users"])) & (E["users"][np.minimum(eu_idx, len(E["users"]) - 1)] == qu)
    ei_idx = np.searchsorted(E["items"], cands); ei_idx = np.minimum(ei_idx, len(E["items"]) - 1)
    ok_i = E["items"][ei_idx] == cands
    s = np.einsum("qd,qkd->qk", E["eu"][np.minimum(eu_idx, len(E["users"]) - 1)], E["ei"][ei_idx])
    s[~ok_u] = np.nan; s[~ok_i] = np.nan
    UI[f"emb_{nm}"] = s.astype(np.float32)
    log(f"embedding feature {nm}: users found {ok_u.mean()*100:.1f}%, items found {ok_i.mean()*100:.1f}%")

# ---------------- relative features within each question ----------------
def rank_in_q(x): return (np.argsort(np.argsort(-x, axis=1), axis=1) + 1).astype(np.float32)
rel = {}
for n in ["pop_cnt30", "pop_cnt365", "pop_cnt_all", "pop_trend30_365"]:
    rel[f"{n}_rank"] = rank_in_q(item_feats[n])
for n in ["knn_top20_sum", "knn_sum", "knn_decay_sum", "knnr_sum", "seq_last5_norm"] + [k for k in UI if k.startswith("emb_")]:
    rel[f"{n}_rank"] = rank_in_q(np.nan_to_num(UI[n], nan=-1e9))
rel["neg_sum_rank"] = rank_in_q(UI["neg_sum"])

# ---------------- assemble ----------------
df = pd.DataFrame({"qid": np.repeat(np.arange(Q), 100), "user_id": np.repeat(qu, 100), "app_id": cands.ravel(),
                   "label": (cands == q.answer_app_id.values[:, None]).ravel().astype(np.int8)})
for blk in (item_feats, UI, rel):
    for n, v in blk.items(): df[n] = v.ravel()
for n in uf.columns: df[n] = np.repeat(uf[n].values, 100)
assert (df.groupby("qid").label.sum() == 1).all()
df.to_parquet(args.out, index=False)
log(f"saved {args.out}: {df.shape[0]:,} rows, {df.shape[1] - 4} features")
