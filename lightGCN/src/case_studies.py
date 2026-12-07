"""Pick test questions for case studies: final reranker vs ItemKNN alone.
Refits the final reranker exactly like rerank_test.py (all valid questions, fixed rounds) to get full rankings."""
import argparse, json
import numpy as np
import pandas as pd
import lightgbm as lgb

p = argparse.ArgumentParser()
p.add_argument("--train_features", default="features/valid_emb.parquet")
p.add_argument("--test_features", default="features/test_emb.parquet")
p.add_argument("--cv_json", default="results/rerank_valid/rerank_emb.json")
p.add_argument("--cache", default="../eda/splits/_cache")
p.add_argument("--games", default="../eda/processed/games_clean.csv")
args = p.parse_args()
tr = pd.read_parquet(args.train_features); te = pd.read_parquet(args.test_features)
cv = json.load(open(args.cv_json))
cols = [c for c in tr.columns if c not in ("qid", "user_id", "app_id", "label")]
m = lgb.train(cv["params"], lgb.Dataset(tr[cols].values.astype(np.float32), tr.label.values, group=[100] * (tr.qid.max() + 1)),
              int(round(np.mean(cv["best_iters"]))))
te["score"] = m.predict(te[cols].values.astype(np.float32))
rng = np.random.default_rng(0)
te["r_final"] = te.groupby("qid").score.rank(ascending=False, method="first")
te["knn_tb"] = te.knn_top20_sum + rng.random(len(te)) * 1e-9
te["r_knn"] = te.groupby("qid").knn_tb.rank(ascending=False, method="first")
g = pd.read_csv(args.games, usecols=["app_id", "title", "date_release"]).set_index("app_id")
ans = te[te.label == 1].copy()
ans["gain"] = ans.r_knn - ans.r_final

# user history titles
C = args.cache; t0 = (pd.Timestamp("2022-07-01") - pd.Timestamp("1970-01-01")).days
u = np.load(f"{C}/user_id.npy"); a = np.load(f"{C}/app_id.npy"); d = np.load(f"{C}/date.npy"); y = np.load(f"{C}/is_recommended.npy")

def show(row, why):
    q = int(row.qid); uid = int(row.user_id)
    mk = (u == uid) & (d < t0)
    hist = pd.DataFrame({"app_id": a[mk], "d": d[mk], "rec": y[mk]}).sort_values("d")
    liked = hist[hist.rec].app_id.tail(5).map(lambda x: g.title.get(x, x)).tolist()
    disl = hist[~hist.rec].app_id.tail(3).map(lambda x: g.title.get(x, x)).tolist()
    top = te[te.qid == q].sort_values("score", ascending=False).head(5)
    print(f"\n### {why}  (question {q}, user {uid})")
    print(f"answer: {g.title.get(row.app_id, row.app_id)} (released {g.date_release.get(row.app_id, '?')})"
          f" | rank: final {int(row.r_final)}, ItemKNN {int(row.r_knn)}")
    print(f"history: {int(hist.rec.sum())} recommended / {int((~hist.rec).sum())} not; last liked: {liked}; last not-recommended: {disl}")
    a_row = te[(te.qid == q) & (te.label == 1)].iloc[0]
    print(f"answer features: reviews last 30d {a_row.pop_cnt30:.0f} (rank {a_row.pop_cnt30_rank:.0f}/100), all-time {a_row.pop_cnt_all:.0f}, "
          f"trend30/365 {a_row.pop_trend30_365:.2f}, ItemKNN top20 {a_row.knn_top20_sum:.3f}, "
          f"LightGCN(disliked-neg) rank {a_row.emb_lgcn_disliked_rank:.0f}, seq_last5 {a_row.seq_last5_sum:.0f}")
    print("final top-5:", [f"{g.title.get(x, x)}{' *' if l else ''}" for x, l in zip(top.app_id, top.label)])

np.random.seed(1)
wins = ans[(ans.r_final <= 3) & (ans.r_knn >= 40)]
print(f"questions where final ranks the answer top-3 but ItemKNN ranks it 40+: {len(wins)}")
# win driven by popularity trend vs by personalization (LightGCN / KNN)
w_trend = wins.sort_values("pop_cnt30_rank").iloc[0]
w_pers = ans[(ans.r_final <= 3) & (ans.r_knn >= 20) & (ans.pop_cnt30_rank >= 40)].sort_values("gain", ascending=False).iloc[0]
fail = ans[(ans.r_final >= 60)].sort_values("r_final", ascending=False).iloc[0]
show(w_trend, "WIN (recent trend)")
show(w_pers, "WIN (personal similarity, not a trending game)")
show(fail, "FAILURE")
print(f"\nfinal rank of answer: median {ans.r_final.median():.0f}; ItemKNN median {ans.r_knn.median():.0f}; "
      f"final better {np.mean(ans.r_final < ans.r_knn)*100:.1f}% / worse {np.mean(ans.r_final > ans.r_knn)*100:.1f}% of questions")
