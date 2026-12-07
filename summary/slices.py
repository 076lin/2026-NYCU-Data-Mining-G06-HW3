"""Slice analysis and paired bootstrap CIs from the per-question answer ranks the three groups already saved.
No model is re-run. Test questions only.

  python summary/slices.py <HW3 dir>

Inputs
  eda/splits/test_questions.csv, test_cold_questions.csv     question order, answer, answer_hist_count, n_hist_pos
  eda/processed/games_clean.csv                               date_release, tag_source, n_tags (all tags, incl. SteamSpy)
  A: lightGCN/results_new/{rerank_test,lgcn_test,cold_K3/test,cold_K1/test}/*_ranks.npy   (question-file row order)
  B: steam_hw3_eda_new/results/{temporal,tags,cold_recency}/test_*answer_ranks.csv         (joined on user_id)
  C: logistic_{warm,cold}/.../question_ranks.csv, split == test                            (joined on user_id)
Outputs (summary/slices/)
  {warm,cold}_overall.csv   recomputed metrics, to check against each group's reported numbers
  {warm,cold}_slices.csv    HR@10 / NDCG@10 / MRR per slice x method
  {warm,cold}_deltas.csv    NDCG@10 difference of fixed method pairs per slice, paired bootstrap 95% CI
Bootstrap: resample questions with replacement, 1,000 times, percentile CI (same as eda/scripts/evaluate.py)."""
import os
import sys

import numpy as np
import pandas as pd

H = sys.argv[1]
OUT = f"{H}/summary/slices"
os.makedirs(OUT, exist_ok=True)
A = f"{H}/lightGCN/results_new"
B = f"{H}/steam_hw3_eda_new/results"
SEED = 2026


def ndcg(r):
    return np.where(r <= 10, 1 / np.log2(r + 1), 0.0)


def metrics(r):
    return {"HR@10": (r <= 10).mean(), "NDCG@10": ndcg(r).mean(), "MRR": (1 / r).mean(), "n": len(r)}


def boot(diff, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), (n_boot, len(diff)))
    b = diff[idx].mean(1)
    return diff.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def by_user(q, path, cols, split=None):
    d = pd.read_csv(path)
    if split is not None:
        d = d[d.split == split]
    assert d.user_id.is_unique and len(d) == len(q), path
    d = d.set_index("user_id").reindex(q.user_id)
    assert d[cols].notna().all().all(), path
    return {c: d[c].to_numpy().astype(int) for c in cols}


games = pd.read_csv(f"{H}/eda/processed/games_clean.csv", usecols=["app_id", "date_release", "tag_source", "n_tags"])
games = games.set_index("app_id")
rel = pd.to_datetime(games.date_release)


def answer_info(q):
    q = q.copy()
    q["age"] = (pd.to_datetime(q.answer_date) - rel.reindex(q.answer_app_id).values).dt.days
    q["tag_source"] = games.tag_source.reindex(q.answer_app_id).fillna("none").values
    return q


def ntags_probe(q):
    """Shortcut probe: rank candidates by how many tags they carry (random tie-break)."""
    rng = np.random.default_rng(SEED)
    nt = games.n_tags.fillna(0)
    ranks = np.empty(len(q), dtype=int)
    for i, (cands, ans) in enumerate(zip(q.candidates, q.answer_app_id)):
        c = np.array(cands.split("|"), dtype=np.int64)
        s = nt.reindex(c).fillna(0).to_numpy() + rng.random(100) * 1e-3
        ranks[i] = (s > s[c == ans][0]).sum() + 1
    return ranks


def run(name, q, R, slices, pairs):
    over = pd.DataFrame([{"method": m, **metrics(r)} for m, r in R.items()])
    over.to_csv(f"{OUT}/{name}_overall.csv", index=False, float_format="%.4f")
    rows, drows = [], []
    for sname, labels in slices.items():
        for lab in pd.unique(labels[labels.notna()]):
            m = (labels == lab).to_numpy()
            for meth, r in R.items():
                rows.append({"slice": sname, "bucket": lab, "method": meth, **metrics(r[m])})
            for a, b in pairs:
                d, lo, hi = boot(ndcg(R[a][m]) - ndcg(R[b][m]))
                drows.append({"slice": sname, "bucket": lab, "n": int(m.sum()), "method": a, "reference": b,
                              "delta_ndcg": d, "ci_low": lo, "ci_high": hi, "significant": not (lo <= 0 <= hi)})
    for a, b in pairs:
        d, lo, hi = boot(ndcg(R[a]) - ndcg(R[b]))
        drows.append({"slice": "all", "bucket": "all", "n": len(q), "method": a, "reference": b,
                      "delta_ndcg": d, "ci_low": lo, "ci_high": hi, "significant": not (lo <= 0 <= hi)})
    pd.DataFrame(rows).to_csv(f"{OUT}/{name}_slices.csv", index=False, float_format="%.4f")
    pd.DataFrame(drows).to_csv(f"{OUT}/{name}_deltas.csv", index=False, float_format="%.4f")
    print(f"\n===== {name}: overall")
    print(over.to_string(index=False, float_format="%.4f"))
    return pd.DataFrame(rows), pd.DataFrame(drows)


# ---------------------------------------------------------------- warm
qw = answer_info(pd.read_csv(f"{H}/eda/splits/test_questions.csv"))
Rw = {
    "Random": np.load(f"{A}/rerank_test/random_ranks.npy"),
    "MostPop": np.load(f"{A}/rerank_test/mostpop_ranks.npy"),
    "RecentPop30": np.load(f"{A}/rerank_test/recent30_ranks.npy"),
    "ItemKNN(A)": np.load(f"{A}/rerank_test/itemknn_top20_ranks.npy"),
    "LightGCN": np.load(f"{A}/rerank_test/lgcn_std_alone_ranks.npy"),
    "LightGCN+othersNeg": np.load(f"{A}/rerank_test/lgcn_disliked_alone_ranks.npy"),
    "LightGBM_noLightGCN": np.load(f"{A}/rerank_test/final_no_emb_ranks.npy"),
    "LightGBM_final": np.load(f"{A}/rerank_test/final_ranks.npy"),
}
assert all(len(v) == len(qw) for v in Rw.values())
b1 = by_user(qw, f"{B}/temporal/test_answer_ranks.csv", ["rank_itemknn", "rank_itemknn_temporal"])
b2 = by_user(qw, f"{B}/tags/test_warm_answer_ranks.csv", ["rank_itemknn", "rank_steamspy_backfilled"])
assert (b1["rank_itemknn"] == b2["rank_itemknn"]).all()
Rw["ItemKNN(B)"] = b1["rank_itemknn"]
Rw["ItemKNN(B)+tags"] = b2["rank_steamspy_backfilled"]
Rw["HGB_temporal(B)"] = b1["rank_itemknn_temporal"]
c = by_user(qw, f"{H}/logistic_warm/logistic_warm/results_warm/question_ranks.csv", ["rank_Selected_Logistic"], split="test")
Rw["Logistic(C)"] = c["rank_Selected_Logistic"]

hc = qw.answer_hist_count
warm_slices = {
    "answer_history_reviews": pd.Series(np.select([hc < 100, hc < 1000, hc < 10000], ["10-99", "100-999", "1k-9.9k"], "10k+")),
    "user_history_positives": pd.Series(np.select([qw.n_hist_pos < 15, qw.n_hist_pos < 25, qw.n_hist_pos < 50],
                                                  ["10-14", "15-24", "25-49"], "50+")),
    "answer_age_days": pd.Series(np.select([qw.age <= 90, qw.age <= 365], ["<=90", "91-365"], ">365")),
    "answer_month": pd.Series(np.where(pd.to_datetime(qw.answer_date).dt.month <= 9, "Jul-Sep", "Oct-Dec")),
    "answer_tag_source": qw.tag_source,
    "answer_released_by_question_date": pd.Series(np.where(qw.age >= 0, "released", "not yet (early access)")),
}
warm_pairs = [("LightGBM_final", "LightGCN+othersNeg"), ("LightGBM_final", "RecentPop30"), ("LightGBM_final", "MostPop"),
              ("Logistic(C)", "RecentPop30"), ("HGB_temporal(B)", "ItemKNN(B)"), ("ItemKNN(B)+tags", "ItemKNN(B)"),
              ("LightGBM_final", "Logistic(C)"), ("LightGBM_final", "HGB_temporal(B)")]
run("warm", qw, Rw, warm_slices, warm_pairs)

# ---------------------------------------------------------------- cold
qc = answer_info(pd.read_csv(f"{H}/eda/splits/test_cold_questions.csv"))
K3, K1 = f"{A}/cold_K3/test", f"{A}/cold_K1/test"
Rc = {
    "Random": np.load(f"{K3}/random_ranks.npy"),
    "Newest(A)": np.load(f"{K3}/newest_ranks.npy"),
    "TagCountProbe": ntags_probe(qc),
    "TagOnly_top3(A)": np.load(f"{K3}/tag_alone_ranks.npy"),
    "TagxRecency_tau7_top3(A)": np.load(f"{K3}/mix_tau7_ranks.npy"),
    "LightGBM+age(A)": np.load(f"{K3}/cold_no_tag_ranks.npy"),
    "LightGBM+age+tag_top3(A)": np.load(f"{K3}/cold_final_ranks.npy"),
    "LightGBM+age+tag_top1(A)": np.load(f"{K1}/cold_final_ranks.npy"),
}
# the K1 run retrains its own "+age" model (same features, different tie-break draws); pair K1 with it
Rc["LightGBM+age_K1run(A)"] = np.load(f"{K1}/cold_no_tag_ranks.npy")
bc = by_user(qc, f"{B}/cold_recency/test_answer_ranks.csv",
             ["rank_steamspy_tags", "rank_newest_first", "rank_recency_clipped", "rank_recency_plus_steamspy_tags"])
bt = by_user(qc, f"{B}/tags/test_cold_answer_ranks.csv", ["rank_kaggle_only"])
Rc["TagOnly_kaggle(B)"] = bt["rank_kaggle_only"]
Rc["TagOnly_full(B)"] = bc["rank_steamspy_tags"]
Rc["RecencyClipped(B)"] = bc["rank_recency_clipped"]
Rc["Recency+16xTag_full(B)"] = bc["rank_recency_plus_steamspy_tags"]
cc = by_user(qc, f"{H}/logistic_cold/logistic_cold/results_cold/question_ranks.csv",
             ["rank_Newest", "rank_No_Tags_Genres_Logistic", "rank_Full_Logistic"], split="test")
Rc["Newest(C)"] = cc["rank_Newest"]
Rc["Logistic_noTags(C)"] = cc["rank_No_Tags_Genres_Logistic"]
Rc["Logistic_full(C)"] = cc["rank_Full_Logistic"]

top10 = qc.answer_app_id.value_counts().head(10).index
cold_slices = {
    "answer_tag_source": qc.tag_source,
    "answer_age_days": pd.Series(np.select([qc.age < 0, qc.age <= 30], ["<0 (released later)", "0-30"], ">30")),
    "answer_is_top10_game": pd.Series(np.where(qc.answer_app_id.isin(top10), "top10 games", "other games")),
    "answer_released_by_question_date": pd.Series(np.where(qc.age >= 0, "released", "not yet (early access)")),
}
cold_pairs = [("LightGBM+age+tag_top3(A)", "LightGBM+age(A)"), ("LightGBM+age+tag_top1(A)", "LightGBM+age_K1run(A)"),
              ("Recency+16xTag_full(B)", "RecencyClipped(B)"), ("Logistic_full(C)", "Logistic_noTags(C)"),
              ("LightGBM+age+tag_top3(A)", "Newest(A)"), ("Recency+16xTag_full(B)", "Newest(A)"),
              ("Logistic_full(C)", "Newest(A)"), ("Logistic_full(C)", "LightGBM+age+tag_top3(A)")]
run("cold", qc, Rc, cold_slices, cold_pairs)
print("\ncold answer tag source:", qc.tag_source.value_counts().to_dict())
print("cold top10 answer share:", round(qc.answer_app_id.isin(top10).mean(), 3))
