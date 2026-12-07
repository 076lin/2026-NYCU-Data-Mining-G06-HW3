"""Case studies for the report (main method = group C logistic ranker), from saved per-question ranks.
No model is re-run. Picks test questions of three kinds and prints the user's recent liked games and tags:
  W1  warm, niche answer (10-99 history reviews): logistic ranks it top-2, LightGBM (A) and MostPop do not
  C1  cold, answer released > 30 days before the question: logistic top-2, Newest and logistic-without-tags > 20
  C2  cold loss: logistic > 20 while Newest and logistic-without-tags are top-3
Usage: python summary/cases.py <HW3 dir>   -> summary/slices/cases.txt"""
import sys

import numpy as np
import pandas as pd

H = sys.argv[1]
S = f"{H}/eda/splits"
games = pd.read_csv(f"{H}/eda/processed/games_clean.csv", usecols=["app_id", "title", "date_release", "tags", "tag_source"])
games = games.set_index("app_id")
games["tags"] = games.tags.fillna("")


def tags(app, k=6):
    t = games.tags.get(app, "")
    return "|".join(str(t).split("|")[:k]) if t else "(no tags)"


def rank_frame(path, cols, q):
    d = pd.read_csv(path)
    d = d[d.split == "test"].set_index("user_id").reindex(q.user_id)
    return d[cols].reset_index(drop=True)


qw = pd.read_csv(f"{S}/test_questions.csv")
rw = rank_frame(f"{H}/logistic_warm/logistic_warm/results_warm/question_ranks.csv",
                ["rank_MostPop", "rank_RecentPop30", "rank_Selected_Logistic"], qw)
rw["rank_LightGBM_A"] = np.load(f"{H}/lightGCN/results_new/rerank_test/final_ranks.npy")
w = pd.concat([qw.drop(columns="candidates"), rw], axis=1)
qc = pd.read_csv(f"{S}/test_cold_questions.csv")
rc = rank_frame(f"{H}/logistic_cold/logistic_cold/results_cold/question_ranks.csv",
                ["rank_Newest", "rank_Full_Logistic", "rank_No_Tags_Genres_Logistic"], qc)
c = pd.concat([qc.drop(columns="candidates"), rc], axis=1)
c["age"] = (pd.to_datetime(c.answer_date) - pd.to_datetime(games.date_release.reindex(c.answer_app_id).values)).dt.days

pick = {
    "W1": w[(w.answer_hist_count.between(10, 99)) & (w.rank_Selected_Logistic <= 2) & (w.rank_LightGBM_A > 20)
            & (w.rank_MostPop > 50)],
    "C1": c[(c.age > 30) & (c.rank_Full_Logistic <= 2) & (c.rank_Newest > 20) & (c.rank_No_Tags_Genres_Logistic > 20)],
    "C2": c[(c.rank_Full_Logistic > 20) & (c.rank_Newest <= 3) & (c.rank_No_Tags_Genres_Logistic <= 3)],
}
counts = {k: len(v) for k, v in pick.items()}
# within each kind take the question whose answer game is most common in that kind (a typical, not a one-off case)
chosen = {}
for k, v in pick.items():
    top = v.answer_app_id.value_counts().index[0]
    chosen[k] = v[v.answer_app_id == top].iloc[0]

users = {r.user_id for r in chosen.values()}
hist = []
for f in ("train.csv", "valid.csv"):
    for ch in pd.read_csv(f"{S}/{f}", usecols=["user_id", "app_id", "date", "is_recommended"], chunksize=5_000_000):
        hist.append(ch[ch.user_id.isin(users)])
hist = pd.concat(hist)

out = [f"questions of each kind (test): {counts}", ""]
for k, r in chosen.items():
    h = hist[(hist.user_id == r.user_id) & (hist.date < ("2022-07-01"))].sort_values("date", ascending=False)
    pos, neg = h[h.is_recommended], h[~h.is_recommended]
    out.append(f"== {k}  user {r.user_id}  answer {r.answer_app_id} {games.title.get(r.answer_app_id)}  date {r.answer_date}")
    out.append("   ranks: " + ", ".join(f"{col[5:]}={int(r[col])}" for col in r.index if col.startswith("rank_")))
    out.append(f"   answer history reviews {r.answer_hist_count}; released {games.date_release.get(r.answer_app_id)};"
               f" tag source {games.tag_source.get(r.answer_app_id)}; answer tags: {tags(r.answer_app_id)}")
    out.append(f"   user: {len(pos)} liked, {len(neg)} disliked in visible history; 10 most recent liked games:")
    ans = set(str(games.tags.get(r.answer_app_id, "")).split("|")) - {""}
    for a in pos.app_id.head(10):
        shared = ans & (set(str(games.tags.get(a, "")).split("|")) - {""})
        out.append(f"     - {games.title.get(a)} | {tags(a, 5)} | shared tags with answer: {len(shared)}")
    out.append("")
text = "\n".join(out)
print(text)
open(f"{H}/summary/slices/cases.txt", "w", encoding="utf-8").write(text)
