"""Where does the "number of tags" shortcut on cold questions come from?
Checks the tag counts in our data against Steam's 5-20 tag range, and tests three explanations:
  (a) data-source artifact (Kaggle vs SteamSpy tags),
  (b) game age / era (old obscure games carry few tags; cold answers are brand-new games),
  (c) popularity at crawl time (2023 / 2026), i.e. information from after the test period.
Usage: python summary/tag_count_check.py <HW3 dir>"""
import json
import sys

import numpy as np
import pandas as pd

H = sys.argv[1]
P = f"{H}/eda/processed"
pd.set_option("display.width", 200)

g = pd.read_csv(f"{P}/games_clean.csv", usecols=["app_id", "title", "date_release", "is_software", "is_dlc_like",
                                                  "user_reviews", "n_interactions", "n_tags", "tag_source"])
g["n_tags"] = g.n_tags.fillna(0).astype(int)
g["year"] = pd.to_datetime(g.date_release).dt.year
cat = g[~g.is_software & ~g.is_dlc_like].copy()

# raw Kaggle metadata: tag counts before any processing
raw = {}
with open(f"{H}/eda/archive/games_metadata.json", encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        raw[d["app_id"]] = len(d["tags"])
cat["n_raw_kaggle"] = cat.app_id.map(raw).fillna(0).astype(int)
ss = json.load(open(f"{P}/steamspy_tags.json", encoding="utf-8"))["games"]
cat["n_steamspy"] = cat.app_id.astype(str).map(lambda a: len(ss[a]["tags"]) if a in ss else np.nan)


def bucket(n):
    return pd.cut(n, [-1, 0, 4, 19, 20], labels=["0", "1-4", "5-19", "20"])


print("== 1. catalogue (45,970 games): tag count used by the models, by tag source")
print(pd.crosstab(cat.tag_source, bucket(cat.n_tags), margins=True))
print("\n   raw Kaggle metadata tag count (before backfill), all catalogue games")
print(bucket(cat.n_raw_kaggle).value_counts().sort_index().to_dict())
print("   max raw Kaggle tags:", cat.n_raw_kaggle.max(), "| SteamSpy-sourced games' SteamSpy tag count:",
      cat.n_steamspy.dropna().astype(int).value_counts().sort_index().to_dict())

print("\n== 2. Kaggle-tagged games with 1-4 tags: Steam reviews at crawl (user_reviews) and release year")
k = cat[cat.tag_source == "kaggle"]
few = k[k.n_tags <= 4]
print("   n =", len(few), "| median user_reviews", few.user_reviews.median(), "| share with user_reviews < 50:",
      round((few.user_reviews < 50).mean(), 3))
print("   examples:", few.sample(8, random_state=0)[["app_id", "title", "year", "user_reviews", "n_tags"]].values.tolist())

print("\n== 3. Kaggle-tagged games: share with 20 tags / with <=4 tags, by Steam review count at crawl (user_reviews)")
rb = pd.cut(k.user_reviews, [-1, 9, 49, 199, 999, 9999, 1e9], labels=["<10", "10-49", "50-199", "200-999", "1k-9.9k", "10k+"])
t = k.groupby(rb, observed=True).n_tags.agg(n="size", median="median",
                                             share20=lambda s: round((s == 20).mean(), 3),
                                             share_le4=lambda s: round((s <= 4).mean(), 3))
print(t.to_string())

print("\n== 4. Kaggle-tagged games: same, by release year (games with user_reviews < 50 only, to hold popularity low)")
low = k[k.user_reviews < 50]
t = low.groupby("year").n_tags.agg(n="size", median="median", share20=lambda s: round((s == 20).mean(), 3),
                                   share_le4=lambda s: round((s <= 4).mean(), 3))
print(t.loc[2010:2023].to_string())

# ---------------------------------------------------------------- cold test questions
q = pd.read_csv(f"{H}/eda/splits/test_cold_questions.csv")
rows = []
for r in q.itertuples():
    c = np.array(r.candidates.split("|"), dtype=np.int64)
    rows.append(pd.DataFrame({"qid": r.Index, "app_id": c, "label": (c == r.answer_app_id).astype(int),
                              "answer_date": r.answer_date}))
L = pd.concat(rows, ignore_index=True)
L = L.merge(cat[["app_id", "n_tags", "tag_source", "date_release", "user_reviews", "n_interactions"]], on="app_id", how="left")
L["age"] = (pd.to_datetime(L.answer_date) - pd.to_datetime(L.date_release)).dt.days
L["new30"] = L.age.between(-10000, 30)
L["n_tags"] = L.n_tags.fillna(0)

print("\n== 5. cold test: tag count of answers vs distractors")
for name, sub in [("all", L), ("Kaggle-tagged games only", L[L.tag_source == "kaggle"]),
                  ("released <= 30 days before the question (incl. early access)", L[L.new30]),
                  ("Kaggle-tagged AND released <= 30 days", L[(L.tag_source == "kaggle") & L.new30]),
                  ("released > 30 days before", L[~L.new30])]:
    a, d = sub[sub.label == 1], sub[sub.label == 0]
    print(f"   {name}: answers n={len(a)} mean {a.n_tags.mean():.1f}, share 20 = {(a.n_tags == 20).mean():.2f}, <=4 = {(a.n_tags <= 4).mean():.2f}"
          f" | distractors n={len(d)} mean {d.n_tags.mean():.1f}, share 20 = {(d.n_tags == 20).mean():.2f}, <=4 = {(d.n_tags <= 4).mean():.2f}")
print("   distractors never reviewed in the whole dataset (n_interactions == 0):",
      round((L[L.label == 0].n_interactions.fillna(0) == 0).mean(), 3))
d = L[L.label == 0]
print("   distractor tag count by whether ever reviewed in the dataset:",
      d.groupby(d.n_interactions.fillna(0) > 0).n_tags.agg(["size", "mean", lambda s: (s == 20).mean()]).round(2).to_dict())


def probe(df, seed=2026):
    """Rank each question's candidates (restricted to df's rows) by tag count, random tie-break.
    Returns n questions, mean pool size, NDCG@10 of the probe, NDCG@10 of a random order in the same pools
    (exact expectation), and the per-question pairwise AUC (P[answer has more tags than a distractor], ties = 0.5;
    0.5 = no signal, independent of pool size). Questions whose answer is not in df are skipped."""
    rng = np.random.default_rng(seed)
    df = df[df.qid.isin(df[df.label == 1].qid)].copy()
    df["s"] = df.n_tags + rng.random(len(df)) * 1e-3
    df["r"] = df.groupby("qid").s.rank(ascending=False, method="first")
    a = df[df.label == 1].set_index("qid")
    k = df.groupby("qid").size().reindex(a.index).to_numpy()
    r = a.r.to_numpy()
    gain = lambda x: np.where(x <= 10, 1 / np.log2(x + 1), 0.0)
    rand = np.array([gain(np.arange(1, kk + 1)).mean() for kk in k])
    d = df[df.label == 0].merge(a[["n_tags"]].rename(columns={"n_tags": "ans"}), left_on="qid", right_index=True)
    d["w"] = (d.ans > d.n_tags) + 0.5 * (d.ans == d.n_tags)
    auc = d.groupby("qid").w.mean()
    return {"questions": len(r), "pool": round(float(k.mean()), 1), "ndcg_probe": round(float(gain(r).mean()), 3),
            "ndcg_random_same_pool": round(float(rand.mean()), 3), "auc": round(float(auc.mean()), 3)}


print("\n== 6. tag-count probe (rank candidates by number of tags)")
print("   all candidates:", probe(L))
print("   only candidates released <= 30 days before the question:", probe(L[L.new30]))
print("   same, Kaggle-tagged candidates only:", probe(L[L.new30 & (L.tag_source == "kaggle")]))
print("   only candidates released > 30 days before:", probe(L[~L.new30]))
print("   only candidates released 2020 or later:", probe(L[pd.to_datetime(L.date_release).dt.year >= 2020]))

print("\n== 7. Kaggle-tagged games released 2021-2022 (after the 5-tag minimum): share with 20 tags by Steam reviews at crawl")
k2 = k[k.year.isin([2021, 2022])]
rb2 = pd.cut(k2.user_reviews, [-1, 49, 199, 999, 9999, 1e9], labels=["10-49", "50-199", "200-999", "1k-9.9k", "10k+"])
print(k2.groupby(rb2, observed=True).n_tags.agg(n="size", median="median", share20=lambda s: round((s == 20).mean(), 3),
                                                share_le4=lambda s: round((s <= 4).mean(), 3)).to_string())


def pair_auc(df):
    """P[answer has more tags than a distractor of the same question] (ties 0.5), averaged over the questions
    whose answer is in df. 0.5 = no signal."""
    df = df[df.qid.isin(df[df.label == 1].qid)]
    a, d = df[df.label == 1], df[df.label == 0]
    d = d.assign(ans=d.qid.map(a.set_index("qid").n_tags))
    w = (d.ans > d.n_tags) + 0.5 * (d.ans == d.n_tags)
    return {"questions": len(a), "distractors": len(d), "auc": round(float(w.groupby(d.qid).mean().mean()), 3),
            "answers_20": round(float((a.n_tags == 20).mean()), 2), "distractors_20": round(float((d.n_tags == 20).mean()), 2),
            "distractors_le4": round(float((d.n_tags <= 4).mean()), 2)}


print("\n== 8. cold test: tag-count AUC within release era and tag source (does the gap survive without old games / SteamSpy?)")
L["year"] = pd.to_datetime(L.date_release).dt.year
print("   all:", pair_auc(L))
print("   Kaggle-tagged only:", pair_auc(L[L.tag_source == "kaggle"]))
print("   released 2021+ (after the 5-tag minimum):", pair_auc(L[L.year >= 2021]))
print("   released 2021+, Kaggle-tagged only:", pair_auc(L[(L.year >= 2021) & (L.tag_source == "kaggle")]))
print("   released 2022, Kaggle-tagged only:", pair_auc(L[(L.year == 2022) & (L.tag_source == "kaggle")]))
d = L[L.label == 0]
era = pd.Series(np.select([d.year < 2020, d.year == 2020], ["<2020", "2020"], "2021+"))
print("   distractors by release era:", era.value_counts(normalize=True).round(3).to_dict())
print("   tag source, answers:", L[L.label == 1].tag_source.fillna("none").value_counts().to_dict(),
      "| distractors:", d.tag_source.fillna("none").value_counts().to_dict())
few_d = d[d.n_tags <= 4]
print("   distractors with <=4 tags:", round(len(few_d) / len(d), 3), "| of these released before 2020:",
      round(float((few_d.year < 2020).mean()), 3))

print("\n== 9. catalogue games released 2021+ with Kaggle tags and <=4 tags (below Steam's 5-tag minimum)")
f21 = cat[(cat.year >= 2021) & (cat.tag_source == "kaggle")]
few21 = f21[f21.n_tags <= 4]
print("   n =", len(few21), "of", len(f21), "| random sample (mostly add-ons the title-keyword DLC filter missed):")
print(few21.sample(15, random_state=1)[["app_id", "title", "year", "user_reviews", "n_tags"]].to_string(index=False))
ADDON = (r"(?i)add-?on|\bkit\b|costume|outfit|\bskins?\b|bundle|\bpass\b|art ?book|voice|bonus content|weapon|\bcars?\b|"
         r"route|episode|item set|- complete|layered armor|wallpaper|character|mission|scenario|campaign|map pack|track")
title = L.app_id.map(cat.set_index("app_id").title).fillna("")
addon = title.str.contains(ADDON)
print("   rough add-on title keywords (has false positives): answers", round(float(addon[L.label == 1].mean()), 3),
      "| distractors", round(float(addon[L.label == 0].mean()), 3))
