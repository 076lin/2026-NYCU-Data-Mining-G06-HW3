"""Recompute report Table 1 / Table 2 / characteristics on the current eda split (SteamSpy-backfilled).
Usage: python split_stats.py <eda_dir>"""
import json
import sys

import numpy as np
import pandas as pd

E = sys.argv[1]
S = f"{E}/splits"
out = {}

def load(name):
    return pd.read_csv(f"{S}/{name}.csv", usecols=["user_id", "app_id", "is_recommended"],
                       dtype={"user_id": "int32", "app_id": "int32", "is_recommended": "bool"})

parts = {}
for name in ["train", "valid", "test"]:
    df = load(name)
    parts[name] = (df.user_id.to_numpy(), df.app_id.to_numpy(), df.is_recommended.to_numpy())
    print(name, len(df), flush=True)
    del df

def period_stats(u, a, y):
    nu, ng = len(np.unique(u)), len(np.unique(a))
    return {"reviews": int(len(u)), "users": int(nu), "games": int(ng),
            "pct_recommended": round(float(y.mean()) * 100, 2),
            "sparsity_pct": round((1 - len(u) / (nu * ng)) * 100, 4)}

for k, v in parts.items():
    out[k] = period_stats(*v)
U = np.concatenate([p[0] for p in parts.values()])
A = np.concatenate([p[1] for p in parts.values()])
Y = np.concatenate([p[2] for p in parts.values()])
out["all"] = period_stats(U, A, Y)

# long tail over all cleaned reviews
cnt = np.bincount(A)
cnt = np.sort(cnt[cnt > 0])[::-1]
n = len(cnt)
out["long_tail"] = {
    "reviewed_games": int(n),
    "top1pct_share": round(float(cnt[: int(np.ceil(n * 0.01))].sum() / cnt.sum()) * 100, 2),
    "top5pct_share": round(float(cnt[: int(np.ceil(n * 0.05))].sum() / cnt.sum()) * 100, 2),
    "games_lt50": int((cnt < 50).sum()),
    "games_lt50_pct": round(float((cnt < 50).mean()) * 100, 2),
}
ucnt = np.bincount(U)
ucnt = ucnt[ucnt > 0]
out["users"] = {"median_reviews": float(np.median(ucnt)), "users_ge10": int((ucnt >= 10).sum()),
                "users_ge20": int((ucnt >= 20).sum())}

# catalogue and tag coverage
g = pd.read_csv(f"{E}/processed/games_clean.csv",
                usecols=["app_id", "title", "is_software", "is_dlc_like", "tag_source", "n_tags"])
cat = g[~g.is_software & ~g.is_dlc_like]
out["catalogue"] = {"all_products": int(len(g)), "dropped": int(len(g) - len(cat)),
                    "software": int(g.is_software.sum()), "dlc_like": int(g.is_dlc_like.sum()),
                    "games": int(len(cat)),
                    "tag_source": cat.tag_source.value_counts().to_dict()}
rev_by_app = pd.Series(np.bincount(A, minlength=int(g.app_id.max()) + 1))
for src in ["kaggle", "steamspy", "none"]:
    ids = cat.app_id[cat.tag_source == src].to_numpy()
    ids = ids[ids < len(rev_by_app)]
    out["catalogue"][f"review_share_{src}_pct"] = round(float(rev_by_app.iloc[ids].sum() / len(A)) * 100, 2)
    out["catalogue"][f"reviewed_games_{src}"] = int((rev_by_app.iloc[ids] > 0).sum())
none_rev = cat[cat.tag_source == "none"].assign(n=lambda d: rev_by_app.reindex(d.app_id).fillna(0).astype(int).values)
out["catalogue"]["untagged_with_reviews"] = none_rev[none_rev.n > 0].sort_values("n", ascending=False)[["app_id", "title", "n"]].head(15).values.tolist()
tagged = cat[cat.n_tags > 0]
out["catalogue"]["mean_tags_per_tagged_game"] = round(float(tagged.n_tags.mean()), 2)

# question sets
out["questions"] = {}
for qn in ["valid_questions", "valid_cold_questions", "test_questions", "test_cold_questions"]:
    q = pd.read_csv(f"{S}/{qn}.csv")
    vc = q.answer_app_id.value_counts()
    out["questions"][qn] = {"n": int(len(q)), "distinct_answers": int(q.answer_app_id.nunique()),
                            "median_hist_pos": float(q.n_hist_pos.median()),
                            "top10_answer_share_pct": round(float(vc.head(10).sum() / len(q)) * 100, 1),
                            "answer_date_min": str(q.answer_date.min()), "answer_date_max": str(q.answer_date.max())}
    if qn == "test_cold_questions":
        out["questions"][qn]["entropy_zero2_1583720_count"] = int((q.answer_app_id == 1583720).sum())
        top = vc.head(5)
        out["questions"][qn]["top5_answers"] = [[int(k), g.set_index("app_id").title.get(k, "?"), int(v)] for k, v in top.items()]

print(json.dumps(out, indent=1, ensure_ascii=False))
