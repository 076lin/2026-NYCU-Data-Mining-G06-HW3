"""User-shuffle permutation test for the cold-start logistic ranker.

Each question keeps its 100 candidates, their tags and release ages; only the
player profile (liked / disliked anchor games) is swapped with another
player's from the same split. Any signal that depends on the candidate alone
(release age, tag counts, reception tags, game quality) survives the shuffle;
only the match between this player's taste and the candidate is destroyed.
The model is refit on shuffled validation questions with the locked L2
penalty and scored on shuffled test questions. Repeating this gives a null
distribution for "tags without personalization".
"""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from data import END, TEST, VALID, Reviews, catalog, day, read_questions
from features import GENRES, build_features, catalog_vectors, reviews_by_user, summarize_pairs
from run import HW3, SEED, aligned_history, fit, ndcg, predict, question_ties, ranks

TAG_COLUMNS = ("mean_positive_tag_cosine", "max_positive_tag_cosine", "recent_3_tag_cosine",
               "decayed_tag_cosine", "latest_tag_cosine", "mean_negative_tag_cosine",
               "max_negative_tag_cosine", "positive_minus_negative_tag_cosine")


class Split:
    """Features of one split plus what is needed to recompute the user-dependent columns."""

    def __init__(self, rows, q, games, tags, genres, cutoff):
        self.q = q
        self.x, self.names, _ = build_features(rows, q, games, tags, cutoff, cold=True)
        pos, neg, *_ = reviews_by_user(rows, q.frame.user_id.to_numpy(), len(games), cutoff)
        self.anchors = np.column_stack((pos, neg))
        self.tags, self.genres = tags, genres
        self.cols = [self.names.index(c) for c in (*TAG_COLUMNS, "recent_genre_match")]

    def shuffled(self, perm):
        """Features with every question's player profile taken from question perm[i]."""
        anchors = self.anchors[perm]
        ids = self.q.candidates
        t = summarize_pairs(anchors, ids, self.tags)
        user_genres = self.genres[anchors[:, :10]].mean(axis=1)
        values = (*t, t[0] - t[5], np.einsum("qf,qcf->qc", user_genres, self.genres[ids]))
        x = self.x.copy()
        for col, v in zip(self.cols, values):
            x[..., col] = v
        return x


def derangement(n, rng):
    """Random permutation with no fixed point: nobody keeps their own profile."""
    order = rng.permutation(n)
    perm = np.empty(n, dtype=np.int64)
    perm[order] = np.roll(order, 1)
    return perm


def score(valid, test, x_valid, x_test, penalty, ties):
    nonconstant = np.flatnonzero(np.ptp(x_valid.reshape(-1, x_valid.shape[-1]), axis=0) > 0)
    model = fit(x_valid, valid.q.answers, np.arange(len(valid.q.frame)), tuple(nonconstant), penalty)
    return ranks(predict(x_test, model), ties, test.q.answers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=HW3 / "eda" / "archive")
    parser.add_argument("--eda-dir", type=Path, default=HW3 / "eda")
    parser.add_argument("--locked", type=Path, default=Path(__file__).parent / "results_cold" / "locked_settings.json")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "results_shuffle")
    parser.add_argument("--permutations", type=int, default=50)
    args = parser.parse_args()
    started = perf_counter()
    sys.path.insert(0, str(args.eda_dir / "scripts"))
    from evaluate import bootstrap_diff

    penalty = json.loads(args.locked.read_text(encoding="utf-8"))["l2_penalty"]
    games = catalog(args.dataset_dir, args.eda_dir)
    tags = catalog_vectors(games)
    genres = np.array([[g in group for g in GENRES] for group in games.tags], dtype=np.float32)
    ids = games.index.to_numpy()
    histories, _ = aligned_history(args.dataset_dir, args.eda_dir, games)
    split_dir = args.eda_dir / "splits"
    q_valid = read_questions(split_dir / "valid_cold_questions.csv", ids, VALID, TEST)
    q_test = read_questions(split_dir / "test_cold_questions.csv", ids, TEST, END)
    valid = Split(histories["train"], q_valid, games, tags, genres, day(VALID))
    test = Split(Reviews.combine((histories["train"], histories["valid"])), q_test, games, tags, genres, day(TEST))
    del histories
    ties = question_ties(q_test.candidates.shape, True, True)

    newest = ranks(-test.x[..., test.names.index("log_days_since_release")], ties, q_test.answers)
    real = score(valid, test, valid.x, test.x, penalty, ties)
    print(f"Real profiles: NDCG@10 {ndcg(real):.4f}; Newest {ndcg(newest):.4f}", flush=True)

    rng = np.random.default_rng(SEED)
    records, null_ranks = [], []
    for i in range(args.permutations):
        pv, pt = derangement(len(q_valid.frame), rng), derangement(len(q_test.frame), rng)
        r = score(valid, test, valid.shuffled(pv), test.shuffled(pt), penalty, ties)
        null_ranks.append(r)
        records.append({"permutation": i, "ndcg_at_10": ndcg(r), "hr_at_10": float((r <= 10).mean())})
        print(f"Shuffle {i + 1}/{args.permutations}: NDCG@10 {records[-1]['ndcg_at_10']:.4f}", flush=True)

    def paired(a, b):
        delta, ci = bootstrap_diff(a, b)
        return {"delta": float(delta), "ci": [float(v) for v in ci]}

    null = np.array([rec["ndcg_at_10"] for rec in records])
    real_ndcg = ndcg(real)
    median_run = null_ranks[int(np.argsort(null)[len(null) // 2])]
    summary = {
        "permutations": args.permutations, "l2_penalty": penalty, "seed": SEED,
        "real_ndcg_at_10": real_ndcg, "newest_ndcg_at_10": ndcg(newest),
        "null_median": float(np.median(null)), "null_p2_5": float(np.percentile(null, 2.5)),
        "null_p97_5": float(np.percentile(null, 97.5)), "null_max": float(null.max()),
        "p_value": float(((null >= real_ndcg).sum() + 1) / (len(null) + 1)),
        "real_minus_null_median": real_ndcg - float(np.median(null)),
        "median_shuffle_minus_newest": paired(median_run, newest),
        "real_minus_median_shuffle": paired(real, median_run),
        "runtime_seconds": round(perf_counter() - started, 1),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(args.output_dir / "shuffle_runs.csv", index=False, float_format="%.6f")
    q_test.frame[["user_id", "answer_app_id", "answer_date"]].assign(
        rank_real=real, rank_newest=newest, rank_median_shuffle=median_run).to_csv(
        args.output_dir / "test_ranks.csv", index=False)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
