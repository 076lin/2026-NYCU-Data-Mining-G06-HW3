"""Empirical bounds on tag-snapshot leakage for the cold-start logistic ranker.

Tests:
1. Full cold-start ranker (reproduces official 0.6711 NDCG@10).
2. Drop all 9 reception tags (Great Soundtrack, Classic, Cult Classic,
   Replay Value, Addictive, Beautiful, Epic, Well-Written, Nostalgia).
3. Raw Kaggle 2023 tags only (no 2026 SteamSpy backfill anywhere in catalog,
   IDF, user history, or candidates), evaluated overall and on the 2,249
   questions whose answer had Kaggle tags (plus dropping the 9 reception tags).
"""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HW3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HW3 / "logistic_cold" / "logistic_cold"))
sys.path.insert(0, str(HW3 / "eda" / "scripts"))

from data import END, TEST, VALID, Reviews, catalog, day, read_questions
from evaluate import bootstrap_diff
from features import build_features, catalog_vectors
from run import aligned_history, fit, fit_and_validate, ndcg, predict, question_ties, ranks

RECEPTION_TAGS = frozenset({
    "Great Soundtrack", "Classic", "Cult Classic", "Replay Value",
    "Addictive", "Beautiful", "Epic", "Well-Written", "Nostalgia",
})


def metrics_dict(r):
    return {
        "HR@10": round(float((r <= 10).mean()), 4),
        "NDCG@10": round(float(ndcg(r)), 4),
        "MRR": round(float((1.0 / r).mean()), 4),
        "NDCG@10_exact": float(ndcg(r)),
    }


def paired_ci(r_a, r_b):
    delta, ci = bootstrap_diff(r_a, r_b)
    return {
        "delta": round(float(delta), 4),
        "ci_low": round(float(ci[0]), 4),
        "ci_high": round(float(ci[1]), 4),
        "delta_exact": float(delta),
    }


def evaluate_variant(games_df, histories, q_valid, q_test, ties_test, locked_penalty=None):
    tag_vecs = catalog_vectors(games_df)
    x_val, names, groups = build_features(histories["train"], q_valid, games_df, tag_vecs, day(VALID), cold=True)
    x_test, _, _ = build_features(
        Reviews.combine((histories["train"], histories["valid"])),
        q_test, games_df, tag_vecs, day(TEST), cold=True,
    )
    if locked_penalty is None:
        val_ranks, fitted, locked = fit_and_validate(x_val, q_valid, names, groups, True, None)
        penalty = locked["l2_penalty"]
        val_ndcg = round(float(ndcg(val_ranks["Full_Logistic"])), 4)
        r_full = ranks(predict(x_test, fitted["Full_Logistic"]), ties_test, q_test.answers)
        r_notag = ranks(predict(x_test, fitted["No_Tags_Genres_Logistic"]), ties_test, q_test.answers)
        r_newest = ranks(-x_test[..., names.index("log_days_since_release")], ties_test, q_test.answers)
        return r_full, r_notag, r_newest, penalty, val_ndcg


def main():
    dataset_dir = HW3 / "eda" / "archive"
    eda_dir = HW3 / "eda"
    games = catalog(dataset_dir, eda_dir)
    ids = games.index.to_numpy()
    histories, _ = aligned_history(dataset_dir, eda_dir, games)
    split_dir = eda_dir / "splits"
    q_valid = read_questions(split_dir / "valid_cold_questions.csv", ids, VALID, TEST)
    q_test = read_questions(split_dir / "test_cold_questions.csv", ids, TEST, END)
    ties_test = question_ties(q_test.candidates.shape, True, True)

    # Identify which games had raw Kaggle tags vs SteamSpy backfill
    raw_meta = pd.read_json(dataset_dir / "games_metadata.json", lines=True)[["app_id", "tags"]].set_index("app_id")
    raw_tags_series = raw_meta.tags.reindex(games.index)

    out = {}

    # 1. Baseline full model
    print("=== 1. Full model (all 461 tags, Kaggle + SteamSpy) ===", flush=True)
    r_full, r_notag, r_newest, pen, val_full = evaluate_variant(games, histories, q_valid, q_test, ties_test)
    out["full"] = {
        "penalty": pen,
        "val_oof_ndcg": val_full,
        "metrics": metrics_dict(r_full),
        "no_tags_metrics": metrics_dict(r_notag),
        "newest_metrics": metrics_dict(r_newest),
    }

    # 2. Drop the 9 reception tags
    print("=== 2. Drop 9 reception tags ===", flush=True)
    games_no_rec = games.copy()
    games_no_rec["tags"] = [[t for t in ts if t not in RECEPTION_TAGS] for ts in games.tags]
    r_norec, _, _, pen_norec, val_norec = evaluate_variant(games_no_rec, histories, q_valid, q_test, ties_test)
    out["no_reception_9"] = {
        "penalty": pen_norec,
        "val_oof_ndcg": val_norec,
        "metrics": metrics_dict(r_norec),
        "vs_full": paired_ci(r_norec, r_full),
        "vs_no_tags": paired_ci(r_norec, r_notag),
        "vs_newest": paired_ci(r_norec, r_newest),
    }

    # 3. Raw Kaggle 2023 tags ONLY (0 SteamSpy tags anywhere in user history, IDF, or candidates) + drop 9 reception tags
    print("=== 3. Raw Kaggle 2023 tags only (no SteamSpy 2026) ===", flush=True)
    games_kaggle = games.copy()
    games_kaggle["tags"] = [list(ts) if isinstance(ts, list) else [] for ts in raw_tags_series]
    r_kag, _, _, pen_kag, val_kag = evaluate_variant(games_kaggle, histories, q_valid, q_test, ties_test)

    games_kaggle_norec = games.copy()
    games_kaggle_norec["tags"] = [
        [t for t in ts if t not in RECEPTION_TAGS] if isinstance(ts, list) else []
        for ts in raw_tags_series
    ]
    r_kag_norec, _, _, pen_kag_nr, val_kag_nr = evaluate_variant(games_kaggle_norec, histories, q_valid, q_test, ties_test)

    # Mask of test questions whose answer had raw Kaggle tags (2,249 questions)
    ans_has_kaggle = np.array([len(raw_tags_series.loc[aid]) > 0 for aid in q_test.frame.answer_app_id])
    n_kag_q = int(ans_has_kaggle.sum())

    out["kaggle_only_all_5000"] = {
        "penalty": pen_kag,
        "val_oof_ndcg": val_kag,
        "metrics": metrics_dict(r_kag),
        "no_rec_metrics": metrics_dict(r_kag_norec),
    }
    out["kaggle_only_2249_tagged_answers"] = {
        "n_questions": n_kag_q,
        "full_model_on_slice": metrics_dict(r_full[ans_has_kaggle]),
        "no_tags_on_slice": metrics_dict(r_notag[ans_has_kaggle]),
        "newest_on_slice": metrics_dict(r_newest[ans_has_kaggle]),
        "strict_kaggle_only_model": metrics_dict(r_kag[ans_has_kaggle]),
        "strict_kaggle_no_reception_model": metrics_dict(r_kag_norec[ans_has_kaggle]),
        "strict_kaggle_vs_no_tags": paired_ci(r_kag[ans_has_kaggle], r_notag[ans_has_kaggle]),
        "strict_kaggle_vs_newest": paired_ci(r_kag[ans_has_kaggle], r_newest[ans_has_kaggle]),
        "strict_kaggle_norec_vs_no_tags": paired_ci(r_kag_norec[ans_has_kaggle], r_notag[ans_has_kaggle]),
        "strict_kaggle_norec_vs_newest": paired_ci(r_kag_norec[ans_has_kaggle], r_newest[ans_has_kaggle]),
    }

    # 4. Top-5 tags only (Steam's pre-launch developer minimum) + no reception tags
    print("=== 4. Top-5 tags per game (pre-launch developer minimum) + no reception ===", flush=True)
    games_top5 = games.copy()
    games_top5["tags"] = [[t for t in ts if t not in RECEPTION_TAGS][:5] for ts in games.tags]
    r_top5, _, _, pen_top5, val_top5 = evaluate_variant(games_top5, histories, q_valid, q_test, ties_test)
    out["top5_no_reception"] = {
        "penalty": pen_top5,
        "val_oof_ndcg": val_top5,
        "metrics": metrics_dict(r_top5),
        "vs_no_tags": paired_ci(r_top5, r_notag),
        "vs_newest": paired_ci(r_top5, r_newest),
    }

    out_path = HW3 / "summary" / "slices" / "tag_leakage_bounds.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
