"""Warm logistic ranker tag ablation (Ours vs. Ours without tags) + IDF N=45,970 check."""

import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.model_selection import KFold
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

HW3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HW3 / "logistic_warm" / "logistic_warm"))
sys.path.insert(0, str(HW3 / "eda" / "scripts"))

from data import END, TEST, VALID, Reviews, catalog, day, read_questions
from evaluate import bootstrap_diff
from features import build_features, catalog_vectors
from run import PENALTIES, SEED, aligned_history, fit, ndcg, predict, question_ties, ranks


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


def standalone_idf_vectors(games):
    """Compute IDF strictly over the 45,970 standalone games."""
    standalone = ~(games.is_software | games.is_dlc_like)
    tag_rows = [{tag: 1.0 for tag in tags} for tags in games.tags]
    vec = DictVectorizer(dtype=np.float32)
    tag_vectors = vec.fit_transform(tag_rows).tocsr()
    standalone_mask = standalone.to_numpy()
    df_standalone = np.asarray(tag_vectors[standalone_mask].sum(axis=0)).ravel()
    n_standalone = int(standalone_mask.sum())
    # Avoid div by zero for software-only tags (e.g. Utilities/Software if zero on games)
    weights = np.sqrt(np.log1p(n_standalone / np.maximum(df_standalone, 1.0)))
    tag_vectors.data *= weights[tag_vectors.indices]
    return normalize(tag_vectors, copy=False), vec.get_feature_names_out()


def main():
    started = perf_counter()
    dataset_dir = HW3 / "eda" / "archive"
    eda_dir = HW3 / "eda"
    spec_path = HW3 / "logistic_warm" / "logistic_warm" / "warm_model_spec.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    penalty = spec["l2_penalty"]
    selected_features = (*spec["features"], "release_date_missing")

    games = catalog(dataset_dir, eda_dir)
    ids = games.index.to_numpy()

    # Check IDF N=45,970 vs N=50,872 on Entropy: Zero 2 (app_id 1583720) and cold-start ranker
    tags_50k = catalog_vectors(games)
    tags_46k, vocab = standalone_idf_vectors(games)
    ez2_idx = int(np.searchsorted(ids, 1583720))
    ez2_row_46k = tags_46k[ez2_idx]
    ez2_weights_46k = {
        vocab[i]: round(float(v), 3)
        for i, v in sorted(zip(ez2_row_46k.indices, ez2_row_46k.data), key=lambda kv: -kv[1])
    }

    histories, _ = aligned_history(dataset_dir, eda_dir, games)
    split_dir = eda_dir / "splits"

    # Quick cold check with N=45,970 IDF
    qc_val = read_questions(split_dir / "valid_cold_questions.csv", ids, VALID, TEST)
    qc_test = read_questions(split_dir / "test_cold_questions.csv", ids, TEST, END)
    xc_val, c_names, _ = build_features(histories["train"], qc_val, games, tags_46k, day(VALID), cold=True)
    xc_test, _, _ = build_features(
        Reviews.combine((histories["train"], histories["valid"])),
        qc_test, games, tags_46k, day(TEST), cold=True,
    )
    c_nonconst = tuple(np.flatnonzero(np.ptp(xc_val.reshape(-1, len(c_names)), axis=0) > 0))
    c_model = fit(xc_val, qc_val.answers, np.arange(len(qc_val.frame)), c_nonconst, 1e-3)
    c_ties = question_ties(qc_test.candidates.shape, True, True)
    rc_46k = ranks(predict(xc_test, c_model), c_ties, qc_test.answers)
    del xc_val, xc_test

    # Warm ablation: Ours (50 active features) vs Ours without tags (33 active features)
    qw_val = read_questions(split_dir / "valid_questions.csv", ids, VALID, TEST)
    qw_test = read_questions(split_dir / "test_questions.csv", ids, TEST, END)
    print("Building warm validation features...", flush=True)
    xw_val, w_names, w_groups = build_features(histories["train"], qw_val, games, tags_50k, day(VALID), cold=False)
    print("Building warm test features...", flush=True)
    full_hist = Reviews.combine((histories["train"], histories["valid"]))
    del histories
    xw_test, _, _ = build_features(full_hist, qw_test, games, tags_50k, day(TEST), cold=False)
    del full_hist

    nonconstant = set(np.flatnonzero(np.ptp(xw_val.reshape(-1, len(w_names)), axis=0) > 0))
    tag_drop = set(w_groups["tag_similarity"]) | set(w_groups["genres"]) | {"recent_genre_match"}

    full_cols = tuple(w_names.index(f) for f in selected_features if w_names.index(f) in nonconstant)
    notag_cols = tuple(w_names.index(f) for f in selected_features if f not in tag_drop and w_names.index(f) in nonconstant)

    # Also check tuning penalty for notag on validation 5-fold OOF vs locked penalty=1e-5
    folds = list(KFold(n_splits=5, shuffle=True, random_state=SEED).split(qw_val.frame))
    val_ties = question_ties(qw_val.candidates.shape, False, False)
    test_ties = question_ties(qw_test.candidates.shape, True, False)

    def eval_warm(cols, pen):
        oof = np.empty(qw_val.candidates.shape, dtype=np.float32)
        for tr, sc in folds:
            m = fit(xw_val, qw_val.answers, tr, cols, pen)
            oof[sc] = predict(xw_val, m, sc)
        r_val = ranks(oof, val_ties, qw_val.answers)
        final_m = fit(xw_val, qw_val.answers, np.arange(len(qw_val.frame)), cols, pen)
        r_tst = ranks(predict(xw_test, final_m), test_ties, qw_test.answers)
        return r_val, r_tst

    print(f"Fitting warm full ({len(full_cols)} features) and without-tags ({len(notag_cols)} features)...", flush=True)
    rv_full, rt_full = eval_warm(full_cols, penalty)
    rv_notag, rt_notag = eval_warm(notag_cols, penalty)

    # Check if re-tuning L2 penalty over PENALTIES changes without-tags on validation
    notag_tuning = {}
    for p in PENALTIES:
        oof = np.empty(qw_val.candidates.shape, dtype=np.float32)
        for tr, sc in folds:
            m = fit(xw_val, qw_val.answers, tr, notag_cols, p)
            oof[sc] = predict(xw_val, m, sc)
        notag_tuning[str(p)] = round(float(ndcg(ranks(oof, val_ties, qw_val.answers))), 5)
    best_p_notag = float(max(notag_tuning.items(), key=lambda kv: kv[1])[0])
    _, rt_notag_retuned = eval_warm(notag_cols, best_p_notag) if best_p_notag != penalty else (rv_notag, rt_notag)

    # Slice breakdown by answer history reviews
    hist_cnt = qw_test.frame.answer_hist_count.to_numpy()
    slices = {
        "10-99_niche": (hist_cnt >= 10) & (hist_cnt < 100),
        "100-999": (hist_cnt >= 100) & (hist_cnt < 1000),
        "1k-9.9k": (hist_cnt >= 1000) & (hist_cnt < 10000),
        "10k+_hits": hist_cnt >= 10000,
    }
    slice_results = {}
    for sname, mask in slices.items():
        slice_results[sname] = {
            "n": int(mask.sum()),
            "full": metrics_dict(rt_full[mask]),
            "without_tags": metrics_dict(rt_notag[mask]),
            "full_minus_without_tags": paired_ci(rt_full[mask], rt_notag[mask]),
        }

    # Save ranks of warm without-tags so all results are traceable
    pd.DataFrame({
        "user_id": qw_test.frame.user_id,
        "answer_app_id": qw_test.frame.answer_app_id,
        "answer_date": qw_test.frame.answer_date,
        "rank_Ours_full": rt_full,
        "rank_Ours_without_tags": rt_notag,
    }).to_csv(HW3 / "summary" / "slices" / "warm_ours_ablation_ranks.csv", index=False)

    out = {
        "warm_full_n_features": len(full_cols),
        "warm_without_tags_n_features": len(notag_cols),
        "dropped_features": [f for f in selected_features if f in tag_drop],
        "warm_val_oof": {
            "full": metrics_dict(rv_full),
            "without_tags": metrics_dict(rv_notag),
            "without_tags_penalty_tuning": notag_tuning,
        },
        "warm_test_overall": {
            "full": metrics_dict(rt_full),
            "without_tags": metrics_dict(rt_notag),
            "without_tags_retuned": metrics_dict(rt_notag_retuned),
            "best_penalty_notag": best_p_notag,
            "full_minus_without_tags": paired_ci(rt_full, rt_notag),
            "full_minus_without_tags_retuned": paired_ci(rt_full, rt_notag_retuned),
        },
        "warm_test_by_popularity_slice": slice_results,
        "idf_standalone_45970_check": {
            "cold_test_metrics_N45970": metrics_dict(rc_46k),
            "entropy_zero_2_top_weights_N45970": dict(list(ez2_weights_46k.items())[:6]),
            "entropy_zero_2_bottom_weights_N45970": dict(list(ez2_weights_46k.items())[-4:]),
        },
        "runtime_seconds": round(perf_counter() - started, 1),
    }
    out_path = HW3 / "summary" / "slices" / "warm_tag_ablation.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
