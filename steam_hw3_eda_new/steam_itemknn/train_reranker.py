"""Train a warm reranker from temporal questions sampled within the allowed history."""

import argparse
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from evaluate import metrics_from_ranks
from run import load_questions
from temporal_rerank import fit_and_score, fit_ranker, score_history, score_ranker, summarize
from tune_warm import answer_ranks


TRAIN_CUTOFF = np.datetime64("2021-07-01")
VALID_CUTOFF = np.datetime64("2022-01-01")
TEST_CUTOFF = np.datetime64("2022-07-01")
QUESTION_COUNT = 10_000
SEED = 2026
MIN_HISTORY = 10
PARAMETERS = ((60, 15), (120, 15), (100, 31))
FEATURES = {
    "activity_only": slice(3, None),
    "itemknn_all_time": slice(None, 7),
    "itemknn_temporal": slice(None),
}


def make_training_questions(paths, game_ids, cutoff, end, seed, destination):
    """Sample warm training questions using only reviews before the stated end."""
    logging.info("Sampling training questions from %s through %s (exclusive)", cutoff, end)
    columns = {"user_id": "int32", "app_id": "int32", "date": "str", "is_recommended": "bool"}
    user_parts, game_parts, date_parts, positive_parts = [], [], [], []
    game_index = pd.Index(game_ids)
    for path in paths:
        for reviews in pd.read_csv(path, usecols=list(columns), dtype=columns, chunksize=1_000_000):
            dates = reviews.date.to_numpy(dtype="datetime64[D]")
            games = game_index.get_indexer(reviews.app_id).astype(np.int32)
            if np.isnat(dates).any() or (dates >= end).any() or (games < 0).any():
                raise ValueError(f"Invalid or out-of-window review in {path}")
            user_parts.append(reviews.user_id.to_numpy())
            game_parts.append(games)
            date_parts.append(dates)
            positive_parts.append(reviews.is_recommended.to_numpy())

    users, games, dates, positive = (
        np.concatenate(parts) for parts in (user_parts, game_parts, date_parts, positive_parts)
    )
    del user_parts, game_parts, date_parts, positive_parts
    history = dates < cutoff
    game_counts = np.bincount(games[history], minlength=len(game_ids))
    user_counts = np.bincount(users[history & positive], minlength=int(users.max()) + 1)
    pool = np.flatnonzero(game_counts >= MIN_HISTORY)
    eligible = ~history & positive & (game_counts[games] >= MIN_HISTORY)
    eligible &= user_counts[users] >= MIN_HISTORY
    eligible_users = np.unique(users[eligible])
    if len(eligible_users) < QUESTION_COUNT:
        raise ValueError(f"Only {len(eligible_users)} users qualify for {QUESTION_COUNT} training questions")

    rng = np.random.default_rng(seed)
    sampled = np.sort(rng.choice(eligible_users, QUESTION_COUNT, replace=False))
    seen_rows = np.flatnonzero(np.isin(users, sampled))
    answers = seen_rows[eligible[seen_rows]]
    order = np.lexsort((game_ids[games[answers]], dates[answers], users[answers]))
    ordered_answers = answers[order]
    _, first = np.unique(users[ordered_answers], return_index=True)
    answer_rows = ordered_answers[first]

    seen_order = np.argsort(users[seen_rows], kind="stable")
    seen_rows = seen_rows[seen_order]
    seen_boundaries = np.searchsorted(users[seen_rows], np.r_[sampled, sampled[-1] + 1])
    cumulative_weights = np.cumsum(np.sqrt(game_counts[pool] + 1))
    candidate_rows = []
    for i, row in enumerate(answer_rows):
        seen = set(games[seen_rows[seen_boundaries[i]:seen_boundaries[i + 1]]])
        if len(pool) - len(seen) < 99 and np.isin(pool, list(seen), invert=True).sum() < 99:
            raise ValueError(f"Too few unseen warm candidates for user {users[row]}")
        candidates = set()
        while len(candidates) < 99:
            draws = np.searchsorted(cumulative_weights, rng.random(200) * cumulative_weights[-1])
            for game in pool[draws]:
                if game not in seen:
                    candidates.add(int(game))
                if len(candidates) == 99:
                    break
        candidate_apps = game_ids[[games[row], *sorted(candidates)]]
        rng.shuffle(candidate_apps)
        candidate_rows.append("|".join(map(str, candidate_apps)))

    pd.DataFrame({
        "user_id": sampled,
        "answer_app_id": game_ids[games[answer_rows]],
        "answer_date": dates[answer_rows],
        "candidates": candidate_rows,
        "n_hist_pos": user_counts[sampled],
        "answer_hist_count": game_counts[games[answer_rows]],
    }).to_csv(destination, index=False)
    return int(history.sum()), int((~history).sum()), len(eligible_users)


def run(args):
    splits = args.eda_dir / "splits"
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    game_ids = pd.read_csv(args.eda_dir / "processed/games_clean.csv", usecols=["app_id"]).app_id.to_numpy()
    device = torch.device(args.device)
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    logging.info("Scoring device: %s", device_name)

    train_paths = [splits / "train.csv"]
    train_questions = output / "train_questions_2021_h2.csv"
    train_counts = make_training_questions(
        train_paths, game_ids, TRAIN_CUTOFF, VALID_CUTOFF, args.seed, train_questions,
    )
    train = load_questions(train_questions, game_ids, None)
    train_x = score_history(game_ids, train, train_paths, TRAIN_CUTOFF, device, filter_history=True)
    logging.info("Scoring the official validation questions with train.csv history")
    valid = load_questions(splits / "valid_questions.csv", game_ids, None)
    valid_x = score_history(game_ids, valid, train_paths, VALID_CUTOFF, device)
    np.savez_compressed(
        output / "valid_warm_itemknn.npz", users=valid[0], candidates=valid[1], scores=valid_x[:, :, 0],
    )
    logging.info("Selecting tree parameters on %d official validation questions", len(valid[2]))

    baseline = answer_ranks(valid_x[:, :, 0], valid[2])
    rows = [summarize("itemknn", baseline, baseline, "valid_tuning")]
    selected, tuning = {}, []
    for method, features in FEATURES.items():
        best_metric = -np.inf
        for iterations, leaves in PARAMETERS:
            scores = fit_and_score(train_x[:, :, features], train[2], valid_x[:, :, features], iterations, leaves)
            ranks = answer_ranks(scores, valid[2])
            metric = metrics_from_ranks(ranks)["NDCG@10"]
            tuning.append({"method": method, "iterations": iterations, "leaves": leaves, "NDCG@10": metric})
            if metric > best_metric:
                best_metric = metric
                selected[method] = (iterations, leaves)
                best_ranks = ranks
        rows.append(summarize(method, best_ranks, baseline, "valid_tuning"))
        logging.info("%s selected %s, validation NDCG@10=%.6f", method, selected[method], best_metric)
    controlled = "itemknn_all_time_matched"
    main = "itemknn_temporal"
    run_features = {**FEATURES, controlled: FEATURES["itemknn_all_time"]}
    selected[controlled] = selected[main]
    matched_x = run_features[controlled]
    scores = fit_and_score(train_x[:, :, matched_x], train[2], valid_x[:, :, matched_x], *selected[controlled])
    matched_ranks = answer_ranks(scores, valid[2])
    rows.append(summarize(controlled, matched_ranks, baseline, "valid_tuning"))
    pd.DataFrame(tuning).to_csv(output / "tuning.csv", index=False)
    pd.DataFrame(rows).to_csv(output / "metrics.csv", index=False)
    settings = {
        "selection_metric": "NDCG@10",
        "initial_fit": {
            "source": ["train.csv"], "history_cutoff": str(TRAIN_CUTOFF), "label_end": str(VALID_CUTOFF),
            "history_reviews": train_counts[0], "target_reviews": train_counts[1],
            "eligible_users": train_counts[2], "questions": len(train[2]), "seed": args.seed,
        },
        "tuning": {"questions_file": "valid_questions.csv", "questions": len(valid[2])},
        "iterations_and_leaves": selected,
        "matched_ablation": {"method": controlled, "same_tree_settings_as": main},
        "refit": {
            "sources": ["train.csv", "valid.csv"],
            "extra_label_start": str(VALID_CUTOFF), "extra_label_end": str(TEST_CUTOFF),
        },
        "test": {"questions_file": "test_questions.csv", "feature_cutoff": str(TEST_CUTOFF)},
    }
    (output / "locked_settings.json").write_text(json.dumps(settings, indent=2) + "\n")

    logging.info("Settings frozen. Building additional refit questions from train.csv + valid.csv only")
    del valid_x
    refit_paths = [*train_paths, splits / "valid.csv"]
    refit_questions = output / "refit_questions_2022_h1.csv"
    refit_counts = make_training_questions(
        refit_paths, game_ids, VALID_CUTOFF, TEST_CUTOFF, args.seed + 1, refit_questions,
    )
    refit = load_questions(refit_questions, game_ids, None)
    refit_x = score_history(game_ids, refit, train_paths, VALID_CUTOFF, device)
    fit_x = np.concatenate((train_x, refit_x))
    fit_answers = np.concatenate((train[2], refit[2]))
    del train_x, refit_x
    logging.info("Refitting the locked models on %d training questions", len(fit_answers))
    fit_start = perf_counter()
    models = {
        method: fit_ranker(fit_x[:, :, features], fit_answers, *selected[method])
        for method, features in run_features.items()
    }
    final_fit_seconds = perf_counter() - fit_start
    del fit_x

    logging.info("Refit complete. Opening the official test questions")
    test = load_questions(splits / "test_questions.csv", game_ids, None)
    test_details = {}
    test_x = score_history(game_ids, test, refit_paths, TEST_CUTOFF, device, details=test_details)
    np.savez_compressed(
        output / "test_warm_itemknn.npz", users=test[0], candidates=test[1], scores=test_x[:, :, 0],
    )
    baseline = answer_ranks(test_x[:, :, 0], test[2])
    rows.append(summarize("itemknn", baseline, baseline, "test"))
    rank_rows = {"user_id": test[0], "rank_itemknn": baseline}
    ranking_seconds = {}
    for method, features in run_features.items():
        scoring_start = perf_counter()
        scores = score_ranker(models[method], test_x[:, :, features])
        ranks = answer_ranks(scores, test[2])
        ranking_seconds[method] = perf_counter() - scoring_start
        rows.append(summarize(method, ranks, baseline, "test"))
        rank_rows[f"rank_{method}"] = ranks
    pd.DataFrame(rank_rows).to_csv(output / "test_answer_ranks.csv", index=False)
    (output / "refit_data.json").write_text(json.dumps({
        "additional_history_reviews": refit_counts[0], "additional_target_reviews": refit_counts[1],
        "additional_eligible_users": refit_counts[2], "additional_questions": len(refit[2]),
        "total_fit_questions": len(fit_answers), "seed": args.seed + 1,
    }, indent=2) + "\n")
    (output / "test_timing.json").write_text(json.dumps({
        "device": device_name, "all_final_tree_fits_seconds": final_fit_seconds,
        "test_shared": {key: value for key, value in test_details.items() if key.endswith("_seconds")},
        "test_additional_tree_scoring_and_answer_rank_seconds": ranking_seconds,
    }, indent=2) + "\n")
    result = pd.DataFrame(rows)
    result.to_csv(output / "metrics.csv", index=False)
    print(result.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eda-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=SEED,
                        help="samples the training questions (seed) and the refit questions (seed + 1); "
                             "the trees themselves are deterministic (no subsampling, no early stopping)")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    with torch.inference_mode():
        run(parser.parse_args())
