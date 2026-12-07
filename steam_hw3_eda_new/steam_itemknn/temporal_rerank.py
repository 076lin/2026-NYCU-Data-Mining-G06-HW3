"""Learn a warm reranker from historical ItemKNN and review activity features."""
import argparse
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
import torch

from evaluate import bootstrap_diff, metrics_from_ranks
from run import build_similarities, load_interactions, load_questions, score_questions
from tune_warm import answer_ranks

WINDOWS = (30, 90, 180, 365)


def collect_activity(paths, game_ids, cutoff, *, filter_history=False):
    game_index = pd.Index(game_ids)
    reviews = np.zeros((len(WINDOWS) + 1, len(game_ids)), dtype=np.int64)
    positive = np.zeros_like(reviews)
    windows = [cutoff - np.timedelta64(days, "D") for days in WINDOWS]
    for path in paths:
        for chunk in pd.read_csv(
            path, usecols=["app_id", "date", "is_recommended"],
            dtype={"app_id": "int32", "is_recommended": "bool"}, chunksize=1_000_000,
        ):
            dates = chunk.date.to_numpy(dtype="datetime64[D]")
            items = game_index.get_indexer(chunk.app_id)
            if (items < 0).any() or np.isnat(dates).any():
                raise ValueError(f"Unknown app or invalid review date in {path}")
            liked = chunk.is_recommended.to_numpy()
            before = dates < cutoff
            if filter_history:
                dates, items, liked = dates[before], items[before], liked[before]
            elif not before.all():
                raise ValueError(f"Unexpected review at or after {cutoff} in {path}")
            reviews[0] += np.bincount(items, minlength=len(game_ids))
            positive[0] += np.bincount(items[liked], minlength=len(game_ids))
            for i, low in enumerate(windows, start=1):
                recent = dates >= low
                reviews[i] += np.bincount(items[recent], minlength=len(game_ids))
                positive[i] += np.bincount(items[recent & liked], minlength=len(game_ids))
    return reviews, positive


def relative_rank(values):
    return pd.DataFrame(values).rank(axis=1, method="average", pct=True).to_numpy(dtype=np.float32)


def make_features(cf, candidates, reviews, positive):
    cf_rank = relative_rank(cf)
    relative_cf = cf / np.maximum(cf.max(axis=1, keepdims=True), 1e-12)
    cf_features = [cf, relative_cf, cf_rank]
    all_time, recent = [], []
    for i in range(len(reviews)):
        n = reviews[i][candidates]
        likes = positive[i][candidates]
        rate = (likes + 8.6) / (n + 10)
        destination = all_time if i == 0 else recent
        destination.extend([np.log1p(n), np.log1p(likes), rate, relative_rank(n)])
    # The short-window fraction distinguishes current activity from lifetime popularity.
    recent.extend([
        (reviews[i][candidates] + 1) / (reviews[-1][candidates] + 2)
        for i in (1, 2)
    ])
    return np.stack(cf_features + all_time + recent, axis=-1).astype(np.float32)


def build_features(eda_dir, phase, device, cf_cache=None, details=None):
    game_ids = pd.read_csv(eda_dir / "processed/games_clean.csv", usecols=["app_id"]).app_id.to_numpy()
    questions_path = eda_dir / "splits" / f"{phase}_questions.csv"
    questions = load_questions(questions_path, game_ids, None)
    question_dates = pd.read_csv(questions_path, usecols=["answer_date"]).answer_date.to_numpy(dtype="datetime64[D]")
    history = ["train.csv"] if phase == "valid" else ["train.csv", "valid.csv"]
    paths = [eda_dir / "splits" / name for name in history]
    cutoff = np.datetime64("2022-01-01" if phase == "valid" else "2022-07-01")
    logging.info("Computing historical review counts for %s questions", phase)
    features = score_history(game_ids, questions, paths, cutoff, device, cf_cache, details)
    return features, questions[2], question_dates


def score_history(game_ids, questions, paths, cutoff, device, cf_cache=None, details=None, *, filter_history=False):
    """Build candidate features with review history strictly before the cutoff."""
    _, candidates, answers = questions
    t0 = perf_counter()
    reviews, positive = collect_activity(paths, game_ids, cutoff, filter_history=filter_history)
    activity_seconds = perf_counter() - t0
    t0 = perf_counter()
    if cf_cache is not None:
        with np.load(cf_cache) as cache:
            if not np.array_equal(cache["answers"], answers) or not np.allclose(
                cache["pop"], np.log1p(positive[0][candidates]), atol=1e-5
            ):
                raise ValueError("The ItemKNN score cache does not match validation candidates")
            cf = cache["cf"]
    else:
        selected = np.unique(candidates)
        lookup = np.full(len(game_ids), -1, dtype=np.int32)
        lookup[selected] = np.arange(len(selected))
        interactions = load_interactions(paths, game_ids, before=cutoff if filter_history else None)
        with TemporaryDirectory(prefix="steam-temporal-bank-") as tmp:
            bank_path = Path(tmp) / "similarities.bin" if device.type == "cpu" else None
            bank = build_similarities(interactions, selected, device, bank_file=bank_path)
            no_tags = torch.zeros((len(game_ids) + 1, 1), device=device)
            cf_build_seconds = perf_counter() - t0
            t0 = perf_counter()
            cf, _ = score_questions(questions, interactions, lookup, bank, no_tags, neighbors=20)
            cf_score_seconds = perf_counter() - t0
            del bank
    t0 = perf_counter()
    features = make_features(cf, candidates, reviews, positive)
    if details is not None:
        details.update(
            activity_seconds=activity_seconds,
            assemble_seconds=perf_counter() - t0,
            cf_build_seconds=None if cf_cache is not None else cf_build_seconds,
            cf_score_seconds=None if cf_cache is not None else cf_score_seconds,
            game_ids=game_ids, candidates=candidates, reviews=reviews, positive=positive,
        )
    return features


def fit_ranker(x_train, answers, iterations, leaves):
    labels = np.zeros(x_train.shape[:2], dtype=np.uint8)
    labels[np.arange(len(answers)), answers] = 1
    model = HistGradientBoostingClassifier(
        max_iter=iterations, max_leaf_nodes=leaves, learning_rate=0.1,
        min_samples_leaf=50, l2_regularization=2, early_stopping=False, random_state=42,
    )
    model.fit(x_train.reshape(-1, x_train.shape[-1]), labels.ravel())
    return model


def score_ranker(model, x_eval):
    return model.decision_function(x_eval.reshape(-1, x_eval.shape[-1])).reshape(x_eval.shape[:2])


def fit_and_score(x_train, answers, x_eval, iterations, leaves, timing=None):
    t0 = perf_counter()
    model = fit_ranker(x_train, answers, iterations, leaves)
    fit_seconds = perf_counter() - t0
    t0 = perf_counter()
    scores = score_ranker(model, x_eval)
    if timing is not None:
        timing.update(fit_seconds=fit_seconds, score_seconds=perf_counter() - t0)
    return scores


def summarize(name, ranks, baseline, phase):
    delta, ci = bootstrap_diff(ranks, baseline)
    return {
        "phase": phase, "method": name, **metrics_from_ranks(ranks),
        "delta_ndcg_vs_itemknn": delta, "ci_low": ci[0], "ci_high": ci[1],
    }


def run_study(args):
    x, answers, dates = build_features(args.eda_dir, "valid", torch.device(args.device), args.cf_cache)
    fit = dates < np.datetime64("2022-04-01")
    tune = (dates >= np.datetime64("2022-04-01")) & (dates < np.datetime64("2022-05-01"))
    audit = dates >= np.datetime64("2022-05-01")
    if not (fit.any() and tune.any() and audit.any()):
        raise ValueError("Expected validation queries from January through June 2022")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    baseline = answer_ranks(x[audit, :, 0], answers[audit])
    rows = [summarize("itemknn", baseline, baseline, "validation_audit")]
    tuning_rows = []
    families = {
        "activity_only": slice(3, None),
        "itemknn_all_time": slice(None, 7),
        "itemknn_temporal": slice(None),
    }
    selected = {}
    # The audit partition is scored after hyperparameters are selected on April.
    for name, cols in families.items():
        logging.info("Tuning %s", name)
        best = None
        for iterations, leaves in ((60, 15), (120, 15), (100, 31)):
            scores = fit_and_score(x[fit, :, cols], answers[fit], x[tune, :, cols], iterations, leaves)
            metric = metrics_from_ranks(answer_ranks(scores, answers[tune]))["NDCG@10"]
            tuning_rows.append({"method": name, "iterations": iterations, "leaves": leaves, "NDCG@10": metric})
            if best is None or metric > best[0]:
                best = metric, iterations, leaves
        _, iterations, leaves = best
        selected[name] = (iterations, leaves)
        before_audit = fit | tune
        scores = fit_and_score(x[before_audit, :, cols], answers[before_audit], x[audit, :, cols], iterations, leaves)
        rows.append(summarize(name, answer_ranks(scores, answers[audit]), baseline, "validation_audit"))

    config = {
        "ranker_fit_queries": int(fit.sum()), "parameter_tuning_queries": int(tune.sum()),
        "audit_queries": int(audit.sum()), "iterations_and_leaves": selected,
    }
    if args.test:
        logging.info("Scoring the original warm test questions at the selected settings")
        xt, at, _ = build_features(args.eda_dir, "test", torch.device(args.device))
        test_base = answer_ranks(xt[:, :, 0], at)
        rows.append(summarize("itemknn", test_base, test_base, "test"))
        for name, cols in families.items():
            scores = fit_and_score(x[:, :, cols], answers, xt[:, :, cols], *selected[name])
            rows.append(summarize(name, answer_ranks(scores, at), test_base, "test"))
    result = pd.DataFrame(rows)
    result.to_csv(args.output_dir / "metrics.csv", index=False)
    pd.DataFrame(tuning_rows).to_csv(args.output_dir / "tuning.csv", index=False)
    (args.output_dir / "settings.json").write_text(json.dumps(config, indent=2) + "\n")
    print(json.dumps(config, indent=2), flush=True)
    print(result.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eda-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--cf-cache", type=Path, help="optional validation score cache from tune_warm.py")
    parser.add_argument("--test", action="store_true")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    with torch.inference_mode():
        run_study(parser.parse_args())
