"""Run answer-date logistic experiments directly from the Steam archive and New EDA."""

import argparse
import gc
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from data import END, ORIGIN, QUESTION_HASHES, TEST, VALID, Reviews, align_split, catalog, day, read_questions, read_raw_history
from features import build_features, catalog_vectors

HERE = Path(__file__).resolve().parent
HW3 = HERE.parents[1]
SEED = 2026
PENALTIES = (1e-5, 1e-4, 1e-3, 1e-2)
NEGATIVE_SAMPLE = 24


def ranks(scores, ties, answers):
    pos = np.arange(len(answers))
    truth = scores[pos, answers, None]
    truth_tie = ties[pos, answers, None]
    return 1 + ((scores > truth) | ((scores == truth) & (ties > truth_tie))).sum(axis=1)


def ties_for(shape, test=False):
    rng = np.random.default_rng(0)
    # Match the shared evaluator's Warm MostPop tie stream.
    rng.bit_generator.advance(int(np.prod(shape)) + (3_000_000 if test else 0))
    return rng.random(shape)


def ndcg(answer_ranks):
    return np.where(answer_ranks <= 10, 1 / np.log2(answer_ranks + 1), 0).mean()


def training_rows(x, answers, question_rows, sample=False):
    width = x.shape[1]
    positives = answers[question_rows]
    if sample:
        random = np.random.default_rng(SEED).random((len(question_rows), width))
        random[np.arange(len(question_rows)), positives] = np.inf
        negatives = np.argpartition(random, NEGATIVE_SAMPLE - 1, axis=1)[:, :NEGATIVE_SAMPLE]
        candidates = np.column_stack((positives, negatives))
        weights = np.full(candidates.shape, (width - 1) / NEGATIVE_SAMPLE, dtype=np.float32)
        weights[:, 0] = 1
    else:
        candidates = np.broadcast_to(np.arange(width), (len(question_rows), width))
        weights = None
    ids = (question_rows[:, None] * width + candidates).ravel()
    y = (candidates == positives[:, None]).ravel()
    return ids, y, None if weights is None else weights.ravel()


def fit(x, answers, question_rows, columns, penalty, sample=False):
    indices, y, weights = training_rows(x, answers, question_rows, sample)
    flat = x.reshape(-1, x.shape[-1])
    data = np.ascontiguousarray(flat[indices[:, None], columns], dtype=np.float64)
    scaler = StandardScaler(copy=False)
    data = scaler.fit_transform(data, sample_weight=weights)
    mass = len(indices) if weights is None else weights.sum(dtype=np.float64)
    model = LogisticRegression(C=1 / (mass * penalty), solver="lbfgs", max_iter=400, tol=1e-6)
    model.fit(data, y, sample_weight=weights)
    if model.n_iter_.max() == model.max_iter:
        raise RuntimeError("Logistic regression reached its iteration limit")
    raw = np.zeros(x.shape[-1], dtype=np.float64)
    raw[list(columns)] = model.coef_[0] / scaler.scale_
    return {"weights": raw, "intercept": float(model.intercept_[0] - scaler.mean_ @ raw[list(columns)]),
            "standardized_weights": model.coef_[0], "iterations": int(model.n_iter_[0])}


def predict(x, settings, question_rows=None):
    weights = settings["weights"].astype(np.float32)
    if question_rows is None:
        return x @ weights + settings["intercept"]
    # Compute only the requested questions without copying all their features.
    return np.vstack([x[part] @ weights for part in np.array_split(question_rows, 8)]) + settings["intercept"]


DEFAULT_COLD = True


def baselines(x, names, cold):
    if cold:
        return {"Newest": -x[..., names.index("log_days_since_release")]}
    return {"MostPop": x[..., names.index("log_total_reviews")],
            "RecentPop30": x[..., names.index("log_reviews_30d")]}


def score_phase(x, q, names, fitted, ties, cold):
    scores = baselines(x, names, cold)
    scores.update({key: predict(x, model) for key, model in fitted.items()})
    return {name: ranks(values, ties, q.answers) for name, values in scores.items()}


def question_ties(shape, test, cold):
    if not cold:
        return ties_for(shape, test=test)
    return np.random.default_rng(SEED + int(test)).random(shape)


def fit_and_validate(x, q, names, groups, cold, warm_spec):
    ties = question_ties(q.candidates.shape, False, cold)
    folds = list(KFold(n_splits=5, shuffle=True, random_state=SEED).split(q.frame))
    nonconstant = np.flatnonzero(np.ptp(x.reshape(-1, len(names)), axis=0) > 0)
    tuning = []
    if cold:
        # Candidate ablations are fixed. Tune only the shared L2 coefficient
        # on a 3,000 / 1,000 question screen, leaving one fold out of screening.
        screen = folds[1][1]
        inner_train = np.setdiff1d(folds[0][0], screen, assume_unique=True)
        for penalty in PENALTIES:
            params = fit(x, q.answers, inner_train, tuple(nonconstant), penalty, sample=True)
            rank = ranks(predict(x, params, screen), ties[screen], q.answers[screen])
            tuning.append({"l2_penalty": penalty, "screen_ndcg_at_10": ndcg(rank)})
        penalty = max(tuning, key=lambda item: item["screen_ndcg_at_10"])["l2_penalty"]
        no_tags = set(groups["tag_similarity"] + groups["genres"])
        subsets = {"Full_Logistic": tuple(names),
                   "No_Tags_Genres_Logistic": tuple(name for name in names if name not in no_tags)}
    else:
        spec = json.loads(warm_spec.read_text(encoding="utf-8"))
        if spec["seed"] != SEED:
            raise ValueError("Warm reference seed differs from the paired protocol")
        subsets = {"Selected_Logistic": (*spec["features"], "release_date_missing")}
        penalty = spec["l2_penalty"]

    rank_map = score_phase(x, q, names, {}, ties, cold)
    fitted, model_audit = {}, {}
    for method, chosen in subsets.items():
        indices = tuple(names.index(name) for name in chosen)
        active = tuple(i for i in indices if i in nonconstant)
        if not active:
            raise ValueError(f"No nonconstant features for {method}")
        buffer = np.empty(q.candidates.shape, dtype=np.float32)
        for fold, (train, scored) in enumerate(folds, 1):
            fit_fold = fit(x, q.answers, train, active, penalty)
            buffer[scored] = predict(x, fit_fold, scored)
            print(f"{method} validation fold {fold}/{len(folds)}", flush=True)
        rank_map[method] = ranks(buffer, ties, q.answers)
        final = fit(x, q.answers, np.arange(len(q.frame)), active, penalty)
        fitted[method] = final
        model_audit[method] = {"configured_features": list(chosen),
                               "nonconstant_features": [names[i] for i in active],
                               "coef_by_feature": {names[i]: float(final["weights"][i]) for i in indices},
                               "intercept": final["intercept"], "iterations": final["iterations"]}
    fold_rows = len(folds[0][1])
    locked = {"seed": SEED, "l2_penalty": penalty, "n_folds": len(folds),
              "oof_held_out_questions_per_fold": fold_rows, "oof_train_questions_per_fold": len(q.frame) - fold_rows,
              "refit_questions": len(q.frame), "models": model_audit, "groups": groups}
    if cold:
        locked["screen"] = {"train_questions": len(inner_train), "score_questions": len(screen),
                            "excluded_questions": fold_rows, "negatives_sampled_per_question": NEGATIVE_SAMPLE,
                            "trials": tuning}
    return rank_map, fitted, locked


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def release_audit(q, games, cutoff):
    from features import release_date_features

    ages, missing, after = release_date_features(q, games)
    rows = np.arange(len(q.frame))
    candidates_after = pd.to_datetime(games.date_release).to_numpy(dtype="datetime64[D]")[q.candidates]
    cutoff_after = candidates_after > np.datetime64(cutoff)

    def counts(mask):
        positives = int(mask[rows, q.answers].sum())
        return {"correct": positives, "distractors": int(mask.sum()) - positives}

    return {"questions": len(q.frame), "missing_release": counts(missing),
            "release_after_cutoff": counts(cutoff_after), "release_after_answer_date": counts(after),
            "zero_age_after_clipping": counts(ages == 0)}


def write_results(out, valid_q, test_q, valid_ranks, test_ranks, cold, prior_ranks, metrics, bootstrap):
    diffs, summary, frames = [], [], []
    for phase, q, ranks_by_method in (("validation_oof", valid_q, valid_ranks), ("test", test_q, test_ranks)):
        summary.extend({"split": phase, "method": name, **metrics(values)} for name, values in ranks_by_method.items())
        frames.append(q.frame.drop(columns="candidates").assign(
            split=phase, **{f"rank_{name}": values for name, values in ranks_by_method.items()}))
    if cold:
        left = "Full_Logistic"
        comparison = ("Newest", "No_Tags_Genres_Logistic")
    else:
        left = "Selected_Logistic"
        comparison = ("MostPop", "RecentPop30")
        if prior_ranks is not None and prior_ranks.is_file():
            previous = pd.read_csv(prior_ranks)
            previous = previous.loc[previous.split == "test"].reset_index(drop=True)
            keys = ["user_id", "answer_app_id", "answer_date"]
            pd.testing.assert_frame_equal(previous[keys], test_q.frame[keys].reset_index(drop=True))
            test_ranks = {**test_ranks, "Old_Cutoff_Logistic": previous.rank_Selected_Logistic.to_numpy()}
            comparison += ("Old_Cutoff_Logistic",)
            summary.append({"split": "test", "method": "Old_Cutoff_Logistic", **metrics(test_ranks[comparison[-1]])})
            frames[-1]["rank_Old_Cutoff_Logistic"] = previous.rank_Selected_Logistic.to_numpy()
    for reference in comparison:
        a, b = test_ranks[left], test_ranks[reference]
        diff, ci = bootstrap(a, b)
        diffs.append({"split": "test", "method": left, "reference": reference,
                      "ndcg_delta": diff, "ci_low": ci[0], "ci_high": ci[1],
                      "new_hits": int(((a <= 10) & (b > 10)).sum()),
                      "lost_hits": int(((a > 10) & (b <= 10)).sum())})
    for filename, records in (("metrics.csv", summary), ("comparisons.csv", diffs)):
        pd.DataFrame(records).to_csv(out / filename, index=False, float_format="%.8f")
    pd.concat(frames, ignore_index=True).to_csv(out / "question_ranks.csv", index=False)


def aligned_history(dataset, eda, games):
    raw = read_raw_history(dataset, games)
    ids = games.index.to_numpy()
    audit = {}
    for name, start, stop in (("train", str(ORIGIN), VALID), ("valid", VALID, TEST)):
        raw[name], audit[name] = align_split(eda / "splits" / f"{name}.csv", raw[name], ids, start, stop)
    return raw, audit


def run(dataset, eda, out, *, cold, warm_spec, reference_ranks, history_loader=aligned_history):
    started = perf_counter()
    sys.path.insert(0, str(eda / "scripts"))
    from evaluate import bootstrap_diff, metrics_from_ranks

    out.mkdir(parents=True, exist_ok=True)
    games = catalog(dataset, eda)
    tags = catalog_vectors(games)
    game_ids = games.index.to_numpy()
    split_dir = eda / "splits"
    histories, review_audit = history_loader(dataset, eda, games)
    suffix = "_cold" if cold else ""
    valid_file = f"valid{suffix}_questions.csv"
    test_file = f"test{suffix}_questions.csv"
    q_valid = read_questions(split_dir / valid_file, game_ids, VALID, TEST)
    print(f"Building {len(q_valid.frame):,} validation questions", flush=True)
    x, names, groups = build_features(histories["train"], q_valid, games, tags, day(VALID), cold=cold)
    valid_ranks, fitted, locked = fit_and_validate(x, q_valid, names, groups, cold, warm_spec)
    write_json(out / "locked_settings.json", locked)
    del x
    gc.collect()
    print("Settings locked; opening the official test questions", flush=True)
    q_test = read_questions(split_dir / test_file, game_ids, TEST, END)
    full_history = Reviews.combine((histories["train"], histories["valid"]))
    del histories
    x, test_names, _ = build_features(full_history, q_test, games, tags, day(TEST), cold=cold)
    if test_names != names:
        raise ValueError("Feature schema changed between validation and test")
    ties = question_ties(q_test.candidates.shape, True, cold)
    test_ranks = score_phase(x, q_test, names, fitted, ties, cold)
    if cold:
        # Diagnostic for the teammate's reference that sorts the raw dates directly.
        raw_date = pd.to_datetime(games.date_release, errors="coerce").to_numpy(dtype="datetime64[D]")
        raw_scores = (raw_date - np.datetime64("2014-01-01")).astype(np.float64)
        raw_scores[np.isnat(raw_date)] = -np.inf
        raw_ranks = ranks(raw_scores[q_test.candidates], ties, q_test.answers)
    write_results(out, q_valid, q_test, valid_ranks, test_ranks, cold, reference_ranks, metrics_from_ranks, bootstrap_diff)
    audit = {"experiment": "cold" if cold else "warm", "dataset": str(dataset.resolve()), "eda": str(eda.resolve()),
             "review_alignment": review_audit, "questions_sha256": {f: QUESTION_HASHES[f] for f in (valid_file, test_file)},
             "cutoffs": {"validation": VALID, "test": TEST}, "release_reference": "answer_date",
             "release_age_missing": "within-query median observed age; all-missing fallback 0",
             "validation_release": release_audit(q_valid, games, VALID),
             "test_release": release_audit(q_test, games, TEST),
             "runtime_seconds": round(perf_counter() - started, 2)}
    if cold:
        audit["test_raw_date_newest"] = metrics_from_ranks(raw_ranks)
    write_json(out / "audit.json", audit)
    print(pd.read_csv(out / "metrics.csv").to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cold", action=argparse.BooleanOptionalAction, default=DEFAULT_COLD)
    parser.add_argument("--dataset-dir", type=Path, default=HW3 / "dataset")
    parser.add_argument("--eda-dir", type=Path, default=HW3 / "New EDA" / "seanlin")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--warm-spec", type=Path, default=HERE.parent / "logistic_warm" / "warm_model_spec.json")
    parser.add_argument("--reference-ranks", type=Path,
                        default=HW3 / "model/logistic regression/results_full_features/question_ranks.csv")
    args = parser.parse_args()
    out = args.output_dir or HERE / ("results_cold" if args.cold else "results_warm")
    with threadpool_limits(limits=4):
        run(args.dataset_dir, args.eda_dir, out, cold=args.cold,
            warm_spec=args.warm_spec, reference_ranks=args.reference_ranks)


if __name__ == "__main__":
    main()
