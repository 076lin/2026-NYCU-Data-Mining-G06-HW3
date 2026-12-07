"""Evaluate release recency and its combination with the existing SteamSpy tag scorer."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from compare_tag_sources import SOURCES, cosine_scores, guarded_ranks, load_binary_tags
from evaluate import bootstrap_diff, metrics_from_ranks
from run import guarded_tag_ranking, load_interactions, load_questions, ranks


WEIGHTS = (0.0, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 16.0, 24.0, 32.0, 64.0, 128.0)
SEED = 2026


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_scores(data, question_path, phase):
    catalog = pd.read_csv(data / "processed/games_clean.csv", usecols=["app_id", "date_release"])
    questions = load_questions(question_path, catalog.app_id.to_numpy(), None)
    _, candidates, answers = questions
    query_dates = pd.read_csv(question_path, usecols=["answer_date"]).answer_date.to_numpy(dtype="datetime64[D]")
    releases = catalog.date_release.to_numpy(dtype="datetime64[D]")[candidates]
    if np.isnat(query_dates).any() or np.isnat(releases).any():
        raise ValueError("Every cold question and candidate must have its date available")
    age = (query_dates[:, None] - releases).astype("float64")
    rng = np.random.default_rng(SEED)
    jitter = rng.random(age.shape) * 1e-9
    # Keep a separate exact newest-first reference, including scheduled release dates.
    newest = -age + jitter * (np.abs(age).max() + 1)
    recency = -np.log1p(np.maximum(age, 0)) + jitter
    history = ["train.csv"] if phase == "valid" else ["train.csv", "valid.csv"]
    interactions = load_interactions([data / "splits" / name for name in history], catalog.app_id.to_numpy())
    if interactions[:, np.unique(candidates)].nnz:
        raise ValueError("Cold candidates include items with positive history")
    tags = load_binary_tags(data / "processed" / SOURCES["steamspy_backfilled"], catalog.app_id.to_numpy())
    cosine, has_tags = cosine_scores(questions, interactions, tags)
    tags_only = guarded_ranks(questions, np.zeros_like(cosine), cosine, has_tags, 1.0)[0]
    baseline, baseline_order = ranks(recency, answers)
    missing_slots = ~np.take_along_axis(has_tags, baseline_order, axis=1)
    return questions, age, newest, recency, cosine, has_tags, tags_only, baseline, baseline_order, missing_slots


def run(args):
    data, output, phase = args.eda_dir, args.output_dir, args.phase
    output.mkdir(parents=True, exist_ok=True)
    question_path = data / "splits" / f"{phase}_cold_questions.csv"
    lock_path = output / "locked_settings.json"
    if phase == "test":
        settings = json.loads(lock_path.read_text())
        validation = data / "splits/valid_cold_questions.csv"
        if settings["validation_question_sha256"] != file_digest(validation):
            raise ValueError("The cold validation questions differ from those used for weight selection")

    (questions, age, newest, recency, cosine, has_tags, tags_only,
     baseline, baseline_order, missing_slots) = load_scores(data, question_path, phase)
    users, _, answers = questions
    newest_ranks = ranks(newest, answers)[0]
    if phase == "valid":
        trials = []
        for weight in WEIGHTS:
            answer_ranks, _ = guarded_tag_ranking(recency, cosine, has_tags, answers, weight)
            trials.append({"tag_weight": weight, **metrics_from_ranks(answer_ranks)})
        winner = max(trials, key=lambda row: row["NDCG@10"])
        settings = {
            "tag_weight": winner["tag_weight"], "selection_metric": "NDCG@10",
            "recency": "-log1p(max(answer_date - date_release, 0))",
            "score": "recency + tag_weight * cosine",
            "missing_tags": "Keep candidate in its recency-only position",
            "tag_source": SOURCES["steamspy_backfilled"], "tie_seed": SEED,
            "validation_question_sha256": file_digest(question_path),
        }
        pd.DataFrame(trials).to_csv(output / "validation_grid.csv", index=False)
        lock_path.write_text(json.dumps(settings, indent=2) + "\n")
    hybrid, order = guarded_tag_ranking(recency, cosine, has_tags, answers, settings["tag_weight"])
    if not np.array_equal(order[missing_slots], baseline_order[missing_slots]):
        raise AssertionError("A missing-tag candidate changed position")

    all_ranks = {
        "steamspy_tags": tags_only, "newest_first": newest_ranks,
        "recency_clipped": baseline, "recency_plus_steamspy_tags": hybrid,
    }
    row_indices = np.arange(len(users))
    answer_age = age[row_indices, answers].astype(int)
    pd.DataFrame({
        "user_id": users, "answer_age_days": answer_age,
        **{f"rank_{name}": values for name, values in all_ranks.items()},
    }).to_csv(output / f"{phase}_answer_ranks.csv", index=False)
    rows = []
    for subset, eligible in [("all", np.ones(len(users), dtype=bool)), ("answer_released", answer_age >= 0)]:
        for method, method_ranks in all_ranks.items():
            delta, ci = bootstrap_diff(method_ranks[eligible], newest_ranks[eligible])
            rows.append({
                "phase": phase, "subset": subset, "method": method,
                **metrics_from_ranks(method_ranks[eligible]),
                "delta_ndcg_vs_newest": delta, "ci_low": ci[0], "ci_high": ci[1],
            })
    table = pd.DataFrame(rows)
    table.to_csv(output / f"{phase}_metrics.csv", index=False)
    delta, ci = bootstrap_diff(hybrid, baseline)
    (output / f"{phase}_diagnostics.json").write_text(json.dumps({
        "question_sha256": file_digest(question_path),
        "negative_age_answers": int((answer_age < 0).sum()),
        "negative_age_distractors": int((age < 0).sum() - (answer_age < 0).sum()),
        "paired_hybrid_minus_clipped_ndcg": {"delta": float(delta), "ci": ci.tolist()},
    }, indent=2) + "\n")
    print(f"Locked tag weight: {settings['tag_weight']:g}")
    print(table[table.subset.eq("all")].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eda-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--phase", choices=("valid", "test"), required=True)
    run(parser.parse_args())
