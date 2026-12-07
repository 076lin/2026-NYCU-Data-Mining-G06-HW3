"""Compare warm fusion settings on a tuning/audit split of validation users."""
import argparse
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from evaluate import bootstrap_diff, metrics_from_ranks
from run import (
    build_similarities, build_tags, guarded_tag_ranking, load_interactions,
    load_questions, normalize_cf_scores, score_questions,
)


def warm_scores(eda_dir, device):
    games = pd.read_csv(eda_dir / "processed/games_clean.csv", usecols=["app_id", "tags"])
    game_ids = games.app_id.to_numpy()
    questions = load_questions(eda_dir / "splits/valid_questions.csv", game_ids, None)
    _, candidates, answers = questions
    selected = np.unique(candidates)
    lookup = np.full(len(game_ids), -1, dtype=np.int32)
    lookup[selected] = np.arange(len(selected))
    interactions = load_interactions([eda_dir / "splits/train.csv"], game_ids)
    tags = build_tags(games, device)
    # On CPU, keep the similarity bank file-backed to limit memory pressure.
    with TemporaryDirectory(prefix="steam-warm-bank-") as tmp:
        bank_path = Path(tmp) / "similarities.bin" if device.type == "cpu" else None
        bank = build_similarities(interactions, selected, device, bank_file=bank_path)
        cf, tag_scores = score_questions(questions, interactions, lookup, bank, tags, neighbors=20)
        del bank

    popularity = np.asarray(interactions.sum(axis=0)).ravel()
    has_tags = games.tags.fillna("").ne("").to_numpy()
    return {
        "cf": cf,
        "tags": tag_scores,
        "pop": np.log1p(popularity[candidates]),
        "has_tags": has_tags[candidates],
        "answers": answers,
    }


def answer_ranks(scores, answers):
    answer_scores = np.take_along_axis(scores, answers[:, None], axis=1)
    ahead = (scores > answer_scores) | (
        (scores == answer_scores) & (np.arange(scores.shape[1]) < answers[:, None])
    )
    return ahead.sum(axis=1) + 1


def run_study(data, output):
    cf, tags, pop, has_tags, answers = (data[key] for key in ("cf", "tags", "pop", "has_tags", "answers"))
    baseline = answer_ranks(cf, answers)
    cf_normalized = normalize_cf_scores(cf)
    pop = pop - pop.min(axis=1, keepdims=True)
    pop = pop / np.maximum(pop.max(axis=1, keepdims=True), 1e-12)
    perm = np.random.default_rng(42).permutation(len(answers))
    tuning, audit = np.split(perm, [len(perm) * 7 // 10])
    output.mkdir(parents=True, exist_ok=True)

    rows = []
    rank_by_trial = {}
    def record(family, pop_weight, tag_weight, ranks):
        key = (family, pop_weight, tag_weight)
        rank_by_trial[key] = ranks
        rows.append({
            "family": family,
            "pop_weight": pop_weight,
            "tag_weight": tag_weight,
            **{k: v for k, v in metrics_from_ranks(ranks[tuning]).items()},
        })

    record("itemknn", 0.0, 0.0, baseline)
    for weight in (0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05):
        record("raw_tags", 0.0, weight, answer_ranks(cf + weight * tags, answers))
    for pop_weight in (0.0, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.2):
        base = cf_normalized + pop_weight * pop
        if pop_weight:
            record("itemknn_pop", pop_weight, 0.0, answer_ranks(base, answers))
        family = "guarded_tags" if pop_weight == 0 else "guarded_tags_pop"
        for weight in (0.005, 0.015, 0.04, 0.08, 0.15, 0.3):
            trial_ranks, _ = guarded_tag_ranking(base, tags, has_tags, answers, weight)
            record(family, pop_weight, weight, trial_ranks)

    sweep = pd.DataFrame(rows).sort_values("NDCG@10", ascending=False, kind="stable")
    sweep.to_csv(output / "tuning_grid.csv", index=False)
    report = []
    for row in sweep.drop_duplicates("family").itertuples(index=False):
        family, pop_weight, tag_weight = row.family, row.pop_weight, row.tag_weight
        selected_ranks = rank_by_trial[family, pop_weight, tag_weight]
        delta, ci = bootstrap_diff(selected_ranks[audit], baseline[audit])
        report.append({
            "family": family, "pop_weight": pop_weight, "tag_weight": tag_weight,
            **metrics_from_ranks(selected_ranks[audit]),
            "delta_ndcg_vs_itemknn": delta, "ci_low": ci[0], "ci_high": ci[1],
        })
    frame = pd.DataFrame(report)
    frame.to_csv(output / "audit_scores.csv", index=False)
    hybrid = sweep.loc[sweep.family.eq("guarded_tags_pop")].iloc[0]
    popularity_only = cf_normalized + hybrid.pop_weight * pop
    tag_delta, tag_ci = bootstrap_diff(
        rank_by_trial[hybrid.family, hybrid.pop_weight, hybrid.tag_weight][audit],
        answer_ranks(popularity_only, answers)[audit],
    )
    supported = has_tags[np.arange(len(answers)), answers]
    diagnostics = {
        "tuning_users": len(tuning),
        "audit_users": len(audit),
        "fraction_answers_missing_tags": float((~supported).mean()),
        "median_per_user_max_itemknn_score": float(np.median(cf.max(axis=1))),
        "median_per_user_max_tag_score": float(np.median(tags.max(axis=1))),
        "median_per_user_max_itemknn_gap": float(np.median(np.ptp(cf, axis=1))),
        "tag_delta_at_same_pop_weight": float(tag_delta),
        "tag_delta_ci_at_same_pop_weight": tag_ci.tolist(),
    }
    (output / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n")
    print(json.dumps(diagnostics, indent=2), flush=True)
    print(frame.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eda-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--score-cache", type=Path, help="optional validation-only score cache")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    with torch.inference_mode():
        if args.score_cache is not None and args.score_cache.is_file():
            with np.load(args.score_cache) as scores:
                data = dict(scores)
        else:
            data = warm_scores(args.eda_dir, torch.device(args.device))
            if args.score_cache is not None:
                np.savez_compressed(args.score_cache, **data)
        run_study(data, args.output_dir)
