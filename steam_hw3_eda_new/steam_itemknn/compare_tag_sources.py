"""Compare tag sources on the same EDA questions with neutral missing tags."""

import argparse
from hashlib import sha256
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from evaluate import bootstrap_diff, metrics_from_ranks
from run import guarded_tag_ranking, load_interactions, load_questions, ranks


WEIGHTS = (0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0)
SOURCES = {"kaggle_only": "kaggle_only/game_tags.csv", "steamspy_backfilled": "game_tags.csv"}


def load_binary_tags(path, game_ids):
    frame = pd.read_csv(path, usecols=["app_id", "tag"])
    apps = pd.Index(game_ids).get_indexer(frame.app_id)
    if (apps < 0).any():
        raise ValueError(f"Tag references an unknown app in {path}")
    tags, vocab = pd.factorize(frame.tag, sort=True)
    matrix = sparse.csr_matrix(
        (np.ones(len(apps), dtype=np.float32), (apps, tags)), shape=(len(game_ids), len(vocab)),
    )
    matrix.data.fill(1)
    return matrix


def cosine_scores(questions, interactions, tags):
    users, candidates, _ = questions
    profiles = interactions[users] @ tags
    profile_norm = np.sqrt(np.asarray(profiles.multiply(profiles).sum(axis=1)).ravel())
    item_norm = np.sqrt(np.diff(tags.indptr)).astype(np.float32)
    scores = np.zeros(candidates.shape, dtype=np.float32)
    question_width = candidates.shape[1]
    for start in range(0, len(users), 128):
        end = min(start + 128, len(users))
        players = np.repeat(np.arange(start, end), question_width)
        games = candidates[start:end].ravel()
        dot = np.asarray(tags[games].multiply(profiles[players]).sum(axis=1)).ravel()
        denominator = profile_norm[players] * item_norm[games]
        np.divide(dot, denominator, out=scores[start:end].reshape(-1), where=denominator > 0)
    return scores, item_norm[candidates] > 0


def guarded_ranks(questions, base, content, mask, weight):
    """Missing candidates retain their ItemKNN ranks; content only reorders tagged slots."""
    max_score = base.max(axis=1, keepdims=True)
    content = content * np.where(max_score > 0, max_score, 1)
    return guarded_tag_ranking(base, content, mask, questions[2], weight)


def metric_row(phase, split, method, answer_ranks, reference):
    delta, ci = bootstrap_diff(answer_ranks, reference)
    return {
        "phase": phase, "split": split, "method": method, **metrics_from_ranks(answer_ranks),
        "delta_ndcg_vs_itemknn": delta, "ci_low": ci[0], "ci_high": ci[1],
    }


def run(args):
    data, output, phase = args.eda_dir, args.output_dir, args.phase
    output.mkdir(parents=True, exist_ok=True)
    lock_path = output / "locked_tag_weights.json"
    locked = json.loads(lock_path.read_text()) if phase == "test" else None
    if locked is not None:
        for name, digest in locked["validation_question_sha256"].items():
            if sha256((data / "splits" / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"The validation question file changed after weight selection: {name}")

    game_ids = pd.read_csv(data / "processed/games_clean.csv", usecols=["app_id"]).app_id.to_numpy()
    splits = {
        "warm": data / "splits" / f"{phase}_questions.csv",
        "cold": data / "splits" / f"{phase}_cold_questions.csv",
    }
    q = {name: load_questions(path, game_ids, None) for name, path in splits.items()}
    with np.load(args.temporal_dir / f"{phase}_warm_itemknn.npz") as cached:
        if not np.array_equal(cached["users"], q["warm"][0]) or not np.array_equal(cached["candidates"], q["warm"][1]):
            raise ValueError("Warm ItemKNN cache does not match the EDA question file")
        base = {"warm": cached["scores"], "cold": np.zeros(q["cold"][1].shape, dtype=np.float32)}
    history_names = ["train.csv"] if phase == "valid" else ["train.csv", "valid.csv"]
    logging.info("%s: loading positive histories from %s", phase, ", ".join(history_names))
    interactions = load_interactions([data / "splits" / name for name in history_names], game_ids)
    counts = np.asarray(interactions.sum(axis=0)).ravel()
    if counts[q["cold"][1]].any():
        raise ValueError("Cold questions include a game with positive collaborative history")

    content = {split: {} for split in splits}
    for source, filename in SOURCES.items():
        logging.info("%s: scoring %s", phase, source)
        tags = load_binary_tags(data / "processed" / filename, game_ids)
        for split in splits:
            content[split][source] = cosine_scores(q[split], interactions, tags)

    metrics, grid, paired, weights = [], [], [], {}
    for split in splits:
        baseline, baseline_order = ranks(base[split], q[split][2])
        metrics.append(metric_row(phase, split, "itemknn", baseline, baseline))
        if phase == "valid":
            best = -np.inf
            for weight in WEIGHTS:
                scores = {
                    source: metrics_from_ranks(guarded_ranks(q[split], base[split], *values, weight)[0])["NDCG@10"]
                    for source, values in content[split].items()
                }
                objective = float(np.mean(list(scores.values())))
                grid.append({"split": split, "weight": weight, **scores, "mean_ndcg": objective})
                if objective > best:
                    best, weights[split] = objective, weight
        else:
            weights[split] = locked["weights"][split]
        logging.info("%s/%s: shared tag weight %g", phase, split, weights[split])
        answers = {"user_id": q[split][0], "rank_itemknn": baseline}
        for source, (tag_scores, mask) in content[split].items():
            rank, order = guarded_ranks(q[split], base[split], tag_scores, mask, weights[split])
            missing_slots = ~np.take_along_axis(mask, baseline_order, axis=1)
            if not np.array_equal(order[missing_slots], baseline_order[missing_slots]):
                raise AssertionError(f"Missing-tag candidate moved for {phase}/{split}/{source}")
            metrics.append(metric_row(phase, split, source, rank, baseline))
            answers[f"rank_{source}"] = rank
        delta, ci = bootstrap_diff(answers["rank_steamspy_backfilled"], answers["rank_kaggle_only"])
        paired.append({"phase": phase, "split": split, "steamspy_minus_kaggle_ndcg": delta, "ci_low": ci[0], "ci_high": ci[1]})
        pd.DataFrame(answers).to_csv(output / f"{phase}_{split}_answer_ranks.csv", index=False)

    if phase == "valid":
        pd.DataFrame(grid).to_csv(output / "tag_weight_grid.csv", index=False)
        lock_path.write_text(json.dumps({
            "weights": weights,
            "selection": "Maximize mean validation NDCG@10 across both sources, separately by warm/cold.",
            "missing_tags": "Keep candidate at its original ItemKNN position.",
            "validation_question_sha256": {path.name: sha256(path.read_bytes()).hexdigest() for path in splits.values()},
        }, indent=2) + "\n")
    pd.DataFrame(paired).to_csv(output / f"{phase}_tag_source_delta.csv", index=False)
    table = pd.DataFrame(metrics)
    table.to_csv(output / f"{phase}_tag_metrics.csv", index=False)
    print(table.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eda-dir", type=Path, required=True)
    parser.add_argument("--temporal-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--phase", choices=("valid", "test"), required=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run(parser.parse_args())
