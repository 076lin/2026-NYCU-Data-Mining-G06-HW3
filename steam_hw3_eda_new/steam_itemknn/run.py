"""Evaluate ItemKNN and ItemKNN + Tags on the team's fixed Steam questions."""
import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
import torch
from torch.nn.functional import normalize

from evaluate import bootstrap_diff, metrics_from_ranks


def load_questions(path, game_ids, limit):
    questions = pd.read_csv(path, usecols=["user_id", "answer_app_id", "candidates"])
    if limit is not None:
        questions = questions.head(limit)
    candidates = np.array(
        [list(map(int, row.split("|"))) for row in questions.candidates], dtype=np.int64
    )
    answers = candidates == questions.answer_app_id.to_numpy()[:, None]
    if (
        candidates.shape != (len(questions), 100)
        or len(questions) == 0
        or (np.diff(np.sort(candidates, axis=1), axis=1) == 0).any()
        or not (answers.sum(axis=1) == 1).all()
    ):
        raise ValueError(f"{path}: each question needs 100 unique candidates and one answer")
    indices = pd.Index(game_ids).get_indexer(candidates.ravel()).reshape(candidates.shape)
    if (indices < 0).any():
        raise ValueError(f"{path}: candidate absent from games_clean.csv")
    return questions.user_id.to_numpy(), indices, answers.argmax(axis=1)


def load_interactions(paths, game_ids, *, before=None):
    users, games = [], []
    game_index = pd.Index(game_ids)
    columns = ["user_id", "app_id", "is_recommended"]
    if before is not None:
        columns.append("date")
    for path in paths:
        for chunk in pd.read_csv(
            path, usecols=columns,
            dtype={"user_id": "int32", "app_id": "int32", "is_recommended": "bool"},
            chunksize=1_000_000,
        ):
            liked = chunk.loc[chunk.is_recommended]
            if before is not None:
                liked = liked.loc[liked.date < str(before)]
            item_index = game_index.get_indexer(liked.app_id)
            if (item_index < 0).any():
                raise ValueError(f"{path}: positive interaction outside game catalog")
            users.append(liked.user_id.to_numpy())
            games.append(item_index.astype(np.int32))
    rows, cols = np.concatenate(users), np.concatenate(games)
    matrix = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)),
        shape=(int(rows.max()) + 1, len(game_ids)),
    )
    matrix.data.fill(1)
    return matrix


def build_similarities(interactions, candidates, device, bank_file=None):
    # The full positive history is used for co-occurrence. Sparse CPU products
    # are written into a candidate-by-catalog bank on the scoring device.
    item_users = interactions.T.tocsr()
    popularity = np.sqrt(np.asarray(interactions.sum(axis=0)).ravel())
    scale = np.divide(
        1, popularity, out=np.zeros_like(popularity), where=popularity > 0
    )
    n_games = interactions.shape[1]
    shape = (len(candidates), n_games + 1)
    if bank_file is None:
        bank = torch.empty(shape, device=device, dtype=torch.float32)
    else:
        bank = torch.from_file(
            str(bank_file), shared=True, size=shape[0] * shape[1], dtype=torch.float32
        ).reshape(shape)
    bank[:, -1] = 0
    for lo in range(0, len(candidates), 512):
        block = candidates[lo:lo + 512]
        scores = (item_users[block] @ interactions).toarray()
        scores *= scale
        scores *= scale[block, None]
        bank[lo:lo + len(block), :-1].copy_(torch.from_numpy(scores))
        if lo % 4096 == 0:
            logging.info("Built ItemKNN similarities for %d/%d games", lo + len(block), len(candidates))
    return bank


def build_tags(games, device):
    tags = games.tags.fillna("").str.get_dummies(sep="|").to_numpy(dtype=np.float32)
    tags = np.pad(tags, ((0, 1), (0, 0)))  # last index is padding or no feature
    return torch.as_tensor(tags, device=device)


def score_questions(questions, interactions, candidate_index, bank, tags, neighbors):
    users, candidates, _ = questions
    device = bank.device
    n_games = interactions.shape[1]
    if (users >= interactions.shape[0]).any():
        raise ValueError("A question user has no positive history")
    lengths = interactions.indptr[users + 1] - interactions.indptr[users]
    if (lengths == 0).any():
        raise ValueError("A question user has no positive history")
    collaborative, content = np.empty(candidates.shape, "float32"), np.empty(candidates.shape, "float32")
    # Batch players with similar history lengths to limit GPU padding.
    order = np.argsort(lengths, kind="stable")
    for start in range(0, len(order), 64):
        batch = order[start:start + 64]
        width = max(neighbors, int(lengths[batch].max()))
        history = np.full((len(batch), width), n_games, dtype=np.int32)
        for i, user in enumerate(users[batch]):
            items = interactions.indices[interactions.indptr[user]:interactions.indptr[user + 1]]
            history[i, :len(items)] = items
        h = torch.as_tensor(history, dtype=torch.long, device=device)
        c = torch.as_tensor(candidates[batch], dtype=torch.long, device=device)
        c_bank = torch.as_tensor(candidate_index[candidates[batch]], dtype=torch.long, device=device)
        sims = bank[c_bank[..., None], h[:, None, :]]
        top = sims.topk(neighbors, dim=-1, sorted=False).values.sum(dim=-1)
        denom = torch.as_tensor(np.minimum(lengths[batch], neighbors), device=device)
        collaborative[batch] = (top / denom[:, None]).cpu().numpy()
        profile = normalize(tags[h].sum(dim=1))
        candidates_normalized = normalize(tags[c], dim=-1)
        content[batch] = torch.bmm(candidates_normalized, profile[..., None]).squeeze(-1).cpu().numpy()
    return collaborative, content


def ranks(scores, correct):
    # The EDA already shuffled the candidates. Keep that order for tied scores.
    order = np.argsort(-scores, axis=1, kind="stable")
    return (order == correct[:, None]).argmax(axis=1) + 1, order


def normalize_cf_scores(scores):
    return scores / np.maximum(scores.max(axis=1, keepdims=True), 1e-12)


def guarded_tag_ranking(base, tag_scores, has_tags, correct, weight):
    """Reorder tagged items without changing where untagged items rank."""
    order = np.argsort(-base, axis=1, kind="stable")
    tagged_slots = np.take_along_axis(has_tags, order, axis=1)
    scores = np.where(has_tags, base + weight * tag_scores, -np.inf)
    sorted_tagged = np.argsort(-scores, axis=1, kind="stable")
    rows, slots = np.nonzero(tagged_slots)
    positions = np.cumsum(tagged_slots, axis=1)[rows, slots] - 1
    order[rows, slots] = sorted_tagged[rows, positions]
    return (order == correct[:, None]).argmax(axis=1) + 1, order


def write_rankings(path, questions, game_ids, order):
    users, candidates, _ = questions
    app_ids = game_ids[np.take_along_axis(candidates, order, axis=1)]
    pd.DataFrame({
        "user_id": users,
        "ranking": ["|".join(map(str, row)) for row in app_ids],
    }).to_csv(path, index=False)


def run(args):
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check PyTorch and CUDA_VISIBLE_DEVICES.")
    device = torch.device(args.device)
    if device.type == "cuda":
        logging.info("Scoring device: %s", torch.cuda.get_device_name(device))
    data = args.eda_dir
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    games = pd.read_csv(data / "processed/games_clean.csv", usecols=["app_id", "tags"])
    game_ids = games.app_id.to_numpy()
    tags = build_tags(games, device)
    has_tags = games.tags.fillna("").ne("").to_numpy()
    grid = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0)
    weight = args.guarded_tag_weight
    results, validation_grid = [], []
    phases = ("valid",) if args.valid_only else ("valid", "test")
    for phase in phases:
        history = ["train.csv"] if phase == "valid" else ["train.csv", "valid.csv"]
        questions = {
            split: load_questions(data / "splits" / f"{phase}{suffix}_questions.csv", game_ids, args.limit)
            for split, suffix in (("warm", ""), ("cold", "_cold"))
        }
        all_candidates = np.unique(np.concatenate([q[1].ravel() for q in questions.values()]))
        candidate_index = np.full(len(game_ids), -1, dtype=np.int32)
        candidate_index[all_candidates] = np.arange(len(all_candidates))
        logging.info("%s: loading %s", phase, ", ".join(history))
        interactions = load_interactions([data / "splits" / name for name in history], game_ids)
        bank = build_similarities(interactions, all_candidates, device)
        for split, q in questions.items():
            cf, tags_score = score_questions(q, interactions, candidate_index, bank, tags, args.neighbors)
            logging.info("%s/%s: scored %d questions", phase, split, len(q[0]))
            if phase == "valid" and split == "warm" and args.guarded_tag_weight is None:
                for trial in grid:
                    trial_ranks, _ = ranks(cf + trial * tags_score, q[2])
                    validation_grid.append({"tag_weight": trial, **metrics_from_ranks(trial_ranks)})
                weight = max(validation_grid, key=lambda row: row["NDCG@10"])["tag_weight"]
                pd.DataFrame(validation_grid).to_csv(output / "validation_grid.csv", index=False)
                logging.info("Selected tag weight on warm validation: %g", weight)

            rank_cf, order_cf = ranks(cf, q[2])
            if args.guarded_tag_weight is None:
                rank_hybrid, order_hybrid = ranks(cf + weight * tags_score, q[2])
                hybrid_label = "itemknn_tags"
            else:
                rank_hybrid, order_hybrid = guarded_tag_ranking(
                    normalize_cf_scores(cf), tags_score, has_tags[q[1]], q[2], weight
                )
                hybrid_label = "itemknn_tags_guarded"
            for label, model_ranks, order in (
                ("itemknn", rank_cf, order_cf), (hybrid_label, rank_hybrid, order_hybrid)
            ):
                write_rankings(output / f"{phase}_{split}_{label}.csv", q, game_ids, order)
                results.append({"phase": phase, "split": split, "method": label, **metrics_from_ranks(model_ranks)})
            delta, ci = bootstrap_diff(rank_hybrid, rank_cf)
            logging.info("%s/%s: paired ΔNDCG@10 %+.5f, 95%% CI [%+.5f, %+.5f]", phase, split, delta, ci[0], ci[1])
            with (output / "results.json").open("w") as stream:
                json.dump({
                    "tag_weight": weight, "neighbors": args.neighbors, "question_limit_per_split": args.limit,
                    "metrics": results,
                }, stream, indent=2)
        del bank, interactions
        if device.type == "cuda":
            torch.cuda.empty_cache()
    print(pd.DataFrame(results).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eda-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--neighbors", type=int, default=20, choices=range(1, 101), metavar="1-100")
    parser.add_argument("--valid-only", action="store_true")
    parser.add_argument("--guarded-tag-weight", type=float, help="fixed weight for tag-only reranking within tagged positions")
    parser.add_argument("--limit", type=int, help="limit questions per split for smoke tests")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    with torch.inference_mode():
        run(parser.parse_args())
