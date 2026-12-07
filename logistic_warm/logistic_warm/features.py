"""Features for the full raw-data logistic ranker."""

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import normalize

GENRES = (
    "Action", "Adventure", "Casual", "Indie", "RPG", "Simulation", "Strategy",
    "Sports", "Racing", "Massively Multiplayer", "Free to Play", "Early Access",
)
ANCHORS = 10


def reviews_by_user(rows, question_users, n_items, cutoff):
    selected = np.isin(rows.users, question_users, kind="table")
    users, items, dates = rows.users[selected], rows.items[selected], rows.dates[selected]
    liked = rows.liked[selected]
    order = np.lexsort((items, -dates, users))
    users, items, dates, liked = (col[order] for col in (users, items, dates, liked))

    def indices(values, width):
        begin = np.searchsorted(values, question_users)
        end = np.searchsorted(values, question_users, side="right")
        i = begin[:, None] + np.arange(width)
        return i, i < end[:, None], end - begin

    def anchors(mask):
        i, exists, counts = indices(users[mask], ANCHORS)
        games = np.r_[items[mask], n_items]
        return games[np.where(exists, i, len(games) - 1)], exists, counts

    positives, pos_mask, pos_count = anchors(liked)
    negatives, neg_mask, neg_count = anchors(~liked)
    latest, _, _ = indices(users, 1)
    return positives, negatives, pos_mask, pos_count, neg_count, cutoff - dates[latest[:, 0]]


def catalog_vectors(games):
    tag_rows = [{tag: 1.0 for tag in tags} for tags in games.tags]
    tag_vectors = DictVectorizer(dtype=np.float32).fit_transform(tag_rows).tocsr()
    # Give rare tags more weight while damping the contribution of very rare tags.
    document_frequency = np.asarray(tag_vectors.sum(axis=0)).ravel()
    tag_vectors.data *= np.sqrt(np.log1p(len(games) / document_frequency[tag_vectors.indices]))
    return normalize(tag_vectors, copy=False)


def pair_blocks(anchors, candidates, left, right=None):
    """Yield candidate similarities for anchor slots, with one product per anchor block."""
    order = np.argsort(anchors.ravel())
    ordered = anchors.ravel()[order]
    n_items = left.shape[0]
    anchors_used = np.unique(ordered[ordered < n_items])
    candidates_used, candidate_columns = np.unique(candidates, return_inverse=True)
    candidate_columns = candidate_columns.reshape(candidates.shape)
    right = left[candidates_used].T.tocsr() if right is None else right[:, candidates_used].tocsr()
    for start in range(0, len(anchors_used), 192):
        block = anchors_used[start:start + 192]
        similarities = (left[block] @ right).tocsr()
        begin, end = np.searchsorted(ordered, [block[0], block[-1] + 1])
        for offset in range(begin, end, 2048):
            part = slice(offset, min(offset + 2048, end))
            queries, slots = np.divmod(order[part], anchors.shape[1])
            left_index = np.searchsorted(block, ordered[part])[:, None]
            cols = candidate_columns[queries]
            values = np.asarray(similarities[np.broadcast_to(left_index, cols.shape).ravel(),
                                             cols.ravel()]).reshape(cols.shape)
            values[ordered[part, None] == candidates[queries]] = 0
            yield queries, slots, values


def historical_similarity(rows, anchors, candidates, n_items):
    items, users = rows.items[rows.liked], rows.users[rows.liked]
    user_counts = np.bincount(users)
    multi = user_counts[users] > 1
    counts = np.bincount(items, minlength=n_items)
    item_weights = np.divide(1, np.sqrt(counts), out=np.zeros(n_items), where=counts > 0).astype(np.float32)
    supported_items = items[multi]
    matrix = sparse.csr_matrix((item_weights[supported_items], (supported_items, users[multi])),
                               shape=(n_items, len(user_counts)))
    return summarize_pairs(anchors, candidates, matrix)


def summarize_pairs(anchors, candidates, matrix):
    shape = candidates.shape
    positive_sum = np.zeros(shape, dtype=np.float32)
    positive_max = np.zeros_like(positive_sum)
    positive_recent = np.zeros_like(positive_sum)
    positive_decay = np.zeros_like(positive_sum)
    recent_one = np.zeros_like(positive_sum)
    negative_sum = np.zeros_like(positive_sum)
    negative_max = np.zeros_like(positive_sum)
    decay = np.exp2(-np.arange(ANCHORS) / 5).astype(np.float32)
    decay /= decay.sum()
    for q, slots, values in pair_blocks(anchors, candidates, matrix):
        pos = slots < ANCHORS
        q_pos, v_pos, s_pos = q[pos], values[pos], slots[pos]
        np.add.at(positive_sum, q_pos, v_pos)
        np.maximum.at(positive_max, q_pos, v_pos)
        np.add.at(positive_decay, q_pos, v_pos * decay[s_pos, None])
        np.add.at(positive_recent, q_pos[s_pos < 3], v_pos[s_pos < 3])
        recent_one[q_pos[s_pos == 0]] = v_pos[s_pos == 0]
        np.add.at(negative_sum, q[~pos], values[~pos])
        np.maximum.at(negative_max, q[~pos], values[~pos])
    negatives = np.maximum(1, (anchors[:, ANCHORS:] < matrix.shape[0]).sum(axis=1))[:, None]
    return (positive_sum / ANCHORS, positive_max, positive_recent / 3,
            positive_decay, recent_one, negative_sum / negatives, negative_max)


def sequence_features(rows, anchors, candidates, n_items):
    users, games, dates = rows.users[rows.liked], rows.items[rows.liked], rows.dates[rows.liked]
    order = np.lexsort((games, dates, users))
    same_user = users[order[1:]] == users[order[:-1]]
    # Reviews on the same day have no reliable temporal order.
    forward = same_user & (dates[order[1:]] > dates[order[:-1]])
    src, dst = games[order[:-1][forward]], games[order[1:][forward]]
    n_out = np.bincount(src, minlength=n_items)
    transitions = sparse.csr_matrix((np.ones(len(src), dtype=np.float32), (src, dst)), shape=(n_items, n_items))
    del users, games, dates, order, same_user, forward, src, dst
    identity = sparse.eye(n_items, dtype=np.float32, format="csr")
    latest = np.zeros(candidates.shape, dtype=np.float32)
    probable = np.zeros_like(latest)
    recent = np.zeros_like(latest)
    for q, slots, counts in pair_blocks(anchors[:, :5], candidates, identity, transitions):
        chance = counts / np.maximum(1, n_out[anchors[q, slots]])[:, None]
        is_latest = slots == 0
        latest[q[is_latest]] = np.log1p(counts[is_latest])
        probable[q[is_latest]] = chance[is_latest]
        np.maximum.at(recent, q, chance)
    return latest, probable, recent


def release_date_features(questions, games):
    release = pd.to_datetime(games.date_release, errors="coerce").to_numpy(dtype="datetime64[D]")
    release = release[questions.candidates]
    answer = pd.to_datetime(questions.frame.answer_date).to_numpy(dtype="datetime64[D]")
    missing = np.isnat(release)
    after_answer = ~missing & (release > answer[:, None])
    ages = np.maximum((answer[:, None] - release).astype(np.float64), 0)
    # All supplied dates are present. The fallback uses only the same query's
    # available candidate metadata, and remains separate from true age zero.
    for row in np.flatnonzero(missing.any(axis=1)):
        observed = ages[row, ~missing[row]]
        ages[row, missing[row]] = np.median(observed) if len(observed) else 0
    return np.log1p(ages), missing, after_answer


def build_features(rows, questions, games, tag_vectors, cutoff, *, cold=False):
    columns = {}
    groups = {}
    ids = questions.candidates
    n_items = len(games)
    q_rows = np.arange(len(ids))

    def add(group, **features):
        groups.setdefault(group, []).extend(features)
        for name, values in features.items():
            columns[name] = np.broadcast_to(values, ids.shape).astype(np.float32, copy=False)

    def counts(values):
        return np.bincount(rows.items[values], minlength=n_items)

    n = np.bincount(rows.items, minlength=n_items)
    bad = (n[ids] != 0).any() if cold else (n[ids] < 10).any()
    if bad or not np.array_equal(n[ids[q_rows, questions.answers]], questions.frame.answer_hist_count):
        raise ValueError("Historical counts differ from the official questions")
    time = cutoff - rows.dates
    if (time <= 0).any():
        raise ValueError("A review reaches past its history cutoff")
    windows = (7, 30, 90, 180, 365)
    volume = {days: counts(time <= days) for days in windows}
    add("popularity", log_total_reviews=np.log1p(n[ids]),
        **{f"log_reviews_{days}d": np.log1p(volume[days][ids]) for days in windows})
    last = np.zeros(n_items, dtype=np.int16)
    first = np.full(n_items, cutoff, dtype=np.int16)
    np.maximum.at(last, rows.items, rows.dates)
    np.minimum.at(first, rows.items, rows.dates)
    add("review_recency", log_days_since_first_review=np.log1p(cutoff - first[ids]),
        log_days_since_last_review=np.log1p(cutoff - last[ids]),
        share_30d_of_365d=(volume[30] / np.maximum(volume[365], 1))[ids],
        share_90d_of_total=(volume[90] / np.maximum(n, 1))[ids],
        trend_30_vs_previous_60=((volume[30] + 1) / ((volume[90] - volume[30]) / 2 + 1))[ids])
    positive = counts(rows.liked)
    global_rate = rows.liked.mean()
    add("sentiment", smoothed_like_rate=((positive + 20 * global_rate) / (n + 20))[ids],
        log_positive_reviews=np.log1p(positive[ids]), log_negative_reviews=np.log1p((n - positive)[ids]),
        **{f"smoothed_like_rate_{days}d":
           ((counts(rows.liked & (time <= days)) + 20 * global_rate) / (volume[days] + 20))[ids]
           for days in (30, 90, 365)})
    users = questions.frame.user_id.to_numpy()
    pos, neg, pos_mask, pos_count, neg_count, inactivity = reviews_by_user(rows, users, n_items, cutoff)
    if not pos_mask.all() or not np.array_equal(pos_count, questions.frame.n_hist_pos):
        raise ValueError("Player historical positive counts differ from the official questions")
    anchors = np.column_stack((pos, neg))
    zeros = np.zeros(ids.shape, dtype=np.float32)
    if not cold:
        print("Computing collaborative similarities", flush=True)
    sim = (zeros,) * 7 if cold else historical_similarity(rows, anchors, ids, n_items)
    add("collaborative_positive", personal_similarity=sim[0], max_positive_cosine=sim[1],
        mean_3_positive_cosine=sim[2], decayed_positive_cosine=sim[3], latest_positive_cosine=sim[4])
    add("collaborative_negative", mean_negative_cosine=sim[5], max_negative_cosine=sim[6],
        positive_minus_negative_cosine=sim[0] - sim[5])

    if not cold:
        print("Computing historical review transitions", flush=True)
    seq = (zeros,) * 3 if cold else sequence_features(rows, pos, ids, n_items)
    add("sequence", latest_transition_log_count=seq[0], latest_transition_probability=seq[1],
        max_recent_5_transition_probability=seq[2])

    print("Computing game metadata and tag similarities", flush=True)
    tags = summarize_pairs(anchors, ids, tag_vectors)
    add("tag_similarity", mean_positive_tag_cosine=tags[0], max_positive_tag_cosine=tags[1],
        recent_3_tag_cosine=tags[2], decayed_tag_cosine=tags[3], latest_tag_cosine=tags[4],
        mean_negative_tag_cosine=tags[5], max_negative_tag_cosine=tags[6],
        positive_minus_negative_tag_cosine=tags[0] - tags[5])
    release_age, missing, _ = release_date_features(questions, games)
    add("catalog", log_days_since_release=release_age, release_date_missing=missing,
        **{f"supports_{platform}": games[platform].to_numpy(dtype=bool)[ids] for platform in ("win", "mac", "linux")})
    genres = np.array([[genre in group for genre in GENRES] for group in games.tags], dtype=np.float32)
    add("genres", **{f"genre_{name.lower().replace(' ', '_')}": genres[ids, index]
                     for index, name in enumerate(GENRES)})
    user_genres = genres[pos].mean(axis=1)
    genre_match = np.einsum("qf,qcf->qc", user_genres, genres[ids])
    add("genres" if cold else "personal_interactions", recent_genre_match=genre_match)
    add("personal_interactions",
        cosine_x_log_player_likes=sim[0] * np.log1p(pos_count[:, None]),
        cosine_x_log_player_inactivity=sim[0] * np.log1p(inactivity[:, None]),
        negative_cosine_x_dislike_fraction=sim[5] * (neg_count / (pos_count + neg_count))[:, None],
        recent_popularity_x_log_player_likes=columns["log_reviews_30d"] * np.log1p(pos_count[:, None]))
    x = np.stack(tuple(columns.values()), axis=-1)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite features")
    return x, tuple(columns), groups
