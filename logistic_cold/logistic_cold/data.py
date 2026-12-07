"""Build historical snapshots from the raw archive and verify the New EDA contract."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import pandas as pd

COLUMNS = {"user_id": "int32", "app_id": "int32", "is_recommended": bool, "hours": "float32"}
ORIGIN = np.datetime64("2014-01-01")
VALID = "2022-01-01"
TEST = "2022-07-01"
END = "2023-01-01"
QUESTION_HASHES = {
    "valid_cold_questions.csv": "b1d26a79b12de9b56604472ca754b5d70532b1e1b013ad77c4d233fa45ca6a63",
    "test_cold_questions.csv": "9c0de85261c1125d357fcf503fddf109dc88f42e3aa81faf55823236a2a531c2",
    "valid_questions.csv": "fb50b73d1a545d1f9c990cd01203a7671a4a55434936669203577ce4b312ef64",
    "test_questions.csv": "4fe94ec41ffc7571d19960b2a46d2b84e4fda583f9004cc3022a781f3e996f66",
}


def day(value):
    return int((np.datetime64(value, "D") - ORIGIN) / np.timedelta64(1, "D"))


def game_indices(ids, values):
    positions = np.searchsorted(ids, values)
    if (positions >= len(ids)).any() or not np.array_equal(ids[positions], values):
        raise ValueError("Game ID missing from catalog")
    return positions.astype(np.int32)


@dataclass
class Questions:
    frame: pd.DataFrame
    candidates: np.ndarray
    answers: np.ndarray


def read_questions(path, game_ids, start, end):
    if sha256(path.read_bytes()).hexdigest() != QUESTION_HASHES[path.name]:
        raise ValueError(f"Not the official New EDA question file: {path}")
    frame = pd.read_csv(path)
    apps = np.array([list(map(int, s.split("|"))) for s in frame.candidates], dtype=np.int32)
    matches = apps == frame.answer_app_id.to_numpy()[:, None]
    expected = 5_000 if path.name.endswith("_cold_questions.csv") else 10_000
    if (apps.shape != (expected, 100) or not frame.user_id.is_unique
            or not (matches.sum(axis=1) == 1).all()
            or (np.diff(np.sort(apps, axis=1), axis=1) == 0).any()
            or not frame.answer_date.between(start, end, inclusive="left").all()):
        raise ValueError(f"Invalid question contents: {path}")
    return Questions(frame, game_indices(game_ids, apps), matches.argmax(axis=1))


@dataclass
class Reviews:
    users: np.ndarray
    items: np.ndarray
    dates: np.ndarray
    liked: np.ndarray
    hours: np.ndarray

    @classmethod
    def combine(cls, parts):
        return cls(*(np.concatenate([getattr(p, name) for p in parts])
                     for name in cls.__dataclass_fields__))


def catalog(dataset, eda):
    raw_cols = ["app_id", "title", "date_release", "win", "mac", "linux"]
    raw = pd.read_csv(dataset / "games.csv", usecols=raw_cols).set_index("app_id")
    processed = pd.read_csv(eda / "processed/games_clean.csv",
                            usecols=["app_id", "is_software", "is_dlc_like", "tags"]).set_index("app_id")
    metadata = pd.read_json(dataset / "games_metadata.json", lines=True)[["app_id", "tags"]]
    metadata = metadata.set_index("app_id", verify_integrity=True)
    if not raw.index.is_unique or not processed.index.is_unique or set(raw.index) != set(processed.index) or set(raw.index) != set(metadata.index):
        raise ValueError("Catalogs do not identify the same games")
    result = raw.join(processed[["is_software", "is_dlc_like"]]).sort_index()
    raw_tags = metadata.tags.reindex(result.index)
    filled = processed.tags.reindex(result.index).fillna("").str.split("|")
    result["tags"] = [original if original else [tag for tag in replacement if tag]
                      for original, replacement in zip(raw_tags, filled)]
    return result


def chunks(path):
    return pd.read_csv(path, usecols=[*COLUMNS, "date"], dtype=COLUMNS, chunksize=750_000)


def decode(frame, ids):
    return Reviews(
        frame.user_id.to_numpy(), game_indices(ids, frame.app_id.to_numpy()),
        (pd.to_datetime(frame.date, format="%Y-%m-%d").to_numpy(dtype="datetime64[D]") - ORIGIN).astype(np.int16),
        frame.is_recommended.to_numpy(), frame.hours.to_numpy(),
    )


def deduplicate(rows):
    keys = (rows.users.astype(np.uint64) << 32) | rows.items.astype(np.uint64)
    order = np.lexsort((rows.dates, keys))
    sorted_keys = keys[order]
    last = np.r_[sorted_keys[1:] != sorted_keys[:-1], True]
    take = order[last]
    return Reviews(*(getattr(rows, name)[take] for name in rows.__dataclass_fields__))


def read_raw_history(dataset, games):
    ids = games.index.to_numpy()
    allowed = games.index[~(games.is_software | games.is_dlc_like)]
    parts = {"train": [], "valid": []}
    print("Reading raw recommendations and keeping only pre-test eligible history", flush=True)
    for chunk in chunks(dataset / "recommendations.csv"):
        keep = chunk.date.between(str(ORIGIN), TEST, inclusive="left") & chunk.app_id.isin(allowed)
        past = chunk.loc[keep]
        in_train = past.date < VALID
        for name, mask in (("train", in_train), ("valid", ~in_train)):
            if mask.any():
                parts[name].append(decode(past.loc[mask], ids))
    blocks = {}
    for name, pieces in parts.items():
        combined = Reviews.combine(pieces)
        pieces.clear()
        blocks[name] = deduplicate(combined)
        print(f"Raw {name}: {len(blocks[name].users):,} distinct reviews", flush=True)
    return blocks


def fingerprint(rows):
    # Two commutative fingerprints of all used fields, independent of file ordering.
    packed = (rows.users.astype(np.uint64) << 32) | (rows.items.astype(np.uint64) << 16)
    packed |= (rows.dates.astype(np.uint64) << 1) | rows.liked.astype(np.uint64)
    hours = np.nan_to_num(rows.hours, nan=-1)
    packed ^= np.rint(hours.astype(np.float64) * 10).astype(np.int64).view(np.uint64) * np.uint64(0x9E3779B185EBCA87)
    packed ^= packed >> 30
    packed *= np.uint64(0xBF58476D1CE4E5B9)
    packed ^= packed >> 27
    packed *= np.uint64(0x94D049BB133111EB)
    packed ^= packed >> 31
    return int(packed.sum()), int(np.bitwise_xor.reduce(packed, initial=np.uint64(0)))


def align_split(path, raw, ids, start, stop):
    # The shared EDA splits govern eligibility. Match their events back to raw
    # history, keeping the raw feature values from the matched rows.
    raw_keys = (raw.users.astype(np.uint64) << 32) | raw.items.astype(np.uint64)
    matched = np.zeros(len(raw_keys), dtype=bool)
    count, checksum, xor = 0, 0, 0
    for chunk in chunks(path):
        if not chunk.date.between(start, stop, inclusive="left").all():
            raise ValueError(f"Unexpected date in {path}")
        reference = decode(chunk, ids)
        keys = (reference.users.astype(np.uint64) << 32) | reference.items.astype(np.uint64)
        positions = np.searchsorted(raw_keys, keys)
        if (positions >= len(raw_keys)).any() or not np.array_equal(raw_keys[positions], keys):
            raise ValueError(f"An official review is missing from raw history: {path}")
        if (not np.array_equal(raw.dates[positions], reference.dates)
                or not np.array_equal(raw.liked[positions], reference.liked)
                or not np.allclose(raw.hours[positions], reference.hours, rtol=0, atol=0.05001, equal_nan=True)):
            raise ValueError(f"Raw dates, labels or rounded hours differ from New EDA: {path}")
        matched[positions] = True
        count += len(chunk)
        add, toggle = fingerprint(reference)
        checksum = (checksum + add) % (1 << 64)
        xor ^= toggle
    if int(matched.sum()) != count:
        raise ValueError(f"Duplicate interactions in official history: {path}")
    removed = len(raw_keys) - count
    print(f"Verified {path.name}: {count:,} matched official reviews; {removed:,} raw-only rows excluded", flush=True)
    if removed:
        raw = Reviews(*(getattr(raw, name)[matched] for name in raw.__dataclass_fields__))
    return raw, {"rows": count, "excluded_raw_only": removed, "sum64": f"{checksum:016x}", "xor64": f"{xor:016x}"}
