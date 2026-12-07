"""Apply the preprocessing team's drop list to their review cache, exactly like 10_make_splits.py:
drop every review of a game with is_software or is_dlc_like in <eda>/processed/games_clean.csv.
(eda_new's _cache predates the new drop list: 10_make_splits.py re-applies it at run time, so we must too.)
Checks that the result has exactly train + valid + test rows from split_stats.json.
Usage: filter_cache.py <eda_dir> <out_dir>"""
import json, os, sys
import numpy as np
import pandas as pd

E, OUT = sys.argv[1], sys.argv[2]
g = pd.read_csv(f"{E}/processed/games_clean.csv", usecols=["app_id", "is_software", "is_dlc_like"])
drop = g.app_id[g.is_software | g.is_dlc_like].values
a = np.load(f"{E}/splits/_cache/app_id.npy")
keep = ~np.isin(a, drop)
expect = sum(json.load(open(f"{E}/splits/split_stats.json"))["rows"].values())
print(f"cache rows {len(a):,}; drop list {len(drop):,} games; kept {keep.sum():,}; train+valid+test {expect:,}")
assert keep.sum() == expect, "filtered cache does not match the split files"
os.makedirs(OUT, exist_ok=True)
for k in ["user_id", "app_id", "date", "is_recommended", "hours"]:
    np.save(f"{OUT}/{k}.npy", np.load(f"{E}/splits/_cache/{k}.npy")[keep])
print("saved", OUT)
