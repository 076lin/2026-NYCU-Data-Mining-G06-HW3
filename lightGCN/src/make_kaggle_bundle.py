"""Pack everything the multi-seed LightGCN run needs into one folder for a Kaggle dataset.

train_eval.py only reads the review cache to build the taste exam: rows dated inside the evaluated period
(valid: 2022 H1, test: 2022 H2) by that stage's question users. Keeping only those rows gives exactly the same
evaluation and shrinks the upload from ~520 MB to a few MB.

Usage: make_kaggle_bundle.py <eda_dir> <data_dir with cache/, valid_data.npz, test_data.npz> <out_dir>"""
import os, shutil, sys
import numpy as np
import pandas as pd

E, D, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
L = os.path.dirname(os.path.abspath(__file__))
os.makedirs(f"{OUT}/cache", exist_ok=True); os.makedirs(f"{OUT}/splits", exist_ok=True)

day = lambda s: (pd.Timestamp(s) - pd.Timestamp("1970-01-01")).days
u = np.load(f"{D}/cache/user_id.npy"); d = np.load(f"{D}/cache/date.npy")
keep = np.zeros(len(u), bool)
for stage, (a, b) in {"valid": ("2022-01-01", "2022-07-01"), "test": ("2022-07-01", "2023-01-01")}.items():
    qu = pd.read_csv(f"{E}/splits/{stage}_questions.csv", usecols=["user_id"]).user_id.values
    keep |= (d >= day(a)) & (d < day(b)) & np.isin(u, qu)
    shutil.copy(f"{E}/splits/{stage}_questions.csv", f"{OUT}/splits/")
for k in ["user_id", "app_id", "date", "is_recommended"]:
    np.save(f"{OUT}/cache/{k}.npy", np.load(f"{D}/cache/{k}.npy")[keep])
print(f"cache rows kept {keep.sum():,} of {len(u):,}")

for f in ["valid_data.npz", "test_data.npz"]: shutil.copy(f"{D}/{f}", OUT)
shutil.copy(f"{E}/scripts/evaluate.py", OUT)
shutil.copy(f"{L}/train_eval.py", OUT)
shutil.copy(f"{L}/../kaggle/run_seeds_kaggle.py", OUT)
print("bundle ->", OUT, sorted(os.listdir(OUT)))
