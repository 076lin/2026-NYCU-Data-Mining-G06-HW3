"""Write recommendations_clean.csv: drop review_id/helpful/funny, remove duplicate (user, game) pairs (keep latest).
Usage: python 03_clean_recommendations.py <rec_npy_dir> <out_csv> [start_row end_row]"""
import sys, os, numpy as np, pandas as pd
R, out = sys.argv[1], sys.argv[2]
keep_path = os.path.join(R, 'keep.npy')
if not os.path.exists(keep_path):
    u = np.load(f'{R}/user_id.npy'); a = np.load(f'{R}/app_id.npy'); d = np.load(f'{R}/date.npy')
    order = np.lexsort((d, a, u))                       # sort by user, app, date
    key = u[order].astype(np.int64) * 4_000_000 + a[order]
    last = np.ones(len(key), bool); last[:-1] = key[:-1] != key[1:]   # keep the latest record per pair
    keep = np.zeros(len(key), bool); keep[order[last]] = True
    np.save(keep_path, keep); print('duplicates removed:', (~keep).sum()); sys.exit()
keep = np.load(keep_path, mmap_mode='r')
s, e = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, len(keep))
step = 3_000_000
for i in range(s, e, step):
    j = min(i + step, e); k = np.asarray(keep[i:j])
    ld = lambda c, dt=None: np.asarray(np.load(f'{R}/{c}.npy', mmap_mode='r')[i:j])[k]
    df = pd.DataFrame({'user_id': ld('user_id'), 'app_id': ld('app_id'),
                       'date': pd.to_datetime(ld('date'), unit='D').strftime('%Y-%m-%d'),
                       'is_recommended': ld('is_recommended'), 'hours': ld('hours')})
    df.to_csv(out, mode='a' if i > 0 else 'w', header=(i == 0), index=False, float_format='%.1f')
    print('written up to', j, flush=True)
