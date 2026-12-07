"""How strong is 'recent review count' as a ranking signal, and does it matter where the window ends?
  anchor = period start (2022-01-01 for valid, 2022-07-01 for test): only history data -> allowed
  anchor = answer date of each question: uses reviews inside the valid/test period -> leakage
Ranks the 100 candidates by review count in [anchor - N days, anchor), random tie-break."""
import sys
import numpy as np
import pandas as pd

C, S = sys.argv[1], sys.argv[2]
EPOCH = pd.Timestamp("1970-01-01")
a = np.load(f"{C}/app_id.npy"); d = np.load(f"{C}/date.npy")
rng = np.random.default_rng(0)

for split, t0 in [("valid", "2022-01-01"), ("test", "2022-07-01")]:
    q = pd.read_csv(f"{S}/{split}_questions.csv")
    t0 = (pd.Timestamp(t0) - EPOCH).days
    cands = np.array([np.array(c.split("|"), dtype=np.int64) for c in q.candidates])
    ans = q.answer_app_id.values
    ad = (pd.to_datetime(q.answer_date) - EPOCH).dt.days.values
    games = np.unique(cands); gi = np.searchsorted(games, cands)
    lo = t0 - 400; hi = ad.max() + 1
    m = (d >= lo) & (d < hi) & np.isin(a, games)
    daily = np.zeros((len(games), hi - lo + 1), dtype=np.int32)
    np.add.at(daily, (np.searchsorted(games, a[m]), d[m] - lo + 1), 1)
    cum = daily.cumsum(1)                     # cum[:, x - lo] = reviews with date < x
    def window(end, n):                       # end: per-question array of days
        e = (end - lo)[:, None]; s = np.maximum(end - n - lo, 0)[:, None]
        return cum[gi, e] - cum[gi, s]
    rows = []
    for n in [30, 90, 180, 365]:
        for anchor, end in [("period start (allowed)", np.full(len(q), t0)), ("answer date (leak)", ad)]:
            sc = window(end, n) + rng.random(cands.shape)
            rank = (sc > sc[np.arange(len(q)), np.argmax(cands == ans[:, None], 1)][:, None]).sum(1) + 1
            rows.append({"split": split, "window_days": n, "anchor": anchor,
                         "HR@10": np.mean(rank <= 10), "NDCG@10": np.mean(np.where(rank <= 10, 1 / np.log2(rank + 1), 0))})
    print(pd.DataFrame(rows).round(4).to_string(index=False), "\n", flush=True)
