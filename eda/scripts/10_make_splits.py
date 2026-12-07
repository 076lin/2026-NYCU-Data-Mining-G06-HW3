"""
Time-based train / valid / test split + fixed evaluation questions (1 answer + 99 candidates).
Usage: python 10_make_splits.py <processed_dir> <out_dir>
Reads  processed/recommendations_clean.csv, processed/games_clean.csv
Writes out_dir/train.csv, valid.csv, test.csv, {valid,test}_questions.csv, {valid,test}_cold_questions.csv, split_stats.json
"""
import sys, os, json, time, numpy as np, pandas as pd

P, O = sys.argv[1], sys.argv[2]; os.makedirs(O, exist_ok=True)
CFG = dict(
    data_start='2014-01-01',        # 2010-2013: few reviews, ~95% positive -> dropped
    valid_start='2022-01-01',       # train  = [data_start, valid_start)
    test_start='2022-07-01',        # valid  = [valid_start, test_start), test = [test_start, 2023-01-01)
    min_hist_pos=10,                # a user needs >= 10 positive reviews in the history period to get a question
    warm_min_hist=10,               # warm game: >= 10 reviews in the history period; cold game: 0 reviews (1-9: in neither set)
    n_neg=99, n_users_warm=10000, n_users_cold=5000,
    neg_weight='sqrt(pop+1)',       # negatives drawn with prob ~ sqrt(history-period review count + 1)
    drop_software=True, drop_dlc_like=True, seed=2026)
D = lambda s: (pd.Timestamp(s) - pd.Timestamp('1970-01-01')).days
t0 = time.time(); log = lambda *a: print(f'[{time.time()-t0:5.0f}s]', *a, flush=True)

# ---------- load ----------
g = pd.read_csv(os.path.join(P, 'games_clean.csv'), usecols=['app_id', 'first_available_date', 'is_software', 'is_dlc_like'])
drop = set(g.app_id[(g.is_software & CFG['drop_software']) | (g.is_dlc_like & CFG['drop_dlc_like'])])
avail = pd.Series((pd.to_datetime(g.first_available_date) - pd.Timestamp('1970-01-01')).dt.days.values, index=g.app_id)
CACHE = os.path.join(O, '_cache'); os.makedirs(CACHE, exist_ok=True)   # resumable: re-run the script if interrupted
KEYS = ['user_id', 'app_id', 'date', 'is_recommended', 'hours']
if all(os.path.exists(f'{CACHE}/{k}.npy') for k in KEYS):
    r = {k: np.load(f'{CACHE}/{k}.npy') for k in KEYS}
else:
  cols = {k: [] for k in KEYS}
  for ch in pd.read_csv(os.path.join(P, 'recommendations_clean.csv'), chunksize=4_000_000,
                      dtype={'user_id': 'int32', 'app_id': 'int32', 'date': 'str', 'is_recommended': 'bool', 'hours': 'float32'}):
      ch['date'] = (pd.to_datetime(ch.date, format='%Y-%m-%d') - pd.Timestamp('1970-01-01')).dt.days.astype('int32')
      ch = ch[(ch.date >= D(CFG['data_start'])) & ~ch.app_id.isin(drop)]
      for k in cols: cols[k].append(ch[k].values)
  r = {k: np.concatenate(v) for k, v in cols.items()}; del cols
  o = np.lexsort((r['app_id'], r['date'], r['user_id'])); r = {k: v[o] for k, v in r.items()}  # sort by user, date
  for k in KEYS: np.save(f'{CACHE}/{k}.npy', r[k])
keep = ~np.isin(r['app_id'], list(drop)); r = {k: v[keep] for k, v in r.items()}   # re-apply (cache may predate a new drop list)
u, a, d, y = r['user_id'], r['app_id'], r['date'], r['is_recommended']
VS, TS = D(CFG['valid_start']), D(CFG['test_start'])
part = np.where(d < VS, 0, np.where(d < TS, 1, 2))
log('loaded', len(u), 'rows; dropped software/dlc games:', len(drop))

# ---------- write interaction splits ----------
for i, name in enumerate(['train', 'valid', 'test']):
    path = os.path.join(O, f'{name}.csv')
    if os.path.exists(path): log('exists, skip', name); continue
    m = np.where(part == i)[0]; tmp = path + '.tmp'; prog = path + '.progress'   # resumable, chunk by chunk
    start = 0
    if os.path.exists(prog) and os.path.exists(tmp):
        start, nbytes = map(int, open(prog).read().split(','))
        os.truncate(tmp, nbytes)                       # drop a half-written chunk, if any
    for s in range(start, len(m), 4_000_000):
        idx = m[s:s + 4_000_000]
        pd.DataFrame({'user_id': u[idx], 'app_id': a[idx], 'date': pd.to_datetime(d[idx], unit='D').strftime('%Y-%m-%d'),
                      'is_recommended': y[idx], 'hours': r['hours'][idx]}).to_csv(tmp, mode='w' if s == 0 else 'a', header=s == 0, index=False, float_format='%.1f')
        open(prog, 'w').write(f'{s + 4_000_000},{os.path.getsize(tmp)}'); log(name, 'rows written', min(s + 4_000_000, len(m)), '/', len(m))
    os.replace(tmp, path); os.replace(prog, os.path.join(CACHE, name + '.progress.done')); log('wrote', name, len(m))

# ---------- questions ----------
def make_questions(hist_mask, target_mask, n_users, cold, rng):
    hist_cnt = pd.Series(1, index=a[hist_mask]).groupby(level=0).size()              # game popularity in history period
    hist_pos = pd.Series(1, index=u[hist_mask & y]).groupby(level=0).size()          # user positives in history period
    warm = set(hist_cnt.index[hist_cnt >= CFG['warm_min_hist']])
    seen_hist = set(hist_cnt.index)                                                   # games with >= 1 review in history
    kind = (lambda ids: ~np.isin(ids, list(seen_hist))) if cold else (lambda ids: np.isin(ids, list(warm)))
    # warm question: answer game has >= warm_min_hist history reviews; cold question: answer game has 0 history reviews
    tm = target_mask & y & kind(a)
    users = np.intersect1d(np.unique(u[tm]), hist_pos.index[hist_pos >= CFG['min_hist_pos']])
    n_eligible = len(users)
    users = np.sort(rng.choice(users, min(n_users, len(users)), replace=False))
    q = pd.DataFrame({'user_id': u[tm], 'answer_app_id': a[tm], 'answer_date': d[tm]})
    q = q[q.user_id.isin(users)].groupby('user_id', sort=True).head(1).reset_index(drop=True)  # first one (data sorted by date)
    # candidate pool: games available before the answer date, of the same kind as the answer
    # (warm questions -> warm games, cold questions -> cold games), so popularity alone cannot spot the answer
    pool = avail[~avail.index.isin(drop)]
    pool = pool[kind(pool.index.values)]
    pool = pool.sort_values(); pid = pool.index.values; pday = pool.values
    w = np.sqrt(hist_cnt.reindex(pid).fillna(0).values + 1); cw = np.cumsum(w)
    sm = np.isin(u, users); seen = pd.Series(a[sm]).groupby(u[sm]).apply(set).to_dict()   # everything the user ever reviewed
    cands = []
    for row in q.itertuples():
        k = np.searchsorted(pday, row.answer_date)            # games available strictly before answer date
        chosen = set()
        while len(chosen) < CFG['n_neg']:
            draw = pid[np.searchsorted(cw[:k], rng.random(200) * cw[k - 1])]
            for x in draw:
                if x not in seen[row.user_id] and x != row.answer_app_id: chosen.add(int(x))
                if len(chosen) == CFG['n_neg']: break
        c = np.array([row.answer_app_id] + sorted(chosen)); rng.shuffle(c)
        cands.append('|'.join(map(str, c)))
    q['candidates'] = cands
    q['answer_date'] = pd.to_datetime(q.answer_date, unit='D').dt.strftime('%Y-%m-%d')
    q['n_hist_pos'] = hist_pos.reindex(q.user_id).values
    q['answer_hist_count'] = hist_cnt.reindex(q.answer_app_id).fillna(0).astype(int).values
    return q, n_eligible

stats = {'config': CFG, 'rows': {n: int((part == i).sum()) for i, n in enumerate(['train', 'valid', 'test'])}}
for j, (name, hist, target) in enumerate([('valid', part == 0, part == 1), ('test', part <= 1, part == 2)]):
    for cold in [False, True]:
        fn = f'{name}_cold_questions.csv' if cold else f'{name}_questions.csv'
        if os.path.exists(os.path.join(O, fn)):
            stats[fn] = {'questions': int(sum(1 for _ in open(os.path.join(O, fn))) - 1)}; log('exists, skip', fn); continue
        rng = np.random.default_rng([CFG['seed'], j, int(cold)])
        q, n = make_questions(hist, target, CFG['n_users_cold'] if cold else CFG['n_users_warm'], cold, rng)
        q.to_csv(os.path.join(O, fn + '.tmp'), index=False); os.replace(os.path.join(O, fn + '.tmp'), os.path.join(O, fn))
        stats[fn] = {'questions': len(q), 'eligible_users': int(n)}; log('wrote', fn, len(q), 'eligible users', n)
json.dump(stats, open(os.path.join(O, 'split_stats.json'), 'w'), indent=2)
log('done')
