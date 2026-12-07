"""
Backfill missing tags from SteamSpy (extra data source) and rebuild the tag-derived columns.
Usage: python 12_backfill_tags.py <processed_dir> <steamspy_tags.json>

- Kaggle tags are kept as-is; only games with NO Kaggle tags get SteamSpy tags
  (SteamSpy tags sorted by vote count, top 20, vote counts dropped -> same format as Kaggle).
- The original Kaggle-only tables are moved to <processed_dir>/kaggle_only/ for the ablation
  ("with vs. without backfill"); processed/*.csv become the backfilled version.
- Recomputes n_tags, is_software, genre_* and adds tag_source = kaggle / steamspy / none.
"""
import sys, os, json, shutil, pandas as pd
P, J = sys.argv[1], sys.argv[2]
KO = os.path.join(P, 'kaggle_only'); os.makedirs(KO, exist_ok=True)
for f in ['games_clean.csv', 'game_tags.csv', 'tag_vocab.csv']:
    if not os.path.exists(os.path.join(KO, f)): shutil.copy(os.path.join(P, f), os.path.join(KO, f))
g = pd.read_csv(os.path.join(KO, 'games_clean.csv'))
_j = json.load(open(J, encoding='utf-8')); spy = {int(k): v for k, v in _j.get('games', _j).items()}

kaggle_vocab = set(pd.read_csv(os.path.join(KO, 'tag_vocab.csv')).tag)
key = lambda t: t.strip().lower().replace('-', '').replace(' ', '')
canon = {key(t): t for t in kaggle_vocab}                          # map SteamSpy spelling to Kaggle spelling
def spy_tags(app_id):
    t = (spy.get(app_id) or {}).get('tags') or []                    # list already sorted by votes (12a script)
    if isinstance(t, dict): t = [k for k, v in sorted(t.items(), key=lambda kv: -kv[1])]
    top = t[:20]
    return [canon.get(key(k), k.strip()) for k in top]

old = g.tags.fillna('').astype(str)
src, new = [], []
for app_id, t in zip(g.app_id, old):
    if t: src.append('kaggle'); new.append(t)
    else:
        s = spy_tags(app_id); src.append('steamspy' if s else 'none'); new.append('|'.join(s))
g['tags'] = new; g['tag_source'] = src
tl = g.tags.apply(lambda s: s.split('|') if s else [])
g['n_tags'] = tl.apply(len)

SOFTWARE = {'Software', 'Utilities', 'Design & Illustration', 'Animation & Modeling', 'Video Production',
            'Audio Production', 'Photo Editing', 'Game Development', 'Software Training', 'Web Publishing', 'Education'}
CORE_SOFTWARE = SOFTWARE - {'Education', 'Game Development'}
STEAM_GENRES = ['Action', 'Adventure', 'Casual', 'Indie', 'RPG', 'Simulation', 'Strategy', 'Sports', 'Racing',
                'Massively Multiplayer', 'Free to Play', 'Early Access']
g['is_software'] = tl.apply(lambda t: any(x in CORE_SOFTWARE for x in t[:2]))
for gen in STEAM_GENRES:
    g['genre_' + gen.lower().replace(' ', '_')] = tl.apply(lambda t, gen=gen: gen in t)

cols = [c for c in g.columns if c != 'tag_source'] ; cols.insert(cols.index('tags') + 1, 'tag_source')
g[cols].to_csv(os.path.join(P, 'games_clean.csv'), index=False)
long = pd.DataFrame({'app_id': g.app_id, 'tag': tl, 'tag_source': g.tag_source}).explode('tag').dropna(subset=['tag'])
long['tag_rank'] = long.groupby('app_id').cumcount() + 1
long[['app_id', 'tag', 'tag_rank', 'tag_source']].to_csv(os.path.join(P, 'game_tags.csv'), index=False)
vocab = long.groupby('tag').agg(n_games=('app_id', 'size')).sort_values('n_games', ascending=False).reset_index()
vocab['is_steam_genre'] = vocab.tag.isin(STEAM_GENRES); vocab['is_software_tag'] = vocab.tag.isin(SOFTWARE)
vocab['in_kaggle_vocab'] = vocab.tag.isin(kaggle_vocab)
vocab.to_csv(os.path.join(P, 'tag_vocab.csv'), index=False)

ko = pd.read_csv(os.path.join(KO, 'games_clean.csv'), usecols=['app_id', 'is_software'])
newly_sw = g[g.is_software & ~ko.is_software.values]
print('tag_source:', g.tag_source.value_counts().to_dict())
print('still no tags:', (g.n_tags == 0).sum(), ' new tags not in Kaggle vocab:', (~vocab.in_kaggle_vocab).sum(), list(vocab.tag[~vocab.in_kaggle_vocab])[:20])
print('newly flagged software:', len(newly_sw), newly_sw.sort_values('n_interactions', ascending=False).title.head(15).tolist())
