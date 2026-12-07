"""Align games.csv with games_metadata.json (tags) and drop columns that are hard to use without an LLM.
Usage: python 02_clean_games.py <archive_dir> <rec_npy_dir> <out_dir>"""
import sys, os, numpy as np, pandas as pd
A, R, O = sys.argv[1], sys.argv[2], sys.argv[3]
g = pd.read_csv(os.path.join(A, 'games.csv'))
m = pd.read_json(os.path.join(A, 'games_metadata.json'), lines=True)
assert g.app_id.is_unique and m.app_id.is_unique and set(g.app_id) == set(m.app_id)
g = g.merge(m[['app_id', 'tags']], on='app_id', how='left', validate='1:1')

# first time the game could be reviewed: min(release date, first review date)
a = np.load(os.path.join(R, 'app_id.npy'), mmap_mode='r'); d = np.load(os.path.join(R, 'date.npy'), mmap_mode='r')
first_rev = pd.Series(np.asarray(d)).groupby(np.asarray(a)).min()
n_rev = pd.Series(1, index=np.asarray(a)).groupby(level=0).size()
g['date_release'] = pd.to_datetime(g.date_release)
fr = pd.to_datetime(first_rev.reindex(g.app_id).values, unit='D')
g['first_review_date'] = fr
g['first_available_date'] = np.where(pd.isna(fr) | (g.date_release <= fr), g.date_release, fr)
g['first_available_date'] = pd.to_datetime(g['first_available_date'])
g['reviewed_before_release'] = (~pd.isna(fr)) & (fr < g.date_release - pd.Timedelta(days=30))
g['n_interactions'] = n_rev.reindex(g.app_id).fillna(0).astype(int).values

rating_order = ['Overwhelmingly Negative', 'Very Negative', 'Negative', 'Mostly Negative', 'Mixed',
                'Mostly Positive', 'Positive', 'Very Positive', 'Overwhelmingly Positive']
g['rating_level'] = g.rating.map({k: i for i, k in enumerate(rating_order)}).astype(int)
fix = (g.price_original == 0) & (g.price_final > 0) & (g.discount == 0)   # original price missing -> same as final
g.loc[fix, 'price_original'] = g.loc[fix, 'price_final']
g['price_anomaly'] = g.price_original < g.price_final
g['is_dlc_like'] = g.title.str.contains(r'\b(?:DLC|Soundtrack|OST|Season Pass|Expansion|Upgrade|Pack)\b', case=False, regex=True)
g['is_free'] = g.price_final == 0
g['title_duplicated'] = g.title.duplicated(keep=False)

SOFTWARE = {'Software', 'Utilities', 'Design & Illustration', 'Animation & Modeling', 'Video Production',
            'Audio Production', 'Photo Editing', 'Game Development', 'Software Training', 'Web Publishing', 'Education'}
STEAM_GENRES = ['Action', 'Adventure', 'Casual', 'Indie', 'RPG', 'Simulation', 'Strategy', 'Sports', 'Racing',
                'Massively Multiplayer', 'Free to Play', 'Early Access']
g['n_tags'] = g.tags.apply(len)
CORE_SOFTWARE = SOFTWARE - {'Education', 'Game Development'}  # these two also tag real games
g['is_software'] = g.tags.apply(lambda t: any(x in CORE_SOFTWARE for x in t[:2]))  # top-2 tags are software-type
for gen in STEAM_GENRES:
    g['genre_' + gen.lower().replace(' ', '_')] = g.tags.apply(lambda t, gen=gen: gen in t)

# long tag table (tag_rank = position in Steam's list, 1 = first)
long = g[['app_id', 'tags']].explode('tags').dropna().rename(columns={'tags': 'tag'})
long['tag_rank'] = long.groupby('app_id').cumcount() + 1
vocab = long.groupby('tag').agg(n_games=('app_id', 'size')).sort_values('n_games', ascending=False).reset_index()
vocab['is_steam_genre'] = vocab.tag.isin(STEAM_GENRES); vocab['is_software_tag'] = vocab.tag.isin(SOFTWARE)

g['tags'] = g.tags.apply(lambda t: '|'.join(t))
g = g.drop(columns=['steam_deck', 'rating'])  # steam_deck: True for 50,870/50,872 games; rating -> rating_level
cols = ['app_id', 'title', 'date_release', 'first_review_date', 'first_available_date', 'reviewed_before_release',
        'win', 'mac', 'linux', 'rating_level', 'positive_ratio', 'user_reviews', 'price_final', 'price_original',
        'discount', 'is_free', 'price_anomaly', 'title_duplicated', 'is_software', 'is_dlc_like', 'n_interactions', 'n_tags', 'tags'] + \
       [c for c in g.columns if c.startswith('genre_')]
g[cols].to_csv(os.path.join(O, 'games_clean.csv'), index=False, date_format='%Y-%m-%d')
long.to_csv(os.path.join(O, 'game_tags.csv'), index=False)
vocab.to_csv(os.path.join(O, 'tag_vocab.csv'), index=False)
print(g.shape, long.shape, vocab.shape, 'software', g.is_software.sum(), 'early-reviewed', g.reviewed_before_release.sum())
