"""users_clean.csv + EDA figures. Usage: python 04_users_and_figures.py <archive_dir> <rec_npy_dir> <processed_dir> <fig_dir>"""
import sys, os, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
A, R, P, F = sys.argv[1:5]
keep = np.load(f'{R}/keep.npy')
L = lambda c: np.load(f'{R}/{c}.npy')[keep]
u, a, d, y, h = L('user_id'), L('app_id'), L('date'), L('is_recommended'), L('hours')
us = pd.read_csv(os.path.join(A, 'users.csv'))
cnt = pd.Series(1, index=u).groupby(level=0).size()
us['n_reviews'] = cnt.reindex(us.user_id).fillna(0).astype(int).values
us['private_library'] = us.products == 0
us['products_lt_reviews'] = us.products < us.n_reviews
us[['user_id', 'products', 'n_reviews', 'private_library', 'products_lt_reviews']].to_csv(os.path.join(P, 'users_clean.csv'), index=False)
plt.rcParams.update({'figure.dpi': 130, 'axes.spines.top': False, 'axes.spines.right': False})
C = '#3b6ea5'
# 1 interactions per year + positive rate
yr = pd.to_datetime(d, unit='D').year; s = pd.Series(y).groupby(yr).agg(['size', 'mean'])
fig, ax = plt.subplots(figsize=(7, 3.5)); ax.bar(s.index, s['size'] / 1e6, color=C)
ax.set_xlabel('Review year'); ax.set_ylabel('Reviews (millions)'); ax2 = ax.twinx(); ax2.plot(s.index, s['mean'] * 100, 'o-', color='#c0504d')
ax2.set_ylabel('Recommended (%)', color='#c0504d'); ax2.set_ylim(70, 100); ax.set_title('Reviews per year and share recommended'); fig.tight_layout(); fig.savefig(f'{F}/01_reviews_per_year.png'); plt.close()
# 2 user activity
uc = cnt.values; fig, ax = plt.subplots(figsize=(7, 3.5)); bins = np.logspace(0, np.log10(uc.max() + 1), 40)
ax.hist(uc, bins=bins, color=C); ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('Reviews per user (log scale)'); ax.set_ylabel('Number of users (log scale)')
ax.set_title(f'User activity: median {int(np.median(uc))}, {np.mean(uc==1)*100:.0f}% of users have 1 review'); fig.tight_layout(); fig.savefig(f'{F}/02_user_activity.png'); plt.close()
# 3 long tail
ac = np.sort(pd.Series(1, index=a).groupby(level=0).size().values)[::-1]; cs = np.cumsum(ac) / ac.sum()
fig, ax = plt.subplots(figsize=(7, 3.5)); x = np.arange(1, len(ac) + 1) / len(ac) * 100; ax.plot(x, cs * 100, color=C)
for p in [1, 5, 20]: ax.axvline(p, ls=':', c='gray'); ax.text(p + .5, cs[int(len(ac) * p / 100) - 1] * 100 - 8, f'top {p}%: {cs[int(len(ac)*p/100)-1]*100:.0f}%', fontsize=8)
ax.set_xlabel('Games, most-reviewed first (% of games)'); ax.set_ylabel('Cumulative share of reviews (%)'); ax.set_title('Long tail: a few games get most reviews'); fig.tight_layout(); fig.savefig(f'{F}/03_long_tail.png'); plt.close()
# 4 hours vs recommended
bins = [-0.01, 0, 1, 5, 20, 100, 500, 1000]; lab = ['0', '0-1', '1-5', '5-20', '20-100', '100-500', '500-1000']
cut = pd.cut(h, bins, labels=lab); t = pd.Series(y).groupby(cut, observed=False).agg(['size', 'mean'])
fig, ax = plt.subplots(figsize=(7, 3.5)); ax.bar(lab, t['size'] / 1e6, color=C); ax.set_xlabel('Hours played when reviewing'); ax.set_ylabel('Reviews (millions)')
ax2 = ax.twinx(); ax2.plot(lab, t['mean'] * 100, 'o-', color='#c0504d'); ax2.set_ylabel('Recommended (%)', color='#c0504d'); ax2.set_ylim(50, 100)
ax.set_title('Playtime vs. recommendation (hours capped at 1000)'); fig.tight_layout(); fig.savefig(f'{F}/04_hours_vs_recommended.png'); plt.close()
# 5 top tags
v = pd.read_csv(os.path.join(P, 'tag_vocab.csv')).head(25)[::-1]
fig, ax = plt.subplots(figsize=(7, 6)); ax.barh(v.tag, v.n_games, color=np.where(v.is_steam_genre, '#c0504d', C)); ax.set_xlabel('Number of games')
ax.set_title('Top 25 tags (red = Steam genre)'); fig.tight_layout(); fig.savefig(f'{F}/05_top_tags.png'); plt.close()
print('ok', us.private_library.sum(), us.products_lt_reviews.sum())
