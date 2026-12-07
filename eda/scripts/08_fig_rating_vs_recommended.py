"""Fig 07: Steam game rating vs is_recommended. Usage: python 08_fig_rating_vs_recommended.py <rec_npy_dir> <processed_dir> <fig_dir>"""
import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R, P, F = sys.argv[1:4]
keep = np.load(f'{R}/keep.npy'); a = np.load(f'{R}/app_id.npy')[keep]; y = np.load(f'{R}/is_recommended.npy')[keep]
g = pd.read_csv(f'{P}/games_clean.csv', usecols=['app_id', 'rating_level', 'positive_ratio']).set_index('app_id')
per = pd.DataFrame({'rec_rate': pd.Series(y).groupby(a).mean(), 'n': pd.Series(1, index=a).groupby(level=0).size()}).join(g)
plt.rcParams.update({'figure.dpi': 130, 'axes.spines.top': False, 'axes.spines.right': False})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={'width_ratios': [1.3, 1]})
# left: per review, share recommended by the game's Steam rating level
lv = g.rating_level.reindex(a).values; t = pd.Series(y).groupby(lv).agg(['mean', 'size'])
names = ['Overwhelmingly\nNegative', 'Very\nNegative', 'Negative', 'Mostly\nNegative', 'Mixed', 'Mostly\nPositive', 'Positive', 'Very\nPositive', 'Overwhelmingly\nPositive']
bars = ax1.bar(range(len(t)), t['mean'] * 100, color='#3b6ea5')
for i, (m, n) in enumerate(zip(t['mean'], t['size'])): ax1.text(i, m * 100 + 1.5, f'{m*100:.0f}%', ha='center', fontsize=8)
ax1.set_xticks(range(len(t))); ax1.set_xticklabels([f'{names[int(l)]}\n({n/1e3:,.0f}k)' for l, n in zip(t.index, t['size'])], fontsize=7)
ax1.set_ylim(0, 105); ax1.set_ylabel('Reviews that recommend (%)'); ax1.set_title("Per review: share recommended, by game's Steam rating\n(numbers in brackets = reviews in this dataset)")
# right: per game, Steam positive_ratio vs recommend rate in this dataset
d = per[per.n >= 20]; r = d.positive_ratio.corr(d.rec_rate * 100); rs = d.positive_ratio.rank().corr(d.rec_rate.rank())  # Spearman = Pearson on ranks
ax2.scatter(d.positive_ratio, d.rec_rate * 100, s=3, alpha=0.15, color='#3b6ea5', edgecolors='none')
ax2.plot([0, 100], [0, 100], ls='--', c='gray', lw=1, label='perfect agreement')
ax2.set_xlabel("Steam's positive_ratio (%)"); ax2.set_ylabel('Recommend rate in this dataset (%)'); ax2.legend(frameon=False, fontsize=8, loc='upper left')
ax2.set_title(f'Per game (>= 20 reviews, n={len(d):,})\nPearson r = {r:.2f}, Spearman = {rs:.2f}')
fig.tight_layout(); fig.savefig(f'{F}/07_rating_vs_recommended.png'); plt.close()
print(t.round(3).to_string()); print('r', r, 'spearman', rs, 'n', len(d))
lo = per.n.between(20, 49); print('mean abs diff', (d.positive_ratio - d.rec_rate*100).abs().mean())
