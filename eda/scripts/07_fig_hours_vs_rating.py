"""Fig 06: playtime vs rating. Usage: python 07_fig_hours_vs_rating.py <rec_npy_dir> <processed_dir> <fig_dir>"""
import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R, P, F = sys.argv[1:4]
keep = np.load(f'{R}/keep.npy'); L = lambda c: np.load(f'{R}/{c}.npy')[keep]
a, y, h = L('app_id'), L('is_recommended'), L('hours')
plt.rcParams.update({'figure.dpi': 130, 'axes.spines.top': False, 'axes.spines.right': False})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={'width_ratios': [1, 1.5]})
# left: per review, share of reviews in each playtime bin, recommended vs not
bins = [-0.01, 1, 5, 20, 100, 500, 1000]; lab = ['<1', '1-5', '5-20', '20-100', '100-500', '500-1000']
x = np.arange(len(lab)); w = 0.4
for k, (flag, col, name) in enumerate([(True, '#3b6ea5', 'Recommended'), (False, '#c0504d', 'Not recommended')]):
    share = pd.Series(pd.cut(h[y == flag], bins, labels=lab)).value_counts(normalize=True).reindex(lab) * 100
    ax1.bar(x + (k - 0.5) * w, share.values, w, color=col, label=f'{name} (median {np.median(h[y==flag]):.1f} h)')
ax1.set_xticks(x); ax1.set_xticklabels(lab); ax1.set_xlabel('Hours played when reviewing'); ax1.set_ylabel('Share of reviews in group (%)')
ax1.legend(fontsize=8, frameon=False); ax1.set_title('Per review: playtime of positive vs negative reviews')
# right: per game, median playtime by Steam rating level (games with >= 20 reviews)
g = pd.read_csv(f'{P}/games_clean.csv', usecols=['app_id', 'rating_level'])
med = pd.Series(h).groupby(a).median(); n = pd.Series(1, index=a).groupby(level=0).size()
df = g.set_index('app_id').join(med.rename('med')).join(n.rename('n')).dropna(); df = df[df.n >= 20]
names = ['Overwhelmingly\nNegative', 'Very\nNegative', 'Negative', 'Mostly\nNegative', 'Mixed', 'Mostly\nPositive', 'Positive', 'Very\nPositive', 'Overwhelmingly\nPositive']
levels = sorted(df.rating_level.unique()); data = [df.med[df.rating_level == l].values for l in levels]
ax2.boxplot(data, showfliers=False, patch_artist=True, boxprops=dict(facecolor='#dce6f2'), medianprops=dict(color='#c0504d', lw=2))
ax2.set_yscale('log'); ax2.set_xticks(range(1, len(levels) + 1)); ax2.set_xticklabels([f'{names[l]}\n(n={len(d)})' for l, d in zip(levels, data)], fontsize=7)
ax2.set_ylabel("Game's median playtime (hours, log scale)"); ax2.set_title('Per game: Steam rating vs median playtime (games with >= 20 reviews)')
fig.tight_layout(); fig.savefig(f'{F}/06_hours_vs_rating.png'); plt.close()
print('rec median', np.median(h[y]), 'not', np.median(h[~y]))
print(pd.DataFrame({'level': levels, 'n_games': [len(d) for d in data], 'median_of_medians': [np.median(d) for d in data]}).to_string())
