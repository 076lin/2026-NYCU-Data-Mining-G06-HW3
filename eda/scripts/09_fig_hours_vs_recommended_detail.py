"""Fig 08: recommend rate vs playtime (fine log bins). Usage: python 09_fig_hours_vs_recommended_detail.py <rec_npy_dir> <fig_dir>"""
import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R, F = sys.argv[1:3]
keep = np.load(f'{R}/keep.npy'); h = np.load(f'{R}/hours.npy')[keep]; y = np.load(f'{R}/is_recommended.npy')[keep]
edges = np.concatenate([[-0.01, 0.05], np.logspace(np.log10(0.15), np.log10(999.5), 28), [1000.01]])
cut = pd.cut(h, edges); t = pd.Series(y).groupby(cut, observed=False).agg(['mean', 'size']); t = t[t['size'] > 0]
mid = [0.07] + [np.sqrt(max(iv.left, 0.1) * iv.right) for iv in t.index[1:-1]] + [1000]
plt.rcParams.update({'figure.dpi': 130, 'axes.spines.top': False})
fig, ax = plt.subplots(figsize=(9, 4.5)); ax2 = ax.twinx()
ax2.bar(mid, t['size'] / 1e6, width=np.array(mid) * 0.25, color='#c9d6e8', zorder=0); ax2.set_ylabel('Reviews (millions)', color='#7f8fa6')
ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)
ax.plot(mid, t['mean'] * 100, 'o-', color='#c0504d', lw=2, ms=4)
ax.axhline(y.mean() * 100, ls='--', c='gray', lw=1); ax.text(0.08, y.mean() * 100 + 1, f'overall {y.mean()*100:.1f}%', fontsize=8, color='gray')
ax.annotate('0 h', (mid[0], t['mean'].iloc[0] * 100), textcoords='offset points', xytext=(0, -14), ha='center', fontsize=8)
ax.annotate('capped at 1000 h', (mid[-1], t['mean'].iloc[-1] * 100), textcoords='offset points', xytext=(-10, -16), ha='right', fontsize=8)
ax.set_xscale('log'); ax.set_ylim(45, 100); ax.set_xlabel('Hours played when reviewing (log scale)'); ax.set_ylabel('Reviews that recommend (%)', color='#c0504d')
ax.set_title('Playtime vs. is_recommended: share recommended rises until ~50 h, then flattens/declines')
fig.tight_layout(); fig.savefig(f'{F}/08_hours_vs_recommended_detail.png'); plt.close()
print(pd.DataFrame({'mid': np.round(mid, 2), 'rate': (t['mean'] * 100).round(1).values, 'n': t['size'].values}).to_string())
