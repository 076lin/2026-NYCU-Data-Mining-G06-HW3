# Usage: python this.py <archive_dir> <rec_npy_dir>
import sys
# Usage: python this.py <archive_dir> <rec_npy_dir>
import numpy as np, pandas as pd, os
# Usage: python this.py <archive_dir> <rec_npy_dir>
r={f[:-4]:np.load(sys.argv[2]+'/'+f, mmap_mode='r') for f in os.listdir(sys.argv[2]) if f!='keep.npy'}
# Usage: python this.py <archive_dir> <rec_npy_dir>
import sys; A=sys.argv[1]+'/'
# Usage: python this.py <archive_dir> <rec_npy_dir>
g=pd.read_csv(A+'games.csv')
# Usage: python this.py <archive_dir> <rec_npy_dir>
u=np.asarray(r['user_id']); a=np.asarray(r['app_id']); d=np.asarray(r['date']); y=np.asarray(r['is_recommended'])
# Usage: python this.py <archive_dir> <rec_npy_dir>
day=lambda s:(pd.Timestamp(s)-pd.Timestamp('1970-01-01')).days
# Usage: python this.py <archive_dir> <rec_npy_dir>
H,V,T=day('2022-01-01'),day('2022-07-01'),day('2023-01-01')
# Usage: python this.py <archive_dir> <rec_npy_dir>
rel=(pd.to_datetime(g.set_index('app_id').date_release)-pd.Timestamp('1970-01-01')).dt.days
# Usage: python this.py <archive_dir> <rec_npy_dir>
fr=pd.Series(d).groupby(a).min()
# Usage: python this.py <archive_dir> <rec_npy_dir>
first=np.minimum(rel.reindex(fr.index).values, fr.values); avail=pd.Series(first,index=fr.index)
# Usage: python this.py <archive_dir> <rec_npy_dir>
hist=d<H; test=(d>=V)
# Usage: python this.py <archive_dir> <rec_npy_dir>
print('rows hist/val/test', hist.sum(), ((d>=H)&(d<V)).sum(), test.sum())
# Usage: python this.py <archive_dir> <rec_npy_dir>
hp=pd.Series(1,index=u[hist&y]).groupby(level=0).size()
# Usage: python this.py <archive_dir> <rec_npy_dir>
for N in [5,10,20]:
# Usage: python this.py <archive_dir> <rec_npy_dir>
    tu=np.unique(u[test&y]); el=np.intersect1d(tu, hp[hp>=N].index)
# Usage: python this.py <archive_dir> <rec_npy_dir>
    print(f'eligible users (>= {N} hist pos & test pos):', len(el))
# Usage: python this.py <archive_dir> <rec_npy_dir>
pop=pd.Series(1,index=a[hist]).groupby(level=0).size()
# Usage: python this.py <archive_dir> <rec_npy_dir>
# answers
# Usage: python this.py <archive_dir> <rec_npy_dir>
N=10
# Usage: python this.py <archive_dir> <rec_npy_dir>
tu=np.unique(u[test&y]); el=np.intersect1d(tu, hp[hp>=N].index)
# Usage: python this.py <archive_dir> <rec_npy_dir>
rng=np.random.default_rng(0); samp=rng.choice(el, min(20000,len(el)), replace=False)
# Usage: python this.py <archive_dir> <rec_npy_dir>
m=test&y&np.isin(u,samp)
# Usage: python this.py <archive_dir> <rec_npy_dir>
df=pd.DataFrame({'u':u[m],'a':a[m],'d':d[m]}).sort_values(['u','d']).groupby('u').head(1)
# Usage: python this.py <archive_dir> <rec_npy_dir>
print('answers', len(df), 'answer app not seen in history (cold)', (~df.a.isin(pop.index)).mean().round(3))
# Usage: python this.py <archive_dir> <rec_npy_dir>
print('answer popularity rank pct (hist):'); pr=pop.rank(ascending=False,pct=True); print(pr.reindex(df.a).fillna(1).describe().round(3).to_string())
# Usage: python this.py <archive_dir> <rec_npy_dir>
# seen sets
# Usage: python this.py <archive_dir> <rec_npy_dir>
sm=np.isin(u,samp); seen=pd.DataFrame({'u':u[sm],'a':a[sm]}).groupby('u').a.apply(set).to_dict()
# Usage: python this.py <archive_dir> <rec_npy_dir>
apps=avail.index.values; av=avail.values; popv=pop.reindex(apps).fillna(0).values
# Usage: python this.py <archive_dir> <rec_npy_dir>
res={}
# Usage: python this.py <archive_dir> <rec_npy_dir>
for mode in ['uniform','pop']:
# Usage: python this.py <archive_dir> <rec_npy_dir>
    hits=[]; nd=[]
# Usage: python this.py <archive_dir> <rec_npy_dir>
    for row in df.itertuples():
# Usage: python this.py <archive_dir> <rec_npy_dir>
        ok=(av<row.d)
# Usage: python this.py <archive_dir> <rec_npy_dir>
        cand_pool=apps[ok]; w=popv[ok]
# Usage: python this.py <archive_dir> <rec_npy_dir>
        if mode=='uniform': p=None
# Usage: python this.py <archive_dir> <rec_npy_dir>
        else: p=(w+1)/(w+1).sum()
# Usage: python this.py <archive_dir> <rec_npy_dir>
        c=rng.choice(cand_pool, 150, replace=False, p=p)
# Usage: python this.py <archive_dir> <rec_npy_dir>
        c=[x for x in c if x not in seen[row.u]][:99]
# Usage: python this.py <archive_dir> <rec_npy_dir>
        cands=np.array([row.a]+c)
# Usage: python this.py <archive_dir> <rec_npy_dir>
        sc=pop.reindex(cands).fillna(0).values + rng.random(len(cands))*1e-6
# Usage: python this.py <archive_dir> <rec_npy_dir>
        rank=(sc>sc[0]).sum()+1
# Usage: python this.py <archive_dir> <rec_npy_dir>
        hits.append(rank<=10); nd.append(1/np.log2(rank+1) if rank<=10 else 0)
# Usage: python this.py <archive_dir> <rec_npy_dir>
    print(mode,'MostPop HR@10',np.mean(hits).round(3),'NDCG@10',np.mean(nd).round(3),' (random guess HR@10 = 0.10)')
