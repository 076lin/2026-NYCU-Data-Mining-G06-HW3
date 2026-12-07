import sys
import numpy as np, pandas as pd, os
r={f[:-4]:np.load(sys.argv[2]+'/'+f, mmap_mode='r') for f in os.listdir(sys.argv[2]) if f!='keep.npy'}
import sys; A=sys.argv[1]+'/'
g=pd.read_csv(A+'games.csv')
u=np.asarray(r['user_id']); a=np.asarray(r['app_id']); d=np.asarray(r['date']); y=np.asarray(r['is_recommended'])
day=lambda s:(pd.Timestamp(s)-pd.Timestamp('1970-01-01')).days
H,V,T=day('2022-01-01'),day('2022-07-01'),day('2023-01-01')
rel=(pd.to_datetime(g.set_index('app_id').date_release)-pd.Timestamp('1970-01-01')).dt.days
fr=pd.Series(d).groupby(a).min()
first=np.minimum(rel.reindex(fr.index).values, fr.values); avail=pd.Series(first,index=fr.index)
hist=d<H; test=(d>=V)
print('rows hist/val/test', hist.sum(), ((d>=H)&(d<V)).sum(), test.sum())
hp=pd.Series(1,index=u[hist&y]).groupby(level=0).size()
for N in [5,10,20]:
    tu=np.unique(u[test&y]); el=np.intersect1d(tu, hp[hp>=N].index)
    print(f'eligible users (>= {N} hist pos & test pos):', len(el))
pop=pd.Series(1,index=a[hist]).groupby(level=0).size()
# answers
N=10
tu=np.unique(u[test&y]); el=np.intersect1d(tu, hp[hp>=N].index)
rng=np.random.default_rng(0); samp=rng.choice(el, min(20000,len(el)), replace=False)
m=test&y&np.isin(u,samp)
df=pd.DataFrame({'u':u[m],'a':a[m],'d':d[m]}).sort_values(['u','d']).groupby('u').head(1)
print('ALL answers cold share', (~df.a.isin(pop.index)).mean().round(3))
df=pd.DataFrame({'u':u[m],'a':a[m],'d':d[m]}); df=df[df.a.isin(pop[pop>=10].index)].sort_values(['u','d']).groupby('u').head(1)
print('WARM-only answers (answer game has >=10 hist reviews)')
print('answers', len(df), 'answer app not seen in history (cold)', (~df.a.isin(pop.index)).mean().round(3))
print('answer popularity rank pct (hist):'); pr=pop.rank(ascending=False,pct=True); print(pr.reindex(df.a).fillna(1).describe().round(3).to_string())
# seen sets
sm=np.isin(u,samp); seen=pd.DataFrame({'u':u[sm],'a':a[sm]}).groupby('u').a.apply(set).to_dict()
apps=avail.index.values; av=avail.values; popv=pop.reindex(apps).fillna(0).values
res={}
for mode in ['sqrtpop','mix']:
    hits=[]; nd=[]
    for row in df.itertuples():
        ok=(av<row.d)&(popv>=10)
        cand_pool=apps[ok]; w=popv[ok]
        if mode=='uniform': p=None
        elif mode=='sqrtpop': p=np.sqrt(w+1)/np.sqrt(w+1).sum()
        else: p=0.5*(w+1)/(w+1).sum()+0.5/len(w)
        c=rng.choice(cand_pool, 150, replace=False, p=p)
        c=[x for x in c if x not in seen[row.u]][:99]
        cands=np.array([row.a]+c)
        sc=pop.reindex(cands).fillna(0).values + rng.random(len(cands))*1e-6
        rank=(sc>sc[0]).sum()+1
        hits.append(rank<=10); nd.append(1/np.log2(rank+1) if rank<=10 else 0)
    print(mode,'MostPop HR@10',np.mean(hits).round(3),'NDCG@10',np.mean(nd).round(3),' (random guess HR@10 = 0.10)')
