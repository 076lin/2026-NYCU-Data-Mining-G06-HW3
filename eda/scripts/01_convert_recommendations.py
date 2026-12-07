import pandas as pd, numpy as np, sys, time, os
src=sys.argv[1]; out=sys.argv[2]
t=time.time()
cols={'app_id':[], 'helpful':[], 'funny':[], 'date':[], 'is_recommended':[], 'hours':[], 'user_id':[], 'review_id':[]}
n=0
for ch in pd.read_csv(src, chunksize=2_000_000, dtype={'app_id':'int32','helpful':'int32','funny':'int32','date':'str','is_recommended':'str','hours':'float32','user_id':'int32','review_id':'int32'}):
    d=pd.to_datetime(ch['date'], format='%Y-%m-%d', errors='coerce')
    cols['date'].append(((d - pd.Timestamp('1970-01-01')).dt.days.fillna(-1)).astype('int32').values)
    cols['is_recommended'].append((ch['is_recommended'].str.lower()=='true').values)
    for c in ['app_id','helpful','funny','hours','user_id','review_id']:
        cols[c].append(ch[c].values)
    n+=len(ch); print(n, round(time.time()-t), flush=True)
os.makedirs(out,exist_ok=True)
for k in list(cols):
    np.save(f"{out}/{k}.npy", np.concatenate(cols.pop(k)))
print('done', n, round(time.time()-t), flush=True)
