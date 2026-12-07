"""
Fetch Steam user tags from the public SteamSpy API for games that have no tags in the Kaggle data.
Usage: python 12a_fetch_steamspy_tags.py <processed_dir> <out_json>
Output: {app_id: {"name": ..., "tags": [tag1, tag2, ...]}}  (top 20 tags, sorted by vote count; [] if none)
SteamSpy asks for <= 1 request/second on appdetails; ~1,244 games takes ~25 minutes.
(The file used in the report was fetched on 2026-11-29 with the same logic, run in a browser.)
"""
import sys, json, time, os, urllib.request, pandas as pd
P, out = sys.argv[1], sys.argv[2]
g = pd.read_csv(os.path.join(P, 'kaggle_only', 'games_clean.csv') if os.path.exists(os.path.join(P, 'kaggle_only')) else os.path.join(P, 'games_clean.csv'))
ids = g.app_id[g.tags.isna() | (g.tags.astype(str) == '')].tolist()
res = json.load(open(out, encoding='utf-8')) if os.path.exists(out) else {}
for i, app in enumerate(ids):
    if str(app) in res: continue
    for attempt in range(3):
        try:
            j = json.load(urllib.request.urlopen(f'https://steamspy.com/api.php?request=appdetails&appid={app}', timeout=30))
            t = j.get('tags') or {}
            t = [k for k, v in sorted(t.items(), key=lambda kv: -kv[1])][:20] if isinstance(t, dict) else []
            res[str(app)] = {'name': j.get('name'), 'tags': t}; break
        except Exception as e:
            time.sleep(3)
    if i % 50 == 0: json.dump(res, open(out, 'w', encoding='utf-8'), ensure_ascii=False); print(i, len(ids), flush=True)
    time.sleep(1.1)
json.dump({'source': 'SteamSpy appdetails API', 'games': res}, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=0)
print('done', len(res))
