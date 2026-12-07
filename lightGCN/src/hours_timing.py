"""Is `hours` measured at review time or at scrape time?
Test: a review written d days after release can't have more than 24*(d+1) hours if hours = at review time."""
import sys
import numpy as np
import pandas as pd

C, G = sys.argv[1], sys.argv[2]   # _cache dir, games_clean.csv
app = np.load(f"{C}/app_id.npy"); date = np.load(f"{C}/date.npy")
hrs = np.load(f"{C}/hours.npy"); rec = np.load(f"{C}/is_recommended.npy")
g = pd.read_csv(G, usecols=["app_id", "title", "date_release", "first_review_date"])
g["rel"] = (pd.to_datetime(g.date_release) - pd.Timestamp("1970-01-01")).dt.days
g["fr"] = (pd.to_datetime(g.first_review_date) - pd.Timestamp("1970-01-01")).dt.days
# games with no early-access reviews: first review on/after release -> release date is real availability
clean = g[(g.fr >= g.rel)].set_index("app_id")
rel = pd.Series(clean.rel).reindex(app).values
d = date - rel
ok = ~np.isnan(d)
print(f"reviews on games without pre-release reviews: {ok.sum():,}")
print("\n days_after_release  n_reviews  max_possible_h  share_hours>max  median_h  p90_h")
for k in range(0, 8):
    m = ok & (d == k)
    lim = 24 * (k + 1)
    h = hrs[m]
    print(f" {k:>17}  {m.sum():>9,}  {lim:>14}  {np.mean(h > lim)*100:>14.1f}%  {np.median(h):>8.1f}  {np.percentile(h, 90):>5.1f}")

# example: reviews written on release day with impossible hours
m = ok & (d == 0) & (hrs > 100)
ex = pd.DataFrame({"app_id": app[m], "hours": hrs[m]}).merge(g[["app_id", "title", "date_release"]], on="app_id")
print("\nrelease-day reviews with >100 hours (sample):")
print(ex.sample(min(8, len(ex)), random_state=0).to_string(index=False))

# same game, reviews written in different years: if hours = scrape time, earlier reviews have had longer to accumulate
print("\nmedian hours by review year, games released 2015 (reviews >= 1 year after release only):")
r15 = g[(g.rel >= (pd.Timestamp('2015-01-01') - pd.Timestamp('1970-01-01')).days) & (g.rel < (pd.Timestamp('2016-01-01') - pd.Timestamp('1970-01-01')).days)].app_id
m = np.isin(app, r15.values)
yr = (pd.Timestamp("1970-01-01") + pd.to_timedelta(date[m], unit="D")).year
print(pd.Series(hrs[m]).groupby(np.asarray(yr)).agg(["size", "median"]).to_string())
