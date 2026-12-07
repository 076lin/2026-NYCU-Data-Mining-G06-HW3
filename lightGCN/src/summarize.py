"""Summarize every <name>.json in a results dir.
Δ columns: paired bootstrap (resampling questions / taste users), 95% CI, vs the same model's L0 (same tag) and vs pop_recent."""
import glob, json, os, sys
import numpy as np
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "eda", "scripts"))
from evaluate import bootstrap_diff

R = sys.argv[1]
ORDER = ["random", "pop", "pop_recent"]
VARIANTS = ["L0", "H", "S", "P", "A", "B"]

def load(n):
    r = json.load(open(f"{R}/{n}.json"))
    rk = np.load(f"{R}/{n}_ranks.npy")
    t = np.load(f"{R}/{n}_taste.npy") if os.path.exists(f"{R}/{n}_taste.npy") else None
    return r, rk, t

def boot_mean_diff(a, b, n_boot=1000, seed=0):
    d = a - b; g = np.random.default_rng(seed)
    bs = [d[g.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    return d.mean(), np.percentile(bs, [2.5, 97.5])

def fmt(m, ci): return f"{m:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]"

names = [os.path.basename(f)[:-5] for f in glob.glob(f"{R}/*.json")]
def key(n):
    if n in ORDER: return (0, ORDER.index(n), "", 0)
    model, rest = n.split("_", 1)
    v = next((v for v in VARIANTS if rest == v or rest.startswith(v + "_")), rest)
    tag = rest[len(v):]
    return (1 if model == "lgcn" else 2, 0, tag, VARIANTS.index(v) if v in VARIANTS else 99)
names.sort(key=key)

ref = load("pop_recent") if "pop_recent" in names else None
print("| method | best epoch | HR@10 | NDCG@10 | taste AUC | ΔNDCG vs L0 | Δtaste AUC vs L0 | ΔNDCG vs pop_recent |")
print("|---|---|---|---|---|---|---|---|")
for n in names:
    r, rk, t = load(n)
    d_ndcg = d_auc = ""
    if n not in ORDER:
        model, rest = n.split("_", 1)
        v = next((v for v in VARIANTS if rest == v or rest.startswith(v + "_")), None)
        base = f"{model}_L0{rest[len(v):]}" if v else None
        if base and base != n and base in names:
            _, brk, bt = load(base)
            m, ci = bootstrap_diff(rk, brk); d_ndcg = fmt(m, ci)
            if t is not None and bt is not None: d_auc = fmt(*boot_mean_diff(t, bt))
    d_ref = fmt(*bootstrap_diff(rk, ref[1])) if ref is not None and n != "pop_recent" else ""
    print(f"| {n} | {r.get('best_epoch', '')} | {r['HR@10']:.4f} | {r['NDCG@10']:.4f} | {r['taste_AUC']:.4f} | {d_ndcg} | {d_auc} | {d_ref} |")

print("\nNDCG@10 / taste AUC by epoch:")
for n in names:
    r = json.load(open(f"{R}/{n}.json"))
    if "log" in r:
        print(f"{n}: " + " ".join(f"ep{x['epoch']}:{x['NDCG@10']:.4f}/{x['taste_AUC']:.3f}" for x in r["log"]))
