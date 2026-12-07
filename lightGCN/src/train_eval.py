"""Plan 3, VALID stage only. Same model, different training-pair construction.
  L0: liked > random                                   (standard BPR)
  H : L0 + liked > disliked                            (user's own not-recommended games as hard negatives)
  A : H  + random > disliked                           (liked > unknown > disliked)
  B : H  + disliked > random                           (liked > disliked > unknown)
Eval: (1) valid warm questions HR@10/NDCG@10 (shared evaluator); (2) taste exam: per-user AUC of
liked vs disliked games the user reviewed in the valid period (users with both)."""
import argparse, json, os, sys, time
import numpy as np
import pandas as pd
import torch

p = argparse.ArgumentParser()
p.add_argument("--data"); p.add_argument("--cache"); p.add_argument("--splits"); p.add_argument("--evaldir"); p.add_argument("--out")
p.add_argument("--model", default="mf", choices=["mf", "lgcn", "pop", "pop_recent", "random"])
p.add_argument("--variant", default="L0", choices=["L0", "H", "A", "B", "S", "P"],
               help="S/P = controls for H with the same number of extra pairs: "
                    "S = liked > disliked game of a RANDOM OTHER user (same item distribution, no personal info); "
                    "P = liked > game sampled by popularity")
p.add_argument("--dim", type=int, default=64); p.add_argument("--layers", type=int, default=3)
p.add_argument("--epochs", type=int, default=20); p.add_argument("--bs", type=int, default=16384)
p.add_argument("--lr", type=float, default=2e-3); p.add_argument("--reg", type=float, default=1e-4)
p.add_argument("--hard_rep", type=int, default=2, help="extra pairs per disliked review per epoch")
p.add_argument("--seed", type=int, default=2026)
p.add_argument("--eval_every", type=int, default=5)
p.add_argument("--stage", default="valid", choices=["valid", "test"],
               help="test: evaluate test_questions.csv, NO checkpoint selection (keeps the last epoch, evaluates only at the end)")
p.add_argument("--save_emb", action="store_true", help="save the best checkpoint's user/item embeddings (.npz)")
p.add_argument("--tag", default="", help="suffix for output names, e.g. _lr1e-2")
args = p.parse_args()
sys.path.append(args.evaldir)
from evaluate import rank_of_answer, metrics_from_ranks

torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
dev = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
print("device:", dev, flush=True)
D = np.load(args.data)
users, items = D["users"], D["items"]
U, I = len(users), len(items)
uidx, iidx, liked = D["uidx"], D["iidx"], D["liked"]
lu, li = uidx[liked], iidx[liked]          # positive edges
du, di = uidx[~liked], iidx[~liked]        # disliked reviews

# ---------- evaluation data ----------
q = pd.read_csv(f"{args.splits}/{args.stage}_questions.csv")
q_cands = np.array([np.array(c.split("|"), dtype=np.int64) for c in q.candidates])
q_u = np.searchsorted(users, q.user_id.values)
assert (users[q_u] == q.user_id.values).all()
q_ci = np.searchsorted(items, q_cands); assert (items[q_ci] == q_cands).all()

PERIOD = {"valid": ("2022-01-01", "2022-07-01"), "test": ("2022-07-01", "2023-01-01")}[args.stage]
VS, VE = ((pd.Timestamp(x) - pd.Timestamp("1970-01-01")).days for x in PERIOD)
cu = np.load(f"{args.cache}/user_id.npy"); cd = np.load(f"{args.cache}/date.npy")
m = (cd >= VS) & (cd < VE) & np.isin(cu, q.user_id.values)
tu, ta, ty = cu[m], np.load(f"{args.cache}/app_id.npy")[m], np.load(f"{args.cache}/is_recommended.npy")[m]
del cu, cd
ok = np.isin(ta, items); tu, ta, ty = tu[ok], ta[ok], ty[ok]
taste = pd.DataFrame({"u": np.searchsorted(users, tu), "i": np.searchsorted(items, ta), "y": ty})
g = taste.groupby("u").y.agg(["any", "all"]); keep = g.index[g["any"] & ~g["all"]]
taste = taste[taste.u.isin(keep)]

def evaluate(score_fn):
    """score_fn(user_idx array, item_idx 2D array) -> scores (same shape)."""
    sc = score_fn(q_u, q_ci)
    sc = sc + rng.random(sc.shape) * 1e-6 * (np.abs(sc).max() + 1)       # random tie-break
    order = np.argsort(-sc, axis=1)
    rankings = {uid: q_cands[k][order[k]].tolist() for k, uid in enumerate(q.user_id.values)}
    ranks = rank_of_answer(q, rankings)
    res = metrics_from_ranks(ranks)
    ts = score_fn(taste.u.values, taste.i.values[:, None])[:, 0] + rng.random(len(taste)) * 1e-9
    aucs = []
    for _, grp in taste.assign(s=ts).groupby("u"):
        pos, neg = grp.s[grp.y].values, grp.s[~grp.y].values
        aucs.append((pos[:, None] > neg[None, :]).mean())
    aucs = np.array(aucs)                       # one per taste user, same user order for every method
    res["taste_AUC"] = float(aucs.mean()); res["taste_users"] = len(aucs)
    return {k: float(v) for k, v in res.items()}, (ranks, aucs)

def save(res, arrays, name):
    os.makedirs(args.out, exist_ok=True)
    np.save(f"{args.out}/{name}_ranks.npy", arrays[0])     # rank of the answer, per question
    np.save(f"{args.out}/{name}_taste.npy", arrays[1])     # taste-exam AUC, per user
    with open(f"{args.out}/{name}.json", "w") as f: json.dump(res, f, indent=1, default=str)
    print(name, json.dumps({k: round(v, 4) for k, v in res.items() if isinstance(v, float)}), flush=True)

# ---------- non-learned baselines ----------
if args.model in ("pop", "pop_recent", "random"):
    if args.model == "random":
        fn = lambda uu, ii: rng.random(ii.shape)
    else:
        key = "pop_all" if args.model == "pop" else "pop_recent"
        pop = pd.Series(D[key], index=D[key + "_id"]).reindex(items).fillna(0).values.astype(float)
        fn = lambda uu, ii: pop[ii]
    res, ranks = evaluate(fn); save(res, ranks, args.model); sys.exit()

# ---------- model ----------
emb = torch.nn.Embedding(U + I, args.dim).to(dev)
torch.nn.init.normal_(emb.weight, std=0.1)
opt = torch.optim.Adam(emb.parameters(), lr=args.lr)

if args.model == "lgcn":
    r = np.concatenate([lu, li + U]); c = np.concatenate([li + U, lu])
    deg = np.bincount(r, minlength=U + I).astype(np.float32)
    val = 1.0 / np.sqrt(deg[r] * deg[c])
    with torch.sparse.check_sparse_tensor_invariants(False):
        A = torch.sparse_coo_tensor(np.vstack([r, c]), val, (U + I, U + I)).coalesce()
    A = A.to_sparse_csr().to(dev) if dev.type == "cuda" else A.to(dev)   # CSR is much faster on CUDA

class SymSpMM(torch.autograd.Function):
    """y = A x for a SYMMETRIC sparse A: the backward pass is A g, so no transpose is needed."""
    @staticmethod
    def forward(ctx, x): return A @ x
    @staticmethod
    def backward(ctx, g): return A @ g

def propagate():
    e = emb.weight
    if args.model == "mf": return e
    out, x = [e], e
    for _ in range(args.layers):
        x = SymSpMM.apply(x); out.append(x)
    return torch.stack(out).mean(0)

# per-user liked lists, for H/A/B pairs (liked > disliked uses a random liked game of the same user)
order = np.argsort(lu, kind="stable"); lu_s, li_s = lu[order], li[order]
start = np.searchsorted(lu_s, np.arange(U)); cnt = np.bincount(lu, minlength=U)
has_like = cnt[du] > 0
hu, hd = du[has_like], di[has_like]
item_pop = np.bincount(iidx, minlength=I).astype(np.float64); item_pop /= item_pop.sum()   # all history reviews

def epoch_pairs():
    """returns (user, preferred item, less-preferred item) triples for this epoch"""
    P = [(lu, li, rng.integers(0, I, len(lu)))]
    if args.variant != "L0":
        for _ in range(args.hard_rep):
            rl = li_s[start[hu] + (rng.random(len(hu)) * cnt[hu]).astype(np.int64)]
            if args.variant == "S": P.append((hu, rl, hd[rng.permutation(len(hd))])); continue
            if args.variant == "P": P.append((hu, rl, rng.choice(I, len(hu), p=item_pop))); continue
            P.append((hu, rl, hd))
            if args.variant == "A": P.append((hu, rng.integers(0, I, len(hu)), hd))
            if args.variant == "B": P.append((hu, hd, rng.integers(0, I, len(hu))))
    uu, ii, jj = (np.concatenate(x) for x in zip(*P))
    perm = rng.permutation(len(uu))
    return uu[perm], ii[perm], jj[perm]

def scorer(final):
    eu, ei = final[:U].cpu().numpy(), final[U:].cpu().numpy()
    return lambda uu, ii: np.einsum("nd,nkd->nk", eu[uu], ei[ii])

name = f"{args.model}_{args.variant}{args.tag}"
log, best = [], None
for ep in range(1, args.epochs + 1):
    t0 = time.time(); uu, ii, jj = epoch_pairs(); tot = 0.0
    for s in range(0, len(uu), args.bs):
        bu = torch.as_tensor(uu[s:s + args.bs], device=dev, dtype=torch.long)
        bi = torch.as_tensor(ii[s:s + args.bs] + U, device=dev, dtype=torch.long)
        bj = torch.as_tensor(jj[s:s + args.bs] + U, device=dev, dtype=torch.long)
        f = propagate()
        xu, xi, xj = f[bu], f[bi], f[bj]
        loss = -torch.nn.functional.logsigmoid((xu * xi).sum(1) - (xu * xj).sum(1)).mean()
        e0 = emb.weight
        loss = loss + args.reg * (e0[bu].pow(2).sum() + e0[bi].pow(2).sum() + e0[bj].pow(2).sum()) / len(bu)
        opt.zero_grad(); loss.backward(); opt.step(); tot += loss.detach() * len(bu)
    msg = f"{name} ep{ep} loss {tot.item()/len(uu):.4f} pairs {len(uu):,} {time.time()-t0:.0f}s"
    if (ep % args.eval_every == 0 and args.stage == "valid") or ep == args.epochs:
        with torch.no_grad():
            final = propagate(); res, arrays = evaluate(scorer(final))
        log.append({"epoch": ep, **res}); msg += " | " + " ".join(f"{k}={v:.4f}" for k, v in res.items() if k != "n")
        if best is None or res["NDCG@10"] > best[0]["NDCG@10"]:   # same selection rule for every method
            best = (dict(res, epoch=ep), arrays)
            if args.save_emb: best_emb = final.detach().cpu().numpy().astype(np.float32)
    print(msg, flush=True)
# saved metrics/arrays = checkpoint with the best valid NDCG@10 (best_epoch); "last" = final epoch
out = dict(best[0], best_epoch=best[0]["epoch"], last=log[-1], log=log, config=vars(args))
save(out, best[1], name)
if args.save_emb:   # embeddings of the best checkpoint, used as reranking features (rerank_features.py --emb)
    np.savez(f"{args.out}/{name}_emb.npz", users=users, items=items, eu=best_emb[:U], ei=best_emb[U:])
    print("saved", f"{args.out}/{name}_emb.npz", flush=True)
