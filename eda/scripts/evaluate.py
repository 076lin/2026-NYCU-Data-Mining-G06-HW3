"""
Shared evaluation for every method (HR@K, NDCG@K, MRR) + reference baselines.

1) Evaluate your own predictions:
   python 11_evaluate.py splits/valid_questions.csv my_valid_predictions.csv
   prediction file columns: user_id, ranking   (ranking = all 100 candidate app_ids joined by '|', best first)

2) Reference baselines (Random, MostPop) on all question files:
   python 11_evaluate.py --baselines splits

3) In Python:
   from evaluate import evaluate_rankings, bootstrap_diff
"""
import sys, os, numpy as np, pandas as pd

def rank_of_answer(questions, rankings):
    """questions: DataFrame(user_id, answer_app_id, candidates); rankings: dict user_id -> list of app_ids (best first)."""
    ranks = []
    for r in questions.itertuples():
        cand = set(map(int, r.candidates.split('|'))); rk = [int(x) for x in rankings[r.user_id]]
        assert set(rk) == cand and len(rk) == 100, f'user {r.user_id}: ranking must contain exactly the 100 candidates'
        ranks.append(rk.index(int(r.answer_app_id)) + 1)
    return np.array(ranks)

def metrics_from_ranks(ranks, k=10):
    hit = ranks <= k
    return {f'HR@{k}': hit.mean(), f'NDCG@{k}': np.where(hit, 1 / np.log2(ranks + 1), 0).mean(), 'MRR': (1 / ranks).mean(), 'n': len(ranks)}

def evaluate_rankings(questions, rankings, k=10):
    return metrics_from_ranks(rank_of_answer(questions, rankings), k)

def bootstrap_diff(ranks_a, ranks_b, k=10, n_boot=1000, seed=0):
    """95% CI of NDCG@k(A) - NDCG@k(B), resampling users (both rank arrays in the same question order)."""
    f = lambda r: np.where(r <= k, 1 / np.log2(r + 1), 0)
    diff = f(ranks_a) - f(ranks_b); rng = np.random.default_rng(seed)
    boots = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n_boot)]
    return diff.mean(), np.percentile(boots, [2.5, 97.5])

def popularity(split_dir, upto):
    """Review counts per game from history files only (no leakage)."""
    files = ['train.csv'] if upto == 'valid' else ['train.csv', 'valid.csv']
    s = None
    for f in files:
        for ch in pd.read_csv(os.path.join(split_dir, f), usecols=['app_id'], chunksize=5_000_000):
            c = ch.app_id.value_counts(); s = c if s is None else s.add(c, fill_value=0)
    return s

if __name__ == '__main__':
    if sys.argv[1] == '--baselines':
        S = sys.argv[2]; rng = np.random.default_rng(0); rows = []
        for split in ['valid', 'test']:
            pop = popularity(S, split)
            for f in [f'{split}_questions.csv', f'{split}_cold_questions.csv']:
                q = pd.read_csv(os.path.join(S, f))
                for name in ['Random', 'MostPop']:
                    rk = {}
                    for r in q.itertuples():
                        c = np.array(list(map(int, r.candidates.split('|'))))
                        sc = rng.random(100) if name == 'Random' else pop.reindex(c).fillna(0).values + rng.random(100) * 1e-3
                        rk[r.user_id] = c[np.argsort(-sc)]
                    m = evaluate_rankings(q, rk); rows.append({'questions': f, 'method': name, **{k: round(v, 4) if k != 'n' else v for k, v in m.items()}})
                    print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(S, 'baseline_results.csv'), index=False)
    else:
        q = pd.read_csv(sys.argv[1]); p = pd.read_csv(sys.argv[2])
        rk = {int(r.user_id): r.ranking.split('|') for r in p.itertuples()}
        print(evaluate_rankings(q, rk))
