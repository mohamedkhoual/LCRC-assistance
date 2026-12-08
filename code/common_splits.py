import numpy as np, pandas as pd
def common_splits(co, reps=20, seed=2026):
    """100 splits: within each of the 5 score folds, learners 50/50 cal/test, 20 repetitions."""
    rng = np.random.default_rng(seed); out = []
    folds = co.groupby('fold').learner_id.unique()
    for r in range(reps):
        for f in sorted(folds.index):
            L = np.array(sorted(folds[f])); L = rng.permutation(L); h = len(L)//2
            out.append((f, set(L[:h]), set(L[h:])))
    return out
