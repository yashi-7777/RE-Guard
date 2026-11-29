import numpy as np


def _thr(scores, alpha):
    n = len(scores)
    if n == 0:
        return 1.0
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return 1.0 if k > n else float(np.sort(scores)[k - 1])


def group_conformal(p_cal, y_cal, g_cal, p_test, g_test, alpha=0.1, per_group=True):
    """Split conformal for binary PAD. Score = 1 - p(true class). Prediction set = classes with
    score <= group threshold. Abstain when the set is not a single class.
    Returns sets as (n,2) bool array."""
    s_cal = np.where(y_cal == 1, 1 - p_cal, p_cal)
    qg = {g: _thr(s_cal[g_cal == g], alpha) for g in np.unique(g_cal)} if per_group else {}
    q_all = _thr(s_cal, alpha)
    q = np.array([qg.get(g, q_all) for g in g_test]) if per_group else np.full(len(p_test), q_all)
    sets = np.stack([p_test <= q, (1 - p_test) <= q], 1)  # class0 included if 1-(1-p)=p... score(class0)=p
    return sets


def summarize(sets, y, g, min_n=20):
    covered = sets[np.arange(len(y)), y.astype(int)]
    single = sets.sum(1) == 1
    pred = sets[:, 1].astype(int)
    out = dict(coverage=float(covered.mean()), abstain=float((~single).mean()),
               sel_err=float((pred[single] != y[single]).mean()) if single.any() else float('nan'))
    gc = {int(k): float(covered[g == k].mean()) for k in np.unique(g) if (g == k).sum() >= min_n}
    out['min_group_cov'] = min(gc.values()) if gc else float('nan')
    out['group_cov'] = gc
    return out
