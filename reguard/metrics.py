import numpy as np
from sklearn.metrics import roc_auc_score


def apcer_bpcer(pred, y):
    """pred, y: 1 = attack. APCER = attacks accepted as live; BPCER = live rejected."""
    a, l = y == 1, y == 0
    ap = float((pred[a] == 0).mean()) if a.any() else float('nan')
    bp = float((pred[l] == 1).mean()) if l.any() else float('nan')
    return ap, bp


def acer(pred, y):
    ap, bp = apcer_bpcer(pred, y)
    return (ap + bp) / 2


def eer_threshold(p, y):
    ts = np.unique(np.round(p, 5))
    best, bt = 9, 0.5
    for t in ts:
        ap, bp = apcer_bpcer((p >= t).astype(int), y)
        d = abs(ap - bp)
        if d < best:
            best, bt = d, t
    return float(bt)


def ece(p, y, bins=15):
    conf = np.where(p >= 0.5, p, 1 - p)
    correct = ((p >= 0.5).astype(int) == y).astype(float)
    edges = np.linspace(0.5, 1.0, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(e)


def fit_temperature(logit, y):
    best, bt = 1e9, 1.0
    for T in np.exp(np.linspace(np.log(0.3), np.log(6), 60)):
        z = logit / T
        nll = np.mean(np.logaddexp(0, z) - y * z)
        if nll < best:
            best, bt = nll, float(T)
    return bt


def group_acer(pred, y, g, min_each=10):
    out = {}
    for k in np.unique(g):
        m = g == k
        if (y[m] == 1).sum() >= min_each and (y[m] == 0).sum() >= min_each:
            out[int(k)] = acer(pred[m], y[m])
    return out


def selective(conf, pred, y, cov=0.9):
    """Error among the `cov` fraction of samples with the highest confidence, plus AURC."""
    order = np.argsort(-conf)
    err = (pred[order] != y[order]).astype(float)
    cum = np.cumsum(err) / np.arange(1, len(err) + 1)
    k = max(1, int(cov * len(err)))
    return float(cum[k - 1]), float(cum.mean())


def bootstrap_ci(fn, n, B=200, seed=0):
    rng = np.random.default_rng(seed)
    v = [fn(rng.integers(0, n, n)) for _ in range(B)]
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))
