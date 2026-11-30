"""Aggregate results_v4 -> tables (markdown + LaTeX fragments) and paired statistics."""
import glob, json, os, sys, itertools
import numpy as np
from scipy import stats
R = sys.argv[1] if len(sys.argv) > 1 else 'results_v4'
NAME = {'kiya': 'KiYa-LumiSpec', 'kiya_nofreq': ' no frequency branch', 'kiya_nogate': ' no gate (0.5)', 'cdcn_lite': 'CDCN-style (reduced)',
        'resnet18': 'ResNet-18 (scratch)', 'resnet18_pre': 'ResNet-18 (ImageNet)', 'kiya_r18': 'KiYa-LumiSpec, R18 trunk', 'kiya_r18_nofreq': ' no frequency branch'}
ORDER = list(NAME)
TS = ['celeba', 'casia', 'nuaa']

def load(src):
    d = {}
    for f in glob.glob(f'{R}/{src}/*_s*.json'):
        j = json.load(open(f)); d.setdefault(j['model'], {})[j['seed']] = j
    return d

def val(j, key): return j['res'][key]['acer']
def ms(x): x = np.array(x); return f'{x.mean():.3f}$\\pm${x.std(ddof=1):.3f}' if len(x) > 1 else f'{x.mean():.3f}'

def paired(d, a, b, keyf):
    sa, sb = d.get(a, {}), d.get(b, {}); seeds = sorted(set(sa) & set(sb))
    if len(seeds) < 2: return None
    diff = np.array([keyf(sa[s]) - keyf(sb[s]) for s in seeds])   # negative => a better (lower error)
    t = stats.ttest_rel([keyf(sa[s]) for s in seeds], [keyf(sb[s]) for s in seeds]) if len(seeds) > 2 else None
    return dict(n=len(seeds), mean=float(diff.mean()), sd=float(diff.std(ddof=1)), wins=int((diff < 0).sum()), p_t=None if t is None else float(t.pvalue))

out = {}
for src in ('celeba', 'casia', 'nuaa'):
    d = load(src)
    if not d: continue
    tgt = [t for t in TS if t != src]
    print(f'\n=== source {src} (in-domain = {src}; cross = {tgt}) ===')
    rows = []
    for m in ORDER:
        if m not in d: continue
        js = list(d[m].values())
        ind = [val(j, f'{src}/clean') for j in js]; cross = [np.mean([val(j, f'{t}/clean') for t in tgt]) for j in js]
        per = {t: [val(j, f'{t}/clean') for j in js] for t in tgt}
        auc = [np.mean([j['res'][f'{t}/clean']['auc'] for t in tgt]) for j in js]
        rows.append((m, len(js), ind, per, cross, auc, js[0]['params']))
        print(f'{NAME[m]:28s} n={len(js)} in={np.mean(ind):.3f} ' + ' '.join(f'{t}={np.mean(per[t]):.3f}' for t in tgt) + f' cross={np.mean(cross):.3f}±{np.std(cross, ddof=1) if len(cross) > 1 else 0:.3f} crossAUC={np.mean(auc):.3f}')
    out[src] = {m: dict(n=n, in_domain=float(np.mean(i)), cross=float(np.mean(c)), cross_sd=float(np.std(c, ddof=1)) if len(c) > 1 else None, per={t: float(np.mean(v)) for t, v in p.items()}, auc=float(np.mean(a)), params=pr) for m, n, i, p, c, a, pr in rows}
    # illumination
    print('illumination (mean ACER over target sets & seeds):')
    for m in ORDER:
        if m not in d: continue
        cs = {c: np.mean([np.mean([j['res'][f'{t}/{c}']['acer'] for t in tgt]) for j in d[m].values()]) for c in ('clean', 'gain0.5', 'gain0.25', 'gain0.12', 'over2.5')}
        print(f'  {NAME[m]:28s}' + ' '.join(f'{k}={v:.3f}' for k, v in cs.items())); out[src][m]['illum'] = {k: float(v) for k, v in cs.items()}
    print('paired (negative = first is better), on cross-dataset clean ACER / in-domain ACER / dim(gain0.12) cross ACER:')
    cross = lambda j: np.mean([val(j, f'{t}/clean') for t in tgt]); dimk = lambda j: np.mean([val(j, f'{t}/gain0.12') for t in tgt]); ind = lambda j: val(j, f'{src}/clean')
    for a, b in [('kiya', 'kiya_nofreq'), ('kiya', 'kiya_nogate'), ('kiya', 'resnet18'), ('kiya', 'cdcn_lite'), ('kiya_r18', 'resnet18_pre'), ('kiya_r18', 'kiya_r18_nofreq'), ('kiya', 'resnet18_pre')]:
        for nm, kf in (('cross', cross), ('in', ind), ('dim', dimk)):
            r = paired(d, a, b, kf)
            if r: print(f'  {a} vs {b} [{nm}]: n={r["n"]} diff={r["mean"]:+.3f}±{r["sd"]:.3f} wins={r["wins"]}/{r["n"]} p_t={r["p_t"]}'); out[src][f'paired|{a}|{b}|{nm}'] = r
json.dump(out, open(f'{R}/summary.json', 'w'), indent=1, default=float)
