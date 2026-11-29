"""Aggregate results_real/seed*/results_real.json and apply the pre-registered rule (experiments/PREREGISTRATION.md)."""
import json, glob, sys, numpy as np
root = sys.argv[1] if len(sys.argv) > 1 else 'results_real'
runs = [json.load(open(f)) for f in sorted(glob.glob(f'{root}/seed*/results_real.json'))]
names = ['rg_erm', 'rg_old', 'rg_tilt', 'resnet18']
agg = {}
for n in names:
    rs = [r[n] for r in runs if n in r]
    if not rs: continue
    g = lambda k: np.array([r[k] for r in rs])
    agg[n] = dict(n=len(rs), acer=g('acer'), cell=g('worst_cell_acer'), auc=g('auc'), ece=g('ece'),
                  dark=np.array([r['acer_by_exposure']['dark'] for r in rs]), normal=np.array([r['acer_by_exposure']['normal'] for r in rs]),
                  cov=np.array([r['conformal_cell']['coverage'] for r in rs]), mincov=np.array([r['conformal_cell']['min_group_cov'] for r in rs]),
                  abst=np.array([r['conformal_cell']['abstain'] for r in rs]), params=rs[0]['params'], mflops=rs[0]['mflops'])
ms = lambda a: f'{a.mean():.3f} $\\pm$ {a.std(ddof=1) if len(a) > 1 else float("nan"):.3f}'
LAB = {'rg_erm': 'RE-Guard, ERM (no group loss)', 'rg_old': 'RE-Guard, original group loss', 'rg_tilt': 'RE-Guard, tilted group loss', 'resnet18': 'ResNet-18'}
rows = [f"{LAB[n]} & {ms(a['acer'])} & {ms(a['cell'])} & {ms(a['dark'])} & {ms(a['auc'])} & {ms(a['ece'])}" for n, a in agg.items()]
open(f'{root}/real_table.tex', 'w').write(' \\\\\n'.join(rows))
rows2 = [f"{LAB[n]} & {ms(a['cov'])} & {ms(a['mincov'])} & {ms(a['abst'])}" for n, a in agg.items() if n != 'resnet18' or True]
open(f'{root}/real_conf_table.tex', 'w').write(' \\\\\n'.join(rows2))
print({n: (a['n'], ms(a['acer']), ms(a['cell'])) for n, a in agg.items()})
if 'rg_erm' in agg and 'rg_tilt' in agg and agg['rg_erm']['n'] >= 3:
    e, t = agg['rg_erm'], agg['rg_tilt']
    sd = np.sqrt((e['cell'].var(ddof=1) + t['cell'].var(ddof=1)) / 2); sda = np.sqrt((e['acer'].var(ddof=1) + t['acer'].var(ddof=1)) / 2)
    c1 = t['cell'].mean() < e['cell'].mean() - sd
    c2 = t['acer'].mean() <= e['acer'].mean() + sda
    print(f'worst-cell: tilt {t["cell"].mean():.3f} vs erm {e["cell"].mean():.3f}, pooled SD {sd:.3f} -> cond1 {c1}')
    print(f'ACER: tilt {t["acer"].mean():.3f} vs erm {e["acer"].mean():.3f}, pooled SD {sda:.3f} -> cond2 {c2}')
    print('VERDICT:', 'tilted group loss HELPS (pre-registered rule met)' if (c1 and c2) else 'tilted group loss does NOT help under the pre-registered rule')
