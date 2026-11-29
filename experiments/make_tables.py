"""Turn results JSON into LaTeX tables so numbers are never retyped by hand."""
import json, os, sys, numpy as np
R = sys.argv[1] if len(sys.argv) > 1 else '.'
out = sys.argv[2] if len(sys.argv) > 2 else 'tables'
os.makedirs(out, exist_ok=True)
J = lambda p: json.load(open(os.path.join(R, p))) if os.path.exists(os.path.join(R, p)) else {}
main15, cross15, abl = J('results_e15/results_main.json'), J('results_e15/results_cross_attack.json'), J('results/results_main.json')
NAME = {'reguard': 'RE-Guard (ours)', 'resnet18': 'ResNet-18', 'mobilenetv3': 'MobileNetV3-S',
        'abl_no_irsb': 'w/o IRSB', 'abl_no_mstdb': 'w/o MSTDB', 'abl_no_cgfib': 'w/o CGFIB',
        'abl_no_farh': 'w/o FARH loss', 'abl_no_group': 'w/o group-aware loss', 'abl_no_cons': 'w/o illum. consistency'}
f = lambda v, d=3: '--' if v is None or (isinstance(v, float) and np.isnan(v)) else f'{v:.{d}f}'
def w(name, s):
    s = s.rstrip()
    if s.endswith('\\\\'): s = s[:-2].rstrip()   # caller adds the final row terminator
    open(os.path.join(out, name), 'w').write(s)

def tab_main(res, fn):
    rows = []
    for k in ['reguard', 'resnet18', 'mobilenetv3']:
        if k in res:
            r = res[k]
            rows.append(f"{NAME[k]} & {r['params']/1e6:.2f} & {r['mflops']:.1f} & {r['ms_per_img']:.1f} & {f(r['acer'])} [{f(r['acer_ci'][0],2)}, {f(r['acer_ci'][1],2)}] & {f(r['auc'])} & {f(r['worst_race_acer'])} & {f(r['worst_cell_acer'])} & {f(r['ece'])} \\\\")
    w(fn, '\n'.join(rows))
tab_main(main15, 'main.tex')

def tab_abl(res, fn):
    rows = []
    for k in ['reguard', 'abl_no_irsb', 'abl_no_mstdb', 'abl_no_cgfib', 'abl_no_farh', 'abl_no_group', 'abl_no_cons']:
        if k in res:
            r = res[k]
            rows.append(f"{NAME[k]} & {r['params']/1e3:.0f} & {f(r['acer'])} & {f(r['auc'])} & {f(r['worst_race_acer'])} & {f(r['worst_cell_acer'])} & {f(r['ece'])} \\\\")
    w(fn, '\n'.join(rows))
tab_abl(abl, 'ablation.tex')

def tab_expo(res, fn):
    rows = []
    for k in ['reguard', 'resnet18', 'mobilenetv3']:
        if k in res:
            e = res[k]['acer_by_exposure']
            rows.append(f"{NAME[k]} & {f(e['normal'])} & {f(e['dim'])} & {f(e['dark'])} \\\\")
    w(fn, '\n'.join(rows))
tab_expo(main15, 'exposure.tex')

def tab_conf(res, fn):
    rows = []
    for k in ['reguard', 'resnet18', 'mobilenetv3']:
        if k in res:
            r = res[k]
            for tag, key in (('per-cell', 'conformal_cell'), ('global', 'conformal_global')):
                c = r[key]
                rows.append(f"{NAME[k]} & {tag} & {f(c['coverage'])} & {f(c['min_group_cov'])} & {f(c['abstain'])} & {f(c['sel_err'])} \\\\")
    w(fn, '\n'.join(rows))
tab_conf(main15, 'conformal.tex')

def tab_sel(res, fn):
    rows = []
    for k in ['reguard', 'resnet18', 'mobilenetv3']:
        if k in res:
            r = res[k]
            rows.append(f"{NAME[k]} & {r['conf_source']} & {f(r['err_at_90cov'])} & {f(r['aurc'])} \\\\")
    w(fn, '\n'.join(rows))
tab_sel(main15, 'selective.tex')
tab_main(cross15, 'cross.tex')

rows = []
for k in ['reguard', 'abl_no_group', 'resnet18']:
    vals = []
    for p in ['results/results_main.json', 'results_seed1/results_main.json', 'results_seed2/results_main.json']:
        r = J(p)
        if k in r: vals.append(r[k]['acer'])
    if len(vals) >= 2:
        rows.append(f"{NAME[k]} & " + ' & '.join(f(v) for v in vals) + f" & {np.mean(vals):.3f} $\\pm$ {np.std(vals, ddof=1):.3f} \\\\")
w('seeds.tex', '\n'.join(rows))
print('tables written to', out)
