"""v4: subject-disjoint splits, multi-seed, cross-dataset, controlled illumination.
Train on --source (celeba|casia|nuaa). Threshold = EER on the SOURCE validation set (clean), then applied unchanged to every
target test set and every illumination condition. Saves per-image logits for paired statistics."""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn as nn, timm
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from reguard import sim, metrics as M
from kiya.model import KiYa, KiYaR18
from kiya.baselines import CDCNLite
D = '/home/claude/data112'
MODELS = ['kiya', 'kiya_nofreq', 'kiya_nogate', 'cdcn_lite', 'resnet18', 'resnet18_pre', 'kiya_r18', 'kiya_r18_nofreq']
PRE = {'resnet18_pre', 'kiya_r18', 'kiya_r18_nofreq'}
CONDS = {'clean': None, 'gain0.5': 0.5, 'gain0.25': 0.25, 'gain0.12': 0.12, 'over2.5': 2.5}


class Wrap(nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, x): return self.m(x.contiguous())[0][:, None]
class PreR18(nn.Module):
    def __init__(self):
        super().__init__(); self.m = timm.create_model('resnet18.a1_in1k', pretrained=True, num_classes=1)
        self.register_buffer('mu', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)); self.register_buffer('sd', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
    def forward(self, x): return self.m(((x - self.mu) / self.sd).contiguous())

def build(name):
    if name == 'kiya': return Wrap(KiYa())
    if name == 'kiya_nofreq': return Wrap(KiYa(use_freq=False))
    if name == 'kiya_nogate': return Wrap(KiYa(use_gate=False))
    if name == 'cdcn_lite': return CDCNLite()
    if name == 'resnet18': return timm.create_model('resnet18', pretrained=False, num_classes=1)
    if name == 'resnet18_pre': return PreR18()
    if name == 'kiya_r18': return Wrap(KiYaR18())
    if name == 'kiya_r18_nofreq': return Wrap(KiYaR18(use_freq=False))

def tt(x): return (torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255).contiguous()
def load(n):
    z = np.load(f'{D}/{n}.npz'); return z['x'], z['y']
def dim(x, rng):
    g = rng.choice([0.5, 0.2], len(x)); return np.stack([sim.lowlight(i, k, rng=rng) for i, k in zip(x, g)])

def train(name, xb, y, epochs, bs, lr, seed, log):
    torch.manual_seed(seed); torch.set_num_threads(2); rng = np.random.default_rng(seed)
    model = build(name); xd = tt(dim(xb, rng)); xb = tt(xb); y = torch.from_numpy(y).float(); n = len(y)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * ((n + bs - 1) // bs))
    for ep in range(epochs):
        model.train(); perm = torch.randperm(n); tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            if len(idx) < 4: continue
            a, b = xb[idx], xd[idx]
            if torch.rand(1).item() < 0.5: a, b = a.flip(3), b.flip(3)
            lg = model(torch.cat([a, b])).squeeze(1)
            loss = nn.functional.binary_cross_entropy_with_logits(lg, torch.cat([y[idx], y[idx]]))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item() * len(idx)
        log(f'  [{name}] ep {ep + 1}/{epochs} loss {tot / n:.4f}')
    return model

@torch.no_grad()
def logits(model, x, bs=128):
    model.eval(); return np.concatenate([model(tt(x[i:i + bs])).squeeze(1).numpy() for i in range(0, len(x), bs)])

def metrics(l, y, thr):
    p = 1 / (1 + np.exp(-l)); pred = (p >= thr).astype(int); ap, bp = M.apcer_bpcer(pred, y)
    return dict(acer=(ap + bp) / 2, apcer=ap, bpcer=bp, auc=float(M.roc_auc_score(y, p)))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', required=True); ap.add_argument('--models', nargs='+', default=MODELS)
    ap.add_argument('--seeds', nargs='+', type=int, default=[0]); ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--epochs_pre', type=int, default=6); ap.add_argument('--out', required=True)
    ap.add_argument('--sweep_n', type=int, default=700); ap.add_argument('--bs', type=int, default=64)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    logf = open(f'{a.out}/log.txt', 'a')
    def log(s): print(s, flush=True); logf.write(s + '\n'); logf.flush()
    xt, yt = load(f'{a.source}_train'); xv, yv = load(f'{a.source}_val')
    tests = {k: load(f'{k}_test') for k in ('celeba', 'casia', 'nuaa')}
    for seed in a.seeds:
        for name in a.models:
            fn = f'{a.out}/{name}_s{seed}.json'
            if os.path.exists(fn): continue
            t0 = time.time(); ep = a.epochs_pre if name in PRE else a.epochs
            lr = 1e-3 if name in PRE else 2e-3
            m = train(name, xt, yt, ep, a.bs, lr, seed, log)
            pv = 1 / (1 + np.exp(-logits(m, xv))); thr = M.eer_threshold(pv, yv)
            res = dict(model=name, seed=seed, source=a.source, thr=thr, train_sec=0, params=sum(p.numel() for p in m.parameters()), res={}, logits={})
            srng = np.random.default_rng(999)
            for tk, (x, y) in tests.items():
                sub = srng.permutation(len(y))[:a.sweep_n]
                for cn, g in CONDS.items():
                    if g is None: xx, yy = x, y
                    else:
                        r = np.random.default_rng(7); xx, yy = np.stack([sim.lowlight(i, g, rng=r) for i in x[sub]]), y[sub]
                    l = logits(m, xx); res['res'][f'{tk}/{cn}'] = metrics(l, yy, thr)
                    if cn == 'clean': res['logits'][tk] = l.round(3).tolist()
            res['train_sec'] = time.time() - t0
            json.dump(res, open(fn, 'w'))
            log(f'{a.source}->{name} s{seed}: ' + ' '.join(f"{k}={v['acer']:.3f}" for k, v in res['res'].items() if k.endswith('clean')) + f' ({res["train_sec"]:.0f}s)')

if __name__ == '__main__':
    main()
