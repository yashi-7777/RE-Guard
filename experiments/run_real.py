"""Real-data protocol: CelebA-Spoof test-split mirror on HuggingFace (nguyenkhoa/celeba-spoof-for-face-antispoofing-test).
Real print/replay/mask attacks, real lighting. No identity, attack-type or skin-tone labels in this mirror, so:
  * splits are by parquet shard (shards look shuffled => subject overlap between splits is possible; results may be optimistic)
  * groups = ITA quartile x measured-exposure tertile, both computed from the input frame itself
Training adds simulated dimming of each real frame (pair for the illumination-consistency loss); evaluation uses real frames only."""
import argparse, io, json, os, sys, time
import numpy as np, cv2, torch, torch.nn as nn, torchvision
import pyarrow.parquet as pq
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.dirname(__file__))
from reguard import sim
from reguard.model import REGuard
from reguard.losses import GroupWeights, TiltedGroupWeights, illum_consistency, total_loss
import run_smoke as S
from lumispec.model import LumiSpec, LumiSpecPT, LumiSpecPre, LumiSpecR18
import timm


class PreResNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.m = timm.create_model('resnet18.a1_in1k', pretrained=True, num_classes=1)
        self.register_buffer('mu', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('sd', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        return self.m(((x - self.mu) / self.sd).contiguous())


class LSWrap(nn.Module):
    def __init__(self, pt=False, **kw):
        super().__init__(); self.m = LumiSpecPT(**kw) if pt else LumiSpec(**kw)
    def forward(self, x):
        return self.m(x.contiguous())[0][:, None]

MODELS = {'rg_erm': ('reguard', None), 'rg_old': ('reguard', 'old'), 'rg_tilt': ('reguard', 'tilt'), 'resnet18': ('resnet18', None),
          'mobilenetv3': ('mobilenetv3', None), 'lumispec': ('lumispec', 'cons'), 'lumispec_bce': ('lumispec', None),
          'lumi_pre': ('lumipre', None), 'resnet18_pre': ('resnet18pre', None), 'lumi_nofreq': ('lumispec', None), 'lumispec_pt': ('lumispec', None),
          'resnet18_pt': ('resnet18_pt', None), 'mobilenetv3_pt': ('mobilenetv3_pt', None), 'lumi_nogate': ('lumispec', None),
          'lumi_r18': ('lumir18', None), 'lumi_r18_nofreq': ('lumir18', None)}


SIZE = 64


def load_shard(path, n_each, rng, size=None):
    size = size or SIZE
    t = pq.read_table(path, columns=['cropped_image', 'labels']).to_pandas()
    xs, ys = [], []
    ok = np.array([v is not None and v.get('bytes') is not None for v in t.cropped_image])
    print('null images in shard:', int((~ok).sum()), flush=True)
    for lab in (0, 1):
        idx = rng.choice(np.where((t.labels.values == lab) & ok)[0], n_each, replace=False)
        for i in idx:
            im = cv2.cvtColor(cv2.imdecode(np.frombuffer(t.cropped_image.iloc[i]['bytes'], np.uint8), 1), cv2.COLOR_BGR2RGB)
            xs.append(cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)); ys.append(lab)
    p = rng.permutation(len(ys))
    return np.stack(xs)[p], np.array(ys)[p]


def feats(x):
    return (np.array([np.clip(sim.ita(i) / 90, -1, 1) for i in x], np.float32),
            np.array([S.sim.cv2.cvtColor(i, S.sim.cv2.COLOR_RGB2GRAY).mean() / 255 for i in x], np.float32))


def cells(refl, mean, e_edges, r_edges):
    e = np.digitize(mean, e_edges); q = np.digitize(refl, r_edges)
    return q * 3 + e, e


def build(path, n_each, rng, edges=None, train=False):
    x, y = load_shard(path, n_each, rng)
    r, m = feats(x)
    out = dict(xb=x, y=y, refl=r, mean=m)
    if train:
        gains = rng.choice([0.5, 0.2], len(x))
        out['xd'] = np.stack([sim.lowlight(i, g, rng=rng) for i, g in zip(x, gains)])
        out['refl_d'], out['mean_d'] = feats(out['xd'])
    return out


def train_one(name, tr, cid_b, cid_d, epochs, bs, lr, seed, log):
    base, mode = MODELS[name]
    torch.manual_seed(seed); torch.set_num_threads(2)
    if base == 'lumir18': model = LSWrap(); model.m = LumiSpecR18(use_freq=name != 'lumi_r18_nofreq')
    elif base == 'lumipre': model = LSWrap(); model.m = LumiSpecPre()
    elif base == 'resnet18pre': model = PreResNet()
    elif base == 'resnet18_pt': model = timm.create_model('resnet18.a1_in1k', pretrained=True, num_classes=1)
    elif base == 'mobilenetv3_pt': model = timm.create_model('mobilenetv3_small_100.lamb_in1k', pretrained=True, num_classes=1)
    elif name == 'lumispec_pt': model = LSWrap(pt=True)
    else: model = (LSWrap(use_freq=name != 'lumi_nofreq', use_gate=name != 'lumi_nogate') if base == 'lumispec' else S.build_model(base))
    is_rg = isinstance(model, REGuard)
    xb, xd = S.to_t(tr['xb']), S.to_t(tr['xd'])
    y = torch.from_numpy(tr['y']).float()
    rb, rd = torch.from_numpy(tr['refl']), torch.from_numpy(tr['refl_d'])
    gb, gd = torch.from_numpy(cid_b), torch.from_numpy(cid_d)
    n = len(y)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * ((n + bs - 1) // bs))
    gw = GroupWeights(12) if mode == 'old' else (TiltedGroupWeights(12, warmup=(n // bs) * 1) if mode == 'tilt' else None)
    for ep in range(epochs):
        model.train(); perm = torch.randperm(n); tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            if len(idx) < 4: continue
            a, b = xb[idx], xd[idx]
            if torch.rand(1).item() < 0.5: a, b = a.flip(3), b.flip(3)
            if is_rg:
                lb, relb, ab = S.forward(model, a, rb[idx], aux=True)
                ld, reld, ad = S.forward(model, b, rd[idx], aux=True)
                cons = illum_consistency(ab['A_gap'][:, :, None, None], ad['A_gap'][:, :, None, None], ab['L'], ad['L'])
                loss = total_loss(torch.cat([lb, ld]), torch.cat([relb, reld]), torch.cat([y[idx], y[idx]]),
                                  torch.cat([gb[idx], gd[idx]]), gw, cons, True)
            else:
                lg, _ = S.forward(model, torch.cat([a, b]), None)
                loss = nn.functional.binary_cross_entropy_with_logits(lg, torch.cat([y[idx], y[idx]]))
                if mode == 'cons':
                    h = len(idx); loss = loss + 0.5 * ((lg[:h] - lg[h:]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item() * len(idx)
        log(f'  [{name}] epoch {ep + 1}/{epochs} loss {tot / n:.4f}')
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shards', nargs=3, required=True, help='train val test parquet shards')
    ap.add_argument('--n_train', type=int, default=1500); ap.add_argument('--n_val', type=int, default=400)
    ap.add_argument('--n_test', type=int, default=1500)           # per class
    ap.add_argument('--epochs', type=int, default=6); ap.add_argument('--bs', type=int, default=64)
    ap.add_argument('--lr', type=float, default=2e-3); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--size', type=int, default=64)
    ap.add_argument('--models', nargs='+', default=list(MODELS)); ap.add_argument('--out', default='results_real')
    a = ap.parse_args()
    globals()['SIZE'] = a.size
    def cost(m):
        m.eval(); x = torch.rand(1, 3, a.size, a.size)
        from torch.utils.flop_counter import FlopCounterMode
        with FlopCounterMode(display=False) as fc: S.forward(m, x, torch.zeros(1))
        t0 = time.time()
        with torch.no_grad():
            for _ in range(30): S.forward(m, x, torch.zeros(1))
        return dict(params=sum(p.numel() for p in m.parameters()), mflops=fc.get_total_flops() / 2e6, ms_per_img=(time.time() - t0) / 30 * 1000)
    S.cost = cost
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, 'log.txt'), 'a')
    def log(s): print(s, flush=True); logf.write(s + '\n'); logf.flush()
    rng = np.random.default_rng(a.seed)
    tr = build(a.shards[0], a.n_train, rng, train=True); va = build(a.shards[1], a.n_val, rng); te = build(a.shards[2], a.n_test, rng)
    r_edges = np.quantile(tr['refl'], [.25, .5, .75]); e_edges = np.quantile(tr['mean'], [1 / 3, 2 / 3])
    cb, _ = cells(tr['refl'], tr['mean'], e_edges, r_edges); cd, _ = cells(tr['refl_d'], tr['mean_d'], e_edges, r_edges)
    cv, ev = cells(va['refl'], va['mean'], e_edges, r_edges); ct, et = cells(te['refl'], te['mean'], e_edges, r_edges)
    VA = dict(xd=va['xb'], y=va['y'], refl=va['refl'], g=ev, race=np.zeros(len(va['y']), int))
    TE = dict(xd=te['xb'], y=te['y'], refl=te['refl'], g=et, race=np.zeros(len(te['y']), int))
    log(f'real protocol seed={a.seed} train/val/test={2*a.n_train}/{2*a.n_val}/{2*a.n_test} epochs={a.epochs} mean-gray edges={np.round(e_edges,3)} ITA edges={np.round(r_edges,3)}')
    res = {}
    for name in a.models:
        t0 = time.time()
        m = train_one(name, tr, cb, cd, a.epochs, a.bs, a.lr, a.seed, log)
        r = S.evaluate(m, VA, TE, (cv, None), (ct, None), seed=a.seed)
        r.pop('race_acer', None); r.pop('worst_race_acer', None)
        r.update(S.cost(m)); r['train_sec'] = time.time() - t0; res[name] = r
        log(f'{name}: ACER {r["acer"]:.4f} AUC {r["auc"]:.4f} worstCell {r["worst_cell_acer"]:.4f} ECE {r["ece"]:.4f} '
            f'byExposure {np.round(list(r["acer_by_exposure"].values()),3)} ({r["train_sec"]:.0f}s)')
        json.dump(res, open(os.path.join(a.out, 'results_real.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
