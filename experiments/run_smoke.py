"""Smoke-test protocol: FairFace faces + *simulated* print/replay attacks + simulated low light.
This validates the code path and gives a first look at relative behaviour. It is NOT a
substitute for experiments on real PAD datasets (CeFA, OULU-NPU, CelebA-Spoof, ...)."""
import argparse, io, json, os, sys, time
import numpy as np, cv2, torch, torch.nn as nn, torchvision
from torch.utils.flop_counter import FlopCounterMode
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from reguard import sim, metrics as M
from reguard.model import REGuard
from reguard.losses import GroupWeights, illum_consistency, total_loss
from reguard.conformal import group_conformal, summarize

GAINS = [1.0, 0.3, 0.1]           # normal, dim, dark
RACES = ['EastAsian', 'Indian', 'Black', 'White', 'MidEast', 'Latino', 'SEAsian']
CONFIGS = {
    'reguard': {}, 'abl_no_irsb': dict(use_irsb=False), 'abl_no_mstdb': dict(use_mstdb=False),
    'abl_no_cgfib': dict(use_cgfib=False), 'abl_no_farh': dict(use_farh=False),
}
LOSS_FLAGS = {'abl_no_group': dict(group=False), 'abl_no_cons': dict(cons=False)}


def load_bases(parquet, n, seed, size=64):
    import pandas as pd
    d = pd.read_parquet(parquet).sample(n, random_state=seed).reset_index(drop=True)
    imgs = []
    for b in d.image:
        im = cv2.cvtColor(cv2.imdecode(np.frombuffer(b['bytes'], np.uint8), 1), cv2.COLOR_BGR2RGB)
        imgs.append(cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA))
    return np.stack(imgs), d.race.values.astype(int)


def make_split(bases, races, attacks, rng, edges=None):
    n = len(bases)
    y = rng.integers(0, 2, n)
    att = rng.integers(0, len(attacks), n)
    g = rng.integers(0, 3, n)
    xb, xd, refl = [], [], []
    for i in range(n):
        x = bases[i]
        refl.append(np.clip(sim.ita(x) / 90, -1, 1))
        if y[i] == 1:
            x = sim.print_attack(x, rng) if attacks[att[i]] == 'print' else sim.replay_attack(x, rng)
        xb.append(x)
        xd.append(x if GAINS[g[i]] == 1.0 else sim.lowlight(x, GAINS[g[i]], rng=rng))
    refl = np.array(refl, np.float32)
    return dict(xb=np.stack(xb), xd=np.stack(xd), y=y, g=g, refl=refl, race=races)


def cell_ids(refl, g, edges):
    q = np.digitize(refl, edges)
    return q * 3 + g, q


def to_t(x):
    return torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255


def build_model(name):
    if name in CONFIGS or name in LOSS_FLAGS:
        return REGuard(**CONFIGS.get(name, {}))
    if name == 'resnet18':
        return torchvision.models.resnet18(num_classes=1)
    if name == 'mobilenetv3':
        return torchvision.models.mobilenet_v3_small(num_classes=1)
    if name == 'xception':
        import timm
        return timm.create_model('legacy_xception', pretrained=False, num_classes=1)
    raise ValueError(name)


def forward(model, x, refl, aux=False):
    if isinstance(model, REGuard):
        return model(x, refl, aux=aux)
    out = model(x).squeeze(1)
    return (out, None, {}) if aux else (out, None)


def train(name, tr, cellid, epochs, bs, lr, seed, log):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    model = build_model(name)
    is_rg = isinstance(model, REGuard)
    flags = dict(group=True, cons=True)
    flags.update(LOSS_FLAGS.get(name, {}))
    xb, xd = to_t(tr['xb']), to_t(tr['xd'])
    y = torch.from_numpy(tr['y']).float()
    refl = torch.from_numpy(tr['refl'])
    gb = torch.from_numpy(cellid[0] // 3 * 3)           # clean version = exposure 0
    gd = torch.from_numpy(cellid[0])
    n = len(y)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * ((n + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    gw = GroupWeights(12) if (is_rg and flags['group']) else None
    use_rel = is_rg and name != 'abl_no_farh'
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            if len(idx) < 4:
                continue
            flip = torch.rand(1).item() < 0.5
            a, b = xb[idx], xd[idx]
            if flip:
                a, b = a.flip(3), b.flip(3)
            if is_rg:
                lb, rb, ab = forward(model, a, refl[idx], aux=True)
                ld, rd, ad = forward(model, b, refl[idx], aux=True)
                cons = illum_consistency(ab['A_gap'][:, :, None, None], ad['A_gap'][:, :, None, None], ab['L'], ad['L']) \
                    if (flags['cons'] and ab['A_gap'] is not None) else None
                loss = total_loss(torch.cat([lb, ld]), torch.cat([rb, rd]), torch.cat([y[idx], y[idx]]),
                                  torch.cat([gb[idx], gd[idx]]), gw, cons, use_rel)
            else:
                lg, _ = forward(model, torch.cat([a, b]), None)
                loss = nn.functional.binary_cross_entropy_with_logits(lg, torch.cat([y[idx], y[idx]]))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item() * len(idx)
        log(f'  [{name}] epoch {ep + 1}/{epochs} loss {tot / n:.4f}')
    return model


@torch.no_grad()
def predict(model, x_u8, refl, bs=256):
    model.eval()
    L, R = [], []
    for i in range(0, len(x_u8), bs):
        l, r = forward(model, to_t(x_u8[i:i + bs]), torch.from_numpy(refl[i:i + bs]))
        L.append(l.numpy()); R.append(None if r is None else r.numpy())
    return np.concatenate(L), (None if R[0] is None else np.concatenate(R))


def cost(model):
    model.eval()
    x = torch.rand(1, 3, 64, 64)
    r = torch.zeros(1)
    with FlopCounterMode(display=False) as fc:
        forward(model, x, r)
    t0 = time.time()
    with torch.no_grad():
        for _ in range(30):
            forward(model, x, r)
    return dict(params=sum(p.numel() for p in model.parameters()), mflops=fc.get_total_flops() / 2e6,
                ms_per_img=(time.time() - t0) / 30 * 1000)


def evaluate(model, va, te, cid_va, cid_te, alpha=0.1, seed=0):
    lv, rv = predict(model, va['xd'], va['refl'])
    lt, rt = predict(model, te['xd'], te['refl'])
    T = M.fit_temperature(lv, va['y'])
    pv, pt = 1 / (1 + np.exp(-lv / T)), 1 / (1 + np.exp(-lt / T))
    thr = M.eer_threshold(pv, va['y'])
    pred = (pt >= thr).astype(int)
    y = te['y']
    ap, bp = M.apcer_bpcer(pred, y)
    res = dict(apcer=ap, bpcer=bp, acer=(ap + bp) / 2, auc=float(M.roc_auc_score(y, pt)), ece=M.ece(pt, y), T=T)
    res['acer_ci'] = M.bootstrap_ci(lambda ix: M.acer(pred[ix], y[ix]), len(y), seed=seed)
    ga = M.group_acer(pred, y, te['race']); res['race_acer'] = {RACES[k]: v for k, v in ga.items()}
    res['worst_race_acer'] = max(ga.values())
    ca = M.group_acer(pred, y, cid_te[0]); res['cell_acer'] = ca
    res['worst_cell_acer'] = max(ca.values())
    res['acer_by_exposure'] = {['normal', 'dim', 'dark'][e]: M.acer(pred[te['g'] == e], y[te['g'] == e]) for e in range(3)}
    conf = (1 / (1 + np.exp(-rt))) if rt is not None else np.abs(pt - 0.5)
    res['conf_source'] = 'FARH reliability' if rt is not None else '|p-0.5|'
    res['err_at_90cov'], res['aurc'] = M.selective(conf, pred, y, 0.9)
    s = group_conformal(pv, va['y'], cid_va[0], pt, cid_te[0], alpha)
    res['conformal_cell'] = summarize(s, y, cid_te[0])
    s0 = group_conformal(pv, va['y'], cid_va[0], pt, cid_te[0], alpha, per_group=False)
    res['conformal_global'] = summarize(s0, y, cid_te[0])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parquet', required=True)
    ap.add_argument('--n_train', type=int, default=3000)
    ap.add_argument('--n_val', type=int, default=800)
    ap.add_argument('--n_test', type=int, default=2000)
    ap.add_argument('--epochs', type=int, default=6)
    ap.add_argument('--bs', type=int, default=64)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--protocol', default='main', choices=['main', 'cross_attack'])
    ap.add_argument('--models', nargs='+', default=['reguard', 'resnet18', 'mobilenetv3'])
    ap.add_argument('--out', default='results')
    ap.add_argument('--save_ckpt', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, f'log_{a.protocol}.txt'), 'a')
    def log(s):
        print(s, flush=True); logf.write(s + '\n'); logf.flush()
    rng = np.random.default_rng(a.seed)
    tot = a.n_train + a.n_val + a.n_test
    bases, races = load_bases(a.parquet, tot, a.seed)
    sl = [slice(0, a.n_train), slice(a.n_train, a.n_train + a.n_val), slice(a.n_train + a.n_val, tot)]
    tr_att, te_att = (['print', 'replay'],) * 2 if a.protocol == 'main' else (['print'], ['replay'])
    tr = make_split(bases[sl[0]], races[sl[0]], tr_att, rng)
    va = make_split(bases[sl[1]], races[sl[1]], tr_att, rng)
    te = make_split(bases[sl[2]], races[sl[2]], te_att, rng)
    edges = np.quantile(tr['refl'], [0.25, 0.5, 0.75])
    cid = [cell_ids(d['refl'], d['g'], edges) for d in (tr, va, te)]
    log(f'protocol={a.protocol} train/val/test={a.n_train}/{a.n_val}/{a.n_test} epochs={a.epochs} seed={a.seed}')
    allres = {}
    for name in a.models:
        t0 = time.time()
        model = train(name, tr, cid[0], a.epochs, a.bs, a.lr, a.seed, log)
        r = evaluate(model, va, te, cid[1], cid[2], seed=a.seed)
        r.update(cost(model)); r['train_sec'] = time.time() - t0
        allres[name] = r
        log(f'{name}: ACER {r["acer"]:.4f} AUC {r["auc"]:.4f} worstRace {r["worst_race_acer"]:.4f} worstCell {r["worst_cell_acer"]:.4f} '
            f'ECE {r["ece"]:.4f} params {r["params"]} MFLOPs {r["mflops"]:.1f} ({r["train_sec"]:.0f}s)')
        if a.save_ckpt:
            torch.save(model.state_dict(), os.path.join(a.out, f'{name}_{a.protocol}.pt'))
        json.dump(allres, open(os.path.join(a.out, f'results_{a.protocol}.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
