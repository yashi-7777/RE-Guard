import time
import torch
from model import LumiSpec, HomomorphicDCT

torch.manual_seed(0)
m = LumiSpec().eval()
n = sum(p.numel() for p in m.parameters())
x = torch.rand(4, 3, 112, 112) * 0.8 + 0.2
z, M, g, s = m(x)
print('shapes', tuple(z.shape), tuple(M.shape), tuple(g.shape), tuple(s.shape))
print('params', n)

# FLOPs via hooks (conv + linear MACs x2)
macs = 0
def hook(mod, inp, out):
    global macs
    if isinstance(mod, torch.nn.Conv2d):
        macs += out.numel() // out.shape[0] * (mod.in_channels // mod.groups) * mod.kernel_size[0] * mod.kernel_size[1]
    elif isinstance(mod, torch.nn.Linear):
        macs += mod.in_features * mod.out_features
hs = [mm.register_forward_hook(hook) for mm in m.modules() if isinstance(mm, (torch.nn.Conv2d, torch.nn.Linear))]
with torch.no_grad():
    m(x[:1])
print('MFLOPs (2 x MACs, convs+linear)', round(2 * macs / 1e6, 1))
for h in hs: h.remove()

# Test 1: gain invariance of the 63 AC channels
f = HomomorphicDCT().eval()
with torch.no_grad():
    for lo in (0.2, 0.05):
        xb = torch.rand(8, 3, 112, 112) * (1 - lo) + lo
        a0 = f.ac(xb)
        for a in (0.5, 0.25):
            a1 = f.ac(xb * a)
            rel = ((a1 - a0).abs().max() / a0.abs().std()).item()
            print(f'gain {a} min-pixel {lo}: max|dAC|/std = {rel:.4f}')
    # exact check with eps -> tiny
    f2 = HomomorphicDCT(eps=1e-8).eval()
    xb = torch.rand(8, 3, 112, 112) * 0.8 + 0.2
    print('eps=1e-8 gain 0.5: max|dAC| =', (f2.ac(xb * 0.5) - f2.ac(xb)).abs().max().item())
    # gamma: not invariant
    print('gamma 0.6: max|dAC|/std =', ((f.ac(xb ** 0.6) - f.ac(xb)).abs().max() / f.ac(xb).std()).item())

# Test 2: one-batch overfit
m.train()
opt = torch.optim.Adam(m.parameters(), 3e-3)
xb = torch.rand(16, 3, 112, 112)
yb = (torch.arange(16) % 2).float()
t = time.time()
for i in range(60):
    z, M, g, s = m(xb)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(z, yb)
    opt.zero_grad(); loss.backward(); opt.step()
print('overfit loss', round(loss.item(), 4), 'in', round(time.time() - t, 1), 's')
