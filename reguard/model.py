"""RE-Guard: a small custom CNN for face presentation attack detection (PAD).

Blocks: IRSB (illumination-reflectance separation), MSTDB (multi-scale spoof texture
difference), CGFIB (condition-guided feature interaction), FARH (reliability head).
No ResNet / MobileNet / Xception / ConvNeXt / ViT components are used.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_bn(i, o, k=3, s=1, d=1, g=1):
    return nn.Sequential(
        nn.Conv2d(i, o, k, s, padding=d * (k // 2), dilation=d, groups=g, bias=False),
        nn.BatchNorm2d(o), nn.ReLU(inplace=True))


def exposure_stats(x):
    """x in [0,1], (B,3,H,W) -> (B,4): mean gray, clip-high, clip-low, sharpness."""
    g = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2])
    mean = g.mean((1, 2))
    hi = (g > 0.98).float().mean((1, 2))
    lo = (g < 0.02).float().mean((1, 2))
    gx = (g[:, :, 1:] - g[:, :, :-1]).abs().mean((1, 2))
    gy = (g[:, 1:, :] - g[:, :-1, :]).abs().mean((1, 2))
    return torch.stack([mean, hi, lo, 10 * (gx + gy) / 2], 1)


class IRSB(nn.Module):
    """Splits features into appearance A, illumination-related L and residual R.
    L is a smooth, positive map; A = F / (L + eps) is a Retinex-style reflectance-like
    term; R is what is left after recombining, so spoof-specific traces are not thrown away."""
    def __init__(self, c, k=9):
        super().__init__()
        self.k = k
        self.illum = nn.Conv2d(c, 1, 1)
        self.app = conv_bn(c, c, 3)
        self.l_feat = conv_bn(2, c // 2, 3)
        self.res = conv_bn(c, c // 2, 1)
        self.out_ch = c + c // 2   # appearance + residual go forward; L-feat is returned separately

    def forward(self, f):
        pooled = F.avg_pool2d(f, self.k, 1, self.k // 2)
        L = torch.sigmoid(self.illum(pooled))                    # (B,1,H,W) smooth illumination
        A = self.app(f / (L + 0.1))                              # appearance
        lf = self.l_feat(torch.cat([L, L - L.mean((2, 3), keepdim=True)], 1))
        R = self.res(f - A * L)                                  # residual
        return torch.cat([A, R], 1), lf, L, A


class MSTDB(nn.Module):
    """Fine / medium / large depthwise branches (dilation 1,2,4) + learned cross-scale differences."""
    def __init__(self, i, o, stride=1):
        super().__init__()
        self.pw = conv_bn(i, o, 1)
        self.fine = conv_bn(o, o, 3, stride, 1, o)
        self.med = conv_bn(o, o, 3, stride, 2, o)
        self.large = conv_bn(o, o, 3, stride, 4, o)
        self.fuse = conv_bn(5 * o, o, 1)
        self.short = nn.Sequential(nn.Conv2d(i, o, 1, stride, bias=False), nn.BatchNorm2d(o))

    def forward(self, x):
        p = self.pw(x)
        f1, f2, f3 = self.fine(p), self.med(p), self.large(p)
        y = self.fuse(torch.cat([f1, f2, f3, f1 - f2, f2 - f3], 1))
        return F.relu(y + self.short(x))


class CGFIB(nn.Module):
    """FiLM + channel gate driven by a condition vector (reflectance, exposure, quality)."""
    def __init__(self, c, cdim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(cdim, 32), nn.ReLU(inplace=True), nn.Linear(32, 3 * c))
        self.c = c

    def forward(self, x, cond):
        g, b, gate = self.net(cond).chunk(3, 1)
        g, b, gate = [t[:, :, None, None] for t in (g, b, gate)]
        return x * (1 + torch.tanh(g)) * torch.sigmoid(gate + 2.0) + b


class FARH(nn.Module):
    """Outputs a PAD logit and a reliability logit (probability the PAD call is right)."""
    def __init__(self, c, cdim, use_rel=True):
        super().__init__()
        self.use_rel = use_rel
        self.body = nn.Sequential(nn.Linear(c + cdim, 64), nn.ReLU(inplace=True), nn.Dropout(0.1))
        self.pad = nn.Linear(64, 1)
        self.rel = nn.Linear(64, 1)

    def forward(self, h, cond):
        z = self.body(torch.cat([h, cond], 1))
        return self.pad(z).squeeze(1), self.rel(z).squeeze(1)


class REGuard(nn.Module):
    def __init__(self, use_irsb=True, use_mstdb=True, use_cgfib=True, use_farh=True, width=(32, 48, 64, 96, 128)):
        super().__init__()
        w0, w1, w2, w3, w4 = width
        self.flags = dict(irsb=use_irsb, mstdb=use_mstdb, cgfib=use_cgfib, farh=use_farh)
        self.cdim = 5 + w0 // 2   # refl + 4 exposure stats + pooled illumination feature
        self.stem = nn.Sequential(conv_bn(3, 16, 3, 2), conv_bn(16, w0, 3, 1))
        if use_irsb:
            self.irsb = IRSB(w0)
            self.mix = conv_bn(w0 + w0 // 2, w1, 1)
        else:
            self.plain0 = conv_bn(w0, w1, 3)
        make = (lambda i, o, s: MSTDB(i, o, s)) if use_mstdb else (lambda i, o, s: conv_bn(i, o, 3, s))
        self.s2, self.s3, self.s4 = make(w1, w2, 2), make(w2, w3, 2), make(w3, w4, 2)
        if use_cgfib:
            self.g2, self.g3, self.g4 = CGFIB(w2, self.cdim), CGFIB(w3, self.cdim), CGFIB(w4, self.cdim)
        self.head = FARH(w4, self.cdim, use_farh)

    def forward(self, x, refl=None, aux=False):
        B = x.shape[0]
        refl = torch.zeros(B, device=x.device) if refl is None else refl
        stats = exposure_stats(x)
        f = self.stem(x)
        A_gap = L = None
        if self.flags['irsb']:
            fa, lf, L, A = self.irsb(f)
            A_gap = A.mean((2, 3))
            lpool = lf.mean((2, 3))
            f = self.mix(fa)
        else:
            lpool = torch.zeros(B, f.shape[1] // 2, device=x.device)
            f = self.plain0(f)
        cond = torch.cat([refl[:, None], stats, lpool], 1)
        for blk, g in ((self.s2, 'g2'), (self.s3, 'g3'), (self.s4, 'g4')):
            f = blk(f)
            if self.flags['cgfib']:
                f = getattr(self, g)(f, cond)
        h = f.mean((2, 3))
        logit, rel = self.head(h, cond)
        return (logit, rel, dict(A_gap=A_gap, L=L)) if aux else (logit, rel)
