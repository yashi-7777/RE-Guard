"""LumiSpec-PAD scratch implementation (not pushed). Input: B x 3 x 112 x 112 in [0, 1]."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CDConv(nn.Module):
    """3x3 central-difference conv: y = conv(x) - theta * x_c * sum(w)."""
    def __init__(self, i, o, stride=1, theta=0.7):
        super().__init__()
        self.conv = nn.Conv2d(i, o, 3, stride, 1, bias=False)
        self.theta = theta
        self.bn = nn.BatchNorm2d(o)

    def forward(self, x):
        y = self.conv(x)
        w = self.conv.weight.sum((2, 3), keepdim=True)
        y = y - self.theta * F.conv2d(x, w, stride=self.conv.stride)
        return F.relu(self.bn(y))


class IRB(nn.Module):
    def __init__(self, i, o, stride=1, expand=3):
        super().__init__()
        m = i * expand
        self.f = nn.Sequential(
            nn.Conv2d(i, m, 1, bias=False), nn.BatchNorm2d(m), nn.ReLU(inplace=True),
            nn.Conv2d(m, m, 3, stride, 1, groups=m, bias=False), nn.BatchNorm2d(m), nn.ReLU(inplace=True),
            nn.Conv2d(m, o, 1, bias=False), nn.BatchNorm2d(o))
        self.res = stride == 1 and i == o

    def forward(self, x):
        y = self.f(x)
        return x + y if self.res else y


def dct_basis(n=8):
    k = torch.arange(n).float()
    b = torch.zeros(n * n, 1, n, n)
    for u in range(n):
        for v in range(n):
            a = math.sqrt((1 if u == 0 else 2) / n) * math.sqrt((1 if v == 0 else 2) / n)
            cu = torch.cos((2 * k + 1) * u * math.pi / (2 * n))
            cv = torch.cos((2 * k + 1) * v * math.pi / (2 * n))
            b[u * n + v, 0] = a * torch.outer(cu, cv)
    return b


class HomomorphicDCT(nn.Module):
    """log-luminance -> 8x8 block DCT -> drop DC -> learned per-coefficient gain -> small conv."""
    def __init__(self, out=64, eps=1e-3):
        super().__init__()
        self.eps = eps
        self.register_buffer('basis', dct_basis(8))
        self.gain = nn.Parameter(torch.ones(1, 63, 1, 1))
        self.bn0 = nn.BatchNorm2d(63)
        self.head = nn.Sequential(
            nn.Conv2d(63, 32, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, 1, 1, groups=32, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, out, 1, bias=False), nn.BatchNorm2d(out), nn.ReLU(inplace=True))

    @staticmethod
    def luminance(x):
        return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]

    def ac(self, x):
        y = torch.log(self.luminance(x) + self.eps)
        c = F.conv2d(y, self.basis, stride=8)  # B x 64 x 14 x 14
        return c[:, 1:]

    def forward(self, x):
        return self.head(self.bn0(self.ac(x) * self.gain))


class Probe(nn.Module):
    """Condition vector from the observed image only (no clean image, no ITA)."""
    def __init__(self, out=64):
        super().__init__()
        self.psi = nn.Sequential(nn.Conv2d(1, 8, 3, 2, 1), nn.ReLU(inplace=True))
        self.mlp = nn.Sequential(nn.Linear(4 + 8, 32), nn.ReLU(inplace=True), nn.Linear(32, out))

    def stats(self, x):
        y = HomomorphicDCT.luminance(x)
        gx = (y[..., :, 1:] - y[..., :, :-1]).abs().mean((1, 2, 3))
        gy = (y[..., 1:, :] - y[..., :-1, :]).abs().mean((1, 2, 3))
        return torch.stack([y.mean((1, 2, 3)), (y > 0.98).float().mean((1, 2, 3)),
                            (y < 0.02).float().mean((1, 2, 3)), 10 * (gx + gy) / 2], 1)

    def forward(self, x):
        y = HomomorphicDCT.luminance(x)
        L = F.avg_pool2d(y, 15, 1, 7, count_include_pad=False)
        s = self.stats(x)
        h = self.psi(L).mean((2, 3))
        return torch.sigmoid(self.mlp(torch.cat([s, h], 1))), s


class LumiSpec(nn.Module):
    def __init__(self, use_freq=True, use_gate=True):
        super().__init__()
        self.use_freq, self.use_gate = use_freq, use_gate
        self.spatial = nn.Sequential(
            CDConv(3, 16, 2), CDConv(16, 24, 2),
            IRB(24, 32, 2), IRB(32, 48), IRB(48, 48), IRB(48, 64))
        self.freq = HomomorphicDCT(64)
        self.probe = Probe(64)
        self.fuse = nn.Sequential(nn.Conv2d(128, 96, 1, bias=False), nn.BatchNorm2d(96), nn.ReLU(inplace=True))
        self.fc = nn.Linear(96, 1)
        self.mask = nn.Conv2d(96, 1, 1)

    def forward(self, x):
        fs = self.spatial(x)
        ff = self.freq(x) if self.use_freq else torch.zeros_like(fs)
        g, s = self.probe(x)
        if not self.use_gate:
            g = torch.full_like(g, 0.5)
        g4 = g[:, :, None, None]
        f = self.fuse(torch.cat([g4 * fs, (1 - g4) * ff], 1))
        return self.fc(f.mean((2, 3))).squeeze(1), self.mask(f), g, s


class PretrainedSpatial(nn.Module):
    """ImageNet-pretrained MobileNetV3-Small trunk (stride 16, 48 ch) -> 1x1 to 64 ch."""
    def __init__(self, pretrained=True):
        super().__init__()
        import timm
        self.trunk = timm.create_model('mobilenetv3_small_100.lamb_in1k', pretrained=pretrained,
                                       features_only=True, out_indices=(3,))
        self.proj = nn.Sequential(nn.Conv2d(48, 64, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        return self.proj(self.trunk((x - self.mean) / self.std)[0])


class LumiSpecPT(LumiSpec):
    """LumiSpec with a pretrained spatial trunk; frequency map is pooled to the trunk's resolution."""
    def __init__(self, pretrained=True, **kw):
        super().__init__(**kw)
        self.spatial = PretrainedSpatial(pretrained)

    def forward(self, x):
        fs = self.spatial(x)
        ff = F.adaptive_avg_pool2d(self.freq(x), fs.shape[-2:]) if self.use_freq else torch.zeros_like(fs)
        g, s = self.probe(x)
        if not self.use_gate:
            g = torch.full_like(g, 0.5)
        g4 = g[:, :, None, None]
        f = self.fuse(torch.cat([g4 * fs, (1 - g4) * ff], 1))
        return self.fc(f.mean((2, 3))).squeeze(1), self.mask(f), g, s


class PretrainedStem(nn.Module):
    """ImageNet-pretrained MobileNetV3-Small up to stride 8 (24 ch), then two new inverted-residual blocks."""
    def __init__(self):
        super().__init__()
        import timm
        self.f = timm.create_model('mobilenetv3_small_100.lamb_in1k', pretrained=True, features_only=True, out_indices=(2,))
        self.register_buffer('mu', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('sd', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.tail = nn.Sequential(IRB(24, 48), IRB(48, 64))

    def forward(self, x):
        return self.tail(self.f((x - self.mu) / self.sd)[0])


class LumiSpecPre(LumiSpec):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.spatial = PretrainedStem()


class R18Stem(nn.Module):
    """ImageNet-pretrained ResNet-18 up to layer2 (stride 8, 128 ch), then one new inverted-residual block to 64 ch."""
    def __init__(self):
        super().__init__()
        import timm
        self.f = timm.create_model('resnet18.a1_in1k', pretrained=True, features_only=True, out_indices=(2,))
        self.register_buffer('mu', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('sd', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.tail = IRB(128, 64)

    def forward(self, x):
        return self.tail(self.f((x - self.mu) / self.sd)[0])


class LumiSpecR18(LumiSpec):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.spatial = R18Stem()
