"""Established-PAD-style baseline, reimplemented here (NOT the authors' code, no depth supervision, reduced width).
CDCNLite follows the CDCN layout (Yu et al., CVPR 2020): CDC stem, three CDC blocks at successive strides whose outputs are
resized and concatenated, then CDC head. Half width; binary logit through GAP+FC instead of a depth map."""
import torch, torch.nn as nn, torch.nn.functional as F
from .model import CDConv


class CDCNLite(nn.Module):
    def __init__(self, w=24):
        super().__init__()
        blk = lambda i, o: nn.Sequential(CDConv(i, o), CDConv(o, o), CDConv(o, o))
        self.stem = CDConv(3, w, stride=2)                 # 56
        self.b1 = blk(w, w * 2); self.b2 = blk(w * 2, w * 2); self.b3 = blk(w * 2, w * 2)
        self.head = nn.Sequential(CDConv(w * 6, w * 2), CDConv(w * 2, w))
        self.fc = nn.Linear(w, 1)

    def forward(self, x):
        x = self.stem(x)
        f1 = self.b1(x); f2 = self.b2(F.max_pool2d(f1, 2)); f3 = self.b3(F.max_pool2d(f2, 2))   # 56, 28, 14
        s = f3.shape[-2:]
        f = torch.cat([F.adaptive_avg_pool2d(f1, s), F.adaptive_avg_pool2d(f2, s), f3], 1)
        return self.fc(self.head(f).mean((2, 3)))
