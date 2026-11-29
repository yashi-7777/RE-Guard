import torch, torch.nn.functional as F


class GroupWeights:
    """Exponentiated-gradient weights over groups (GroupDRO-style worst-cell emphasis)."""
    def __init__(self, n, eta=0.5, device='cpu'):
        self.q = torch.ones(n, device=device) / n
        self.eta = eta

    def __call__(self, loss_vec, gid):
        n = self.q.numel()
        sums = torch.zeros(n, device=loss_vec.device).index_add_(0, gid, loss_vec.detach())
        cnt = torch.zeros(n, device=loss_vec.device).index_add_(0, gid, torch.ones_like(loss_vec))
        gl = sums / cnt.clamp(min=1)
        present = cnt > 0
        self.q = torch.where(present, self.q * torch.exp(self.eta * gl), self.q)
        self.q = self.q / self.q.sum()
        w = (self.q[gid] / cnt[gid].clamp(min=1))
        return (w * loss_vec).sum() / self.q[present].sum()


def illum_consistency(A_b, A_d, L_b, L_d):
    """Appearance of a clean/dim pair should agree; illumination maps should be smooth."""
    cons = ((A_d - A_b).abs().sum(1) / (A_b.abs().sum(1) + 1e-3)).mean()
    def tv(L): return (L[:, :, 1:] - L[:, :, :-1]).abs().mean() + (L[:, :, :, 1:] - L[:, :, :, :-1]).abs().mean()
    return cons + 0.1 * (tv(L_b) + tv(L_d))


def total_loss(logit, rel, y, gid=None, gw=None, cons=None, use_rel=True, w_cons=0.5, w_rel=0.3):
    per = F.binary_cross_entropy_with_logits(logit, y, reduction='none')
    l_pad = gw(per, gid) if (gw is not None and gid is not None) else per.mean()
    out = l_pad
    if cons is not None:
        out = out + w_cons * cons
    if use_rel:
        correct = ((logit.detach() > 0).float() == y).float()
        out = out + w_rel * F.binary_cross_entropy_with_logits(rel, correct)
    return out
