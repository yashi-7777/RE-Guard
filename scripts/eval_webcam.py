"""Evaluate a trained checkpoint on webcam_data (from capture_webcam.py). Reports ACER per light level / MST group.
Threshold: pass --thr from your validation run (never tune on the webcam test set)."""
import argparse, os, sys
import numpy as np, pandas as pd, cv2, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from reguard.model import REGuard
from reguard import sim, metrics as M

ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True); ap.add_argument('--ckpt', required=True)
ap.add_argument('--thr', type=float, default=0.5); ap.add_argument('--T', type=float, default=1.0)
a = ap.parse_args()
df = pd.read_csv(os.path.join(a.data, 'meta.csv'))
m = REGuard(); m.load_state_dict(torch.load(a.ckpt)); m.eval()
P = []
for fn in df.file:
    im = cv2.cvtColor(cv2.imread(os.path.join(a.data, fn)), cv2.COLOR_BGR2RGB)
    im = cv2.resize(im, (64, 64), interpolation=cv2.INTER_AREA)   # NOTE: use a face crop in real runs
    x = torch.from_numpy(im).permute(2, 0, 1).float()[None] / 255
    with torch.no_grad():
        l, _ = m(x, torch.tensor([np.clip(sim.ita(im) / 90, -1, 1)], dtype=torch.float32))
    P.append(1 / (1 + np.exp(-l.item() / a.T)))
df['p'] = P; df['pred'] = (df.p >= a.thr).astype(int)
print('overall ACER', M.acer(df.pred.values, df.label.values))
for col in ['light', 'mst']:
    for k, g in df.groupby(col):
        if g.label.nunique() == 2:
            print(col, k, 'n=%d' % len(g), 'ACER %.3f' % M.acer(g.pred.values, g.label.values))
