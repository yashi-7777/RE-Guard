"""Build 112x112 uint8 caches with SUBJECT-DISJOINT splits.
CelebA-Spoof mirror: no identity labels (identity-unknown; shards train=t0 val=t2 test=t3).
CASIA-FASD mirror: the mirror's own train/test folders share subjects 1-20 (frame-level re-split), so we pool both and split by subject id:
   train 1-16, val 17-20, test 21-30.
NUAA: official lists share identities too; we split by subject id: train 1-9, val 10-11, test 12-16.
y: 1 = attack, 0 = live."""
import glob, os, sys, numpy as np, cv2, pyarrow.parquet as pq
OUT = '/home/claude/data112'; S = 112; rng = np.random.default_rng(1234)
HAAR = cv2.CascadeClassifier('/home/claude/xd/haar.xml')

def rs(im): return cv2.resize(im, (S, S), interpolation=cv2.INTER_AREA)
def pick(items, n_each):
    out = []
    for lab in (0, 1):
        ii = [i for i in items if i[1] == lab]
        k = rng.permutation(len(ii))[:n_each]; out += [ii[j] for j in k]
    return out
def save(name, xs, ys, ss):
    np.savez_compressed(f'{OUT}/{name}.npz', x=np.stack(xs), y=np.array(ys), s=np.array(ss))
    print(name, len(ys), 'attack frac', np.mean(ys), 'subjects', len(set(ss)), flush=True)

# ---- CelebA mirror
def celeba(shard, n_each, name):
    t = pq.read_table(shard, columns=['cropped_image', 'labels']).to_pandas()
    ok = np.array([v is not None and v.get('bytes') is not None for v in t.cropped_image])
    xs, ys = [], []
    for lab in (0, 1):
        idx = rng.choice(np.where((t.labels.values == lab) & ok)[0], n_each, replace=False)
        for i in idx:
            im = cv2.cvtColor(cv2.imdecode(np.frombuffer(t.cropped_image.iloc[i]['bytes'], np.uint8), 1), cv2.COLOR_BGR2RGB)
            xs.append(rs(im)); ys.append(lab)
    save(name, xs, ys, [-1] * len(ys))

# ---- CASIA
def casia():
    items = {}
    for sp in ('train', 'test'):
        for f in glob.glob(f'/home/claude/xd/casia/{sp}_img/{sp}_img/color/*.jpg'):
            b = os.path.basename(f); items[b] = f
    rows = [(f, 0 if b.endswith('_real.jpg') else 1, int(b.split('_')[0])) for b, f in items.items()]
    for name, lo, hi, n in (('casia_train', 1, 16, 1000), ('casia_val', 17, 20, 300), ('casia_test', 21, 30, 1000)):
        sel = pick([r for r in rows if lo <= r[2] <= hi], n)
        save(name, [cv2.cvtColor(rs(cv2.imread(r[0])), cv2.COLOR_BGR2RGB) for r in sel], [r[1] for r in sel], [r[2] for r in sel])

# ---- NUAA
def face_crop(im):
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    d = HAAR.detectMultiScale(g, 1.1, 5, minSize=(60, 60))
    if len(d) == 0: return None
    x, y, w, h = max(d, key=lambda r: r[2] * r[3]); c = (x + w / 2, y + h / 2); s = max(w, h) * 1.5 / 2
    H, W = g.shape; x0, x1, y0, y1 = int(max(0, c[0] - s)), int(min(W, c[0] + s)), int(max(0, c[1] - s)), int(min(H, c[1] + s))
    return im[y0:y1, x0:x1]
def nuaa():
    rows = []
    for lab, d in ((0, 'ClientRaw'), (1, 'ImposterRaw')):
        for f in glob.glob(f'/home/claude/xd/nuaa/raw/{d}/*/*.jpg'): rows.append((f, lab, int(f.split('/')[-2])))
    fails = 0
    for name, lo, hi, n in (('nuaa_train', 1, 9, 1000), ('nuaa_val', 10, 11, 300), ('nuaa_test', 12, 16, 1000)):
        sel = pick([r for r in rows if lo <= r[2] <= hi], n); xs, ys, ss = [], [], []
        for r in sel:
            c = face_crop(cv2.imread(r[0]))
            if c is None or min(c.shape[:2]) < 40: fails += 1; continue
            xs.append(cv2.cvtColor(rs(c), cv2.COLOR_BGR2RGB)); ys.append(r[1]); ss.append(r[2])
        save(name, xs, ys, ss)
    print('nuaa detection failures dropped:', fails)

if __name__ == '__main__':
    R = '/home/claude/real'
    celeba(f'{R}/t0.parquet', 1000, 'celeba_train'); celeba(f'{R}/t2.parquet', 300, 'celeba_val'); celeba(f'{R}/t3.parquet', 1000, 'celeba_test')
    casia(); nuaa()
