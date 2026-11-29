"""Collect real laptop-webcam samples for the real low-light validation.
Run on your own machine:  python scripts/capture_webcam.py --out webcam_data --subject s01 --mst 7 --light dim --kind live
  --kind: live | print | replay     --light: normal | dim | dark (state how you made the room dim)
  --mst: self-reported Monk Skin Tone 1-10 (optional but strongly recommended)
Press SPACE to save a frame (or hold 'a' for burst of 10), q to quit. Only record people who consented."""
import argparse, csv, os, time
import cv2

ap = argparse.ArgumentParser()
ap.add_argument('--out', default='webcam_data'); ap.add_argument('--subject', required=True)
ap.add_argument('--mst', type=int, default=0); ap.add_argument('--light', required=True, choices=['normal', 'dim', 'dark'])
ap.add_argument('--kind', required=True, choices=['live', 'print', 'replay'])
ap.add_argument('--lux', type=float, default=-1, help='optional lux-meter reading')
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
meta = os.path.join(a.out, 'meta.csv')
new = not os.path.exists(meta)
f = open(meta, 'a', newline=''); w = csv.writer(f)
if new: w.writerow(['file', 'subject', 'mst', 'light', 'kind', 'lux', 'label'])
cap = cv2.VideoCapture(0)
n = 0
while True:
    ok, fr = cap.read()
    if not ok: break
    cv2.imshow('capture (SPACE=save, a=burst, q=quit)', fr)
    k = cv2.waitKey(1) & 0xFF
    save = 1 if k == 32 else (10 if k == ord('a') else 0)
    for _ in range(save):
        ok, fr = cap.read()
        name = f'{a.subject}_{a.kind}_{a.light}_{int(time.time() * 1000)}.png'
        cv2.imwrite(os.path.join(a.out, name), fr)
        w.writerow([name, a.subject, a.mst, a.light, a.kind, a.lux, 0 if a.kind == 'live' else 1]); n += 1
        time.sleep(0.05)
    if k == ord('q'): break
f.close(); cap.release(); cv2.destroyAllWindows(); print('saved', n)
