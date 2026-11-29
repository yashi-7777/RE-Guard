"""Simulation helpers (numpy, uint8 RGB). Low-light and *simulated* presentation attacks.
These are proxies for pipeline testing, not substitutes for real spoof recordings."""
import numpy as np, cv2


def lowlight(rgb, gain=0.15, read_std=0.01, rng=None, photons=400.0):
    rng = rng or np.random.default_rng()
    lin = (rgb.astype(np.float32) / 255) ** 2.2 * gain
    lin = rng.poisson(lin * photons).astype(np.float32) / photons
    lin = lin + rng.normal(0, read_std, lin.shape).astype(np.float32)
    return (np.clip(lin, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8)


def print_attack(rgb, rng):
    h, w = rgb.shape[:2]
    s = rng.uniform(0.4, 0.65)
    x = cv2.resize(cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
    x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.6, 1.2)).astype(np.float32)
    gray = x.mean(2, keepdims=True)
    x = gray + (x - gray) * rng.uniform(0.6, 0.85)                  # reduced gamut
    x = 255 * (x / 255) ** rng.uniform(1.05, 1.25)
    x = x * np.array([1.03, 1.0, 0.94]) + rng.normal(0, 3.5, x.shape)  # warm cast + paper grain
    return np.clip(x, 0, 255).astype(np.uint8)


def replay_attack(rgb, rng):
    h, w = rgb.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    th, fr = rng.uniform(0, np.pi), rng.uniform(0.25, 0.6)
    moire = np.sin(2 * np.pi * fr * (xx * np.cos(th) + yy * np.sin(th)))[..., None]
    x = cv2.GaussianBlur(rgb, (0, 0), rng.uniform(0.4, 0.9)).astype(np.float32)
    x = x * np.array([0.96, 1.0, 1.06]) * rng.uniform(1.0, 1.15) + moire * rng.uniform(6, 14)
    return np.clip(x, 0, 255).astype(np.uint8)


def ita(rgb):
    ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    m = cv2.inRange(ycc, (0, 133, 77), (255, 173, 127)) > 0
    if m.sum() < 30:
        m = np.ones(m.shape, bool)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L, b = lab[..., 0][m] * 100 / 255, lab[..., 2][m] - 128
    return float(np.degrees(np.arctan2(np.median(L) - 50, np.median(b) + 1e-6)))
