"""Shared benchmark helpers. All sizes are os.path.getsize of real files."""
import os, sys, json, subprocess, time, tempfile, io
import numpy as np
from PIL import Image
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import convolve1d
B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SS2 = B + '/ext/jpegli/build/tools/ssimulacra2'
TUNE = [f'kodim{i:02d}' for i in range(1, 25, 3)]          # 01 04 07 10 13 16 19 22
KODAK_HELD = [f'kodim{i:02d}' for i in range(1, 25) if f'kodim{i:02d}' not in TUNE]
EXTRA = ['flower', 'ria', 'macan', 'bliznaca', 'coffee', 'chelsea', 'uigraphic']

def run(cmd, env=None):
    t = time.perf_counter(); r = subprocess.run(cmd, capture_output=True, text=True, env=env); t = time.perf_counter() - t
    if r.returncode: raise RuntimeError(f'{cmd}: {r.stderr}')
    return r.stdout, t
def ssim2(orig, dist): return float(run([SS2, orig, dist])[0].split()[0])
def load(p): return np.asarray(Image.open(p).convert('RGB')).astype(np.float64)
def psnr(a, b): m = np.mean((a - b) ** 2); return 99.0 if m == 0 else float(10 * np.log10(255 ** 2 / m))
_g = np.exp(-(np.arange(11) - 5) ** 2 / (2 * 1.5 ** 2)); _g /= _g.sum()
def msssim(a, b):
    """MS-SSIM (Wang et al. 2003) on BT.601 luma, 11-tap gaussian, valid region, 5 scales."""
    w = np.array([.299, .587, .114]); x, y = a @ w, b @ w; C1, C2 = 6.5025, 58.5225; W = [.0448, .2856, .3001, .2363, .1333]; r = 1.0
    f = lambda z: convolve1d(convolve1d(z, _g, axis=0), _g, axis=1)[5:-5, 5:-5]
    for i, wt in enumerate(W):
        mx, my = f(x), f(y); vx, vy, c = f(x * x) - mx * mx, f(y * y) - my * my, f(x * y) - mx * my
        cs = (2 * c + C2) / (vx + vy + C2)
        v = np.mean(cs) if i < 4 else np.mean(cs * (2 * mx * my + C1) / (mx * mx + my * my + C1)); r *= max(v, 0) ** wt
        x, y = [(z[:z.shape[0] // 2 * 2, :z.shape[1] // 2 * 2]) for z in (x, y)]; x, y = [(z[::2, ::2] + z[1::2, ::2] + z[::2, 1::2] + z[1::2, 1::2]) / 4 for z in (x, y)]
    return float(r)

def curve(pts, key='ssim2'):
    """monotone (quality -> log bpp) interpolant from RD points"""
    p = sorted((r[key], np.log(r['bytes'])) for r in pts); q, l = [], []
    for a, b in p:  # keep strictly increasing in both
        while q and l[-1] >= b: q.pop(); l.pop()
        if not q or a > q[-1] + 1e-9: q.append(a); l.append(b)
    return np.array(q), PchipInterpolator(q, l)
def bdrate(ref, test, key='ssim2', lo=None, hi=None):
    qa, fa = curve(ref, key); qb, fb = curve(test, key); a, b = max(qa[0], qb[0]), min(qa[-1], qb[-1])
    if lo is not None: a = max(a, lo)
    if hi is not None: b = min(b, hi)
    return 100 * (np.exp((fb.integrate(a, b) - fa.integrate(a, b)) / (b - a)) - 1)
def size_at(pts, s, key='ssim2'):
    q, f = curve(pts, key); return float(np.exp(f(s))) if q[0] <= s <= q[-1] else None
