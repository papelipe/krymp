"""BD-rate table: average size difference at equal quality, negative = smaller.
summary.py [DIR]           results in DIR, default: the recorded test in results/sealed_test
summary.py DIR --check     compare every measurement in DIR with the recorded test"""
import sys, os, json, glob
import numpy as np
from scipy.interpolate import PchipInterpolator
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/results/sealed_test'; A = [a for a in sys.argv[1:] if a[:2] != '--']; Z = A[0] if A else R
def curve(pts, key): # monotone interpolation from quality to log size
    q, l = [], []
    for a, b in sorted((r[key], np.log(r['bytes'])) for r in pts):
        while q and l[-1] >= b: q.pop(); l.pop()
        if not q or a > q[-1] + 1e-9: q.append(a); l.append(b)
    return np.array(q), PchipInterpolator(q, l)
def bdrate(ref, test, key, lo=None, hi=None):
    qa, fa = curve(ref, key); qb, fb = curve(test, key); a, b = max(qa[0], qb[0]), min(qa[-1], qb[-1])
    if lo is not None: a, b = max(a, lo), min(b, hi)
    return float(100 * (np.exp((fb.integrate(a, b) - fa.integrate(a, b)) / (b - a)) - 1)) if b > a else float('nan')
def read(d):
    o = {}
    for f in glob.glob(d + '/*.json'): c, i = os.path.basename(f)[:-5].rsplit('_', 1); o.setdefault(c, {})[i] = json.load(open(f))
    return o
if __name__ == '__main__':
    X = read(Z)
    if not X: sys.exit('no results in ' + Z)
    if '--check' in sys.argv:
        Y = read(R)
        for c in sorted(X):
            d = [(abs(a['bytes'] / b['bytes'] - 1) * 100, abs(a['ssim2'] - b['ssim2'])) for i in X[c] if i in Y.get(c, {}) for a, b in zip(X[c][i], Y[c][i])]
            if d: print(f'{c:9} {len(d):4} files, {sum(x[0] == 0 for x in d):4} with the same size, largest difference {max(x[0] for x in d):.2f} % in size and {max(x[1] for x in d):.2f} in score')
        sys.exit()
    for title, g in (('photos', [i for i in X[max(X, key=lambda c: len(X[c]))] if i[0] != 's']), ('screenshots', [f's{i}' for i in range(10)])):
        for ref in ('jpeg', 'jxl', 'avif10', 'avif10s0'):
            rows = []
            for c in sorted(X):
                I = [i for i in g if i in X[c] and i in X.get(ref, {})]
                if c == ref or not I or (ref != 'jpeg' and c[:5] != 'krymp'): continue
                v = [[bdrate(X[ref][i], X[c][i], k, *z) for i in I] for k, *z in (('ssim2', 30, 90), ('butter',), ('psnr',))]
                if np.isfinite(v[0]).any(): rows.append(f'  {c:9} ' + ' '.join(f'{np.nanmean(x):+8.1f}' for x in v) + f'   worst {np.nanmax(v[0]):+.1f}, {len(I)} images')
            if rows: print(f'{title} against {ref}\n  {"":9}    SSIM2   Butter     PSNR'); print('\n'.join(rows))
