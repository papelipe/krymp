import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench import *
L = lambda c, n: json.load(open(f'{B}/results/cache/{c}_{n}.json'))
for n in TUNE + KODAK_HELD + EXTRA:
    if os.path.exists(f'{B}/results/cache/jpeg_{n}.json'): print(n, *['%7.1f' % bdrate(L('jpeg', n), L('krymp', n), k, lo, hi) for k, lo, hi in [('ssim2', 30, 90), ('ssim2', 30, 60), ('ssim2', 60, 90), ('psnr', None, None), ('msssim', None, None)]], [round(r['bpp'], 2) for r in L('krymp', n)][::3])
