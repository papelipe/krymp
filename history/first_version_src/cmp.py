import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench import *
imgs = TUNE
L = lambda c, n: json.load(open(f'{B}/results/cache/{c}_{n}.json'))
for c in 'jpeg_plain jpeg444 mozjpeg jpegli jpegli444 webp avif avif_best jxl jxl_e9'.split():
    print(f'{c:12s}', *['%7.2f' % np.mean([bdrate(L('jpeg', n), L(c, n), k, lo, hi) for n in imgs]) for k, lo, hi in [('ssim2', 30, 90), ('ssim2', 30, 60), ('ssim2', 60, 90), ('psnr', None, None), ('msssim', None, None)]], '  enc s %.2f' % np.mean([r['enc_s'] for n in imgs for r in L(c, n)]))
