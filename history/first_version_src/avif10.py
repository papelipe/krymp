"""Side check: does 10-bit AVIF (4:4:4, speed 2, default tune) beat 8-bit? 4 held-out images. Scored after rounding back to 8-bit RGB."""
import sys, os, json, tempfile
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench import *
import imagecodecs
def one(a):
    n, q, bits = a; png = f'{B}/data/png/{n}.png'; x = np.asarray(Image.open(png).convert('RGB'))
    s = x if bits == 8 else np.rint(x.astype(float) * 1023 / 255).astype(np.uint16)
    d = imagecodecs.avif_encode(s, level=q, speed=2, pixelformat='yuv444', bitspersample=bits, numthreads=1)
    with tempfile.TemporaryDirectory() as t:
        open(t + '/a.avif', 'wb').write(d); y = imagecodecs.avif_decode(open(t + '/a.avif', 'rb').read()); y = y if bits == 8 else np.rint(y.astype(float) * 255 / 1023).astype(np.uint8)
        Image.fromarray(y[..., :3]).save(t + '/d.png'); return dict(bytes=len(d), ssim2=ssim2(png, t + '/d.png'), psnr=psnr(x.astype(float), y[..., :3].astype(float)))
Q = [25, 35, 45, 55, 65, 75, 83, 90]
with ThreadPoolExecutor(4) as ex: r = {(n, b): list(ex.map(one, [(n, q, b) for q in Q])) for n in ['kodim02', 'kodim08', 'kodim18', 'kodim23'] for b in (8, 10)}
for k in ('ssim2', 'psnr'): print('10-bit vs 8-bit', k, [round(float(bdrate(r[n, 8], r[n, 10], k)), 2) for n in ['kodim02', 'kodim08', 'kodim18', 'kodim23']])
