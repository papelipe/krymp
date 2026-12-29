"""RD sweep for our codec with the release binary: encode, decode with a separate process, check decoder == encoder reconstruction."""
import sys, os, json, tempfile
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench import *
Q = [8, 14, 20, 28, 36, 44, 52, 60, 68, 76, 84, 92]
def one(a):
    n, q = a; src = f'{B}/data/ppm/{n}.ppm'
    with tempfile.TemporaryDirectory() as t:
        te = run([B + '/krymp', 'enc', src, t + '/a.krymp', '-q', str(q), '-r', t + '/r.ppm'])[1]; td = run([B + '/krymp', 'dec', t + '/a.krymp', t + '/d.ppm'])[1]
        assert open(t + '/r.ppm', 'rb').read() == open(t + '/d.ppm', 'rb').read(), (n, q)
        x, y = load(src), load(t + '/d.ppm'); by = os.path.getsize(t + '/a.krymp')
        return dict(q=q, bytes=by, bpp=by * 8 / (x.shape[0] * x.shape[1]), ssim2=ssim2(src, t + '/d.ppm'), psnr=psnr(x, y), msssim=msssim(x, y), enc_s=te, dec_s=td)
if __name__ == '__main__':
    names = TUNE + KODAK_HELD + EXTRA
    with ThreadPoolExecutor(4) as ex:
        for n in names: json.dump(list(ex.map(one, [(n, q) for q in Q])), open(f'{B}/results/cache/krymp_{n}.json', 'w')); print(n, flush=True)
