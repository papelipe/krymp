"""Quick BD-rate on the tuning images. tune.py label NAME=VAL ... ; env vars KRYMP_NAME override codec params."""
import sys, os, json, tempfile
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench import *
import imagecodecs
QS = [16, 28, 40, 52, 64, 76]
def jpeg_ref(n):
    c = f'{B}/results/cache/jpegref_{n}.json'
    if os.path.exists(c): return json.load(open(c))
    os.makedirs(os.path.dirname(c), exist_ok=True); a = np.asarray(Image.open(f'{B}/data/png/{n}.png')); r = []
    with tempfile.TemporaryDirectory() as t:
        for q in [5, 8, 12, 18, 25, 35, 45, 55, 65, 75, 82, 88, 92, 95]:
            d = imagecodecs.jpeg8_encode(a, level=q, subsampling='420', optimize=True); open(t + '/a.jpg', 'wb').write(d)
            Image.open(t + '/a.jpg').save(t + '/a.png'); r.append(dict(q=q, bytes=len(d), ssim2=ssim2(f'{B}/data/png/{n}.png', t + '/a.png'), psnr=psnr(load(f'{B}/data/png/{n}.png'), load(t + '/a.png'))))
    json.dump(r, open(c, 'w')); return r
def one(a):
    n, q, env, exe = a
    with tempfile.TemporaryDirectory() as t:
        run([exe, 'enc', f'{B}/data/ppm/{n}.ppm', t + '/a.krymp', '-q', str(q), '-r', t + '/a.ppm'], env)
        return dict(q=q, bytes=os.path.getsize(t + '/a.krymp'), ssim2=ssim2(f'{B}/data/ppm/{n}.ppm', t + '/a.ppm'), psnr=psnr(load(f'{B}/data/ppm/{n}.ppm'), load(t + '/a.ppm')))
def evaluate(kv, exe=B + '/krymp_tune', imgs=TUNE, qs=QS):
    env = dict(os.environ); env.update({'KRYMP_' + k: str(v) for k, v in kv.items()})
    with ThreadPoolExecutor(4) as ex: res = list(ex.map(one, [(n, q, env, exe) for n in imgs for q in qs]))
    out = {n: res[i * len(qs):(i + 1) * len(qs)] for i, n in enumerate(imgs)}; return out
def summary(out):
    r = {n: jpeg_ref(n) for n in out}
    f = lambda k, lo, hi: np.mean([bdrate(r[n], out[n], k, lo, hi) for n in out])
    return dict(bd=f('ssim2', 30, 90), low=f('ssim2', 30, 60), hi=f('ssim2', 60, 90), psnr=f('psnr', None, None))
if __name__ == '__main__':
    kv = dict(a.split('=') for a in sys.argv[2:]); exe = kv.pop('EXE', B + '/krymp_tune'); s = summary(evaluate(kv, exe)); line = f"{sys.argv[1]:28s} ssim2 {s['bd']:.2f}  low {s['low']:.2f}  high {s['hi']:.2f}  psnr {s['psnr']:.2f}"
    print(line, flush=True); open(B + '/results/tune_log.txt', 'a').write(line + '  ' + ' '.join(sys.argv[2:]) + '\n')
