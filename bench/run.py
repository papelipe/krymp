"""Encode, decode and score images. One JSON file per codec and image, so a stopped run can be continued.
run.py [codec ...] [--images DIR] [--only p00,p01] [--jobs N] [--out DIR]
Codecs: jpeg jpegli webp jxl avif8 avif10 krymp3 (default effort) krymp4, or "all" for these. Extra: krymp0..krymp4 avif10s0 avif8scr avif8ssim jxle9"""
import sys, os, io, json, argparse, tempfile, subprocess, hashlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np, imagecodecs as ic
from PIL import Image
D = os.path.dirname(os.path.abspath(__file__)); W = D + '/work/'; T = W + 'jpegli/build/tools/'
def cpu(cmd):
    with tempfile.TemporaryFile() as eo:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=eo, text=True); o = p.stdout.read(); p.stdout.close(); _, st, ru = os.wait4(p.pid, 0); p.returncode = st
        if st: eo.seek(0); raise RuntimeError(f"{' '.join(map(str, cmd))}: {eo.read()[-400:]!r}")
    return o, ru.ru_utime + ru.ru_stime
def pil(**k):
    def f(a, q): b = io.BytesIO(); Image.fromarray(a).save(b, quality=q, **k); return b.getvalue()
    return f
def avif10(speed): return lambda a, q: ic.avif_encode(np.rint(a.astype(float) * 1023 / 255).astype(np.uint16), level=q, speed=speed, pixelformat='yuv444', bitspersample=10, numthreads=1)
def avif8(speed, **adv): return pil(format='AVIF', speed=speed, max_threads=1, subsampling='4:4:4', advanced=adv)
def jpegli(a, q):
    with tempfile.TemporaryDirectory() as t:
        Image.fromarray(a).save(t + '/i.png', compress_level=1); cpu([T + 'cjpegli', t + '/i.png', t + '/o.jpg', '-q', str(q), '--chroma_subsampling=420']); return open(t + '/o.jpg', 'rb').read()
def jxl(effort): return lambda a, q: ic.jpegxl_encode(a, distance=q, effort=effort, numthreads=1)
P = lambda d: np.asarray(Image.open(io.BytesIO(d)).convert('RGB')); X = lambda d: ic.jpegxl_decode(d, numthreads=1)
A = lambda d: np.rint(ic.avif_decode(d)[..., :3].astype(float) * 255 / 1023).astype(np.uint8)
QA, QX, QK = [15, 30, 45, 60, 75, 86, 94], [15, 8, 5, 3, 1.8, 1, .5], [10, 20, 32, 44, 56, 68, 80]
REF = {'jpeg': ([5, 8, 12, 18, 25, 35, 50, 65, 80, 90, 95], lambda a, q: ic.jpeg8_encode(a, level=q, subsampling='420', optimize=True), P), 'jpegli': ([10, 25, 45, 65, 80, 90, 95], jpegli, P),
       'webp': ([1, 8, 25, 50, 75, 90, 97], pil(format='WEBP', method=6, use_sharp_yuv=True), P), 'jxl': (QX, jxl(7), X), 'jxle9': (QX, jxl(9), X),
       'avif8': (QA, avif8(2, tune='iq'), P), 'avif10': (QA, avif10(2), A), 'avif10s0': (QA, avif10(0), A),
       'avif8scr': (QA, avif8(0, **{'tune': 'iq', 'tune-content': 'screen'}), P), 'avif8ssim': (QA, avif8(0, **{'tune': 'ssim', 'tune-content': 'screen'}), P)}
def psnr(a, b): m = np.mean((a.astype(float) - b.astype(float)) ** 2); return 99. if m == 0 else float(10 * np.log10(255 ** 2 / m))
def one(j):
    c, img, q = j; a = np.asarray(Image.open(img).convert('RGB')); e = {}
    with tempfile.TemporaryDirectory() as t:
        if c in REF: d = REF[c][1](a, q); n = len(d); y = REF[c][2](d); Image.fromarray(y).save(t + '/d.ppm')
        else:
            K = W + 'krymp'; _, te = cpu([K, 'enc', img, t + '/a', '-q', str(q), '-e', c[5:], '-r', t + '/e.ppm']); _, td = cpu([K, 'dec', t + '/a', t + '/d.ppm'])
            if open(t + '/e.ppm', 'rb').read() != open(t + '/d.ppm', 'rb').read(): raise RuntimeError('decoder and encoder disagree: ' + img)
            n = os.path.getsize(t + '/a'); y = np.asarray(Image.open(t + '/d.ppm')); e = dict(enc=te, dec=td)
        return dict(q=q, bytes=n, ssim2=float(cpu([T + 'ssimulacra2', img, t + '/d.ppm'])[0].split()[0]), butter=-float(cpu([T + 'butteraugli_main', img, t + '/d.ppm'])[0].split()[-1]), psnr=psnr(a, y), **e)
if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument('codecs', nargs='*', default=['all']); p.add_argument('--images', default=W + 'sealed'); p.add_argument('--only', default='')
    p.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 1)); p.add_argument('--out', default=W + 'results'); o = p.parse_args()
    C = ['jpeg', 'jpegli', 'webp', 'jxl', 'avif8', 'avif10', 'krymp3', 'krymp4'] if o.codecs == ['all'] else o.codecs
    for c in C:
        if c not in REF and not (c[:5] == 'krymp' and c[5:] in '01234' and len(c) == 6): p.error('unknown codec ' + c)
    if not os.path.isdir(o.images): p.error(o.images + ' is missing. Run fetch.py first, or point --images at a folder with PNG or PPM files.')
    os.makedirs(o.out, exist_ok=True); tmp = tempfile.TemporaryDirectory(); I = []
    for f in sorted(os.listdir(o.images)):
        n, x = os.path.splitext(f)
        if x.lower() not in ('.ppm', '.png') or o.only and n not in o.only.split(','): continue
        if '_' in n: p.error(f'{f}: image names cannot contain _')
        g = os.path.join(o.images, f)
        if x.lower() == '.png': im = Image.open(g).convert('RGB'); g = f'{tmp.name}/{n}.ppm'; Image.frombytes('RGB', im.size, im.tobytes()).save(g)
        I.append((n, g))
    if not I: p.error('no images found')
    with ThreadPoolExecutor(o.jobs) as ex:
        F = [(c, n, [ex.submit(one, (c, g, q)) for q in (REF[c][0] if c in REF else QK)]) for c in C for n, g in I if not os.path.exists(f'{o.out}/{c}_{n}.json')]
        for i, (c, n, r) in enumerate(F, 1):
            r = [z.result() for z in r]; json.dump(r, open(f'{o.out}/{c}_{n}.json.part', 'w')); os.replace(f'{o.out}/{c}_{n}.json.part', f'{o.out}/{c}_{n}.json'); print(f'{i}/{len(F)} {c} {n}', flush=True)
