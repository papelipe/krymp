"""Encode every image with every reference codec over a quality sweep; cache RD points. Real files, decoded back from disk."""
import sys, os, json, tempfile, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench import *
import imagecodecs
from PIL import Image
CJ = B + '/ext/mozjpeg/build/cjpeg'; CL = B + '/ext/jpegli/build/tools/cjpegli'; DL = B + '/ext/jpegli/build/tools/djpegli'
def pil_save(png, out, **k):
    im = Image.open(png).convert('RGB'); im.load(); t = time.perf_counter(); im.save(out, **k); return time.perf_counter() - t
def ic_jpeg(png, out, q, opt, ss):
    a = np.asarray(Image.open(png).convert('RGB')); t = time.perf_counter(); d = imagecodecs.jpeg8_encode(a, level=q, subsampling=ss, optimize=opt); t = time.perf_counter() - t; open(out, 'wb').write(d); return t
def jxl(png, out, dist, e):
    a = np.asarray(Image.open(png).convert('RGB')); t = time.perf_counter(); d = imagecodecs.jpegxl_encode(a, distance=dist, effort=e, numthreads=1); t = time.perf_counter() - t; open(out, 'wb').write(d); return t
JQ = [5, 8, 12, 18, 25, 35, 45, 55, 65, 75, 82, 88, 92, 95]
ppm = lambda p: p.replace('/png/', '/ppm/').replace('.png', '.ppm')
CODECS = {
 'jpeg':        ('jpg', JQ, lambda p, o, q: ic_jpeg(p, o, q, True, '420')),
 'jpeg_plain':  ('jpg', JQ, lambda p, o, q: ic_jpeg(p, o, q, False, '420')),
 'jpeg444':     ('jpg', JQ, lambda p, o, q: ic_jpeg(p, o, q, True, '444')),
 'mozjpeg':     ('jpg', JQ, lambda p, o, q: run([CJ, '-quality', str(q), '-outfile', o, ppm(p)])[1]),
 'jpegli':      ('jpg', [10, 18, 25, 35, 45, 55, 65, 75, 82, 88, 92, 95], lambda p, o, q: run([CL, p, o, '-q', str(q), '--chroma_subsampling=420'])[1]),
 'jpegli444':   ('jpg', [10, 18, 25, 35, 45, 55, 65, 75, 82, 88, 92, 95], lambda p, o, q: run([CL, p, o, '-q', str(q), '--chroma_subsampling=444'])[1]),
 'webp':        ('webp', [1, 5, 15, 30, 45, 60, 75, 85, 92, 97], lambda p, o, q: pil_save(p, o, quality=q, method=6, use_sharp_yuv=True)),
 'avif':        ('avif', [15, 25, 35, 45, 55, 65, 75, 83, 90, 95], lambda p, o, q: pil_save(p, o, quality=q, speed=6, max_threads=1)),
 'avif_best':   ('avif', [15, 25, 35, 45, 55, 65, 75, 83, 90, 95], lambda p, o, q: pil_save(p, o, quality=q, speed=2, max_threads=1, subsampling='4:4:4', advanced={'tune': 'iq'})),
 'jxl':         ('jxl', [15, 10, 7, 5, 3.6, 2.6, 1.8, 1.2, .8, .5], lambda p, o, q: jxl(p, o, q, 7)),
 'jxl_e9':      ('jxl', [15, 10, 7, 5, 3.6, 2.6, 1.8, 1.2, .8, .5], lambda p, o, q: jxl(p, o, q, 9)),
}
def decode(f):
    t = time.perf_counter()
    if f.endswith('.jxl'): a = imagecodecs.jpegxl_decode(open(f, 'rb').read(), numthreads=1)
    else: a = np.asarray(Image.open(f).convert('RGB'))
    return a, time.perf_counter() - t
def one(a):
    c, n, q = a; ext, _, enc = CODECS[c]; png = f'{B}/data/png/{n}.png'
    with tempfile.TemporaryDirectory() as t:
        o = f'{t}/a.{ext}'; te = enc(png, o, q); im, td = decode(o); Image.fromarray(im).save(t + '/d.png', compress_level=1)
        x, y = load(png), im.astype(float); by = os.path.getsize(o)
        return dict(q=q, bytes=by, bpp=by * 8 / (x.shape[0] * x.shape[1]), ssim2=ssim2(png, t + '/d.png'), psnr=psnr(x, y), msssim=msssim(x, y), enc_s=te, dec_s=td)
if __name__ == '__main__':
    os.makedirs(B + '/results/cache', exist_ok=True); names = sys.argv[1].split(',') if len(sys.argv) > 1 else TUNE + KODAK_HELD + EXTRA; sel = sys.argv[2].split(',') if len(sys.argv) > 2 else list(CODECS)
    with ThreadPoolExecutor(int(os.environ.get('J', 4))) as ex:
        for c in sel:
            for n in names:
                fn = f'{B}/results/cache/{c}_{n}.json'
                if not os.path.exists(fn): r = list(ex.map(one, [(c, n, q) for q in CODECS[c][1]])); json.dump(r, open(fn, 'w'))
            print(c, flush=True)
