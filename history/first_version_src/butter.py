"""Second opinion with Butteraugli (3-norm), a metric NOT used while tuning. Held-out + extra images, same quality grids."""
import sys, os, json, tempfile
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench import *
import baselines as b, run_krymp
BA = B + '/ext/jpegli/build/tools/butteraugli_main'
SEL = dict(jpeg=[12, 18, 25, 35, 45, 55, 65, 75, 82, 88, 92, 95], jpegli=b.CODECS['jpegli'][1], avif=b.CODECS['avif'][1], jxl=b.CODECS['jxl'][1], krymp=run_krymp.Q[1:])
def one(a):
    c, n, q = a; png = f'{B}/data/png/{n}.png'
    with tempfile.TemporaryDirectory() as t:
        if c == 'krymp': o = t + '/a.krymp'; run([B + '/krymp', 'enc', f'{B}/data/ppm/{n}.ppm', o, '-q', str(q)]); run([B + '/krymp', 'dec', o, t + '/d.ppm']); d = t + '/d.ppm'
        else: o = f'{t}/a.{b.CODECS[c][0]}'; b.CODECS[c][2](png, o, q); d = t + '/d.png'; Image.fromarray(b.decode(o)[0]).save(d, compress_level=1)
        mx, p3 = map(float, run([BA, png, d])[0].split()); return dict(q=q, bytes=os.path.getsize(o), max=mx, nb3=-p3)
if __name__ == '__main__':
    names = [n for n in KODAK_HELD + EXTRA if n != 'flower']; out = {}
    with ThreadPoolExecutor(4) as ex:
        for c, qs in SEL.items():
            for n in names: out.setdefault(c, {})[n] = list(ex.map(one, [(c, n, q) for q in qs]))
            print(c, flush=True)
    json.dump(out, open(B + '/results/cache/butteraugli.json', 'w'))
    for c in SEL:
        if c != 'jpeg': v = {n: bdrate(out['jpeg'][n], out[c][n], 'nb3') for n in names}; print(c, 'held-out Kodak mean', round(np.mean([v[n] for n in KODAK_HELD]), 1), {k: round(float(x), 1) for k, x in v.items()})
