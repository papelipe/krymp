"""Before/after sets. Selection rule (mechanical for Kodak, held-out images only, by BD-rate vs libjpeg-turbo):
worst Kodak image, the two Kodak images closest to the held-out median, best Kodak image, plus 'coffee' (product-like) and 'uigraphic' (text/graphics)."""
import sys, os, json, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench import *
from baselines import ic_jpeg
from PIL import Image
L = lambda c, n: json.load(open(f'{B}/results/cache/{c}_{n}.json'))
bd = {n: bdrate(L('jpeg', n), L('krymp', n), 'ssim2', 30, 90) for n in KODAK_HELD}; order = sorted(bd, key=bd.get); med = float(np.median(list(bd.values())))
near = sorted(bd, key=lambda n: abs(bd[n] - med)); worst, best = order[-1], order[0]; mids = [n for n in near if n not in (worst, best)][:2]
sel = [(worst, 'held-out Kodak image where we gain least')] + [(n, 'held-out Kodak image closest to the median gain') for n in mids] + [(best, 'held-out Kodak image where we gain most'), ('coffee', 'product-like photo, chosen for its content'), ('uigraphic', 'text and graphics, synthetic, chosen for its content')]
O = B + '/results/before_after'; shutil.rmtree(O, ignore_errors=True); os.makedirs(O)
def enc(kind, n, q, stem):
    png, ppm = f'{B}/data/png/{n}.png', f'{B}/data/ppm/{n}.ppm'
    if kind == 'jpeg': f = stem + '.jpg'; ic_jpeg(png, f, q, True, '420'); Image.open(f).convert('RGB').save(stem + '.png')
    else: f = stem + '.krymp'; run([B + '/krymp', 'enc', ppm, f, '-q', str(q)]); run([B + '/krymp', 'dec', f, stem + '.ppm']); Image.open(stem + '.ppm').save(stem + '.png'); os.remove(stem + '.ppm')
    x, y = load(png), load(stem + '.png'); by = os.path.getsize(f)
    return dict(file=os.path.basename(f), png=os.path.basename(stem) + '.png', quality_param=q, bytes=by, bpp=round(by * 8 / (x.shape[0] * x.shape[1]), 4), ssimulacra2=round(ssim2(png, stem + '.png'), 2), psnr=round(psnr(x, y), 2), msssim=round(msssim(x, y), 4))
def best_q(kind, n, key, target, rng):
    lo, hi = rng; c = {}; inc = kind == 'jpeg'  # both size and quality are monotone in q; bisect then compare neighbours
    def g(q):
        if q not in c: c[q] = enc(kind, n, q, O + '/_tmp')
        return c[q][key]
    while hi - lo > 1:
        m = (lo + hi) // 2
        if (g(m) < target) == inc: lo = m
        else: hi = m
    return min((lo, hi), key=lambda q: abs(g(q) - target))
man = []
for n, why in sel:
    shutil.copy(f'{B}/data/png/{n}.png', f'{O}/{n}_original.png'); w, h = Image.open(f'{B}/data/png/{n}.png').size
    e = dict(image=n, width=w, height=h, why=why, bd_rate_vs_jpeg=round(bdrate(L('jpeg', n), L('krymp', n), 'ssim2', 30, 90), 2), original=dict(png=f'{n}_original.png', bytes_png=os.path.getsize(f'{O}/{n}_original.png'), bytes_raw=w * h * 3))
    # (a) same quality: SSIMULACRA2 about 70. ours is matched to the score the JPEG really got
    qj = best_q('jpeg', n, 'ssimulacra2', 70, (5, 97)); a = enc('jpeg', n, qj, f'{O}/{n}_samequality_jpeg'); qn = best_q('krymp', n, 'ssimulacra2', a['ssimulacra2'], (8, 100)); b = enc('krymp', n, qn, f'{O}/{n}_samequality_ours')
    e['same_quality'] = dict(jpeg=a, ours=b, size_change_percent=round(100 * (b['bytes'] / a['bytes'] - 1), 1))
    # (b) same size: about 0.30 bpp; ours never larger than the JPEG
    qj = best_q('jpeg', n, 'bpp', 0.30, (1, 97)); a = enc('jpeg', n, qj, f'{O}/{n}_samesize_jpeg'); qn = best_q('krymp', n, 'bytes', a['bytes'], (8, 127))
    while enc('krymp', n, qn, O + '/_tmp')['bytes'] > a['bytes']: qn += 1
    b = enc('krymp', n, qn, f'{O}/{n}_samesize_ours'); e['same_size'] = dict(jpeg=a, ours=b, ssimulacra2_gain=round(b['ssimulacra2'] - a['ssimulacra2'], 1), psnr_gain_db=round(b['psnr'] - a['psnr'], 2))
    man.append(e); print(n, why, e['bd_rate_vs_jpeg'], e['same_quality']['size_change_percent'], a['bpp'], b['bpp'], a['ssimulacra2'], b['ssimulacra2'], flush=True)
for f in os.listdir(O):
    if f.startswith('_tmp'): os.remove(O + '/' + f)
json.dump(dict(selection_rule=__doc__, jpeg_encoder='libjpeg-turbo, 4:2:0, optimised Huffman', heldout_kodak_median_bd_rate=round(med, 2), images=man), open(O + '/manifest.json', 'w'), indent=1)
