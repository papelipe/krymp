"""Collect cached RD points into results/summary.json and print the tables used in REPORT.md."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench import *
from baselines import CODECS
L = lambda c, n: json.load(open(f'{B}/results/cache/{c}_{n}.json')); r2 = lambda v: None if v is None else round(float(v), 2)
SETS = dict(heldout_kodak=KODAK_HELD, extra=EXTRA, tuning_kodak=TUNE); ALL = TUNE + KODAK_HELD + EXTRA; C = ['jpeg'] + [c for c in CODECS if c != 'jpeg'] + ['krymp']
NAMES = dict(jpeg='libjpeg-turbo 4:2:0, optimised Huffman (reference)', jpeg_plain='libjpeg-turbo 4:2:0, default Huffman tables', jpeg444='libjpeg-turbo 4:4:4, optimised Huffman', mozjpeg='mozjpeg 5.0.0 cjpeg defaults (trellis, progressive, 4:2:0)', jpegli='jpegli 4:2:0', jpegli444='jpegli 4:4:4', webp='WebP lossy, method 6, sharp YUV', avif='AVIF libaom speed 6, 4:2:0, 8-bit (Pillow defaults)', avif_best='AVIF libaom speed 2, tune=iq, 4:4:4, 8-bit', jxl='JPEG XL effort 7', jxl_e9='JPEG XL effort 9', krymp='ours (Krymp)')
D = {c: {n: L(c, n) for n in ALL} for c in C}
def stats(v):
    v = [x for x in v if x is not None]
    if not v: return dict(mean=None, median=None, worst=None, best=None, n=0)
    return dict(mean=r2(np.mean(v)), median=r2(np.median(v)), worst=r2(max(v)), best=r2(min(v)), n=len(v))
def sav(c, n, s, key='ssim2'): a, b = size_at(D['jpeg'][n], s, key), size_at(D[c][n], s, key); return None if a is None or b is None else 100 * (b / a - 1)
out = dict(notes='Percentages are file size change vs reference at equal quality. Negative = smaller files. BD-rate over SSIMULACRA2 30..90 (clipped to common range); PSNR and MS-SSIM over the full common range.', codecs=NAMES, sets=SETS, bd_rate={}, matched_quality={}, per_image=[], timing={}, curves={})
for c in C[1:]:
    out['bd_rate'][c] = {s: {k: stats([bdrate(D['jpeg'][n], D[c][n], *a) for n in im]) for k, a in dict(ssimulacra2=('ssim2', 30, 90), ssimulacra2_30_60=('ssim2', 30, 60), ssimulacra2_60_90=('ssim2', 60, 90), psnr=('psnr',), msssim=('msssim',)).items()} for s, im in SETS.items()}
    out['matched_quality'][c] = {s: {f'ssimulacra2_{t}': stats([sav(c, n, t) for n in im]) for t in (50, 70, 80, 90)} for s, im in SETS.items()}
out['ours_vs_other'] = {c: {s: stats([bdrate(D[c][n], D['krymp'][n], 'ssim2', 30, 90) for n in im]) for s, im in SETS.items()} for c in C[:-1]}
out['ours_vs_other_psnr'] = {c: {s: stats([bdrate(D[c][n], D['krymp'][n], 'psnr') for n in im]) for s, im in SETS.items()} for c in C[:-1]}
losses = []
for n in ALL:
    w, h = Image.open(f'{B}/data/png/{n}.png').size; qa, fa = curve(D['jpeg'][n]); qb, fb = curve(D['krymp'][n]); x = np.linspace(max(qa[0], qb[0]), min(qa[-1], qb[-1]), 200); g = 100 * (np.exp(fb(x) - fa(x)) - 1); k = int(np.argmax(g))
    if g[k] >= 0: losses.append(dict(image=n, ssimulacra2=r2(x[k]), size_change_percent=r2(g[k])))
    out['per_image'].append(dict(image=n, set=[s for s in SETS if n in SETS[s]][0], width=w, height=h, bd_rate={c: r2(bdrate(D['jpeg'][n], D[c][n], 'ssim2', 30, 90)) for c in C[1:]}, ours_bd_psnr=r2(bdrate(D['jpeg'][n], D['krymp'][n], 'psnr')), ours_bd_msssim=r2(bdrate(D['jpeg'][n], D['krymp'][n], 'msssim')), ours_size_change_at={t: r2(sav('krymp', n, t)) for t in (50, 70, 80, 90)}, ours_smallest_gain=dict(ssimulacra2=r2(x[k]), size_change_percent=r2(g[k]))))
    out['curves'][n] = {c: [dict(q=p['q'], bytes=p['bytes'], bpp=round(p['bpp'], 4), ssimulacra2=r2(p['ssim2']), psnr=r2(p['psnr']), msssim=round(p['msssim'], 5)) for p in D[c][n]] for c in C}
out['places_we_lose_to_jpeg'] = losses
for f, k in (('ablation', 'ablation'), ('timing', 'timing')):
    if os.path.exists(f'{B}/results/{f}.json'): out[k] = json.load(open(f'{B}/results/{f}.json'))
p = B + '/results/cache/butteraugli.json'
if os.path.exists(p):
    d = json.load(open(p)); out['butteraugli_3norm_bd_rate'] = {c: {s: stats([bdrate(d['jpeg'][n], d[c][n], 'nb3') for n in SETS[s] if n in d[c]]) for s in ('heldout_kodak', 'extra')} for c in d if c != 'jpeg'}
    out['butteraugli_3norm_per_image'] = {n: r2(bdrate(d['jpeg'][n], d['krymp'][n], 'nb3')) for n in d['krymp']}
json.dump(out, open(B + '/results/summary.json', 'w'), indent=1)
for s in SETS:
    print('\n' + s)
    for c in C[1:]: b = out['bd_rate'][c][s]; m = out['matched_quality'][c][s]; print(f"{c:10s}", 'ss2 mean/med/worst', b['ssimulacra2']['mean'], b['ssimulacra2']['median'], b['ssimulacra2']['worst'], '| psnr', b['psnr']['mean'], '| msssim', b['msssim']['mean'], '| @50/70/80/90', *[m[f'ssimulacra2_{t}']['mean'] for t in (50, 70, 80, 90)], '| ours vs it', out['ours_vs_other'].get(c, {}).get(s, {}).get('mean'), out['ours_vs_other_psnr'].get(c, {}).get(s, {}).get('mean'))
print('losses', losses); print('smallest gain', sorted((p['ours_smallest_gain']['size_change_percent'], p['image'], p['ours_smallest_gain']['ssimulacra2']) for p in out['per_image'])[-4:]); print(out.get('butteraugli_3norm_bd_rate')); print(out.get('butteraugli_3norm_per_image'))
