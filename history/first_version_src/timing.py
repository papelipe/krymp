"""Uncontended single-thread timings: 3 Kodak images + the 3.4 MP image, one mid quality per codec, best of 3 (1 for slow ones)."""
import sys, os, json, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baselines as b, run_krymp
from bench import *
MID = dict(jpeg=65, jpeg_plain=65, mozjpeg=65, jpegli=65, webp=60, avif=65, avif_best=65, jxl=2.6, jxl_e9=2.6, krymp=44); r = {}
for c, q in MID.items():
    for n in ['kodim02', 'kodim08', 'kodim23', 'flower']:
        k = 1 if c in ('avif_best', 'krymp', 'jxl_e9') else 3; f = run_krymp.one if c == 'krymp' else None
        x = [f((n, q)) if f else b.one((c, n, q)) for _ in range(k)]; mp = load(f'{B}/data/png/{n}.png').shape; mp = mp[0] * mp[1] / 1e6
        r.setdefault(c, []).append(dict(image=n, megapixels=round(mp, 2), enc_s=min(a['enc_s'] for a in x), dec_s=min(a['dec_s'] for a in x)))
    print(c, [(round(a['enc_s'], 3), round(a['dec_s'], 3)) for a in r[c]], flush=True)
json.dump(r, open(B + '/results/timing.json', 'w'), indent=1)
