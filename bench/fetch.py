"""Download the test photos, scale them exactly as in the test and check them.
fetch.py          the 23 sealed photos, to work/sealed
fetch.py --dev    the 14 development photos, to work/dev (only for tuning and training)"""
import sys, os, json, hashlib, subprocess, urllib.request
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
D = os.path.dirname(os.path.abspath(__file__)); W = D + '/work/'; J = json.load(open(D + '/images.json')); st = 'dev' if '--dev' in sys.argv else 'sealed'
os.makedirs(W + 'download', exist_ok=True); os.makedirs(W + st, exist_ok=True)
sha = lambda f: hashlib.sha256(open(f, 'rb').read()).hexdigest()
def plain(im, f): im = im.convert('RGB'); Image.frombytes('RGB', im.size, im.tobytes()).save(f)
def get(e):
    f, o = W + 'download/' + e['file'], f"{W}{st}/{e['name']}.ppm"
    if os.path.exists(o) and sha(o) == e['sha256']: return 0
    if not os.path.exists(f): urllib.request.urlretrieve(J['source'] + e['file'], f + '.part'); os.replace(f + '.part', f)
    im = Image.open(f).convert('RGB'); s = e['long_side'] / max(im.size)
    plain(im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS), o)
    if sha(o) != e['sha256']: print('WARNING:', e['name'], 'differs from the test image. Another JPEG decoder or Pillow version can cause small differences.'); return 1
    return 0
with ThreadPoolExecutor(4) as ex: bad = sum(ex.map(get, J[st]))
if st == 'dev':
    k = J['kodak']; r = W + 'kodak'
    if not os.path.isdir(r): subprocess.run(['git', 'clone', '-q', '--depth', '1', k['repo'], r], check=True)
    for f in k['files']: plain(Image.open(f'{r}/{f}'), f"{W}dev/kodim{f[-6:-4]}.ppm")
print(len(J[st]), 'HDR+ photos in', W + st + ',', bad, 'differ')
