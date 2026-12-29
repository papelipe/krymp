"""Convert the lossless sources to plain 8-bit RGB PPM/PNG. Usage: prep.py <codec dir>"""
import sys, os
from PIL import Image
B = sys.argv[1]; D = B + '/data'
src = {f'kodim{i:02d}': f'{D}/kodak_repo/PhotoCD_PCD0992/{i:02d}.png' for i in range(1, 25)}
J = D + '/libjxl_testdata'
src |= {'flower': J + '/jxl/flower/flower.png', 'ria': J + '/external/wesaturate/500px/tmshre_riaphotographs_srgb8.png',
        'macan': J + '/external/wesaturate/500px/cvo9xd_keong_macan_srgb8.png', 'bliznaca': J + '/external/wesaturate/500px/u76c0g_bliznaca_srgb8.png'}
S = D + '/skimg/skimage/data/'
src |= {'coffee': S + 'coffee.png', 'chelsea': S + 'chelsea.png'}
os.makedirs(D + '/ppm', exist_ok=True); os.makedirs(D + '/png', exist_ok=True)
for n, p in src.items():
    im = Image.open(p); assert im.format == 'PNG', p
    im = im.convert('RGB'); a = Image.frombytes('RGB', im.size, im.tobytes())  # drops ICC/metadata; pixels treated as sRGB
    a.save(f'{D}/ppm/{n}.ppm'); a.save(f'{D}/png/{n}.png'); print(n, a.size)
