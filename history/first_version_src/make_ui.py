"""Synthetic text/graphics test image (our own drawing). make_ui.py <codec dir>"""
import sys, glob, math
from PIL import Image, ImageDraw, ImageFont
B = sys.argv[1]; W, H = 960, 640
fp = [p for p in glob.glob('/usr/share/fonts/**/*.ttf', recursive=True) if 'Sans' in p and ('Regular' in p or p.endswith('DejaVuSans.ttf'))]
fp = sorted(fp)[0] if fp else None
F = lambda s: ImageFont.truetype(fp, s) if fp else ImageFont.load_default(s)
im = Image.new('RGB', (W, H), (246, 247, 250)); d = ImageDraw.Draw(im)
d.rectangle((0, 0, W, 56), fill=(24, 38, 72)); d.text((20, 14), 'Warehouse overview', font=F(24), fill='white')
for i, t in enumerate(['Orders', 'Stock', 'Returns', 'Reports']): d.text((560 + i * 95, 19), t, font=F(16), fill=(190, 205, 235))
for i, (t, v, c) in enumerate([('Open orders', '1,284', (32, 122, 214)), ('Shipped today', '342', (24, 150, 96)), ('Delayed', '17', (208, 62, 48)), ('Returns', '58', (214, 140, 22))]):
    x = 20 + i * 232; d.rounded_rectangle((x, 76, x + 218, 166), 10, fill='white', outline=(218, 222, 230)); d.text((x + 14, 88), t, font=F(14), fill=(96, 104, 120)); d.text((x + 14, 112), v, font=F(34), fill=c)
d.rounded_rectangle((20, 184, 560, 440), 10, fill='white', outline=(218, 222, 230))
for i in range(6): d.line((50, 214 + i * 38, 545, 214 + i * 38), fill=(232, 235, 240))
for i in range(12):
    h = 60 + 90 * (1 + math.sin(i * .9)) * .9; d.rectangle((60 + i * 40, 404 - h, 84 + i * 40, 404), fill=(32, 122, 214)); d.text((62 + i * 40, 410), f'{i+1:02d}', font=F(12), fill=(96, 104, 120))
for x in range(340):
    for y in range(256):
        t = x / 340; u = y / 256; im.putpixel((600 + x, 184 + y), (int(255 * t * .8 + 40), int(120 + 100 * u), int(220 - 150 * t * u)))
d.ellipse((690, 230, 850, 390), fill=(255, 214, 64)); d.ellipse((730, 270, 810, 350), fill=(230, 60, 60)); d.line((600, 440, 940, 184), fill='white', width=3)
rows = ['SKU-10482   Cordless drill 18V, two batteries, case     124 pcs   NOK 2,490', 'SKU-10517   Angle grinder 125 mm, brushless                 38 pcs   NOK 1,790', 'SKU-10533   Measuring tape 5 m, magnetic hook             910 pcs   NOK 149', 'SKU-10561   Safety glasses, clear lens, anti-fog         1,405 pcs   NOK 89', 'SKU-10604   Extension cable 20 m, outdoor, IP44           212 pcs   NOK 399']
for i, r in enumerate(rows):
    y = 460 + i * 34; d.rectangle((20, y, 940, y + 33), fill=(255, 255, 255) if i % 2 else (238, 242, 249)); d.text((32, y + 8), r, font=F(14), fill=(40, 46, 60))
im.save(B + '/data/png/uigraphic.png'); im.save(B + '/data/ppm/uigraphic.ppm'); print(fp)
