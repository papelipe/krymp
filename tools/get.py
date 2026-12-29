# Sealed photos: rule fixed before any result. Sorted HDR+ gallery list minus the 6 dev images; seed 2026, 24 images. 12 at 800 px, 12 at 1600 px long side.
import re,urllib.request,sys,random
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
D,L=sys.argv[1:];a=sorted(re.findall(r'<Key>([^<]*\.jpg)',open(L).read()));dev=set(a[::25][:6])
k=random.Random(2026).sample([x for x in a if x not in dev],24)
def g(t):
    i,p=t;f=f'{D}/dl/{i}.jpg';urllib.request.urlretrieve('https://storage.googleapis.com/hdrplusdata/'+p,f)
    m=Image.open(f).convert('RGB');s=(800 if i<12 else 1600)/max(m.size);m=m.resize((round(m.size[0]*s),round(m.size[1]*s)),Image.LANCZOS)
    n=f'p{i:02d}';Image.frombytes('RGB',m.size,m.tobytes()).save(f'{D}/photo/{n}.ppm');return n,p,m.size
for r in ThreadPoolExecutor(4).map(g,enumerate(k)):print(*r)
