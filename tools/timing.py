import subprocess,time,io,json,os
import numpy as np,imagecodecs as ic
from PIL import Image
S=os.environ['KRYMP_WORK']+'/'  # folder with the test images and the built encoder
def best(f,n):
    b=9e9
    for _ in range(n): t=time.perf_counter();f();b=min(b,time.perf_counter()-t)
    return b*1000
for i in('photo/p08','photo/p13','photo/p16','screen/s0'):
    p=S+'sealed/'+i+'.ppm';im=Image.open(p).convert('RGB');a=np.asarray(im);mp=a.shape[0]*a.shape[1]/1e6;o=S+'pitch/tmp/t.k'
    te=best(lambda:subprocess.run([K,'enc',p,o,'-q','56'],check=True),1);td=best(lambda:subprocess.run([K,'dec',o,S+'pitch/tmp/t.ppm'],check=True),7);t0=best(lambda:subprocess.run([K]),7)
    v=np.rint(a.astype(float)*1023/255).astype(np.uint16);f=lambda sp:ic.avif_encode(v,level=50,speed=sp,pixelformat='yuv444',bitspersample=10,numthreads=1)
    r={'mp':round(mp,2),'krymp_enc':te,'krymp_dec':td-t0,'krympB':os.path.getsize(o)}
    for sp in(2,6): r[f'avif_enc{sp}']=best(lambda:f(sp),1)
    d=f(2);r['avifB']=len(d);r['avif_dec']=best(lambda:ic.avif_decode(d,numthreads=1),7)
    b=io.BytesIO();im.save(b,'AVIF',quality=50,speed=2,subsampling='4:2:0',max_threads=1);r['avif420_8_dec']=best(lambda:ic.avif_decode(b.getvalue(),numthreads=1),7)
    j=ic.jpegxl_encode(a,distance=2,effort=7,numthreads=1);r['jxl_dec']=best(lambda:ic.jpegxl_decode(j,numthreads=1),7);r['jxl_enc']=best(lambda:ic.jpegxl_encode(a,distance=2,effort=7,numthreads=1),1)
    j2=ic.jpeg8_encode(a,level=60,subsampling='420',optimize=True);r['jpeg_dec']=best(lambda:ic.jpeg8_decode(j2),7)
    print(i,{k:round(x,1) for k,x in r.items()})
