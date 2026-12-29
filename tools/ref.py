"""Sealed-set reference codecs. ref.py krymp EXE EFFORT NAME | ref.py refs . One JSON per codec+image; resumable. Shares the 4-slot queue."""
import sys,os,json,tempfile,io,time
from concurrent.futures import ThreadPoolExecutor
D=os.path.dirname(os.path.abspath(__file__));C=os.path.dirname(D)+'/codec'
sys.path.insert(0,C+'/src');sys.argv0=sys.argv
from bench import *
import imagecodecs as ic
import importlib.util
src=open(os.path.dirname(D)+'/iter/harness/eval.py').read().rsplit('main()',1)[0]
ns={'__file__':os.path.dirname(D)+'/iter/harness/eval.py'};exec(src,ns);Slot,cpu,T=ns['Slot'],ns['cpu'],ns['T']
def pil(**k): return lambda a,q:(lambda b:(Image.fromarray(a).save(b,quality=q,**k),b.getvalue())[1])(io.BytesIO())
def a10(a,q): return ic.avif_encode(np.rint(a.astype(float)*1023/255).astype(np.uint16),level=q,speed=2,pixelformat='yuv444',bitspersample=10,numthreads=1)
def jl(a,q):
    with tempfile.TemporaryDirectory() as t: Image.fromarray(a).save(t+'/i.png',compress_level=1);run([T+'cjpegli',t+'/i.png',t+'/o.jpg','-q',str(q),'--chroma_subsampling=420']);return open(t+'/o.jpg','rb').read()
P=lambda d:np.asarray(Image.open(io.BytesIO(d)).convert('RGB'))
REF={'jpeg':([5,8,12,18,25,35,50,65,80,90,95],lambda a,q:ic.jpeg8_encode(a,level=q,subsampling='420',optimize=True),P),
'jpegli':([10,25,45,65,80,90,95],jl,P),
'webp':([1,8,25,50,75,90,97],pil(format='WEBP',method=6,use_sharp_yuv=True),P),
'jxl':([15,8,5,3,1.8,1,.5],lambda a,q:ic.jpegxl_encode(a,distance=q,effort=7,numthreads=1),lambda d:ic.jpegxl_decode(d,numthreads=1)),
'avif8':([15,30,45,60,75,86,94],pil(format='AVIF',speed=2,max_threads=1,subsampling='4:4:4',advanced={'tune':'iq'}),P),
'avif10':([15,30,45,60,75,86,94],a10,lambda d:np.rint(ic.avif_decode(d)[...,:3].astype(float)*255/1023).astype(np.uint8))}
def score(img,rgbppm,n):
    return dict(bytes=n,ssim2=float(cpu([T+'ssimulacra2',img,rgbppm])[0].split()[0]),butter=-float(cpu([T+'butteraugli_main',img,rgbppm])[0].split()[-1]),psnr=psnr(load(img),load(rgbppm)))
def one(j):
    c,img,q,x=j
    with tempfile.TemporaryDirectory() as t,Slot():
        if c in REF:
            d=REF[c][1](np.asarray(Image.open(img).convert('RGB')),q);open(t+'/a','wb').write(d);y=REF[c][2](open(t+'/a','rb').read());Image.fromarray(y).save(t+'/d.ppm');e={}
        else:
            _,te=cpu([x[0],'enc',img,t+'/a','-q',str(q),'-e',x[1],'-r',t+'/e.ppm']);_,td=cpu([x[0],'dec',t+'/a',t+'/d.ppm'])
            if open(t+'/e.ppm','rb').read()!=open(t+'/d.ppm','rb').read(): raise RuntimeError('MISMATCH '+img)
            e=dict(enc=te,dec=td)
        return dict(q=q,**score(img,t+'/d.ppm',os.path.getsize(t+'/a')),**e)
if __name__=='__main__':
    os.makedirs(D+'/res',exist_ok=True);I=[f'{D}/{s}/{f}' for s in('screen','photo') for f in sorted(os.listdir(f'{D}/{s}')) if f.endswith('.ppm')]
    if sys.argv[1]=='refs': L=[(c,REF[c][0],None) for c in REF]
    else: L=[(sys.argv[4],[int(v) for v in os.environ.get('KQ','10,20,32,44,56,68,80').split(',')],(sys.argv[2],sys.argv[3]))]
    with ThreadPoolExecutor(4) as ex:
        F=[(f'{D}/res/{c}_{os.path.basename(i)[:-4]}.json',[ex.submit(one,(c,i,q,x)) for q in Q]) for c,Q,x in L for i in I if not os.path.exists(f'{D}/res/{c}_{os.path.basename(i)[:-4]}.json')]
        for f,r in F: json.dump([z.result() for z in r],open(f,'w'))
    print('done',L[0][0] if len(L)==1 else 'refs')
