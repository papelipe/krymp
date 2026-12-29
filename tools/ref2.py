"""Stronger settings for the competitors, chosen after seeing results: everything here can only hurt Krymp's lead."""
import sys;src=open('ref.py').read()
a,b=src.split("if __name__=='__main__':")
__file__=__import__('os').path.abspath('ref.py');exec(a)
Q=[15,30,45,60,75,86,94]
def av(**adv): return pil(format='AVIF',speed=0,max_threads=1,subsampling='4:4:4',advanced=adv)
REF.update({'avif8s0':(Q,av(tune='iq'),P),
'avif8scr':(Q,av(**{'tune':'iq','tune-content':'screen'}),P),
'avif8ssim':(Q,av(tune='ssim',**({'tune-content':'screen'})),P),
'avif10s0':(Q,lambda a,q:ic.avif_encode(np.rint(a.astype(float)*1023/255).astype(np.uint16),level=q,speed=0,pixelformat='yuv444',bitspersample=10,numthreads=1),REF['avif10'][2]),
'jxle9':([15,8,5,3,1.8,1,.5],lambda a,q:ic.jpegxl_encode(a,distance=q,effort=9,numthreads=1),REF['jxl'][2])})
if sys.argv[1]=='test':
    for c in('avif8s0','avif8scr','avif8ssim','avif10s0','jxle9'):
        im=np.asarray(Image.open('screen/s5.ppm'));t=time.time();d=REF[c][1](im,60 if c[0]=='a' else 1);print(c,len(d),round(time.time()-t,1))
else:
    W={'s':['avif8scr','avif8ssim','avif10s0','jxle9'],'p':['avif10s0']}
    I=[(s,f'{D}/{s}/{f}') for s in('screen','photo') for f in sorted(os.listdir(f'{D}/{s}')) if f.endswith('.ppm') and not(s=='photo' and f>'p12')]
    with ThreadPoolExecutor(4) as ex:
        F=[]
        for s,i in I:
            for c in W[s[0]]:
                o=f'{D}/res/{c}_{os.path.basename(i)[:-4]}.json'
                if not os.path.exists(o): F.append((o,[ex.submit(one,(c,i,q,None)) for q in REF[c][0]]))
        for o,r in F: json.dump([z.result() for z in r],open(o,'w'))
    print('done')
