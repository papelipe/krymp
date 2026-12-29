import json,os,sys,glob
D=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,D+'/../codec/src')
from bench import bdrate,np
R={}
for f in glob.glob(D+'/res/*.json'): c,i=os.path.basename(f)[:-5].rsplit('_',1);R.setdefault(c,{})[i]=json.load(open(f))
ref=sys.argv[1]
for s,n in(('p','photo'),('s','screen')):
    for k,lo,hi in(('ssim2',30,90),('butter',None,None),('psnr',None,None)):
        for c in sorted(R):
            if c==ref: continue
            v={}
            for i in sorted(R[c]):
                if i[0]==s and i in R[ref]:
                    try: v[i]=float(bdrate(R[ref][i],R[c][i],k,lo,hi))
                    except Exception as e: v[i]=float('nan')
            a=np.array(list(v.values())+[]);
            if not np.isfinite(a).any(): continue
            print(f'{n:6} {k:6} {c:9} mean {np.nanmean(a):+6.1f} med {np.nanmedian(a):+6.1f} worst {np.nanmax(a):+6.1f} best {np.nanmin(a):+6.1f} n={np.isfinite(a).sum()}')
