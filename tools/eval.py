"""Shared evaluation. python eval.py EXE LABEL [--full] [--set dev|dev_screen] [--save-base] [KRYMP_X=v ...]
Encodes with EXE, decodes with a separate process, checks the two agree, reports BD-rate vs the baseline codec (negative = smaller).
CPU work passes through a 4-slot queue shared by all agents."""
import sys,os,json,subprocess,tempfile,time,fcntl,resource
from concurrent.futures import ThreadPoolExecutor
D=os.path.dirname(os.path.dirname(os.path.abspath(__file__)));C=os.path.dirname(D)+'/codec'
sys.path.insert(0,C+'/src')
from bench import load,psnr,bdrate,np
T=C+'/ext/jpegli/build/tools/'
class Slot:
    def __enter__(s):
        i=os.getpid()
        while 1:
            for k in range(4):
                f=open(f'{D}/harness/slot{(i+k)%4}','w')
                try: fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);s.f=f;return
                except OSError: f.close()
            time.sleep(.05)
    def __exit__(s,*a): s.f.close()
def cpu(cmd,env=None):
    p=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,env=env);o=p.stdout.read();e=p.stderr.read();_,st,ru=os.wait4(p.pid,0);p.returncode=st
    if st: raise RuntimeError(f'{cmd}: {e[-500:]}')
    return o,ru.ru_utime+ru.ru_stime
def one(a):
    exe,img,q,env,full=a
    with tempfile.TemporaryDirectory() as t,Slot():
        _,te=cpu([exe,'enc',img,t+'/a.k','-q',str(q),'-r',t+'/e.ppm'],env);_,td=cpu([exe,'dec',t+'/a.k',t+'/d.ppm'],env)
        if open(t+'/e.ppm','rb').read()!=open(t+'/d.ppm','rb').read(): raise RuntimeError(f'DECODER MISMATCH {img} q{q}')
        r=dict(bytes=os.path.getsize(t+'/a.k'),ssim2=float(cpu([T+'ssimulacra2',img,t+'/d.ppm'])[0].split()[0]),psnr=psnr(load(img),load(t+'/d.ppm')),enc=te,dec=td)
        if full: r['butter']=-float(cpu([T+'butteraugli_main',img,t+'/d.ppm'])[0].split()[-1])
        return r
def main():
    A=sys.argv[1:];full='--full' in A;st='dev';sb='--save-base' in A
    if '--set' in A: i=A.index('--set');st=A[i+1];del A[i:i+2]
    A=[a for a in A if not a.startswith('--')];env=dict(os.environ);env.update(a.split('=',1) for a in A[2:])
    n=sorted(f[:-4] for f in os.listdir(f'{D}/{st}'))
    if not full and st=='dev': n=['hdr1','hdr4','kodim04','kodim07','kodim13','kodim22']
    Q=[16,28,40,54,72] if full else [24,46,70]
    J=[(os.path.abspath(A[0]),f'{D}/{st}/{i}.ppm',q,env,full) for i in n for q in Q];mode='full' if full else 'quick'
    with ThreadPoolExecutor(4) as ex: R=list(ex.map(one,J))
    res={i:R[k*len(Q):(k+1)*len(Q)] for k,i in enumerate(n)};bf=f'{D}/harness/base_{st}_{mode}.json'
    if sb: json.dump(res,open(bf,'w'))
    b=json.load(open(bf));ks=['ssim2','psnr']+(['butter'] if full else []);o={}
    for k in ks:
        v={i:bdrate(b[i],res[i],k) for i in n};o[k]=dict(mean=round(float(np.mean(list(v.values()))),2),worst=round(float(max(v.values())),2),per={i:round(float(x),1) for i,x in v.items()})
    s=lambda d,k:sum(r[k] for v in d.values() for r in v);x,y=s(res,'enc')/s(b,'enc'),s(res,'dec')/s(b,'dec')
    print(A[1],mode,st,' '.join(f"{k} {o[k]['mean']:+.2f}% (worst {o[k]['worst']:+.2f})" for k in ks),f'enc x{x:.2f} dec x{y:.2f}',flush=True)
    if full: print('  per image',{k:o[k]['per'] for k in ks})
    open(os.path.dirname(os.path.abspath(A[0]))+'/log.jsonl','a').write(json.dumps(dict(label=A[1],mode=mode,set=st,args=A[2:],bd=o,enc=x,dec=y))+'\n')
main()
