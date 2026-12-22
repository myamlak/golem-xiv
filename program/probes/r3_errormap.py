import sys; sys.argv=['x','none','0']+sys.argv[1:]; sys.path.insert(0,'/mnt/project-files/dft-tddft/probes')
import numpy as np
from r3_twochannel import *
kind,N,seed=sys.argv[3],int(sys.argv[4]),int(sys.argv[5]); rng=np.random.default_rng(seed); out=[]
for t in range(N):
    h,g,site,nel,inf=make(rng,kind); q=rhf(h,g,nel//2,np.random.default_rng(1))
    if q is None: continue
    X=exact(h,g,nel); E,O,V,D,K,S=channels(h,g,site,nel//2,rng); I=np.eye(len(D)); a=.75*static(D,K,I,f2)+.25*static(D,S,I,f2)
    n=2*np.diag(q[2]); r=np.sqrt(np.sqrt(np.minimum(n,2-n)/np.maximum(n,2-n))) if kind[:4]!='hund' else np.ones(len(n))
    g2=g*r[:,None,None,None]*r[:,None,None]*r[:,None]*r
    Kr=np.einsum('pqrs,pi,qb,rj,sa->iajb',g2,O,V,O,V,optimize=True).reshape(len(D),-1); b=static(D,(Kr+Kr.T)/2,I,f2)
    # strongest-coupling measure: 
    out.append((E-X,E+a-X,E+b-X,nel/len(h),inf['U'],inf['J'],abs(n-1).max(),D.min()))
R=np.array(out); np.save(f'/tmp/w/map_{kind}_{seed}.npy',R)
for f in sorted(set(R[:,3].round(3))):
    s=R[abs(R[:,3]-f)<1e-3]; T=s[:,0].mean(); print(f'{kind} electrons/orbital {f:.2f} n={len(s)} HF {T:.2f} | ph {abs(s[:,1]).mean()/T*100:.0f}% (bias {s[:,1].mean()/T*100:+.0f}) | filling-scaled {abs(s[:,2]).mean()/T*100:.0f}% ({s[:,2].mean()/T*100:+.0f})',flush=True)
if kind[:4]=='hund': o=np.argsort(-abs(R[:,1]))[:6]; print('worst HF,err,U,J,maxpol,gap',R[o][:,[0,1,4,5,6,7]].round(2).tolist()); print('median rel err',np.median(abs(R[:,1])/R[:,0]).round(3))
