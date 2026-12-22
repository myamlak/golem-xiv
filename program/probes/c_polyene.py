"""Mixed single/double 2Ag states of all-trans polyenes, full pi space, screened requantised KS, 6-31G."""
import sys,time; from bc_requant2 import *
def polyene(n):
    r=lambda i:1.345 if i%2==0 else 1.445; c=[np.zeros(2)]; a=np.deg2rad(28.)
    for i in range(n-1): s=1 if i%2==0 else -1; c.append(c[-1]+r(i)*np.array([np.sin(s*a),np.cos(a)]))
    c=np.array(c); at=[('C',(0,*x)) for x in c]
    for i in range(n):
        nb=[c[j]-c[i] for j in(i-1,i+1) if 0<=j<n]; nb=[v/np.linalg.norm(v) for v in nb]
        if len(nb)==2: d=[-(nb[0]+nb[1])]
        else:
            t=np.deg2rad(120.); R=lambda t:np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]]); d=[R(t)@nb[0],R(-t)@nb[0]]
        for v in d: at.append(('H',(0,*(c[i]+1.085*v/np.linalg.norm(v)))))
    return at
n,xc,ns,seed=int(sys.argv[1]),sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); t=time.time()
E,o=run(polyene(n),'6-31g',xc,n,n,nsamp=ns,seed=seed,save=f'/tmp/w/poly{n}_{xc}_{seed}.npz')
for tag,(r,sp) in o.items():
    e0=sp[0]['e']; print(f'C{n} {xc} {tag:8s} rms {r*Ha:.2f} E0-ESCF {(e0-E)*Ha:+.2f} | '+' '.join(f"{'SxTxQ'[x['mult']-1]}{(x['e']-e0)*Ha:.2f}[{x['w'][2]:.2f}]" for x in sp[1:9]),f'{time.time()-t:.0f}s',flush=True)
