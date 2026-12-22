"""C, checkpoint 1: deterministic sampling. For k orbitals and a fixed (na,nb) the fit has a finite number of determined parameters.
Instead of random rotations use a FIXED design: determinants whose occupied orbitals are axis vectors, pairwise mixtures (p+-q)/sqrt2 and
three/four-orbital mixtures, then keep a D-optimal subset by pivoted QR. Compare spectra from the saved KS energies model: E_KS is replaced by the
functional evaluated through a stored evaluator (see c2_run.py)."""
import numpy as np, itertools, sys
from scipy.linalg import qr
from bc_requant2 import spinfree_design
def frames(k,m,rng,nt):
    """m-dimensional occupied subspaces: products of planar rotations by 0,+-pi/4,pi/2 applied to axis frames (closed, reproducible list)"""
    out=[]; th=[0,np.pi/4,-np.pi/4,np.pi/6,-np.pi/6,np.pi/3]
    pairs=list(itertools.combinations(range(k),2)); base=list(itertools.combinations(range(k),m)); seq=0
    while len(out)<nt:
        Q=np.eye(k); s=seq; seq+=1; b=base[s%len(base)]; s//=1
        # van der Corput-like digits choose which planes rotate and by what angle: deterministic, no seed
        x=s
        for d in range(1+ s%4):
            x=(x*7919+104729*(d+1))%1000003; p,q=pairs[x%len(pairs)]; t=th[(x//len(pairs))%len(th)]; R=np.eye(k); R[p,p]=R[q,q]=np.cos(t); R[p,q]=-np.sin(t); R[q,p]=np.sin(t); Q=Q@R
        C=Q[:,list(b)]; out.append(C@C.T)
    return out
def design(k,nel,oversample=1.5,pool=4000):
    A0=[]; Ds=[]
    fr={m:frames(k,m,None,pool) for m in {nel//2,nel//2+1,nel//2-1} if 0<=m<=k}; rs=0
    for i in range(pool):
        sz=0 if i%2 else 2; na=(nel+sz)//2; nb=nel-na
        if na>k or nb<0: na=nb=nel//2
        Ds.append((fr[na][i],fr[nb][(i*31+17)%pool]))
    A=spinfree_design(k,Ds)[0]; sv=np.linalg.svd(A,compute_uv=False); r=int((sv>1e-9*sv[0]).sum()); keep=[]; M=A.copy(); need=int(np.ceil(oversample*r))
    left=np.arange(pool)
    while len(keep)<need:
        _,_,pv=qr(M[left].T,pivoting=True,mode='economic'); take=left[pv[:r]]; keep+=list(take); left=np.setdiff1d(left,take)
    keep=keep[:need]; return [Ds[i] for i in keep],r,np.linalg.cond(A[keep]@np.linalg.svd(A[keep],full_matrices=False)[2][:r].T)
if __name__=='__main__':
    for k,n in((2,2),(3,4),(4,4),(4,2),(5,4),(6,6)):
        d,r,c=design(k,n); rng=np.random.default_rng(1); X=[]
        for i in range(len(d)):
            D=[]; sz=0 if i%2 else 2; na=(n+sz)//2 if (n+sz)//2<=k else n//2
            for m in(na,n-na): Q=np.linalg.qr(rng.standard_normal((k,k)))[0][:,:m]; D.append(Q@Q.T)
            X.append(D)
        A=spinfree_design(k,X)[0]; s=np.linalg.svd(A,compute_uv=False); print(f'k {k} nel {n}: determined parameters {r}, design size {len(d)}, condition: design {c:.0f}, same number of random determinants {s[0]/s[min(r,len(s))-1]:.0f} (rank {(s>1e-9*s[0]).sum()})')
