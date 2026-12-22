"""Hubbard rings/chains: UHF + transverse spin-flip RPA zero-point energy vs exact. H = -t sum + U n_up n_dn, half filling."""
import numpy as np, itertools, sys
from pyscf import fci
def uhf(h,U,N,seed=0,stag=.5):
    n=len(h); na=N//2; nb=N-na; best=None
    for st in (stag,0.):
        ma=.5+st*(-1.)**np.arange(n); mb=1-ma; 
        for it in range(4000):
            ea,Ca=np.linalg.eigh(h+U*np.diag(mb)); eb,Cb=np.linalg.eigh(h+U*np.diag(ma))
            pa=(Ca[:,:na]**2).sum(1); pb=(Cb[:,:nb]**2).sum(1); d=abs(pa-ma).max()+abs(pb-mb).max(); ma=.5*ma+.5*pa; mb=.5*mb+.5*pb
            if d<1e-12: break
        E=ea[:na].sum()+eb[:nb].sum()-U*(pa*pb).sum()
        if best is None or E<best[0]-1e-10: best=(E,ea,Ca,eb,Cb,na,nb,abs(pa-pb).max())
    return best
def sf(h,U,N):
    E,ea,Ca,eb,Cb,na,nb,m=uhf(h,U,N); n=len(h)
    # modes: X: alpha occ i -> beta virt a ; Y partner: beta occ j -> alpha virt b.  Contact interaction: <..||..> = -U sum
    P=np.einsum('xi,xa->iax',Ca[:,:na],Cb[:,nb:]).reshape(-1,n); Q=np.einsum('xj,xb->jbx',Cb[:,:nb],Ca[:,na:]).reshape(-1,n)
    dP=(eb[nb:][None]-ea[:na][:,None]).ravel(); dQ=(ea[na:][None]-eb[:nb][:,None]).ravel()
    AP=np.diag(dP)-U*P@P.T; AQ=np.diag(dQ)-U*Q@Q.T; B=-U*P@Q.T
    M=np.block([[AP,B],[-B.T,-AQ]]); w=np.linalg.eigvals(M); w=np.where(abs(w.imag)>1e-5,0,w.real)
    pos=w[w>0]                                   # one-sided problem contains both +w(P) and -w(Q)
    e=.5*(abs(w).sum()-np.trace(AP)-np.trace(AQ))
    return E,E+e,m
def exact(h,U,N):
    n=len(h); eri=np.zeros((n,)*4); eri[range(n),range(n),range(n),range(n)]=U
    return fci.direct_spin1.kernel(h,eri,n,(N//2,N-N//2),max_cycle=300,conv_tol=1e-11)[0]
def chain(n,ring): 
    h=np.zeros((n,n)); 
    for i in range(n-1): h[i,i+1]=h[i+1,i]=-1
    if ring and n>2: h[0,-1]=h[-1,0]=-1
    return h
if __name__=='__main__':
    for lab,h in(('dimer',chain(2,0)),('4-chain',chain(4,0)),('6-chain',chain(6,0)),('6-ring',chain(6,1)),('8-chain',chain(8,0))):
        for U in(.5,1,2,3,4,6,10,20):
            E,Ez,m=sf(h,U,len(h)); X=exact(h,U,len(h)); print(f'{lab:8s} U {U:4.1f} m {m:.2f} UHF {E:9.4f} +magnon {Ez:9.4f} exact {X:9.4f} | err/site UHF {(E-X)/len(h):+.4f} magnon {(Ez-X)/len(h):+.4f}')
