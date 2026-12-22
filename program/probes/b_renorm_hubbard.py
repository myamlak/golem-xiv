"""Transverse modes with self-consistent depletion (renormalised RPA) and coupling-strength integration at fixed reference."""
import numpy as np, sys; sys.path.insert(0,'/mnt/project-files/dft-tddft/probes')
from b_magnon_hubbard import uhf,exact,chain
gl,wl=np.polynomial.legendre.leggauss(12); gl=(gl+1)/2; wl=wl/2
def ref(h,U,N,restricted):
    if not restricted: return uhf(h,U,N)
    e,C=np.linalg.eigh(h); n=N//2; p=(C[:,:n]**2).sum(1); e2,C2=np.linalg.eigh(h+U*np.diag(p))
    for _ in range(300): p=.5*p+.5*(C2[:,:n]**2).sum(1); e2,C2=np.linalg.eigh(h+U*np.diag(p))
    return 2*e2[:n].sum()-U*(p*p).sum(),e2,C2,e2,C2,n,n,0.
def Ec(h,U,N,restricted=False,renorm=True):
    E,ea,Ca,eb,Cb,na,nb,m=ref(h,U,N,restricted); n=len(h); va,vb=n-na,n-nb
    P=np.einsum('xi,xa->iax',Ca[:,:na],Cb[:,nb:]).reshape(-1,n); Q=np.einsum('xj,xb->jbx',Cb[:,:nb],Ca[:,na:]).reshape(-1,n)
    dP=(eb[nb:][None]-ea[:na][:,None]).ravel(); dQ=(ea[na:][None]-eb[:nb][:,None]).ravel(); nP=len(dP)
    V=np.vstack([P,Q]); s=np.r_[np.ones(nP),-np.ones(len(dQ))]; d=np.r_[dP,dQ]; tot=0; D=np.ones(len(d)); ok=True
    for lam,wt in zip(gl,wl):
        for it in range(400):
            R=V*np.sqrt(np.maximum(D,1e-6))[:,None]; K=-U*R@R.T; H=np.diag(d)+lam*K     # H Z = w s Z
            ev,W=np.linalg.eigh(H)
            if ev[0]<1e-9: stable=False; 
            else: stable=True
            if not stable:
                if not renorm: ok=False; break
                D*=.97; continue
            S=W*np.sqrt(ev)@W.T; Si=W/np.sqrt(ev)@W.T; w,u=np.linalg.eigh(S@np.diag(s)@S); Z=S@u  # Z here ~ s-normalised vectors: Z=H^{1/2}u ... 
            Z=Si@u*np.sqrt(abs(w))                                     # eigenvectors of s H with |Z^T s Z|=1, energies w
            # negative-norm components
            Yamp=np.zeros(len(d)); pos=w>0
            Yamp[nP:]=(Z[nP:][:,pos]**2).sum(1); Yamp[:nP]=(Z[:nP][:,~pos]**2).sum(1)
            if not renorm: break
            x=(D*Yamp); xP=x[:nP].reshape(na,vb); xQ=x[nP:].reshape(nb,va)
            Dn=np.r_[(1-xP.sum(1)[:,None]-xP.sum(0)[None]).ravel(),(1-xQ.sum(1)[:,None]-xQ.sum(0)[None]).ravel()]; Dn=np.clip(Dn,1e-3,1)
            if abs(Dn-D).max()<1e-9: break
            D=.7*D+.3*Dn
        if not ok: return E,np.nan,m
        tot+=wt*.5*(np.einsum('xn,xy,yn->',Z,K,Z)-np.trace(K))
    return E,E+tot,m
if __name__=='__main__':
    print('error per site: UHF | UHF+plain | UHF+renorm | RHF | RHF+plain | RHF+renorm')
    for lab,h in(('dimer',chain(2,0)),('4-chain',chain(4,0)),('6-chain',chain(6,0)),('6-ring',chain(6,1))):
        for U in(.5,1,2,3,4,6,10,20):
            n=len(h); X=exact(h,U,n); r=[Ec(h,U,n,a,b) for a in(False,True) for b in(False,True)]; f=lambda v:f'{(v-X)/n:+8.4f}'
            print(f'{lab:8s} U {U:4.1f} m {r[0][2]:.2f} |',f(r[0][0]),f(r[0][1]),f(r[1][1]),'|',f(r[2][0]),f(r[2][1]),f(r[3][1]),flush=True)
