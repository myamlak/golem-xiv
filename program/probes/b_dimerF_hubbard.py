"""Static correlation from spin-response eigenvalues of a RESTRICTED determinant; the function F is fixed by the exactly solvable symmetric Hubbard dimer only."""
import numpy as np, sys, mpmath as mp
from scipy.interpolate import CubicSpline
from scipy.integrate import quad
sys.path.insert(0,'/mnt/project-files/dft-tddft/probes')
from b_magnon_hubbard import uhf,exact,chain
def Fseries(s):   # hypergeometric form, continued analytically
    # term k>=1: -binom(1/2,k) (s^2/4)^k * 2 sqrt(pi) Gamma(2k)/Gamma(2k-1/2); ratio of consecutive terms is hypergeometric in z=-s^2/4
    z=-mp.mpf(s)**2/4; t1=-mp.binomial(.5,1)*(mp.mpf(s)**2/4)*2*mp.sqrt(mp.pi)*mp.gamma(2)/mp.gamma(1.5)
    # ratio(k->k+1)= z (k-1/2)/(k+1) * (2k)(2k+1)/((2k-1/2)(2k+1/2)) ; shift k=1+j : (j+1/2)(j+1)(j+3/2)/((j+2)(j+3/4)(j+5/4))
    return float(t1*mp.hyp3f2(.5,1,1.5,.75,1.25,z) if False else t1*mp.hyper([.5,1,1,1.5],[2,.75,1.25],z))
g=np.r_[0,np.geomspace(1e-3,3e3,400)]; Fv=np.array([0.]+[Fseries(s) for s in g[1:]]); _q=CubicSpline(np.log(g[1:]),Fv[1:]/g[1:]**2*(1+g[1:]))
def F(s):
    s=np.asarray(s,float); o=np.zeros_like(s); m=s>1e-3; big=s>3e3; o[m]=_q(np.log(np.minimum(s[m],3e3)))*s[m]**2/(1+s[m]); o[~m]=Fv[1]*(s[~m]/1e-3)**2; o[big]=Fv[-1]+(s[big]-3e3)*(Fv[-1]-Fv[-2])/(g[-1]-g[-2]); return o
x,wx=np.polynomial.legendre.leggauss(60); xx=(1+x)/2
def rhf(h,U,no,vext=0):
    p=np.full(len(h),no/len(h)); 
    for it in range(5000):
        e,C=np.linalg.eigh(h+U*np.diag(p)); q=(C[:,:no]**2).sum(1)
        if abs(q-p).max()<1e-11: break
        p=.7*p+.3*q
    return 2*e[:no].sum()-U*(p*p).sum(),e,C,p
def Ec(h,U,no):
    E,e,C,p=rhf(h,U,no); n=len(h); V=np.einsum('xi,xa->xia',C[:,:no],C[:,no:]).reshape(n,-1); d=(e[no:][None]-e[:no][:,None]).ravel(); sc=max(d.mean(),1e-3); t=0
    for u,w in zip(sc*xx/(1-xx),wx/2*sc/(1-xx)**2):
        s=np.linalg.eigvalsh(U*(V*(2*d/(d*d+u*u)))@V.T); t+=2*w/(2*np.pi)*F(np.maximum(s,0)).sum()
    return E,E+t
if __name__=='__main__':
    for s0 in(.5,2,8,40): print('F check s0',s0,2*quad(lambda u:float(F(np.array([s0/(1+u*u)]))[0]),0,np.inf,limit=400)[0]/(2*np.pi),1-np.sqrt(1+s0*s0/4))
    print('err/site: RHF | RHF+F(dimer) | UHF')
    def asym(d): h=chain(2,0); h[0,0]=d/2; h[1,1]=-d/2; return h
    def star(): h=np.zeros((4,4)); h[0,1:]=h[1:,0]=-1; return h
    def lad(): 
        h=np.zeros((6,6))
        for i in range(3): h[2*i,2*i+1]=h[2*i+1,2*i]=-1
        for i in range(2):
            for s in(0,1): h[2*i+s,2*i+2+s]=h[2*i+2+s,2*i+s]=-1
        return h
    def alt(n,t2):
        h=chain(n,0)
        for i in range(1,n-1,2): h[i,i+1]=h[i+1,i]=-t2
        return h
    S=[('dimer',chain(2,0),1),('asym d=2',asym(2),1),('4-chain',chain(4,0),2),('6-chain',chain(6,0),3),('8-chain',chain(8,0),4),('6-ring',chain(6,1),3),('ladder6',lad(),3),('alt6 .5',alt(6,.5),3),('6-ch N=4',chain(6,0),2),('8-ch N=6',chain(8,0),3)]
    for lab,h,no in S:
        for U in(1,2,4,6,10,20):
            n=len(h); 
            from pyscf import fci
            eri=np.zeros((n,)*4); eri[range(n),range(n),range(n),range(n)]=U; X=fci.direct_spin1.kernel(h,eri,n,(no,no),max_cycle=300,conv_tol=1e-10)[0]
            E,Et=Ec(h,U,no); Eu=uhf(h,U,2*no)[0]; print(f'{lab:9s} U {U:3d} exact {X:9.4f} | {(E-X)/n:+8.4f} | {(Et-X)/n:+8.4f} | {(Eu-X)/n:+8.4f}',flush=True)
