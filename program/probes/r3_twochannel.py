"""Two-channel reference-system functional.  E_c = 1/4 [ 3 Tr f(triplet) + Tr f(singlet) ],  triplet t = (ib|ja), singlet c = 2(ia|jb)-(ib|ja).
f on the positive axis: exact two-site, one-orbital model.  f on the negative axis: exact two-site, two-orbital SU(4) model (no parameter, no fit to molecules).
Second order is exact (Moller-Plesset) and the strong-coupling limit is -Tr K."""
import numpy as np, sys, os
sys.path.insert(0,'/mnt/project-files/dft-tddft/probes')
from r3_models import *
X0=np.r_[0,np.geomspace(3e-2,3e3,46)]
def eD(f,k):   # E_c/D of one mode with sigma(w)=2kD/(D^2+w^2)
    y=np.linspace(-26,26,1041); w=np.exp(y/2*1.0); w=np.sinh(y/3); dw=np.cosh(y/3)/3*(y[1]-y[0]); return (f(2*k/(1+w*w))*dw).sum()/(2*np.pi)
def su4(k):    # exact two-site SU(4) half filling, D=2t=1, K=U/2=k
    h=np.zeros((4,4)); h[0,2]=h[2,0]=h[1,3]=h[3,1]=-.5; U=2*k; g=np.zeros((4,)*4)
    for s in((0,1),(2,3)):
        for p in s:
            for q in s: g[p,p,q,q]=U
    E=fci.direct_spin1.FCI(); E.pspace_size=1000; e=E.kernel(h,g,4,(2,2))[0]; ehf=4*(-.5)+2*(U*(4*3/2)/4); return e-ehf
def fminus():
    """tabulate f_-(s), s=|sigma|, as c(s)*s^2/(1+s) with cubic spline in ln s, from the exact SU(4) energies"""
    fn='/tmp/w/fminus.npz'
    if os.path.exists(fn): z=np.load(fn); return z['x'],z['v']
    ks=np.geomspace(2e-2,400,70); T=np.array([4*su4(k)-10*eD(F,k)-eD(F,3*k) for k in ks])/5
    x=np.geomspace(1e-2,2e3,26); from scipy.interpolate import CubicSpline as CS; A=[]
    for j in range(len(x)):
        c=np.zeros(len(x)); c[j]=1; sp=CS(np.log(x),c,bc_type='natural'); A.append([eD(lambda s:np.where(s>1e-12,sp(np.log(np.clip(s,1e-2,2e3)))*s*s/(1+s),0),k) for k in ks])
    A=np.array(A).T; wt=1/np.abs(ks*ks/(1+ks)); R=np.diff(np.eye(len(x)),2,axis=0)*3e-4; v=np.linalg.lstsq(np.r_[A*wt[:,None],R],np.r_[T*wt,np.zeros(len(R))],rcond=None)[0]; r=(A@v-T)*wt; print('f_- fit: max relative residual',abs(r).max(),'c(small)',v[0],'c(large)',v[-1]); np.savez(fn,x=x,v=v); return x,v
_x,_v=fminus(); from scipy.interpolate import CubicSpline as CS; _s=CS(np.log(_x),_v,bc_type='natural')
def Fm(s): s=np.abs(s); return _s(np.log(np.clip(s,1e-2,2e3)))*s*s/(1+s)
def f2(s): s=np.asarray(s,float); return np.where(s>=0,F(np.abs(s)),Fm(s))
def channels(h,g,site,no,rng):
    E,O,V,D,K=parts(h,g,site,no,rng); m=len(D); J=np.einsum('pqrs,pi,qa,rj,sb->iajb',g,O,V,O,V,optimize=True).reshape(m,m); return E,O,V,D,K,2*J-K
if __name__=='__main__':
    for s in(.1,.5,1,2,4,8,20,100): print(f'{s:6.1f} F {float(F(np.array([s]))[0]):9.3f} F- {float(Fm(s)):9.3f}')
    for kind in sys.argv[1].split(','):
        N=int(sys.argv[2]); rng=np.random.default_rng(int(sys.argv[3]) if len(sys.argv)>3 else 7); R=[]
        for t in range(N):
            h,g,site,nel,inf=make(rng,kind); q=rhf(h,g,nel//2,np.random.default_rng(1))
            if q is None: continue
            X=exact(h,g,nel); E,O,V,D,K,S=channels(h,g,site,nel//2,rng); I=np.eye(len(D)); b=static(D,K,I,Fodd); a=.75*static(D,K,I,f2)+.25*static(D,S,I,f2); c=.75*b+.25*static(D,S,I,Fodd); R.append((E-X,E+b-X,E+c-X,E+a-X,inf['J'],inf['U']))
        R=np.array(R); np.savez(f'/tmp/w/r32_{kind}.npz',R=R); T=R[:,0].mean(); print(f'{kind:8s} n={len(R)} HF {T:.3f} | '+' | '.join(f'{l} {abs(R[:,i]).mean()/T*100:.1f}% (bias {R[:,i].mean()/T*100:+.1f}, worst {abs(R[:,i]).max()/T*100:.0f})' for i,l in((1,'triplet odd'),(2,'two-channel odd'),(3,'two-channel f+,f-'))),flush=True)
