import sys; sys.argv=['x','none','0']; sys.path.insert(0,'/mnt/project-files/dft-tddft/probes')
import numpy as np
from r3_twochannel import *
yy=np.arange(0,14,.12); wy=np.full(len(yy),.12); wy[0]=.06; c2=1/np.cosh(yy)**2
def Fc(s):   # complex-argument universal function
    x=.5*np.asarray(s,complex)[...,None]*c2; r=np.sqrt(1+x*x); return -4*((x*x/r-.5*(r-1))*wy).sum(-1)
def Epp(U,site_g,O,V,eo,ev,fun=Fc):
    no,nv=O.shape[1],V.shape[1]; mu=(eo.max()+ev.min())/2; n=O.shape[0]; 
    A=np.einsum('xa,xb->xab',V,V).reshape(n,-1); B=np.einsum('xi,xj->xij',O,O).reshape(n,-1); da=(ev[:,None]+ev[None]).ravel()-2*mu; di=2*mu-(eo[:,None]+eo[None]).ravel(); s=np.sqrt(U); t=0
    for u,w in zip(UF,WF):
        X=(A/(da-1j*u))@A.T+(B/(di+1j*u))@B.T; e=np.linalg.eigvals(s[:,None]*X*s[None]); t+=w*fun(e).sum().real
    return t
if __name__=='__main__':
  print(Fc(np.array([1.,8.])).real,F(np.array([1.,8.])))
  for kind,N in(('dimer',10),('polar',25),('polarUU',20),('net4',60),('chain4',10)):
    rng=np.random.default_rng(5); R=[]
    for t in range(N):
        h,g,site,nel,inf=make(rng,kind); q=rhf(h,g,nel//2,np.random.default_rng(1))
        if q is None: continue
        X=exact(h,g,nel); E,O,V,D,K,S=channels(h,g,site,nel//2,rng); P=q[2]; U=np.einsum('pppp->p',g); F0=h+np.diag(U*np.diag(P)); eo=np.diag(O.T@F0@O); ev=np.diag(V.T@F0@V); ph=static(D,K,np.eye(len(D)),f2); p=Epp(U,g,O,V,eo,ev); r=Epp(U,g,O,V,eo,ev,lambda x:np.log(1+x)-x)
        R.append((E-X,E+ph-X,E+p-X,E+max(p,ph)-X,E+r-X,nel/len(h)))
    R=np.array(R)
    for f in sorted(set(R[:,-1])):
        s=R[R[:,-1]==f]; T=s[:,0].mean(); print(kind,f,len(s),' | '.join(f'{l} {s[:,i].mean()/T*100:+.0f} ({abs(s[:,i]).mean()/T*100:.0f})' for i,l in((1,'ph F'),(2,'pp F'),(3,'smaller'),(4,'pp RPA'))),flush=True)
