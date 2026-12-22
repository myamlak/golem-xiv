import sys; sys.path.insert(0,'/mnt/project-files/dft-tddft/proto_b'); from tsr import *; import time
# F: exact dimer energy; F' ; PBE c vs libxc
from scipy.integrate import quad
for s0 in(.5,8.,40.): v=quad(lambda t:float(F(jnp.array(s0*np.cos(t)**2)))/np.cos(t)**2,0,np.pi/2,limit=300)[0]/np.pi; print('dimer',s0,v-(1-np.sqrt(1+s0*s0/4)))
r=np.random.default_rng(0); n=r.random(6); s=r.random(6); z=r.random(6)*.9; g=np.sqrt(s); ru=np.array([n*(1+z)/2,g*(1+z)/2,0*n,0*n]); rd=np.array([n*(1-z)/2,g*(1-z)/2,0*n,0*n]); print('pbe c',abs(np.array(pbe_c(n,s,z*z))-dft.libxc.eval_xc(',pbe',(ru,rd),spin=1,deriv=0)[0]).max())
for at,b,nc,dyn in(('H 0 0 0; F 0 0 1.4','sto-3g',0,False),('H 0 0 0; F 0 0 1.2','6-31g',0,True)):
    mol=gto.M(atom=at,basis=b,verbose=0); m,u,st=starts(mol); fn=Functional(mol,nc,dyn=dyn); C=jnp.array(st['rhf']); no=fn.no; nb=C.shape[1]
    def e(x):
        X=x.reshape(no,nb-no); A=jnp.block([[jnp.zeros((no,no)),-X],[X.T,jnp.zeros((nb-no,nb-no))]]); return fn.energy(C@jax.scipy.linalg.expm(A))
    vg=jax.jit(jax.value_and_grad(e)); x0=jnp.array(r.normal(size=no*(nb-no))*.02); t=time.time(); E,G=vg(x0); t1=time.time(); d=r.normal(size=len(x0)); h=1e-4; num=(float(vg(x0+h*d)[0])-float(vg(x0-h*d)[0]))/(2*h); print(b,'E',float(E),'grad.d analytic',float(G@d),'FD',num,'compile %.1fs'%(t1-t),'iao orth')
    T=fn.iao(C[:,:no]); print(' IAO spans occ:',abs(np.array((T@C[:,:no]).T@(T@C[:,:no]))-np.eye(no)).max(),'orth',abs(np.array(T@np.linalg.inv(fn.S)@T.T)-np.eye(len(T))).max())
