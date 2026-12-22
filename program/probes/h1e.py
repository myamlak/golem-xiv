"""one-electron law for short-range exchange: scale s so that H atom exact at every mu? use iso-orbital indicator alpha: tau-based: mix exact sr exchange in one-orbital regions. test simpler: srPBEx enhancement check on H, and hydrogen-like Z=2 scaling"""
import sys; sys.path.insert(0,'/mnt/project-files/dft-tddft/probes')
import numpy as np, b4_rsh as R
from r3_srgga import *
from pyscf import gto,scf
mol=gto.M(atom='H',basis='aug-cc-pvqz',spin=1,verbose=0); m=scf.UHF(mol).run(); d=np.array(m.make_rdm1()); r,w=R.grid(mol,4); ao=mol.eval_gto('GTOval_sph_deriv1',r); f=lambda P:np.array([((ao[0]@P)*ao[0]).sum(1)]+[2*((ao[k]@P)*ao[0]).sum(1) for k in(1,2,3)]); A=f(d[0]); n=np.maximum(A[0],1e-13)
for mu in(.0,.2,.3,.4,.5,.6,.8):
    K=m.get_k(mol,d)-(m.get_k(mol,d,omega=mu) if mu else 0*m.get_k(mol,d)); ex=-.5*np.einsum('sij,sij',K,d); mu_=max(mu,1e-3)
    xg=(w*.5*2*n*srx_gga(2*n,4*(A[1:]**2).sum(0),mu_)).sum(); xl=(w*.5*2*n*R.lda(546,2*n,mu_)).sum(); _,c=exc(n,(A[1:]**2).sum(0),np.full_like(n,1-1e-9),mu_); print(f'mu {mu}: exact sr x {ex*627.5:8.2f} wPBE {xg*627.5:8.2f} srLDA {xl*627.5:8.2f} | sr c {(w*c).sum()*627.5:6.2f}')
