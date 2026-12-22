"""Whole-chain C6 of hydrogen chains from the atomic model that MBD@SCS uses (Tkatchenko 2012): one oscillator per atom, free-atom
alpha=4.5, C6=6.5, scaled by the PBE Hirshfeld volume, coupled by the Gaussian-attenuated dipole tensor. Isotropic average, per N^2."""
import numpy as np, sys; from scipy.special import erf; from pyscf import gto,dft,scf
A0,C60=4.5,6.5
def hirsh(mol,mf):
    g=dft.gen_grid.Grids(mol); g.level=3; g.build(); r,w=g.coords,g.weights; ao=mol.eval_gto('GTOval_sph',r); n=np.einsum('gp,pq,gq->g',ao,mf.make_rdm1(),ao,optimize=True)
    d=np.linalg.norm(r[:,None]-mol.atom_coords()[None],axis=2); f=np.exp(-2*d)/np.pi; return np.einsum('g,g,ga,ga->a',w,n,f/np.maximum(f.sum(1),1e-30)[:,None],d**3)/7.5   # <r^3> of the exact H atom = 7.5
def c6(R,v,nu=40):
    a=A0*v; w0=4/3*C60/A0**2; x,wt=np.polynomial.legendre.leggauss(nu); u=.6*(1+x)/(1-x); wu=wt*1.2/(1-x)**2; N=len(R); tot=0
    D=R[:,None]-R[None]; r=np.linalg.norm(D,axis=2)+np.eye(N)
    for uu,ww in zip(u,wu):
        al=a/(1+(uu/w0)**2); s=(np.sqrt(2/np.pi)*al/3)**(1/3); S=np.sqrt(s[:,None]**2+s[None]**2); z=r/S; e=erf(z)-2/np.sqrt(np.pi)*z*np.exp(-z*z)
        T=-((3*np.einsum('abi,abj->abij',D,D)-r[...,None,None]**2*np.eye(3))/r[...,None,None]**5)*e[...,None,None]+(4/np.sqrt(np.pi)*z**3*np.exp(-z*z)/r**5)[...,None,None]*np.einsum('abi,abj->abij',D,D)
        T[range(N),range(N)]=np.eye(3)/al[:,None,None]; B=np.linalg.inv(T.transpose(0,2,1,3).reshape(3*N,3*N)).reshape(N,3,N,3).sum((0,2)); tot+=ww*(np.trace(B)/3)**2
    return 3/np.pi*tot
src=open('/mnt/project-files/dft-tddft/probes/a_lt_aniso.py').read(); M={}; exec(src[src.index('def poly'):src.index('\nx,wx=')])
REF=dict(H2x1=2.791,H2x2=2.962,H2x4=3.252,H2x8=3.503,Hmet4=6.066,Hmet8=10.899,Hmet16=26.971)
for k,ref in REF.items():
    mol=gto.M(atom=M[k][0],basis='cc-pvdz',verbose=0); mf=dft.RKS(mol,xc='pbe').run(); v=hirsh(mol,mf); N=mol.natm; a=c6(mol.atom_coords(),v)/N**2; b=c6(mol.atom_coords(),np.ones(N))/N**2
    print(f'{k:7s} C6/N^2: TDHF {ref:6.2f} | MBD oscillators, Hirshfeld scaled (V/Vfree {v.mean():.2f}) {a:5.2f} ({100*(a/ref-1):+.0f}%) | free-atom {b:5.2f} ({100*(b/ref-1):+.0f}%)',flush=True)
