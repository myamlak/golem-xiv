"""Reference C6 (iso and along the chain) from coupled TDDFT(PBE0) with full A,B matrices, for the chains used in a_lt_aniso.py (6-31+G* / aug-cc-pvdz for H)."""
import sys,numpy as np
from pyscf import gto,dft,tdscf,scf
src=open('/mnt/project-files/dft-tddft/probes/a_lt_aniso.py').read(); M={}; exec(src[src.index('def poly'):src.index('\nx,wx=')])
x,wx=np.polynomial.legendre.leggauss(12); uu=.8*(1+x)/(1-x); wu=wx*1.6/(1-x)**2
for s in sys.argv[1].split(','):
    mol=gto.M(atom=M[s][0],basis='aug-cc-pvdz' if s[0]=='H' else '6-31+g*',verbose=0); m=dft.RKS(mol) if sys.argv[2]!='hf' else scf.RHF(mol); m.xc=sys.argv[2]; (sys.argv[2]!='hf' and setattr(m.grids,'level',0)); m.kernel()
    fr=2*sum(z for z in mol.atom_charges() if z>1)//12 if s[0]!='H' else 0
    if fr: m2=m; 
    A,B=tdscf.TDA(m).get_ab(); no,nv=A.shape[:2]; A=A.reshape(no*nv,-1); B=B.reshape(no*nv,-1)
    C=m.mo_coeff; mu=np.einsum('xpq,pi,qa->xia',mol.intor('int1e_r'),C[:,:no],C[:,no:]).reshape(3,-1)
    d,U=np.linalg.eigh(A-B); S=(U*np.sqrt(np.maximum(d,1e-10)))@U.T; w2,Z=np.linalg.eigh(S@(A+B)@S); f=(mu@S@Z)
    al=np.array([4*(f[:,None]*f[None]/(w2+u*u)).sum(2) for u in np.r_[0,uu]]); iso=np.trace(al,axis1=1,axis2=2)/3; ne=mol.nelectron
    print(f'{s:6s} TD-{sys.argv[2]} C6 {3/np.pi*(wu*iso[1:]**2).sum():9.2f} C6/N^2 {3/np.pi*(wu*iso[1:]**2).sum()/ne**2:.3f} a0 {iso[0]:.2f} eig {np.linalg.eigvalsh(al[0]).round(2)} w1 {np.sqrt(w2[0])*27.2114:.2f} eV',flush=True)
