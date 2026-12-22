"""Library: sharing-weighted dimer-referenced spin-response functional (signed channels, local-potential gaps)."""
import numpy as np, sys; sys.path.insert(0,'/mnt/project-files/dft-tddft/probes')
from b_shared import share,sq
from b_dimerF_hubbard import F
from pyscf import gto,scf,dft,ao2mo,mcscf,lo
# u-quadrature: trapezoid in ln u, safe for near-degenerate gaps
lu=np.linspace(np.log(1e-5),np.log(3e3),120); U_=np.exp(lu); WU=U_*(lu[1]-lu[0]); 
def core(D,K,wmin=1e-3):
    w,Q=np.linalg.eigh((D+D.T)/2); mn=w[0]; w=np.maximum(w,wmin); Kt=Q.T@K@Q; t=0
    for u,q in zip(np.r_[0,U_],np.r_[U_[0],WU]):
        g=np.sqrt(2*w/(w*w+u*u)); s=np.linalg.eigvalsh(g[:,None]*Kt*g[None]); t+=q/np.pi*(np.sign(s)*F(abs(s))).sum()
    return t,mn
def static(mol,m,C,nc,xc='pbe,',grid=None,weights=True):
    """C: orbitals (occ first) ; returns static energy, smallest gap, W_occ"""
    dm=2*C[:,:mol.nelectron//2]@C[:,:mol.nelectron//2].T; k=dft.RKS(mol); k.xc=xc; k.grids.level=1
    if grid is not None: k.grids=grid
    Fk=m.get_hcore()+m.get_j(mol,dm)+k._numint.nr_rks(mol,k.grids if k.grids.coords is not None else k.grids.build(),xc,dm)[2]
    no=mol.nelectron//2-nc; CO=C[:,:no+nc]; CV=C[:,no+nc:]; e,u=np.linalg.eigh(CO.T@Fk@CO); CO=(CO@u)[:,nc:]; eo=e[nc:]; ev,u=np.linalg.eigh(CV.T@Fk@CV); CV=CV@u
    S=mol.intor('int1e_ovlp')
    if mol.basis in('sto-3g',): T=sq(S); fr=[list(range(a,b)) for _,_,a,b in mol.aoslice_by_atom()]
    else: iao=lo.vec_lowdin(lo.iao.iao(mol,C[:,:no+nc]),S); T=iao.T@S; pm=lo.iao.reference_mol(mol); fr=[list(range(a,b)) for _,_,a,b in pm.aoslice_by_atom()]
    Wo,Wv=share(T@CO,fr),share(T@CV,fr); a,A=np.linalg.eigh(Wv); keep=a>1e-6; nv=CV.shape[1]
    g=ao2mo.kernel(mol,(CO,CV,CO,CV),compact=False).reshape(no,nv,no,nv); K=np.einsum('ibja->iajb',g).reshape(no*nv,-1); D=np.diag((ev[None]-eo[:,None]).ravel())
    W=np.kron(sq(Wo),sq(Wv)) if weights else np.eye(no*nv); t,mn=core(D,W@K@W); return t,mn,Wo
