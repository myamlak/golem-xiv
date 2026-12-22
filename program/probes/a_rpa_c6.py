"""Coupled (RPA@PBE) isotropic C6 in the compact operator space vs full ov-space RPA. 27 smooth fn/atom + backflow."""
import sys,numpy as np
from pyscf import df
import a_sma_c6 as A; from a_sma_c6 import *
from a_scaled_rank_geo import G
ref={'Ne':6.38,'Ar':64.3,'N2':73.3,'H2O':45.3,'C2H4':300.2,'C6H6':1723.}
name,basis=sys.argv[1:3]; us,ws=quad(16); b=[[l,[e,1.]] for l in range(3) for e in(.06,.25,1.)]; orig=df.addons.make_auxmol
df.addons.make_auxmol=lambda mol,aux:orig(mol,{a:b for a in set(mol.atom_symbol(i) for i in range(mol.natm))}) if aux is None else orig(mol,aux)
mol,mf,D,d,G0,G1=run(G[name],basis,None)
o=mf.mo_occ>0; c=df.incore.cholesky_eri(mol,auxbasis=basis+'-ri'); from pyscf import lib
B=np.array([(mf.mo_coeff[:,o].T@lib.unpack_tril(x)@mf.mo_coeff[:,~o]).ravel() for x in c])   # (Q,ov)
def alph(Dm,Bm,dm): # Dm sym matrix (n,n), Bm (Q,n), dm (n,3)
    M=Dm+4*Bm.T@Bm; w,U=np.linalg.eigh(Dm); h=U*np.sqrt(w)@U.T; O,V=np.linalg.eigh(h@M@h); f=V.T@(h@dm)
    return np.array([4*np.sum(f**2/(O+u*u)[:,None])/3 for u in us])
def gal(X):
    S=X.T@X; w,U=np.linalg.eigh(S); k=w>1e-9*w.max(); Q=X@(U[:,k]/np.sqrt(w[k])); return alph(Q.T@(D[:,None]*Q),B@Q,Q.T@d),int(k.sum())
ks=c6(*(lambda a:(a,a))(np.array([alpha_exact(D,d,u) for u in us])),us,ws)
n=len(D); full=alph(np.diag(D),B,d) if n<=2500 else None
a0,k0=gal(np.hstack([d,G0])); a1,k1=gal(np.hstack([d,G0,G1])); C=lambda a:c6(a,a,us,ws); F=C(full) if full is not None else np.nan
print(f'{name} {basis} ov {n} | KS C6 {ks:.1f} | RPA full {F:.2f} | L0 {C(a0):.2f} ({100*(C(a0)/F-1):+.1f}%) rank {k0} | L1 {C(a1):.2f} ({100*(C(a1)/F-1):+.1f}%) rank {k1} | expt(DOSD, from memory) {ref[name]}',flush=True)
