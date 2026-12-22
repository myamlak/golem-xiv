"""Critical control: backflow f d_j versus block-Krylov vectors (h-e_i) f|i>, uncoupled KS C6."""
import sys,numpy as np
from pyscf import df
from a_sma_c6 import *; from a_scaled_rank_geo import G
name=sys.argv[1]; us,ws=quad(); orig=df.addons.make_auxmol; cur=[None]
df.addons.make_auxmol=lambda mol,aux:orig(mol,{a:cur[0] for a in set(mol.atom_symbol(i) for i in range(mol.natm))})
for tag,ex in(('9/atom',[.15]),('18/atom',[.08,.35]),('27/atom',[.06,.25,1.])):
    cur[0]=[[l,[e,1.]] for l in range(3) for e in ex]; mol,mf,D,d,G0,G1=run(G[name],'aug-cc-pvtz',None); a=np.array([alpha_exact(D,d,u) for u in us]); E=c6(a,a,us,ws)
    X=np.hstack([d,G0]); o=[]; Y=X
    for lab,Z in(('L0',X),('backflow',np.hstack([X,G1])),('Krylov1',np.hstack([X,D[:,None]*X])),('Krylov2',np.hstack([X,D[:,None]*X,D[:,None]**2*X])),('Krylov3',np.hstack([X]+[D[:,None]**k*X for k in(1,2,3)]))):
        Z=Z/np.linalg.norm(Z,axis=0).clip(1e-12); g,k=galerkin(Z,D,d,us); o.append(f'{lab} {100*(c6(g,g,us,ws)/E-1):+.2f}% rank {k}')
    print(name,tag,'ov',len(D),' | '.join(o),flush=True)
