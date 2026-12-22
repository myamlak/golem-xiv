"""Probe A2: how few smooth functions per atom are needed? f = x,y,z + per-atom s,p,d Gaussians at m exponents.
L0 = f only, L1 = f + f d_j. Control: L0 with a larger function set of at least the L1 rank."""
import sys,numpy as np
from pyscf import gto,df
from a_sma_c6 import *
import a_sma_c6 as A
G={'Ne':'Ne 0 0 0','Ar':'Ar 0 0 0','N2':'N 0 0 0; N 0 0 1.0977','H2O':'O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692',
'C2H4':'C 0 0 0.6695; C 0 0 -0.6695; H 0 0.9289 1.2321; H 0 -0.9289 1.2321; H 0 0.9289 -1.2321; H 0 -0.9289 -1.2321',
'C6H6':'; '.join(f'C {1.3915*np.cos(a)} {1.3915*np.sin(a)} 0; H {2.4715*np.cos(a)} {2.4715*np.sin(a)} 0' for a in np.arange(6)*np.pi/3)}
name,basis=sys.argv[1:3]; us,ws=quad()
def setb(ex,L): return [[l,[e,1.]] for l in range(L+1) for e in ex]
sets={'1xsp':setb([.15],1),'1xspd':setb([.15],2),'2xspd':setb([.08,.35],2),'3xspd':setb([.06,.25,1.],2),'6xspdf(ctl)':setb([.05,.12,.3,.75,2,5],3)}
import pyscf
orig=df.addons.make_auxmol
first=None
for tag,b in sets.items():
    df.addons.make_auxmol=lambda mol,aux,b=b: orig(mol,{a:b for a in set(mol.atom_symbol(i) for i in range(mol.natm))})
    mol,mf,D,d,G0,G1=run(G[name],basis,None)
    ex=np.array([alpha_exact(D,d,u) for u in us]); E=c6(ex,ex,us,ws); r=lambda X:(lambda a,k:(100*(c6(a,a,us,ws)/E-1),k))(*galerkin(X,D,d,us))
    L0=r(np.hstack([d,G0])); s=f'{name} {basis} {tag:12s} per atom {G0.shape[1]/mol.natm:.0f} | L0 {L0[0]:+.1f}% rank {L0[1]}'
    if 'ctl' not in tag:
        g1=d*0; L1=r(np.hstack([d,G0,G1])); s+=f' | L1 {L1[0]:+.1f}% rank {L1[1]}'
    print(s,f'| ov {len(D)} C6 {E:.1f}',flush=True)
