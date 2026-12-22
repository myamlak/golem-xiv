"""Energy-weighted requantisation of H2: projection measure w=exp(-beta(E-Emin)) over determinants (additive in E,
hence a product measure for separated fragments)."""
import sys,json; import numpy as np
from pyscf import gto,scf,dft,fci
from bc_requant_h2 import diag
Ha=27.2114; n=16; xc=sys.argv[1]
print(xc,'columns beta (1/Eh) = 0 5 10 20 40; S0 / S-T gap / highest S')
for R in [0.74,1.5,2.0,2.5,3.0,6.0]:
    mol=gto.M(atom=f'H 0 0 0; H 0 0 {R}',basis='cc-pvtz',verbose=0); hf=scf.RHF(mol).run(); c=fci.FCI(hf); c.nroots=6; ee,cv=c.kernel()
    ss=[fci.spin_op.spin_square0(x,mol.nao,2)[0] for x in cv]; S=[e for e,s in zip(ee,ss) if s<.5]; T=[e for e,s in zip(ee,ss) if s>.5]
    m=dft.RKS(mol); m.xc=xc; m.grids.level=1; m.kernel(); u=dft.UKS(mol); u.xc=xc; u.grids=m.grids; C2=m.mo_coeff[:,:2]
    th=2*np.pi*np.arange(n)/n; E=np.zeros((n,n))
    for a in range(n):
        for b in range(a+1):
            d=[np.outer(C2@v,C2@v) for v in ([np.cos(th[a]/2),np.sin(th[a]/2)],[np.cos(th[b]/2),np.sin(th[b]/2)])]
            E[a,b]=E[b,a]=u.energy_tot(dm=np.array(d))
    F=np.array([np.ones(n),np.sin(th),np.cos(th)]); A=np.einsum('mi,nj->ijmn',F,F).reshape(n*n,9); o=[]
    for be in [0,5,10,20,40]:
        w=np.exp(-.5*be*(E-E.min())).ravel(); c=np.linalg.lstsq(A*w[:,None],E.ravel()*w,rcond=1e-12)[0].reshape(3,3); s,t=diag(c); o.append((s[0],t[0]-s[0],s[-1]))
    print(f'R={R:.2f} FCI {S[0]:.4f} gap {T[0]-S[0]:.4f} | RKS {m.e_tot:.4f} BS {E.min():.4f} | '+'  '.join('%.4f/%.4f/%.3f'%x for x in o),flush=True)
