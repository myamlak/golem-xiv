import numpy as np, json
from pyscf import gto, scf, dft
from hole_variance import orbital_moments
from pair_interp import PairTable
from candidates import N_local_density
pt=PairTable()
systems = [('H-', 'H', -1, 'aug-cc-pvqz', -0.527751),
           ('He', 'He', 0, 'aug-cc-pvqz', -2.903724),
           ('Li+', 'Li', 1, 'cc-pvqz', -7.279913),
           ('Be2+', 'Be', 2, 'cc-pvqz', -13.655566),
           ('H2', 'H 0 0 0;H 0 0 .7414', 0, 'aug-cc-pvqz', -1.174476)]
out={}
for lab, at, q, bas, ex in systems:
    mol=gto.M(atom=at,charge=q,basis=bas,verbose=0); m=scf.RHF(mol).run()
    C=m.mo_coeff[:,m.mo_occ>0]
    dipole,second=orbital_moments(mol,C[:,:1])
    cov=second[:,:,0,0]-np.outer(dipole[:,0,0],dipole[:,0,0])
    s=float(np.linalg.eigvalsh(cov).mean())
    g=dft.gen_grid.Grids(mol); g.atom_grid=(40,110); g.build(); r,w=g.coords,g.weights
    ao=mol.eval_gto('GTOval_sph',r); phi=ao@C
    n=2*np.einsum('gi,gi->g',phi,phi)
    ec_exact=ex-m.e_tot
    ep=pt(np.full(len(r),s),0.0)
    ww=w*0.5*n*ep
    E1=float(ww.sum()); E2=float((ww*N_local_density(n,np.full(len(r),s),0.0)).sum())
    err1=100*(E1/ec_exact-1); err2=100*(E2/ec_exact-1)
    out[lab]=dict(Ec_exact=float(ec_exact),E_N1=E1,E_cand2=E2,err_N1=err1,err_cand2=err2,s=s)
    print(f'{lab:5s}: N1 {1e3*E1:7.2f} ({err1:+5.1f}%) | cand2 {1e3*E2:7.2f} ({err2:+5.1f}%)')
json.dump(out,open('l9_cand.json','w'),indent=1)
