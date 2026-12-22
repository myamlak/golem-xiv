"""HF energies of random REAL determinants fix the full 1+2-body operator: compare with direct CASCI (HNO, 4e4o; and H4)."""
from bc_requant import *
for at,nel,act in(('N 0 0 0; O 0 0 1.212; H 1.0081 0 -0.3373',4,[6,7,8,9]),('H 0 0 0; H 0 0 1.; H .3 0 2.1; H 0 .4 3.3',4,[0,1,2,3])):
    mol=gto.M(atom=at,basis='6-31g',verbose=0); m=scf.RHF(mol).run(); from pyscf import mcscf
    ec,h,g,r=requant(mol,'hf',act,nel,m.mo_coeff,nsamp=400); s=spectrum(ec,h,g,4,nel,8); c=mcscf.CASCI(m,4,nel); c.fcisolver.nroots=8; c.kernel()
    print('fit rms',r*Ha,'eV; max |E - CASCI|',max(abs(a['e']-b) for a,b in zip(s,np.sort(c.e_tot)))*Ha,'eV')
