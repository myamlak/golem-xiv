"""CASSCF(6,6)/NEVPT2 reference for N2, eV relative to 8 Angstrom."""
from pyscf import gto,scf,mcscf,mrpt; import sys
def e(R):
    mol=gto.M(atom=f'N 0 0 0;N 0 0 {R}',basis=sys.argv[1],symmetry='d2h',verbose=0); m=scf.RHF(mol).run(); mc=mcscf.CASSCF(m,6,6); mc.fcisolver.wfnsym='Ag'; mc.fix_spin_(ss=0)
    mo=mcscf.sort_mo_by_irrep(mc,m.mo_coeff,{'Ag':1,'B1u':1,'B2u':1,'B3u':1,'B2g':1,'B3g':1},{'Ag':2,'B1u':2}); mc.kernel(mo); return mc.e_tot+mrpt.NEVPT(mc).kernel()
z=e(6.0)
for R in(1.1,1.4,1.8,2.4,4.0): print(R,round((e(R)-z)*27.2114,2),flush=True)
