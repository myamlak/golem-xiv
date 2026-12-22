"""Ten bond energies, cc-pVTZ, HF orbitals: static term + dynamic correlation at the functional's own on-top spin polarisation. kcal/mol, no fit."""
from b2_lib import *; from b_bond import atom,B
for s in sys.argv[1].split(','):
    geo,nc,ref=B[s]; bas='cc-pvtz'; mol=gto.M(atom=geo,basis=bas,verbose=0); m=scf.RHF(mol).run(); t,mn,P,CO,CV,dm=static2(mol,m,m.mo_coeff,nc); E,E0,I=dyn(mol,P,CO,CV,dm)
    a=sum(atom(mol.atom_symbol(i),bas) for i in range(mol.natm)); k=627.5; b=a[0]-m.e_tot
    print(f'{s:5s} ref {ref:6.1f} | HF {b*k:6.1f} | +PBEc {(b+a[2]-E0[1])*k:6.1f} | +static+LYP {(b-t+a[1]-E0[0])*k:6.1f} | +static+PBEc {(b-t+a[2]-E0[1])*k:6.1f} | on-top LYP {(b-t+a[1]-E[0])*k:6.1f} | on-top PBEc {(b-t+a[2]-E[1])*k:6.1f} | static {-t*k:5.1f}',flush=True)
