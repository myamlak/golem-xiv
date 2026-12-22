"""Bond energies (kcal/mol) in cc-pVTZ: restricted HF + static functional + LYP or PBE correlation; atoms UHF + same correlation. No fit."""
from b_lib import *
from pyscf import dft
AT={'H':1,'C':2,'N':3,'O':2,'F':1,'Li':1,'B':1}; A={}
def ec(mol,dm,xc,pol):
    k=(dft.UKS if pol else dft.RKS)(mol); k.grids.level=3; k.grids.build(); return (k._numint.nr_uks if pol else k._numint.nr_rks)(mol,k.grids,xc,dm)[1]
def atom(z,basis):
    if z not in A:
        mol=gto.M(atom=f'{z} 0 0 0',basis=basis,spin=AT[z],verbose=0); m=scf.UHF(mol).newton(); m.kernel(); dm=m.make_rdm1(); A[z]=np.array([m.e_tot,ec(mol,dm,',lyp',True),ec(mol,dm,',pbe',True)])
    return A[z]
B={'H2':('H 0 0 0; H 0 0 .741',0,109.5),'LiH':('Li 0 0 0; H 0 0 1.595',1,58.0),'HF':('F 0 0 0; H 0 0 .917',1,141.2),'H2O':('O 0 0 .1173; H 0 .7572 -.4692; H 0 -.7572 -.4692',1,232.6),'N2':('N 0 0 0; N 0 0 1.0977',2,228.5),'CO':('C 0 0 0; O 0 0 1.128',2,259.3),'F2':('F 0 0 0; F 0 0 1.412',2,38.5),'CH4':('C 0 0 0; H .6276 .6276 .6276; H -.6276 -.6276 .6276; H -.6276 .6276 -.6276; H .6276 -.6276 -.6276',1,419.3),'C2H2':('C 0 0 .6015; C 0 0 -.6015; H 0 0 1.663; H 0 0 -1.663',2,405.4),'O3':('O 0 0 0; O 0 1.0885 .6697; O 0 -1.0885 .6697',3,148.0)}
if __name__=='__main__':
  for s in sys.argv[1].split(','):
      geo,nc,ref=B[s]; basis='cc-pvtz'; mol=gto.M(atom=geo,basis=basis,verbose=0); m=scf.RHF(mol).run(); dm=m.make_rdm1(); t,mn,Wo=static(mol,m,m.mo_coeff,nc); c=[ec(mol,dm,x,False) for x in(',lyp',',pbe')]
      at=sum(atom(mol.atom_symbol(i),basis) for i in range(mol.natm)); hf=(at[0]-m.e_tot)*627.5; l=(at[1]-c[0])*627.5; p=(at[2]-c[1])*627.5; st=-t*627.5
      print(f'{s:5s} ref {ref:6.1f} | HF {hf:6.1f} | HF+LYP {hf+l:6.1f} | HF+static {hf+st:6.1f} | HF+static+LYP {hf+st+l:6.1f} | HF+static+PBEc {hf+st+p:6.1f} | static {st:.1f} trWo {np.trace(Wo):.2f} gap {mn:.2f}',flush=True)
