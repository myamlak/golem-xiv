"""N2 dissociation, dynamic correlation on the restricted density vs with the functional's own on-top pair density. eV relative to two high-spin atoms."""
from b2_lib import *; from b_bond import atom
bas,R=sys.argv[1],float(sys.argv[2]); mol=gto.M(atom=f'N 0 0 0;N 0 0 {R}',basis=bas,verbose=0); m=scf.RHF(mol); m.max_cycle=200; m.kernel()
if not m.converged: m=m.newton(); m.kernel()
t,mn,P,CO,CV,dm=static2(mol,m,m.mo_coeff,2); E,E0,I=dyn(mol,P,CO,CV,dm); a=2*atom('N',bas); ev=27.2114; b=m.e_tot+t-a[0]
print(f'{R:4.1f} | HF+static {b*ev:7.2f} | +LYP {(b+E0[0]-a[1])*ev:7.2f} | +PBEc {(b+E0[1]-a[2])*ev:7.2f} | +LYP(on-top) {(b+E[0]-a[1])*ev:7.2f} | +PBEc(on-top) {(b+E[1]-a[2])*ev:7.2f} | dPi/Pi0 {I[0]/I[1]:.3f} | Ec PBE mol {E0[1]:.4f} on-top {E[1]:.4f} atoms {a[2]:.4f}',flush=True)
