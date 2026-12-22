"""Does B's long-range static term disturb weakly bound dimers? Interaction part of E_static (mu=.5, fluct weights), HF orbitals, counterpoise not needed for the scale of the answer."""
import sys; from b4_rsh import *; from ase.data.s22 import create_s22_system,data
def st(mol):
    m=scf.RHF(mol).run(); k0=ao2mo.kernel
    def kl(mol_,*a,**k):
        with mol_.with_range_coulomb(MU): return k0(mol_,*a,**k)
    ao2mo.kernel=kl
    try: return static2(mol,m,m.mo_coeff,0)[0]
    finally: ao2mo.kernel=k0
s=sys.argv[1]
if s=='Ar2': g=[('Ar',(0,0,0)),('Ar',(0,0,3.76))]; na=1; ref=-.285
else: A=create_s22_system(s); g=list(zip(A.get_chemical_symbols(),map(tuple,A.positions))); na=data[s]['dimer atoms'][0]; ref=data[s]['interaction energy CC']*23.06
e=[st(gto.M(atom=x,basis='def2-svp',verbose=0)) for x in(g,g[:na],g[na:])]; print(f'{s} static-lr monomers {e[1]*627.5:.2f} {e[2]*627.5:.2f} interaction {(e[0]-e[1]-e[2])*627.5:+.4f} kcal/mol (reference total {ref:.2f})')
