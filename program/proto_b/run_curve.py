"""Dissociation curves with self-consistent orbitals. usage: run_curve.py ATOM1 ATOM2 basis dyn(0/1) R1,R2,..  Errors vs frozen-core FCI (minimal/6-31G) or energies relative to separated atoms (dyn=1)."""
import sys; sys.path.insert(0,'/mnt/project-files/dft-tddft/proto_b'); from tsr import *; from pyscf import mcscf
A,B,bas,dyn,Rs=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]),[float(x) for x in sys.argv[5].split(',')]
SP={'H':1,'C':2,'N':3,'O':2,'F':1,'Li':1}; NC={'H':0,'Li':1}
def atom(z):
    mol=gto.M(atom=z,basis=bas,spin=SP[z],verbose=0); m=scf.UHF(mol).newton(); m.kernel(); d=np.array(m.make_rdm1()); k=dft.UKS(mol); k.grids.level=2; k.grids.build(); return m.e_tot,k._numint.nr_uks(mol,k.grids,',pbe',d)[1]
at=[atom(A),atom(B)] if dyn else None
for R in Rs:
    mol=gto.M(atom=f'{A} 0 0 0; {B} 0 0 {R}',basis=bas,verbose=0); m,u,st=starts(mol); fn=Functional(mol,dyn=False,level=1); S=mol.intor('int1e_ovlp'); best=None
    for k,C in st.items():
        e,C1,g=minimise(fn,orthonormalise(C,S),S)
        if best is None or e<best[0]: best=(e,C1,g,k)
    if dyn:
        f2=Functional(mol,dyn=True,level=1); e2,C2,g2=minimise(f2,best[1],S,maxiter=40); p=[float(x) for x in f2.energy(jnp.array(C2),parts=True)]; q=[float(x) for x in f2.energy(jnp.array(best[1]),parts=True)]; ev=27.2114; a0=at[0][0]+at[1][0]; a1=a0+at[0][1]+at[1][1]
        print(f'{A}{B} {bas} {R:4.2f} eV rel. atoms | RHF {(m.e_tot-a0)*ev:7.2f} | HF+static scf {(best[0]-a0)*ev:7.2f} | +dyn at static orbitals {(sum(q)-a1)*ev:7.2f} | full scf {(e2-a1)*ev:7.2f} (start {best[3]}, |g| {g2:.0e}) dyn {p[2]:.4f} atoms {a1-a0:.4f}',flush=True)
    else:
        nc=NC.get(A,1)+NC.get(B,1); no=mol.nelectron//2; mc=mcscf.CASCI(m,mol.nao-nc,(no-nc)*2); mc.fix_spin_(ss=0); mc.fcisolver.max_cycle=300; X=mc.kernel()[0]; e0=[float(fn.energy(jnp.array(orthonormalise(C,S)))) for C in st.values()]
        print(f'{A}{B} {bas} {R:4.2f} kcal/mol vs FCI | RHF {(m.e_tot-X)*627.5:6.1f} UHF {(u.e_tot-X)*627.5:6.1f} | at RHF orbitals {(e0[0]-X)*627.5:6.1f} | scf {(best[0]-X)*627.5:6.1f} (start {best[3]}, |g| {best[2]:.0e})',flush=True)
