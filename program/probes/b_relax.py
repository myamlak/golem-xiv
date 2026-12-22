"""One-parameter orbital relaxation: orbitals from HF with a charge-transfer field lam*P_A added; the functional picks lam by minimum energy."""
from b_lib import *
def path(name,geo,basis,nc,Rs,lams):
    print(f'--- {name} {basis}: R | FCI | errors kcal/mol: RHF | functional at RHF orbitals | functional, orbitals relaxed (best field)',flush=True)
    for R in Rs:
        mol=gto.M(atom=geo(R),basis=basis,verbose=0); m=scf.RHF(mol); m.max_cycle=200; m.kernel(); S=mol.intor('int1e_ovlp'); h0=scf.hf.get_hcore(mol)
        no=mol.nelectron//2; mc=mcscf.CASCI(m,mol.nao-nc,(no-nc)*2); mc.fix_spin_(ss=0); mc.fcisolver.max_cycle=300; X=mc.kernel()[0]
        P=np.zeros_like(S); a,b=mol.aoslice_by_atom()[0][2:]; s=sq(S); P=s[:,a:b]@s[a:b]
        g=dft.gen_grid.Grids(mol); g.level=1; g.build(); H=m.e_tot; e0=H+static(mol,m,m.mo_coeff,nc,grid=g)[0]; best=(e0,0.); 
        for sg in(1,-1):
            dm=m.make_rdm1()
            for l in lams:
                k=scf.RHF(mol); k.get_hcore=lambda *a,l=l*sg:h0+l*P; k.max_cycle=200; k.level_shift=.2; k.kernel(dm); dm=k.make_rdm1(); E=m.energy_tot(dm=dm)+static(mol,m,k.mo_coeff,nc,grid=g)[0]
                if E<best[0]: best=(E,l*sg)
        print(f'{R:5.2f} {X:11.5f} | {(H-X)*627.5:7.1f} | {(e0-X)*627.5:7.1f} | {(best[0]-X)*627.5:7.1f} ({best[1]:+.2f})',flush=True)
di=lambda a,b:(lambda R:f'{a} 0 0 0; {b} 0 0 {R}')
if __name__=='__main__':
    L=np.r_[.03,.06,.1,.14,.18,.22,.27,.32,.38,.45,.55]
    J={'a':('LiH',di('Li','H'),'6-31g',0,[1.6,2.4,3.2,5],L),'b':('HF',di('F','H'),'sto-3g',1,[.92,1.4,2,3,5],L),'c':('CO',di('C','O'),'sto-3g',2,[1.13,1.5,2,3],L)}; path(*J[sys.argv[1]])
