"""L8: one electron has zero correlation (spin factor) and short-range PBE exchange
error against exact short-range exchange on the same one-electron density."""
import numpy as np, json
from pyscf import gto, scf, dft
import srxc
MU=0.4; KCAL=627.5095
def one_e(system, basis='aug-cc-pvqz', charge=0):
    mol=gto.M(atom=system, basis=basis, spin=1, charge=charge, verbose=0)
    mf=scf.UHF(mol); mf.kernel()
    if not mf.converged: mf=mf.newton(); mf.kernel()
    D=np.array(mf.make_rdm1())
    # exact short-range exchange = E_x(full) - E_x(lr)
    Kfull=mf.get_k(mol,D); Klr=mf.get_k(mol,D,omega=MU)
    Ex_full=-0.5*np.einsum('sij,sij',Kfull,D)
    Ex_lr=-0.5*np.einsum('sij,sij',Klr,D)
    Ex_sr_exact=Ex_full-Ex_lr
    g=dft.gen_grid.Grids(mol); g.level=3; g.build(); r,w=g.coords,g.weights
    C=mf.mo_coeff[0][:,mf.mo_occ[0]>0]
    ao4=mol.eval_gto('GTOval_sph_deriv1',r); o=ao4[0]@C
    n=(o*o).sum(1)  # one electron
    sg=sum((2.0*(o*(ao4[c]@C)).sum(1))**2 for c in (1,2,3))
    ex_dens=n*srxc.srx_pbe(2.0*n,4.0*sg,MU)
    Ex_sr_pbe=float(np.sum(w*ex_dens))
    return Ex_sr_exact,Ex_sr_pbe,float(mf.e_tot)
out={}
for lab,sys,ch in [('H','H 0 0 0',0),('He+','He 0 0 0',1)]:
    ex,pbe,ehf=one_e(sys,charge=ch); out[lab]=dict(exact=float(ex),pbe=float(pbe),err_kcal=float((pbe-ex)*KCAL))
    print(f'{lab}: exact {ex:.8f} pbe {pbe:.8f} err {1e3*(pbe-ex):.4f} mHa = {(pbe-ex)*KCAL:.4f} kcal/mol')
out['H2+']={}
for R in (1.0,1.4,2.0,3.0,4.0,6.0):
    ex,pbe,ehf=one_e(f'H 0 0 0;H 0 0 {R}',charge=1)
    out['H2+'][str(R)]=dict(exact=float(ex),pbe=float(pbe),err_kcal=float((pbe-ex)*KCAL))
    print(f'H2+ R {R}: err {(pbe-ex)*KCAL:+.4f} kcal/mol')
json.dump(out,open('l8_results.json','w'),indent=1)
