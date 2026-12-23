"""Selected-CI full-CI check of the four-electron cigar in Gaussian shells.

For L = 2 the full expansion fits the memory budget; the selected-CI
variational space is grown from the RHF determinant until the energy is
converged to the requested thresholds.
"""
import sys, json, time
import numpy as np
from pyscf import gto, scf, cc, ao2mo, fci
from well_gaussian import build_mol


def run(ne, wp, wz, L, select_cutoff=1e-3, ci_coeff_cutoff=1e-3,
        conv_tol=1e-8, max_cycle=100, verbose=0):
    t0 = time.time()
    mol, h = build_mol(ne, wp, wz, L)
    m = scf.RHF(mol)
    m.get_hcore = lambda *a: h
    m.energy_nuc = lambda *a: 0.0
    m.conv_tol = 1e-11
    m.init_guess = '1e'
    m.kernel()
    if not m.converged:
        m = scf.addons.remove_linear_dep_(m, 1e-8)
        m.kernel()
    C = m.mo_coeff
    h1 = C.T @ h @ C
    eri = ao2mo.full(mol, C)
    e_hf = float(m.e_tot)
    t_eri = time.time() - t0
    res = dict(ne=ne, wp=wp, wz=wz, L=L, nao=int(mol.nao), E_HF=e_hf,
               select_cutoff=select_cutoff, ci_coeff_cutoff=ci_coeff_cutoff,
               t_setup=time.time() - t0, t_eri=t_eri, ok=bool(m.converged))
    t1 = time.time()
    e, ci = fci.selected_ci.kernel(h1, eri, mol.nao, (ne // 2, ne // 2),
                                   verbose=verbose, conv_tol=conv_tol,
                                   max_cycle=max_cycle, select_cutoff=select_cutoff,
                                   ci_coeff_cutoff=ci_coeff_cutoff)
    res['E_sci'] = float(e + m.energy_nuc())
    res['Ec_sci_mHa'] = float(-1e3 * (res['E_sci'] - e_hf))
    res['t_sci'] = time.time() - t1
    res['t_total'] = time.time() - t0
    return res


if __name__ == '__main__':
    L = int(sys.argv[1]); wp = float(sys.argv[2]); wz = float(sys.argv[3])
    sc = float(sys.argv[4]) if len(sys.argv) > 4 else 1e-3
    cc_ = float(sys.argv[5]) if len(sys.argv) > 5 else 1e-3
    out = sys.argv[6] if len(sys.argv) > 6 else f'sci_L{L}.json'
    if sc == cc_:
        r = run(4, wp, wz, L, select_cutoff=sc, ci_coeff_cutoff=cc_)
    else:
        r = run(4, wp, wz, L, select_cutoff=sc, ci_coeff_cutoff=cc_)
    print(json.dumps(r), flush=True)
    old = {}
    try:
        old = json.load(open(out))
    except Exception:
        pass
    old[f'L{L}_wp{wp}_wz{wz}_s{sc}_c{cc_}'] = r
    json.dump(old, open(out, 'w'), indent=1)
