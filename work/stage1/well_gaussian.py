"""Gaussian spherical-shell harmonic-well reference calculation (CCSD(T))."""
import numpy as np
from pyscf import gto, scf, cc


def build_well_basis(wp, wz, L):
    lo, hi = min(wp, wz) / 2, max(wp, wz) / 2
    bas = []
    for l, (a, b) in enumerate([(-2, 6), (-2, 5), (-2, 4), (-1, 4), (-1, 3)][:L + 1]):
        b2 = b + int(np.ceil(np.log(hi / lo) / np.log(1.9))) if hi > lo else b
        bas += [[l, [lo * 1.9 ** k, 1.0]] for k in range(a, b2)]
    return bas


def build_mol(ne, wp, wz, L):
    bas = build_well_basis(wp, wz, L)
    mol = gto.M(atom='ghost-He 0 0 0', basis={'ghost-He': bas}, verbose=0)
    mol.nelectron = ne
    R = mol.intor('int1e_rr').reshape(3, 3, mol.nao, mol.nao)
    h = mol.intor('int1e_kin') + 0.5 * (wp ** 2 * (R[0, 0] + R[1, 1]) + wz ** 2 * R[2, 2])
    return mol, h


def run_ccsd(ne, wp, wz, L):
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
    c = cc.CCSD(m)
    c.conv_tol = 1e-9
    c.max_cycle = 150
    c.kernel()
    et = c.ccsd_t() if ne > 2 else 0.0
    return dict(nao=int(mol.nao), E_HF=float(m.e_tot), e_ccsd=float(c.e_corr),
                e_t=float(et), e_corr=float(c.e_corr + et),
                ok=bool(m.converged and c.converged), mol=mol, mf=m)
