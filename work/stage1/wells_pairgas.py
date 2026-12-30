"""Evaluate the independent pair-gas functional on closed-shell harmonic wells.

Basis and HF orbitals as in the reference closed-shell well construction
(spherical Gaussian shells s through g); the grid is the radial/angular grid
used for the descriptor integrals.  Also returns pointwise descriptors so that
the weight needed by the exact energy can be analysed.
"""
import numpy as np
from pyscf import gto, scf, dft
from pyscf.dft.gen_grid import MakeAngularGrid
from pairgas import PairTableJ, gas_epsilon, CX, KS, evaluate_mol


def build_well(ne, wp, wz, L=4, grid=True, rmax_factor=9.0, nr=60, nang=110):
    lo, hi = min(wp, wz) / 2, max(wp, wz) / 2
    bas = []
    for l, (a, b) in enumerate([(-2, 6), (-2, 5), (-2, 4), (-1, 4), (-1, 3)][:L + 1]):
        b2 = b + int(np.ceil(np.log(hi / lo) / np.log(1.9))) if hi > lo else b
        bas += [[l, [lo * 1.9 ** k, 1.0]] for k in range(a, b2)]
    mol = gto.M(atom='ghost-He 0 0 0', basis={'ghost-He': bas}, verbose=0)
    mol.nelectron = ne
    R = mol.intor('int1e_rr').reshape(3, 3, mol.nao, mol.nao)
    h = mol.intor('int1e_kin') + 0.5 * (wp ** 2 * (R[0, 0] + R[1, 1]) + wz ** 2 * R[2, 2])
    m = scf.RHF(mol)
    m.get_hcore = lambda *a: h
    m.energy_nuc = lambda *a: 0.0
    m.conv_tol = 1e-11
    m.init_guess = '1e'
    m.kernel()
    if not m.converged:
        m = scf.addons.remove_linear_dep_(m, 1e-8)
        m.kernel()
    C = m.mo_coeff[:, m.mo_occ > 0]
    r = w = None
    if grid:
        rmax = rmax_factor / np.sqrt(min(wp, wz))
        x, wx = np.polynomial.legendre.leggauss(nr)
        rr = 0.5 * rmax * (x + 1)
        wr = 0.5 * rmax * wx * rr * rr
        A = MakeAngularGrid(nang)
        r = (rr[:, None, None] * A[None, :, :3]).reshape(-1, 3)
        w = (wr[:, None] * A[None, :, 3] * 4 * np.pi).ravel()
    return dict(mol=mol, mf=m, h=h, C=C, r=r, w=w, ne=ne, wp=wp, wz=wz, L=L)


def eval_well(well, mu_list=(0.0, 0.4), ks=(1.5, 2.0, 3.0), PT=None, batch=300):
    if PT is None:
        PT = PairTableJ()
    res = evaluate_mol(well['mol'], well['C'], well['C'], well['r'], well['w'],
                       mu_list=mu_list, ks=ks, PT=PT, prune=None, batch=batch,
                       return_channels=True)
    return res
