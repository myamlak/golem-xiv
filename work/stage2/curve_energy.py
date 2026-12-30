"""Stage 2 molecular curve energy assembly scaffolding.

The total is the selected Stage 1 pair-gas short-range base at mu=0.4, k=2 plus the
two-channel long-range B expression evaluated with erf(mu r12)/r12 integrals.  No curve
campaign is run by this module; it exposes the component builders and the assembly rule
so that the fixed protocol can be plugged in when the owner freezes it.

Open protocol inputs (basis, core convention, active spaces, reference method, distance
grids, H2O paths) and the molecular local-potential/gap convention are deliberately not
defaulted here.
"""
from dataclasses import dataclass
import importlib.util
import pathlib
import sys
from types import SimpleNamespace

import numpy as np

_STAGE1 = pathlib.Path(__file__).resolve().parents[1] / 'stage1'
_STAGE2 = pathlib.Path(__file__).resolve().parent


def _load_stage1():
    if str(_STAGE1) not in sys.path:
        sys.path.insert(0, str(_STAGE1))
    if 'pairgas' in sys.modules:
        pg = sys.modules['pairgas']; srxc = sys.modules.get('srxc')
    else:
        import pairgas as pg
        import srxc
    if srxc is None:
        import srxc
    return pg, srxc


def _pairgas_table():
    pg, _ = _load_stage1()
    path = str(_STAGE1 / 'pair_table.csv')
    return pg, pg.PairTableJ(path=path)


def hf_energy_full(mol, C):
    """Full-interaction restricted determinant energy for occupied orbitals C."""
    from pyscf import scf
    C = np.asarray(C, float); D = 2.0 * C @ C.T
    h1 = mol.intor('int1e_kin') + mol.intor('int1e_nuc')
    J, K = scf.hf.get_jk(mol, D)
    return float(np.sum(D * h1) + 0.5 * np.sum(D * J)
                 - 0.25 * np.sum(D * K) + mol.energy_nuc())


def long_range_exchange_correction(mol, C, mu=0.4):
    """Return 1/4 Tr[(K_full - K_lr) D], the exact-exchange correction used in Stage 1."""
    from pyscf import scf
    C = np.asarray(C, float); D = 2.0 * C @ C.T
    _, K_full = scf.hf.get_jk(mol, D)
    _, K_lr = scf.hf.get_jk(mol, D, omega=mu)
    return float(0.25 * np.sum((K_full - K_lr) * D))


def _grid_density_gradient(mol, C, grid_level):
    from pyscf import dft
    g = dft.gen_grid.Grids(mol); g.level = grid_level; g.build()
    r, w = g.coords, g.weights
    ao = mol.eval_gto('GTOval_sph_deriv1', r)
    o = ao[0] @ C
    n = 2.0 * np.einsum('gi,gi->g', o, o)
    grad = np.stack([4.0 * np.einsum('gi,gi->g', o, ao[c] @ C) for c in (1, 2, 3)], axis=0)
    s = np.einsum('xg,xg->g', grad, grad)
    return r, w, ao, n, s


def short_range_pbe_exchange(mol, C, mu=0.4, grid_level=2):
    """Short-range PBE exchange energy for the closed-shell determinant C."""
    _, srxc = _load_stage1()
    _, w, _, n, s = _grid_density_gradient(mol, C, grid_level)
    n = np.maximum(n, 1e-13)
    return float(np.sum(w * n * srxc.srx_pbe(n, s, mu)))


def pairgas_short_range(mol, C, mu=0.4, grid_level=2, PT=None):
    """Selected pair-gas short-range correlation energy (k=2, mu=0.4) for C."""
    pg, pt = _pairgas_table() if PT is None else (_load_stage1()[0], PT)
    r, w, ao, n, s = _grid_density_gradient(mol, C, grid_level)
    out = pg.evaluate_mol(mol, np.asarray(C, float), np.asarray(C, float), r, w,
                          ao=ao, mu_list=(mu,), ks=(2.0,), PT=pt, prune=1e-7)
    return float(out[f'k2.0_{float(mu)}']), out


def base_energy_components(mol, C, mu=0.4, grid_level=2, PT=None):
    """Return the Stage 1 base energy components for a determinant C."""
    pg, pt = _pairgas_table() if PT is None else (_load_stage1()[0], PT)
    e_hf = hf_energy_full(mol, C)
    d_ex = long_range_exchange_correction(mol, C, mu=mu)
    e_xsr = short_range_pbe_exchange(mol, C, mu=mu, grid_level=grid_level)
    e_csr, raw = pairgas_short_range(mol, C, mu=mu, grid_level=grid_level, PT=pt)
    return dict(E_HF_full=e_hf, delta_E_x_lr=d_ex, E_x_sr_PBE=e_xsr,
                E_c_sr_pairgas=e_csr, E_base=e_hf + d_ex + e_xsr + e_csr,
                raw_pairgas=raw)


def long_range_ao_eri(mol, mu=0.4):
    """AO two-electron integrals of erf(mu r12)/r12."""
    with mol.with_range_coulomb(mu):
        return mol.intor('int2e')


def long_range_pair_matrices(mol, Ot, Vt, mu=0.4, g_ao=None):
    """Return K and J transition matrices built from long-range ERIs and weighted orbitals."""
    if g_ao is None:
        g_ao = long_range_ao_eri(mol, mu=mu)
    Ot = np.asarray(Ot, float); Vt = np.asarray(Vt, float)
    no, nv = Ot.shape[1], Vt.shape[1]; m = no * nv
    K = np.einsum('pqrs,pi,qb,rj,sa->iajb', g_ao, Ot, Vt, Ot, Vt, optimize=True).reshape(m, m)
    J = np.einsum('pqrs,pi,qa,rj,sb->iajb', g_ao, Ot, Vt, Ot, Vt, optimize=True).reshape(m, m)
    return K, J


def trace_from_gaps(M, f, gaps, omega=None, weight=None, floor=None):
    """Frequency trace for an explicit gap vector; mirrors the model harness convention."""
    from laws_stage2 import OMEGA, WEIGHT, GAP_DELTA
    omega = OMEGA if omega is None else omega
    weight = WEIGHT if weight is None else weight
    floor = GAP_DELTA if floor is None else floor
    M = 0.5 * (M + M.T); d = np.maximum(np.asarray(gaps, float), floor); t = 0.0
    for u, wq in zip(omega, weight):
        q = np.sqrt(2.0 * d / (d * d + u * u))
        t += wq * np.asarray(f(np.linalg.eigvalsh(q[:, None] * M * q)), float).sum()
    return float(t)


def b_energy_from_components(K, J, gaps, kind='two_channel', policy='clip',
                             active_mask=None, fragment_ids=None, delta=None):
    """Assemble E_B^lr from already-built K, J and transition gaps."""
    from laws_stage2 import GAP_DELTA, f_both, f_odd
    if policy == 'clip':
        d = np.maximum(np.asarray(gaps, float), GAP_DELTA)
    elif policy == 'shift':
        d = np.asarray(gaps, float).copy()
        if active_mask is None:
            active_mask = np.ones(d.shape, dtype=bool)
        else:
            active_mask = np.asarray(active_mask, dtype=bool)
        if fragment_ids is None:
            fragment_ids = np.zeros(d.shape, dtype=int)
        else:
            fragment_ids = np.asarray(fragment_ids, dtype=int)
        for frag in sorted(set(fragment_ids[active_mask & (fragment_ids >= 0)].tolist())):
            m = active_mask & (fragment_ids == frag)
            if np.any(m):
                kappa = max(0.0, GAP_DELTA - float(d[m].min()))
                d[m] += kappa
        d = np.maximum(d, GAP_DELTA)
    else:
        raise ValueError(policy)
    if kind == 'spin':
        return trace_from_gaps(K, f_odd, d)
    if kind == 'two_channel':
        return 0.75 * trace_from_gaps(K, f_both, d) + 0.25 * trace_from_gaps(2.0 * J - K, f_both, d)
    raise ValueError(kind)


def valence_bond_flow(P, atom_ranges, floor=1e-7):
    """Bond-flow factor L for a symmetric valence density P and orbital ranges per atom."""
    n = P.shape[0]; site = np.empty(n, dtype=int)
    for a, (start, count) in enumerate(atom_ranges):
        site[start:start + count] = a
    from gradient import bond_flow_from_P
    return bond_flow_from_P(np.asarray(P, float), site, floor=floor)


@dataclass
class CurveProtocol:
    """Protocol fields that must be frozen by the owner before a curve run."""
    basis: str
    core_convention: str
    active_spaces: dict
    reference_method: str
    distances: dict
    h2o_paths: tuple
    mu: float = 0.4
    pairgas_k: int = 2


CURVE_COLUMNS = (
    'distance', 'E_HF_full', 'delta_E_x_lr', 'E_x_sr_PBE', 'E_c_sr_pairgas', 'E_base',
    'E_B_spin_odd_lr', 'E_B_spin_even_lr', 'E_B_charge_lr', 'E_B_two_channel_lr',
    'E_total_stage2', 'E_reference', 'E_reference_asymptote',
)


def stage2_total_from_parts(base_components, E_B_spin_odd=None,
                            E_B_spin_even=None, E_B_charge=None,
                            E_B_two_channel=None):
    """Combine the Stage 1 base with the defined B components.

    E_B_spin_odd is a standalone flow_spin comparator. The two-channel total
    is ALWAYS 0.75*trace(K,f_both) + 0.25*trace(2J-K,f_both).
    """
    if E_B_two_channel is None:
        if E_B_spin_even is None or E_B_charge is None:
            raise ValueError('two-channel assembly requires E_B_spin_even and E_B_charge')
        E_B_two_channel = 0.75*float(E_B_spin_even) + 0.25*float(E_B_charge)
    return dict(E_base=float(base_components['E_base']),
                E_B_spin_odd_lr=None if E_B_spin_odd is None else float(E_B_spin_odd),
                E_B_spin_even_lr=None if E_B_spin_even is None else float(E_B_spin_even),
                E_B_charge_lr=None if E_B_charge is None else float(E_B_charge),
                E_B_two_channel_lr=float(E_B_two_channel),
                E_total_stage2=float(base_components['E_base']) + float(E_B_two_channel))
