#!/usr/bin/env python3
"""Frozen Stage 2 molecular curve protocol and finite-difference driver."""
from dataclasses import dataclass
from functools import lru_cache
import argparse, csv, json, math, pathlib
import numpy as np
from scipy.optimize import minimize

import laws_stage2 as s2
import curve_energy as ce
import relax_stage2 as rs

BASIS = 'aug-cc-pVTZ'
MU = 0.40
PAIRGAS_K = 2.0
GRID_LEVEL = 4
GAP_DELTA = 2.0e-3

DIATOMIC = {
    'H2':  ('H', 'H', [0.50,0.60,0.68,0.7414,0.80,0.90,1.05,1.25,1.60,2.10,3.00,4.00]),
    'LiH': ('Li','H', [1.00,1.20,1.40,1.595,1.80,2.10,2.50,3.20,4.20,5.50,7.00,9.00]),
    'LiF': ('Li','F', [1.10,1.25,1.40,1.564,1.80,2.10,2.60,3.30,4.50,6.00,7.50,10.00]),
    'HF':  ('H','F', [0.65,0.75,0.85,0.917,1.00,1.15,1.40,1.80,2.40,3.20,4.20,5.00]),
    'N2':  ('N','N', [0.75,0.90,1.00,1.098,1.20,1.35,1.60,1.90,2.30,2.80,3.40,4.00]),
}
WATER_R = [0.70,0.80,0.90,0.9572,1.05,1.15,1.30,1.50,1.80,2.20,3.00,4.00]
ACTIVE = {
    'H2':  dict(ncore=0, ncas=2, nelecas=2),
    'LiH': dict(ncore=1, ncas=2, nelecas=2),
    'LiF': dict(ncore=2, ncas=5, nelecas=8),
    'HF':  dict(ncore=1, ncas=5, nelecas=8),
    'N2':  dict(ncore=2, ncas=8, nelecas=10),
    'H2O': dict(ncore=1, ncas=6, nelecas=8),
}


@dataclass
class MolecularContext:
    mol: object
    mf: object
    model: object
    core_ao: np.ndarray
    active_ao: np.ndarray
    pair_table: object
    grid_r: np.ndarray
    grid_w: np.ndarray
    ao_deriv: np.ndarray
    eri_lr_active: np.ndarray
    reference_energy: float
    reference_converged: bool
    geometry: dict


def _make_geometry(name, coordinate, path=None):
    from pyscf import gto
    if name != 'H2O':
        a, b, _ = DIATOMIC[name]
        atom = f'{a} 0 0 0; {b} 0 0 {float(coordinate):.12f}'
    else:
        if path == 'symmetric':
            r1 = r2 = float(coordinate)
        elif path == 'one-bond':
            r1, r2 = float(coordinate), 0.9572
        else:
            raise ValueError(f'unknown H2O path {path!r}')
        theta = math.radians(104.5)
        atom = (f'O 0 0 0; H {r1:.12f} 0 0; '
                f'H {r2*math.cos(theta):.12f} {r2*math.sin(theta):.12f} 0')
    mol = gto.M(atom=atom, unit='Angstrom', basis=BASIS, charge=0, spin=0,
                symmetry=False, verbose=0)
    return mol


def _spin_pair(nelecas, spin):
    if (nelecas + spin) % 2 or (nelecas - spin) % 2:
        raise ValueError('active electron count and spin have inconsistent parity')
    return ((nelecas + spin)//2, (nelecas - spin)//2)


def _cas_nevpt_energy(mol, ncore, ncas, nelecas, spin=0, mf=None):
    """Return (CASSCF total, SC-NEVPT2 total, corr, converged) or raise."""
    from pyscf import scf, mcscf, mrpt
    if mf is None:
        mf = (scf.RHF(mol) if spin == 0 else scf.ROHF(mol))
        mf.conv_tol = 1.0e-11
        mf.max_cycle = 200
        mf.kernel()
        if not mf.converged:
            raise RuntimeError(f'SCF did not converge: {mol.atom}\n')
    if int(nelecas) == 1 and int(ncas) == 1:
        # Single active electron in one orbital: the CASSCF energy is the ROHF
        # energy and there is no active-space SC-NEVPT2 correlation.
        if not mf.converged:
            raise RuntimeError('SCF did not converge for one-electron CAS(1,1)')
        return float(mf.e_tot), float(mf.e_tot), 0.0, True
    mc = mcscf.CASSCF(mf, int(ncas), _spin_pair(int(nelecas), int(spin)),
                       ncore=int(ncore))
    mc.conv_tol = 1.0e-9
    mc.max_cycle_macro = 100
    mc.kernel()
    if not mc.converged:
        raise RuntimeError('CASSCF did not converge')
    corr = float(mrpt.NEVPT(mc).kernel())
    return float(mc.e_tot), float(mc.e_tot + corr), corr, True


def _reference_energy(mol, name, mf=None):
    spec = ACTIVE[name]
    return _cas_nevpt_energy(mol, spec['ncore'], spec['ncas'], spec['nelecas'],
                             spin=0, mf=mf)[1]


@lru_cache(maxsize=None)
def _atom_fragment_energy(atom, spin, ncore, ncas, nelecas):
    from pyscf import gto, scf
    mol = gto.M(atom=f'{atom} 0 0 0', unit='Angstrom', basis=BASIS,
                charge=0, spin=int(spin), symmetry=False, verbose=0)
    mf = (scf.RHF(mol) if spin == 0 else scf.ROHF(mol))
    mf.conv_tol = 1.0e-11
    mf.max_cycle = 200
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f'{atom} asymptote SCF did not converge')
    return _cas_nevpt_energy(mol, ncore, ncas, nelecas, spin=spin, mf=mf)[1]


@lru_cache(maxsize=1)
def _oh_fragment_energy():
    from pyscf import gto, scf
    mol = gto.M(atom='O 0 0 0; H 0 0 0.9572', unit='Angstrom', basis=BASIS,
                charge=0, spin=1, symmetry=False, verbose=0)
    mf = scf.ROHF(mol); mf.conv_tol = 1.0e-11; mf.max_cycle = 200; mf.kernel()
    if not mf.converged:
        raise RuntimeError('OH asymptote SCF did not converge')
    return _cas_nevpt_energy(mol, 1, 5, 7, spin=1, mf=mf)[1]


def _asymptote_fragments(name, path=None):
    """Return the isolated-fragment reference components for one curve path."""
    # Each tuple is (atom, spin=Nalpha-Nbeta, ncore, ncas, nelecas).
    atoms = {
        'H2': [('H',1,0,1,1), ('H',1,0,1,1)],
        'LiH': [('Li',1,1,1,1), ('H',1,0,1,1)],
        'LiF': [('Li',1,1,1,1), ('F',1,1,4,7)],
        'HF': [('H',1,0,1,1), ('F',1,1,4,7)],
        'N2': [('N',3,1,4,5), ('N',3,1,4,5)],
        'H2O': None,
    }
    if name == 'H2O' and path == 'one-bond':
        return [dict(label='OH', spin=1, ncore=1, ncas=5, nelecas=7,
                     energy=float(_oh_fragment_energy())),
                dict(label='H', spin=1, ncore=0, ncas=1, nelecas=1,
                     energy=float(_atom_fragment_energy('H',1,0,1,1)))]
    if name == 'H2O':
        parts = [('O',2,1,4,6), ('H',1,0,1,1), ('H',1,0,1,1)]
    else:
        parts = atoms[name]
    out = []
    for atom, spin, ncore, ncas, nelecas in parts:
        out.append(dict(label=atom, spin=int(spin), ncore=int(ncore),
                        ncas=int(ncas), nelecas=int(nelecas),
                        energy=float(_atom_fragment_energy(
                            atom, int(spin), int(ncore), int(ncas), int(nelecas)))))
    return out


@lru_cache(maxsize=None)
def _asymptote(name, path=None):
    return float(sum(x['energy'] for x in _asymptote_fragments(name, path)))


def _eri_active(mol, C, omega=None):
    """Transform directly to the small active space; never form an AO nao^4 tensor."""
    from pyscf import ao2mo
    if omega is None:
        packed = ao2mo.kernel(mol, C)
    else:
        with mol.with_range_coulomb(float(omega)):
            packed = ao2mo.kernel(mol, C)
    n = C.shape[1]
    return np.asarray(ao2mo.restore(1, packed, n), dtype=float).reshape(n,n,n,n)


def _active_site_info(mol, C):
    labels = np.asarray([row[0] for row in mol.ao_labels(fmt=None)], dtype=int)
    S = mol.intor('int1e_ovlp')
    SC = S @ C
    pop = np.zeros((mol.natm, C.shape[1]), dtype=float)
    for atom in range(mol.natm):
        mask = labels == atom
        pop[atom] = np.einsum('mi,mi->i', C[mask], SC[mask])
    site = np.argmax(pop, axis=0).astype(int)
    ambiguous = np.zeros(C.shape[1], dtype=bool)
    if mol.natm > 1:
        second = np.partition(pop, -2, axis=0)[-2]
        top = pop[site, np.arange(C.shape[1])]
        ambiguous = (top - second) <= 1.0e-8
    return site, pop, ambiguous


def _build_active_model(mol, mf, name, shared=True, basis=None, active_spec=None,
                        mu=MU):
    from pyscf import lo, scf
    spec = ACTIVE[name] if active_spec is None else active_spec
    ncore, ncas, nelecas = spec['ncore'], spec['ncas'], spec['nelecas']
    Ccore = np.asarray(mf.mo_coeff[:, :ncore], float)
    Cact0 = np.asarray(mf.mo_coeff[:, ncore:ncore+ncas], float)
    if Cact0.shape[1] != ncas:
        raise RuntimeError(f'{name}: insufficient MOs for CAS({nelecas},{ncas})')
    # Localise only within the valence active subspace. This preserves its span.
    # Use the BFGS maximiser: PySCF's default CIAH path can remain at a symmetric
    # canonical stationary point (for example H2), which would leave site labels
    # tied and switch the bond-flow weight off.
    loc = lo.PipekMezey(mol, Cact0)
    loc.algorithm = 'bfgs'
    Cact = np.asarray(loc.kernel(), float)
    h_ao = mf.get_hcore(mol)
    if ncore:
        Pcore = Ccore @ Ccore.T
        Jc, Kc = scf.hf.get_jk(mol, Pcore)
        h_eff_ao = h_ao + 2.0*Jc - Kc
        Ecore = (mol.energy_nuc()
                 + 2.0*np.einsum('ij,ji', Pcore, h_ao)
                 + 2.0*np.einsum('ij,ji', Pcore, Jc)
                 - np.einsum('ij,ji', Pcore, Kc))
    else:
        h_eff_ao = h_ao
        Ecore = float(mol.energy_nuc())
    h_eff = Cact.T @ h_eff_ao @ Cact
    g_full = _eri_active(mol, Cact)
    g_lr = _eri_active(mol, Cact, omega=mu)
    site, pop, ambiguous = _active_site_info(mol, Cact)
    model = s2.Model(h_eff, g_full, site, nelecas,
                     info=dict(molecule=name, ncore=ncore, ncas=ncas,
                               nelecas=nelecas, Ecore=float(Ecore),
                               active_atom_populations=pop.tolist(),
                               active_centre_labels=site.tolist(),
                               active_centre_ambiguous=ambiguous.tolist()),
                     fragment_of_site=np.arange(mol.natm, dtype=int),
                     bond_edges=tuple((a,b) for a in range(mol.natm)
                                      for b in range(a+1,mol.natm)))
    # Model.prepare() reads the harness exchange-average setting. Resolve it explicitly
    # for this build; never let a previous curve/control run leak the global choice.
    old_shared = s2.SHARED_EXCHANGE
    s2.SHARED_EXCHANGE = bool(shared)
    try:
        prepared = model.prepare()
    finally:
        s2.SHARED_EXCHANGE = old_shared
    if not prepared:
        raise RuntimeError(f'{name}: frozen-core active RHF did not converge')
    return model, Ccore, Cact, g_lr, float(Ecore)


def _base_cache(mol):
    from pyscf import dft
    pg, PT = ce._pairgas_table()
    grids = dft.gen_grid.Grids(mol)
    grids.level = GRID_LEVEL
    grids.build()
    r, w = np.asarray(grids.coords), np.asarray(grids.weights)
    ao = np.asarray(mol.eval_gto('GTOval_sph_deriv1', r))
    h1 = mol.intor('int1e_kin') + mol.intor('int1e_nuc')
    return dict(pg=pg, PT=PT, r=r, w=w, ao=ao, h1=h1)


def _base_parts(mol, Cocc, cache):
    """Cached-grid form of the exact Stage 1 base assembly."""
    from pyscf import scf
    Cocc = np.asarray(Cocc, float)
    D = 2.0 * Cocc @ Cocc.T
    h1 = cache['h1']
    J, K = scf.hf.get_jk(mol, D)
    e_hf = float(np.einsum('ij,ji', D, h1) + 0.5*np.einsum('ij,ji', D, J)
                   - 0.25*np.einsum('ij,ji', D, K) + mol.energy_nuc())
    with mol.with_range_coulomb(MU):
        _, Klr = scf.hf.get_jk(mol, D, hermi=1)
    d_ex = float(0.25*np.einsum('ij,ji', K-Klr, D))

    ao, r, w = cache['ao'], cache['r'], cache['w']
    o = ao[0] @ Cocc
    n = 2.0*np.einsum('gi,gi->g', o, o)
    grad = np.stack([4.0*np.einsum('gi,gi->g', o, ao[k] @ Cocc)
                     for k in (1,2,3)], axis=0)
    sigma = np.einsum('xg,xg->g', grad, grad)
    n_safe = np.maximum(n, 1.0e-13)
    _, srxc = ce._load_stage1()
    exsr = float(np.sum(w*n_safe*srxc.srx_pbe(n_safe, sigma, MU)))
    pair = cache['pg'].evaluate_mol(
        mol, Cocc, Cocc, r, w, ao=ao, mu_list=(MU,), ks=(PAIRGAS_K,),
        PT=cache['PT'], prune=1.0e-7)
    ecsr = float(pair[f'k{PAIRGAS_K}_{MU}'])
    return dict(E_HF_full=e_hf, delta_E_x_lr=d_ex, E_x_sr_PBE=exsr,
                E_c_sr_pairgas=ecsr,
                E_base=e_hf+d_ex+exsr+ecsr)


def _column_centres(model):
    site_frag = np.asarray(model.fragment_of_site, int)[np.asarray(model.site, int)]
    nfrag = int(site_frag.max()) + 1 if site_frag.size else 1
    def col_info(C):
        out = np.empty(C.shape[1], dtype=int)
        pop = np.zeros((C.shape[1], nfrag), dtype=float)
        for k in range(C.shape[1]):
            np.add.at(pop[k], site_frag, C[:, k]**2)
            out[k] = int(np.argmax(pop[k]))
        ambiguous = np.zeros(C.shape[1], dtype=bool)
        if nfrag > 1:
            second = np.partition(pop, -2, axis=1)[:, -2]
            top = pop[np.arange(C.shape[1]), out]
            ambiguous = (top - second) <= 1.0e-8
        return out, ambiguous, pop
    fo, ao, po = col_info(model.occ)
    fv, av, pv = col_info(model.virt)
    channels = np.asarray([(int(fo[i]), int(fv[a]))
                           for i in range(len(fo)) for a in range(len(fv))], dtype=int)
    diag = dict(occ_centres=[int(x) for x in fo],
                virt_centres=[int(x) for x in fv],
                occ_atom_populations=po.tolist(),
                virt_atom_populations=pv.tolist(),
                occ_centre_ambiguous=ao.tolist(),
                virt_centre_ambiguous=av.tolist(),
                channel_assignment_ambiguous=bool(np.any(ao) or np.any(av)
                                                  or np.any(model.info.get('active_centre_ambiguous', []))))
    return channels, diag


def _channel_shift(raw, active, channels, policy):
    from laws_stage2 import GAP_DELTA
    raw = np.asarray(raw, float)
    d = raw.copy()
    if policy == 'clip':
        return np.maximum(d, GAP_DELTA)
    if policy != 'shift':
        raise ValueError(policy)
    active = np.asarray(active, bool)
    channels = np.asarray(channels, int)
    if channels.shape != (raw.size, 2) or active.shape != raw.shape:
        raise ValueError('transition channel shape mismatch')
    for pair in sorted({tuple(x) for x in channels[active]}):
        m = active & (channels[:,0] == pair[0]) & (channels[:,1] == pair[1])
        if np.any(m):
            d[m] += max(0.0, GAP_DELTA - float(d[m].min()))
    return np.maximum(d, GAP_DELTA)


def _b_components(model, Cdet, g_lr, shared, policy):
    from laws_stage2 import (bond_flow, _active_transition_mask, f_odd, f_both)
    m = model.with_orbitals(Cdet, shared=shared)
    L = bond_flow(m)
    O, V = L @ m.occ, L @ m.virt
    K = np.einsum('pqrs,pi,qb,rj,sa->iajb', g_lr, O,V,O,V, optimize=True).reshape(len(m.gaps),-1)
    J = np.einsum('pqrs,pi,qa,rj,sb->iajb', g_lr, O,V,O,V, optimize=True).reshape(len(m.gaps),-1)
    spin_active = _active_transition_mask(K, None, 'spin')
    two_active = _active_transition_mask(K, J, 'two_channel')
    channels, centre_diag = _column_centres(m)
    d_spin = _channel_shift(m.raw_gaps, spin_active, channels, policy)
    d_two = _channel_shift(m.raw_gaps, two_active, channels, policy)
    from curve_energy import trace_from_gaps
    eb_odd = trace_from_gaps(K, f_odd, d_spin)
    eb_spin_even = trace_from_gaps(K, f_both, d_two)
    eb_charge = trace_from_gaps(2.0*J-K, f_both, d_two)
    eb_two = 0.75*eb_spin_even + 0.25*eb_charge
    return m, dict(E_B_spin_odd_lr=float(eb_odd),
                   E_B_spin_even_lr=float(eb_spin_even),
                   E_B_charge_lr=float(eb_charge),
                   E_B_two_channel_lr=float(eb_two),
                   raw_min_gap=float(np.min(m.raw_gaps)),
                   shifted_min_gap=float(np.min(d_two)),
                   kappa_channels=int(len({tuple(x) for x in channels[two_active]})),
                   active_spin=int(spin_active.sum()), active_two_channel=int(two_active.sum()),
                   transition_centres=channels.tolist(),
                   centre_diagnostics=centre_diag)


def _cayley(C0, x, nocc):
    n = C0.shape[0]
    X = np.zeros((n,n), float)
    X[nocc:,:nocc] = np.asarray(x).reshape(n-nocc,nocc)
    X -= X.T
    return C0 @ np.linalg.solve(np.eye(n)-0.5*X, np.eye(n)+0.5*X)


def _full_occupied(Ccore, Cact, Cdet, nocc):
    Ca = Cact @ Cdet[:,:nocc]
    return np.column_stack((Ccore, Ca))


def _eval_active(mol, model, Ccore, Cact, g_lr, cache, Cdet, shared, policy):
    nocc = model.nel//2
    Cocc = _full_occupied(Ccore, Cact, Cdet, nocc)
    base = _base_parts(mol, Cocc, cache)
    _, b = _b_components(model, Cdet, g_lr, shared, policy)
    return base, b, float(base['E_base'] + b['E_B_two_channel_lr'])


def _optimise_start(mol, model, Ccore, Cact, g_lr, cache, C0,
                    start_name, shared, policy, maxiter=150):
    nocc = model.nel//2
    x0 = np.zeros((model.h.shape[0]-nocc)*nocc, float)
    evaluations = 0
    def objective(x):
        nonlocal evaluations
        evaluations += 1
        Cdet = _cayley(C0, x, nocc)
        return _eval_active(mol, model, Ccore, Cact, g_lr, cache,
                            Cdet, shared, policy)[2]
    result = minimize(objective, x0, method='BFGS',
                      options=dict(maxiter=int(maxiter), gtol=1.0e-5,
                                   finite_diff_rel_step=2.0e-5, disp=False))
    Cdet = _cayley(C0, result.x, nocc)
    base, b, total = _eval_active(mol, model, Ccore, Cact, g_lr, cache,
                                  Cdet, shared, policy)
    grad_inf = float(np.max(np.abs(result.jac))) if result.jac is not None else float('nan')
    # Numerical convergence is explicitly qualified, not inferred from result.success alone.
    converged = bool(result.success and np.isfinite(total) and np.isfinite(grad_inf)
                     and grad_inf <= 1.0e-4)
    return dict(start_name=start_name, success=bool(result.success), converged=converged,
                termination=str(result.message), iterations=int(result.nit),
                evaluations=int(evaluations), gradient_inf=grad_inf,
                energy_base=base, B=b, energy_total_stage2=float(total),
                C_active=Cdet)


def _start_orbitals(model, shared):
    if model.occ is None and not model.prepare():
        raise RuntimeError('active-space HF prepare failed')
    C_hf = np.column_stack((model.occ, model.virt))
    # Option A from relax_stage2: a fixed site-parity field only seeds the start;
    # hf_from_start reconverges on the original (unbiased) active Hamiltonian.
    bs = rs.spatial_broken_symmetry_start(model, lam=0.5, shared=shared)
    return [('hf', C_hf, True),
            ('broken_symmetry', bs['C'], bool(bs['converged']))]


def run_point(name, coordinate, path=None, shared=True, policy='shift', maxiter=150):
    from pyscf import scf
    mol = _make_geometry(name, coordinate, path)
    mf = scf.RHF(mol); mf.conv_tol=1.0e-11; mf.max_cycle=200; mf.kernel()
    if not mf.converged:
        return dict(ok=False, failure='rhf_not_converged', molecule=name,
                    path=path, coordinate=float(coordinate), geometry=mol.atom)
    spec = ACTIVE[name]
    ref_cas, ref, ref_corr, _ref_conv = _cas_nevpt_energy(
        mol, spec['ncore'], spec['ncas'], spec['nelecas'], spin=0, mf=mf)
    ref_asym_fragments = _asymptote_fragments(name, path)
    ref_asym = _asymptote(name, path)  # cached by curve/path; fragments are not recalculated per point
    model, Ccore, Cact, g_lr, Ecore = _build_active_model(
        mol, mf, name, shared=shared)
    cache = _base_cache(mol)
    starts = _start_orbitals(model, shared)
    rows = []
    for row in starts:
        start_name, C0, start_ok = row[:3]
        if not start_ok:
            rows.append(dict(start_name=start_name, converged=False,
                             termination='start_not_converged'))
            continue
        opt = _optimise_start(mol, model, Ccore, Cact, g_lr, cache, C0,
                              start_name, shared, policy, maxiter=maxiter)
        rows.append({k:v for k,v in opt.items() if k != 'C_active'})
    good = [r for r in rows if r.get('converged')]
    selected = min(good, key=lambda r:r['energy_total_stage2']) if good else None
    # The HF determinant is a separate, unrelaxed point; do not replace it by the
    # lower of the two start records.
    Chf = np.column_stack((model.occ, model.virt))
    base_hf, b_hf, total_hf = _eval_active(mol, model, Ccore, Cact, g_lr,
                                          cache, Chf, shared, policy)
    all_b = [b_hf] + [r.get('B', {}) for r in rows if r.get('B')]
    channel_ambiguous = bool(
        np.any(model.info.get('active_centre_ambiguous', []))
        or any(b.get('centre_diagnostics', {}).get('channel_assignment_ambiguous', False)
               for b in all_b))
    return dict(ok=True, molecule=name, path=path, coordinate=float(coordinate),
                geometry=mol.atom, basis=BASIS, mu=MU, pairgas_k=PAIRGAS_K,
                grid_level=GRID_LEVEL, active_space=ACTIVE[name], ncore=ACTIVE[name]['ncore'],
                Ecore_active_reduction=float(Ecore),
                active_atom_populations=model.info.get('active_atom_populations'),
                active_centre_labels=model.info.get('active_centre_labels'),
                active_centre_ambiguous=model.info.get('active_centre_ambiguous'),
                channel_assignment_ambiguous=channel_ambiguous,
                E_reference=float(ref), E_reference_cas=float(ref_cas),
                E_reference_corr=float(ref_corr),
                E_reference_asymptote=float(ref_asym),
                asymptote_fragments=ref_asym_fragments,
                hf=dict(base=base_hf, B=b_hf, E_total_stage2=float(total_hf)),
                starts=rows, selected_start=None if selected is None else selected['start_name'],
                selected=None if selected is None else selected,
                n_converged=len(good), n_starts=len(rows),
                relaxation_gradient='finite_difference_full_energy_preliminary')


def _curve_points():
    for name, (_, _, distances) in DIATOMIC.items():
        for r in distances:
            yield name, r, None
    for path in ('symmetric','one-bond'):
        for r in WATER_R:
            yield 'H2O', r, path


def run_curves(outdir, shared=True, policy='shift', maxiter=150, names=None):
    outdir = pathlib.Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    names = None if names is None else set(names)
    records = []
    for name, coordinate, path in _curve_points():
        if names is not None and name not in names:
            continue
        try:
            row = run_point(name, coordinate, path, shared, policy, maxiter)
        except Exception as exc:
            try:
                geom = _make_geometry(name, coordinate, path).atom
            except Exception:
                geom = None
            row = dict(ok=False, molecule=name, path=path, coordinate=float(coordinate),
                       geometry=geom, failure=f'{type(exc).__name__}: {exc}')
        records.append(row)
        print(name, path or '-', coordinate,
              'OK' if row.get('ok') else 'FAILED',
              'selected='+str(row.get('selected_start')), flush=True)
    with open(outdir/'stage2_curves.json','w') as f:
        json.dump(records, f, indent=2, default=float)
    # One row per geometry; nested start diagnostics remain in JSON.
    cols = ['molecule','path','coordinate','ok','failure','E_reference',
            'E_reference_asymptote','E_HF_full_HF','delta_E_x_lr_HF',
            'E_x_sr_PBE_HF','E_c_sr_pairgas_HF','E_base_HF',
            'E_B_spin_odd_HF','E_B_spin_even_HF','E_B_charge_HF',
            'E_B_two_channel_HF','E_total_stage2_HF','selected_start',
            'E_HF_full_opt','delta_E_x_lr_opt','E_x_sr_PBE_opt',
            'E_c_sr_pairgas_opt','E_base_opt','E_B_spin_odd_opt',
            'E_B_spin_even_opt','E_B_charge_opt','E_B_two_channel_opt',
            'E_total_stage2_opt']
    with open(outdir/'stage2_curves.csv','w',newline='') as f:
        w=csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for rec in records:
            hf=rec.get('hf',{}); base=hf.get('base',{}); b=hf.get('B',{})
            sel=rec.get('selected') or {}; obase=sel.get('energy_base',{}); ob=sel.get('B',{})
            row=dict(molecule=rec.get('molecule'),path=rec.get('path'),
                     coordinate=rec.get('coordinate'),ok=rec.get('ok'),
                     failure=rec.get('failure'),E_reference=rec.get('E_reference'),
                     E_reference_asymptote=rec.get('E_reference_asymptote'),
                     selected_start=rec.get('selected_start'))
            for key in ('E_HF_full','delta_E_x_lr','E_x_sr_PBE','E_c_sr_pairgas','E_base'):
                row[key+'_HF']=base.get(key)
                row[key+'_opt']=obase.get(key)
            for key in ('E_B_spin_odd_lr','E_B_spin_even_lr','E_B_charge_lr','E_B_two_channel_lr'):
                row[key.replace('_lr','')+'_HF']=b.get(key)
                row[key.replace('_lr','')+'_opt']=ob.get(key)
            row['E_total_stage2_HF']=hf.get('E_total_stage2')
            row['E_total_stage2_opt']=sel.get('energy_total_stage2')
            w.writerow(row)
    return records


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--outdir', default='stage2_curve_seed1')
    p.add_argument('--policy', choices=('clip','shift'), default='shift')
    p.add_argument('--average', choices=('shared','plain'), default='shared')
    p.add_argument('--maxiter', type=int, default=150)
    p.add_argument('--molecules', default='H2,LiH,LiF,HF,N2,H2O')
    a=p.parse_args()
    run_curves(a.outdir, shared=(a.average=='shared'), policy=a.policy,
               maxiter=a.maxiter, names=a.molecules.split(','))


if __name__ == '__main__':
    main()
