#!/usr/bin/env python3
"""Mandatory tests for the frozen Stage 2 molecular curve protocol."""
import json
import pathlib
import shutil
import tempfile
import traceback
import numpy as np

import laws_stage2 as s2
import curve_energy as ce
import curve_protocol as cp


def _perms():
    return [(1, 0, 2, 3), (0, 1, 3, 2), (1, 0, 3, 2),
            (2, 3, 0, 1), (3, 2, 0, 1), (2, 3, 1, 0), (3, 2, 1, 0)]


def _eightfold(g):
    return all(np.allclose(g, g.transpose(p), atol=1e-12, rtol=0) for p in _perms())


def _h2_sto3g():
    from pyscf import gto, scf
    mol = gto.M(atom='H 0 0 0; H 0 0 0.741', basis='sto-3g', verbose=0)
    mf = scf.RHF(mol); mf.conv_tol = 1e-11; mf.max_cycle = 200; mf.kernel()
    return mol, mf


def test_protocol_freeze():
    assert cp.BASIS == 'aug-cc-pVTZ'
    assert cp.MU == 0.40 and cp.PAIRGAS_K == 2.0
    assert cp.GRID_LEVEL == 4 and cp.GAP_DELTA == 2.0e-3
    assert cp.ACTIVE == {
        'H2': dict(ncore=0, ncas=2, nelecas=2),
        'LiH': dict(ncore=1, ncas=2, nelecas=2),
        'LiF': dict(ncore=2, ncas=5, nelecas=8),
        'HF': dict(ncore=1, ncas=5, nelecas=8),
        'N2': dict(ncore=2, ncas=8, nelecas=10),
        'H2O': dict(ncore=1, ncas=6, nelecas=8),
    }
    expected = {
        'H2': [0.50,0.60,0.68,0.7414,0.80,0.90,1.05,1.25,1.60,2.10,3.00,4.00],
        'LiH': [1.00,1.20,1.40,1.595,1.80,2.10,2.50,3.20,4.20,5.50,7.00,9.00],
        'LiF': [1.10,1.25,1.40,1.564,1.80,2.10,2.60,3.30,4.50,6.00,7.50,10.00],
        'HF': [0.65,0.75,0.85,0.917,1.00,1.15,1.40,1.80,2.40,3.20,4.20,5.00],
        'N2': [0.75,0.90,1.00,1.098,1.20,1.35,1.60,1.90,2.30,2.80,3.40,4.00],
    }
    for name, dist in expected.items():
        assert cp.DIATOMIC[name][2] == dist and len(dist) == 12
    assert cp.WATER_R == [0.70,0.80,0.90,0.9572,1.05,1.15,1.30,1.50,1.80,2.20,3.00,4.00]
    pts = list(cp._curve_points())
    assert len(pts) == 84
    assert sum(1 for x in pts if x[0] == 'H2O' and x[2] == 'symmetric') == 12
    assert sum(1 for x in pts if x[0] == 'H2O' and x[2] == 'one-bond') == 12
    return dict(points=len(pts), basis=cp.BASIS, grid_level=cp.GRID_LEVEL)


def test_frozen_core_identity():
    rows = []
    for name in ('H2', 'LiH'):
        from pyscf import gto, scf
        if name == 'H2':
            mol, mf = _h2_sto3g()
        else:
            mol = gto.M(atom='Li 0 0 0; H 0 0 1.595', basis='sto-3g', verbose=0)
            mf = scf.RHF(mol); mf.conv_tol = 1e-11; mf.max_cycle = 200; mf.kernel()
        model, Ccore, Cact, g_lr, Ecore = cp._build_active_model(
            mol, mf, name, shared=True)
        total = float(Ecore + model.e_hf)
        assert abs(total - mf.e_tot) < 1e-8, (name, total, mf.e_tot)
        S = mol.intor('int1e_ovlp')
        assert np.max(np.abs(Cact.T @ S @ Cact - np.eye(Cact.shape[1]))) < 1e-9
        assert _eightfold(model.g), name
        rows.append(dict(name=name, Ecore=Ecore, active_HF=float(model.e_hf),
                         full_RHF=float(mf.e_tot), difference=total - float(mf.e_tot)))
    return rows


def test_range_separated_eri():
    from pyscf import ao2mo
    mol, mf = _h2_sto3g()
    model, Ccore, Cact, g_lr, Ecore = cp._build_active_model(
        mol, mf, 'H2', shared=True)
    g_active = cp._eri_active(mol, Cact, omega=cp.MU)
    with mol.with_range_coulomb(cp.MU):
        g_ao = mol.intor('int2e')
    g_direct = np.einsum('pqrs,pi,qj,rk,sl->ijkl', g_ao, Cact, Cact, Cact, Cact,
                         optimize=True)
    diff = float(np.max(np.abs(g_active - g_direct)))
    assert diff <= 1e-10, diff
    return dict(max_abs_difference=diff)


def test_stage1_energy_constants():
    mol, mf = _h2_sto3g()
    C = mf.mo_coeff[:, :1]
    comp = ce.base_energy_components(mol, C, mu=0.4, grid_level=1)
    expected = dict(E_HF_full=-1.1167061372361045,
                    delta_E_x_lr=0.3049516496,
                    E_x_sr_PBE=-0.3078131821,
                    E_c_sr_pairgas=-0.0397900719,
                    E_base=-1.1593577417)
    for key, val in expected.items():
        tol = 1e-8 if key == 'E_HF_full' else 2e-8
        assert abs(comp[key] - val) < tol, (key, comp[key], val)
    return {k: float(comp[k]) for k in expected}


def test_two_channel_component_identity():
    rng = np.random.default_rng([1, s2.LAW_IDS['L5-shell']])
    model = s2.LAWS['L5-shell'][1](rng)
    assert model.prepare()
    Cdet = np.column_stack((model.occ, model.virt))
    out = []
    for policy in ('clip', 'shift'):
        _m, b = cp._b_components(model, Cdet, model.g, shared=False, policy=policy)
        e_odd = float(s2.flow_spin(model, policy=policy))
        e_two = float(s2.flow_two_channel(model, policy=policy))
        d_odd = abs(b['E_B_spin_odd_lr'] - e_odd)
        d_two = abs(b['E_B_two_channel_lr'] - e_two)
        assert d_odd < 1e-13, (policy, d_odd)
        assert d_two < 1e-13, (policy, d_two)
        wrong = 0.75 * b['E_B_spin_odd_lr'] + 0.25 * b['E_B_charge_lr']
        wrong_diff = abs(wrong - b['E_B_two_channel_lr'])
        assert abs(b['E_B_two_channel_lr']) > 1e-6
        assert wrong_diff > 1e-6, (policy, wrong_diff)
        out.append(dict(policy=policy, spin_odd_diff=d_odd, two_channel_diff=d_two,
                        wrong_odd_combination=wrong,
                        two_channel=b['E_B_two_channel_lr'],
                        wrong_diff=wrong_diff,
                        spin_even=b['E_B_spin_even_lr'],
                        charge=b['E_B_charge_lr']))
    return out


def test_cross_centre_shift():
    raw = np.array([0.01, -0.05, 0.0, 0.5, -1.0])
    active = np.array([True, True, True, False, False])
    channels = np.array([[0, 0], [0, 1], [1, 0], [0, 0], [0, 0]], int)
    d_shift = cp._channel_shift(raw, active, channels, 'shift')
    d_clip = cp._channel_shift(raw, active, channels, 'clip')
    # Independent channel shifts: (0,0) active stays 0.01, (0,1) -> 0.002, (1,0) -> 0.002.
    assert abs(d_shift[0] - 0.01) < 1e-15
    assert abs(d_shift[1] - 2e-3) < 1e-15
    assert abs(d_shift[2] - 2e-3) < 1e-15
    assert abs(d_shift[3] - 0.5) < 1e-15
    assert abs(d_shift[4] - 2e-3) < 1e-15
    for pair in {(0,0), (0,1), (1,0)}:
        m = active & (channels[:,0] == pair[0]) & (channels[:,1] == pair[1])
        if np.any(m):
            assert d_shift[m].min() >= 2e-3 - 1e-15
    assert np.allclose(d_clip, np.maximum(raw, 2e-3), atol=0, rtol=0)
    # inactive negative row did not affect active (0,0) shift
    assert d_shift[0] == 0.01
    return dict(shift=d_shift.tolist(), clip=d_clip.tolist())


def test_same_determinant_base_terms():
    mol, mf = _h2_sto3g()
    model, Ccore, Cact, g_lr, Ecore = cp._build_active_model(
        mol, mf, 'H2', shared=True)
    nocc = model.nel // 2
    x = np.array([0.07])
    Cdet = cp._cayley(np.column_stack((model.occ, model.virt)), x, nocc)
    Cocc = cp._full_occupied(Ccore, Cact, Cdet, nocc)
    cache = cp._base_cache(mol)
    wrapper = cp._base_parts(mol, Cocc, cache)
    direct = ce.base_energy_components(mol, Cocc, mu=cp.MU, grid_level=cp.GRID_LEVEL)
    keys = ('E_HF_full', 'delta_E_x_lr', 'E_x_sr_PBE', 'E_c_sr_pairgas', 'E_base')
    diffs = {k: abs(wrapper[k] - direct[k]) for k in keys}
    assert max(diffs.values()) <= 1e-10, diffs
    return dict(max_abs_difference=float(max(diffs.values())), differences=diffs)


def test_both_start_records():
    old_basis, old_grid = cp.BASIS, cp.GRID_LEVEL
    try:
        cp.BASIS = 'sto-3g'
        cp.GRID_LEVEL = 1
        cp._atom_fragment_energy.cache_clear()
        cp._oh_fragment_energy.cache_clear()
        cp._asymptote.cache_clear()
        rec = cp.run_point('H2', 0.7414, path=None, shared=True, policy='clip', maxiter=30)
        assert rec.get('ok') is True, rec
        b_hf = rec['hf']['B']
        assert b_hf['active_two_channel'] > 0
        assert np.isfinite(b_hf['E_B_two_channel_lr'])
        assert abs(b_hf['E_B_two_channel_lr']) > 1e-12
        names = [r['start_name'] for r in rec['starts']]
        assert 'hf' in names and 'broken_symmetry' in names
        good = [r for r in rec['starts'] if r.get('converged')]
        if good:
            assert rec['selected'] is not None
            assert rec['selected']['converged'] is True
            best = min(r['energy_total_stage2'] for r in good)
            assert abs(rec['selected']['energy_total_stage2'] - best) < 1e-12
        else:
            assert rec['selected'] is None
        return dict(names=names, n_converged=rec['n_converged'],
                    selected_start=rec['selected_start'])
    finally:
        cp.BASIS, cp.GRID_LEVEL = old_basis, old_grid
        cp._atom_fragment_energy.cache_clear()
        cp._oh_fragment_energy.cache_clear()
        cp._asymptote.cache_clear()


def test_finite_difference_plateau():
    mol, mf = _h2_sto3g()
    model, Ccore, Cact, g_lr, Ecore = cp._build_active_model(
        mol, mf, 'H2', shared=True)
    cache = cp._base_cache(mol)
    nocc = model.nel // 2
    C0 = np.column_stack((model.occ, model.virt))
    x0 = 0.1
    def f(x):
        Cdet = cp._cayley(C0, np.array([x]), nocc)
        return cp._eval_active(mol, model, Ccore, Cact, g_lr, cache,
                               Cdet, shared=True, policy='shift')[2]
    steps = [2e-3, 1e-3, 5e-4]
    derivs = []
    for h in steps:
        derivs.append(float((f(x0 + h) - f(x0 - h)) / (2.0 * h)))
    rel = abs(derivs[-1] - derivs[-2]) / max(abs(derivs[-1]), 1e-30)
    assert abs(derivs[-1]) > 1e-5
    assert rel <= 2e-3, (derivs, rel)
    return dict(base_x0=x0, steps=steps, derivatives=derivs,
                relative_change=rel, norms=[abs(x) for x in derivs])


def test_failure_retention():
    old_points, old_run_point = cp._curve_points, cp.run_point
    outdir = pathlib.Path(tempfile.mkdtemp(prefix='_stage2_fail_', dir='.'))
    try:
        cp._curve_points = lambda: iter([('H2', 0.7414, None)])
        def boom(*args, **kwargs):
            raise RuntimeError('forced failure')
        cp.run_point = boom
        recs = cp.run_curves(outdir, names=['H2'], maxiter=1)
        assert len(recs) == 1 and recs[0]['ok'] is False
        assert recs[0]['molecule'] == 'H2' and recs[0]['coordinate'] == 0.7414
        assert 'forced failure' in recs[0]['failure']
        js = json.load(open(outdir / 'stage2_curves.json'))
        assert len(js) == 1 and js[0]['ok'] is False
        import csv
        rows = list(csv.DictReader(open(outdir / 'stage2_curves.csv')))
        assert len(rows) == 1 and rows[0]['ok'] == 'False'
        assert rows[0]['molecule'] == 'H2' and 'forced failure' in rows[0]['failure']
        return dict(json_rows=len(js), csv_rows=len(rows), failure=rows[0]['failure'])
    finally:
        cp._curve_points, cp.run_point = old_points, old_run_point
        shutil.rmtree(outdir, ignore_errors=True)


TESTS = [
    ('protocol_freeze', test_protocol_freeze),
    ('frozen_core_identity', test_frozen_core_identity),
    ('range_separated_eri', test_range_separated_eri),
    ('stage1_energy_constants', test_stage1_energy_constants),
    ('two_channel_identity', test_two_channel_component_identity),
    ('cross_centre_shift', test_cross_centre_shift),
    ('same_determinant_base_terms', test_same_determinant_base_terms),
    ('both_start_records', test_both_start_records),
    ('finite_difference_plateau', test_finite_difference_plateau),
    ('failure_retention', test_failure_retention),
]


def main():
    out = []
    failures = []
    for name, fn in TESTS:
        try:
            val = fn()
            out.append(dict(name=name, ok=True, result=val))
            print(name, 'passed', flush=True)
        except Exception as exc:
            failures.append(name)
            out.append(dict(name=name, ok=False, error=repr(exc),
                            traceback=traceback.format_exc()))
            print(name, 'FAILED', repr(exc), flush=True)
    json.dump(out, open('test_curve_protocol_results.json', 'w'), indent=1, default=float)
    open('test_curve_protocol.log', 'w').write('\n'.join(
        f"{r['name']}: {'passed' if r['ok'] else 'FAILED'}" for r in out) + '\n')
    print('written test_curve_protocol_results.json', flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
