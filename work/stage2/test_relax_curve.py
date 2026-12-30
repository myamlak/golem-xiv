#!/usr/bin/env python3
"""Smoke tests for Stage 2 relaxation records and curve-energy assembly scaffolding."""
import json, sys
import numpy as np

import laws_stage2 as s2
import gradient as gr
import relax_stage2 as rs
import curve_energy as ce


def test_b_assembly():
    s2.GAP_POLICY = 'clip'; s2.SHARED_EXCHANGE = False
    rng = np.random.default_rng([1, s2.LAW_IDS['L5-shell']])
    m = s2.LAWS['L5-shell'][1](rng); m.prepare()
    K, J = s2.weighted_pairs(m)
    for kind, fn in [('spin', s2.flow_spin), ('two_channel', s2.flow_two_channel)]:
        e_ref = fn(m, policy='clip')
        e_asm = ce.b_energy_from_components(K, J, m.gaps, kind=kind, policy='clip')
        assert abs(e_ref - e_asm) < 1e-13, (kind, e_ref, e_asm)
    # shift with active mask and fragment ids from the harness
    K, J = s2.weighted_pairs(m)
    active = s2._active_transition_mask(K, J, 'spin')
    fids = s2.transition_fragment_ids(m)
    e_ref = s2.flow_spin(m, policy='shift')
    e_asm = ce.b_energy_from_components(K, J, m.gaps, kind='spin', policy='shift',
                                        active_mask=active, fragment_ids=fids)
    assert abs(e_ref - e_asm) < 1e-13, (e_ref, e_asm)
    return 'b assembly equals harness for clip and shift'


def test_base_components_h2():
    from pyscf import gto, scf
    mol = gto.M(atom='H 0 0 0; H 0 0 0.741', basis='sto-3g', verbose=0)
    mf = scf.RHF(mol); mf.kernel()
    C = mf.mo_coeff[:, :1]
    comp = ce.base_energy_components(mol, C, mu=0.4, grid_level=1)
    assert abs(comp['E_HF_full'] - mf.e_tot) < 1e-10, (comp['E_HF_full'], mf.e_tot)
    assert np.isfinite(comp['delta_E_x_lr']) and np.isfinite(comp['E_x_sr_PBE'])
    assert np.isfinite(comp['E_c_sr_pairgas'])
    assert abs(comp['E_base'] - (comp['E_HF_full'] + comp['delta_E_x_lr']
                                + comp['E_x_sr_PBE'] + comp['E_c_sr_pairgas'])) < 1e-14
    return comp


def test_valence_bond_flow():
    rng = np.random.default_rng(2)
    P = rng.normal(size=(4, 4)); P = 0.5 * (P + P.T)
    L = ce.valence_bond_flow(P, [(0, 2), (2, 2)])
    assert L.shape == P.shape and np.allclose(L, L.T)
    assert np.allclose(ce.valence_bond_flow(P, [(0, 2), (2, 2)]), L)
    return 'valence bond-flow shape/symmetry ok'


def test_relax():
    s2.GAP_POLICY = 'clip'; s2.SHARED_EXCHANGE = False
    rng = np.random.default_rng([1, s2.LAW_IDS['L2-polar']])
    m = s2.lattice(rng, 2, level=3.); m.prepare()
    out = rs.relax_stage2(m, s2.flow_spin, kind='spin', policy='clip', maxiter=60, gtol=1e-5)
    assert len(out['records']) >= 2
    for r in out['records']:
        assert 'start_name' in r and 'converged' in r and 'energy_total' in r
    if out['selected'] is None:
        raise RuntimeError('no converged relaxation record: ' + json.dumps(out['records']))
    assert out['selected']['selected'] is True
    assert out['selected']['gradient_inf'] < 1e-3
    assert abs(out['selected']['energy_mismatch']) < 1e-8
    return dict(start_names=[r['start_name'] for r in out['records']],
                selected=out['selected']['start_name'],
                energy_total=out['selected']['energy_total'],
                gradient_inf=out['selected']['gradient_inf'])


def test_stage2_four_columns():
    base = dict(E_base=-1.0)
    out = ce.stage2_total_from_parts(
        base, E_B_spin_odd=-0.01, E_B_spin_even=-0.02,
        E_B_charge=-0.04)
    assert abs(out['E_B_two_channel_lr'] - (0.75 * -0.02 + 0.25 * -0.04)) < 1e-15
    assert abs(out['E_total_stage2'] - (-1.0 + out['E_B_two_channel_lr'])) < 1e-15
    for key in ('E_B_spin_odd_lr', 'E_B_spin_even_lr', 'E_B_charge_lr',
                'E_B_two_channel_lr'):
        assert key in ce.CURVE_COLUMNS
    wrong = 0.75 * -0.01 + 0.25 * -0.04
    assert abs(wrong - out['E_B_two_channel_lr']) > 1e-6
    try:
        ce.stage2_total_from_parts(base, E_B_spin_odd=-0.01, E_B_charge=-0.04)
        raise AssertionError('expected missing spin-even error')
    except ValueError:
        pass
    return out


def test_cross_centre_shift():
    import curve_protocol as cp
    raw = np.array([0.01, -0.05, 0.0, -1.0])
    active = np.array([True, True, True, False])
    channels = np.array([[0, 0], [0, 1], [1, 0], [0, 0]], int)
    shift = cp._channel_shift(raw, active, channels, 'shift')
    clip = cp._channel_shift(raw, active, channels, 'clip')
    assert abs(shift[0] - 0.01) < 1e-15
    assert abs(shift[1] - 2e-3) < 1e-15
    assert abs(shift[2] - 2e-3) < 1e-15
    assert np.allclose(clip, np.maximum(raw, 2e-3), atol=0, rtol=0)
    return dict(shift=shift.tolist(), clip=clip.tolist())


def test_frozen_core_smoke():
    from pyscf import gto, scf
    import curve_protocol as cp
    mol = gto.M(atom='H 0 0 0; H 0 0 0.741', basis='sto-3g', verbose=0)
    mf = scf.RHF(mol); mf.conv_tol = 1e-11; mf.kernel()
    model, Ccore, Cact, g_lr, Ecore = cp._build_active_model(mol, mf, 'H2', shared=True)
    diff = float(Ecore + model.e_hf - mf.e_tot)
    assert abs(diff) < 1e-8
    return dict(Ecore=Ecore, active_hf=float(model.e_hf),
                full_rhf=float(mf.e_tot), difference=diff)


def main():
    out = {}
    out['b_assembly'] = test_b_assembly(); print('b_assembly passed', flush=True)
    out['base_components_h2'] = test_base_components_h2(); print('base_components_h2 passed', flush=True)
    out['valence_bond_flow'] = test_valence_bond_flow(); print('valence_bond_flow passed', flush=True)
    out['relax'] = test_relax(); print('relax passed', out['relax'], flush=True)
    out['stage2_four_columns'] = test_stage2_four_columns()
    print('stage2_four_columns passed', flush=True)
    out['cross_centre_shift'] = test_cross_centre_shift()
    print('cross_centre_shift passed', flush=True)
    out['frozen_core_smoke'] = test_frozen_core_smoke()
    print('frozen_core_smoke passed', flush=True)
    json.dump(out, open('test_relax_curve_results.json', 'w'), indent=1, default=float)
    print('written test_relax_curve_results.json', flush=True)


if __name__ == '__main__':
    main()
