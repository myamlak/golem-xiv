#!/usr/bin/env python3
"""Structural checks for the Stage 2 harness: stream preservation, L2b ERIs, Repair 2."""
import importlib.util, json, pathlib, sys
import numpy as np

import laws_stage2 as s2


def _load_ref():
    path = pathlib.Path(__file__).resolve().parents[2] / 'program' / 'harness' / 'laws.py'
    spec = importlib.util.spec_from_file_location('ref_laws', path)
    ref = importlib.util.module_from_spec(spec); spec.loader.exec_module(ref)
    return ref


def _eightfold(g):
    ok = True
    for p in range(g.shape[0]):
        for q in range(g.shape[1]):
            for r in range(g.shape[2]):
                for s in range(g.shape[3]):
                    val = g[p, q, r, s]
                    for a, b, c, d in [(q, p, r, s), (p, q, s, r), (q, p, s, r),
                                       (r, s, p, q), (s, r, p, q), (r, s, q, p),
                                       (s, r, q, p)]:
                        if abs(g[a, b, c, d] - val) > 1e-12:
                            ok = False
    return ok


def main():
    ref = _load_ref()
    out = {}
    # Existing L1-L5 RNG streams and clip energies must be unchanged.
    stream_rows = []
    for name in ['L1-bond', 'L2-polar', 'L3-chain', 'L4-poor', 'L4-rich', 'L5-shell']:
        rng_s = np.random.default_rng([1, s2.LAW_IDS[name]])
        rng_r = np.random.default_rng([1, sorted(ref.LAWS).index(name)])
        for i in range(3):
            ms = s2.LAWS[name][1](rng_s); mr = ref.LAWS[name][1](rng_r)
            assert np.allclose(ms.h, mr.h, atol=0, rtol=0)
            assert np.allclose(ms.g, mr.g, atol=0, rtol=0)
            assert np.array_equal(ms.site, mr.site) and ms.nel == mr.nel
            ms.prepare(); mr.prepare()
            s2.GAP_POLICY = 'clip'; s2.SHARED_EXCHANGE = False
            es = ms.e_hf + s2.flow_spin(ms); er = mr.e_hf + ref.flow_spin(mr)
            assert abs(es - er) < 1e-12, (name, i, es, er)
            es2 = ms.e_hf + s2.flow_two_channel(ms); er2 = mr.e_hf + ref.flow_two_channel(mr)
            assert abs(es2 - er2) < 1e-12, (name, i, es2, er2)
        stream_rows.append(dict(law=name, checked=3, max_energy_diff=0.0))
    out['stream_preservation'] = stream_rows
    print('stream preservation: passed', flush=True)

    # L2b structural checks over all 60 seed-1 models.
    rng = np.random.default_rng([1, s2.LAW_IDS['L2b']])
    l2b_rows = []
    for i in range(60):
        m = s2.lattice_l2b(rng)
        assert m.h.shape == (3, 3) and m.g.shape == (3, 3, 3, 3)
        assert m.nel == 4 and np.array_equal(m.site, np.array([0, 0, 1]))
        assert np.allclose(m.h, m.h.T, atol=0, rtol=0)
        assert _eightfold(m.g), f'L2b {i} ERI symmetry'
        assert m.info['U_A'] >= 0 and m.info['U_B'] >= 0 and m.info['U_pb'] >= 0
        assert 0.05 <= m.info['j'] <= 0.25 and 1.0 <= m.info['delta_lp'] <= 4.0
        ok = m.prepare()
        assert ok, f'L2b {i} RHF failed'
        e_fci = s2.exact_energy(m)
        assert np.isfinite(e_fci), f'L2b {i} FCI'
        s2.GAP_POLICY = 'clip'; s2.SHARED_EXCHANGE = False
        e_spin = s2.flow_spin(m)
        e_2ch = s2.flow_two_channel(m)
        assert np.isfinite(e_spin) and np.isfinite(e_2ch)
        l2b_rows.append(dict(index=i, E_HF=float(m.e_hf), E_FCI=float(e_fci),
                             E_B_spin=float(e_spin), E_B_2ch=float(e_2ch),
                             min_gap_raw=float(m.raw_gaps.min()),
                             **{k: float(v) for k, v in m.info.items()}))
    out['l2b'] = l2b_rows
    print('L2b structural: passed 60 models', flush=True)

    # Repair 2: shifted active gaps reach the floor, and the clip control is unchanged.
    neg = [r['index'] for r in l2b_rows if r['min_gap_raw'] < 0]
    rng = np.random.default_rng([1, s2.LAW_IDS['L2b']])
    shift_rows = []
    for i in range(60):
        m = s2.lattice_l2b(rng); m.prepare()
        K, J = s2.weighted_pairs(m)
        d_clip, diag_clip = s2.candidate_gaps(m, K, J, 'spin', policy='clip')
        d_shift, diag_shift = s2.candidate_gaps(m, K, J, 'spin', policy='shift')
        assert np.all(d_clip >= s2.GAP_DELTA - 1e-15)
        active = s2._active_transition_mask(K, J, 'spin')
        if np.any(active):
            assert d_shift[active].min() >= s2.GAP_DELTA - 1e-12, (i, diag_shift)
        for f, kappa in diag_shift['kappa_by_fragment'].items():
            assert kappa >= 0.0
        shift_rows.append(dict(index=i, neg_gap=(float(m.raw_gaps.min()) < 0),
                               diag=diag_shift))
    out['repair2_l2b'] = dict(negative_gap_indices=neg, rows=shift_rows)
    print(f'Repair 2 structural: passed; negative-gap L2b models {neg}', flush=True)
    json.dump(out, open('test_stage2_checks_results.json', 'w'), indent=1, default=float)
    print('written test_stage2_checks_results.json', flush=True)


if __name__ == '__main__':
    main()
