#!/usr/bin/env python3
"""Structural and reference checks for the extended Stage 2 lattice generator."""
import json
import time
import numpy as np

import laws_stage2 as s2
from model_ext import lattice_extended, EXTENSION_STREAM_IDS, DEFAULT_V_RANGE


def _eightfold(g):
    perms = [(1, 0, 2, 3), (0, 1, 3, 2), (1, 0, 3, 2),
             (2, 3, 0, 1), (3, 2, 0, 1), (2, 3, 1, 0), (3, 2, 1, 0)]
    return all(np.array_equal(g, g.transpose(p)) for p in perms)


def main():
    failures = []
    out = dict(extension_stream_ids=dict(EXTENSION_STREAM_IDS),
               default_v_range=list(DEFAULT_V_RANGE))

    # 1. One and two orbitals per site with V_nn=0 reproduce the reference generator.
    equiv = []
    for orbitals, kw in ((1, dict(sites=4, extra=0.5, level=1.5, nel=2)),
                         (2, dict(sites=4, extra=0.5, level=1.5, J=(0.05, 0.25)))):
        r1 = np.random.default_rng([1, 7])
        a = s2.lattice(r1, orbitals=orbitals, **kw)
        r2 = np.random.default_rng([1, 7])
        b = lattice_extended(r2, orbitals=orbitals, V_nn=0.0, **kw)
        ok = (np.array_equal(a.h, b.h) and np.array_equal(a.g, b.g)
              and np.array_equal(a.site, b.site) and a.nel == b.nel
              and a.bond_edges == b.bond_edges and b.info['V_nn'] == 0.0)
        equiv.append(dict(orbitals=orbitals, exact_reference_match=bool(ok)))
        if not ok:
            failures.append(f'equivalence orbitals={orbitals}')
    out['reference_equivalence'] = equiv
    print('reference equivalence:', equiv, flush=True)

    # 2. Six-site, three-orbital models: structure, ERI symmetry, neighbour repulsion.
    rng = np.random.default_rng([1, EXTENSION_STREAM_IDS['L-extended']])
    rows = []
    for i in range(3):
        t = time.time()
        m = lattice_extended(rng, sites=6, orbitals=3, extra=0.0, level=1.5,
                             J=(0.05, 0.25))
        n = 18
        ok_shape = (m.h.shape == (n, n) and m.g.shape == (n,) * 4
                    and m.site.shape == (n,) and m.nel == n)
        ok_site = np.array_equal(m.site, np.repeat(np.arange(6), 3))
        ok_h = np.array_equal(m.h, m.h.T)
        ok_g = _eightfold(m.g)
        V = m.info['V_nn']
        edges = m.info['edges']
        ok_v_range = (V >= DEFAULT_V_RANGE[0] - 1e-15 and V <= DEFAULT_V_RANGE[1] + 1e-15)
        ok_edges = (len(edges) == 5 and all(a - b == 1 for a, b in edges))
        adj = {tuple(sorted(e)) for e in edges}
        ok_nn = True
        for p in range(n):
            for q in range(n):
                if p == q:
                    continue
                sp, sq = int(m.site[p]), int(m.site[q])
                if sp == sq:
                    continue
                if tuple(sorted((sp, sq))) in adj:
                    if (abs(m.g[p, p, q, q] - V) > 1e-12
                            or abs(m.g[q, q, p, p] - V) > 1e-12):
                        ok_nn = False
                    if abs(m.g[p, q, p, q]) > 1e-12 or abs(m.g[p, q, q, p]) > 1e-12:
                        ok_nn = False
                else:
                    if abs(m.g[p, p, q, q]) > 1e-12 or abs(m.g[q, q, p, p]) > 1e-12:
                        ok_nn = False
        ok_frag = np.array_equal(m.fragment_of_site, np.zeros(6, dtype=int))
        prepared = bool(m.prepare())
        e_spin = e_2ch = None
        candidates_ok = False
        if prepared:
            s2.GAP_POLICY = 'clip'; s2.SHARED_EXCHANGE = False
            e_spin = float(s2.flow_spin(m))
            e_2ch = float(s2.flow_two_channel(m))
            candidates_ok = bool(np.isfinite(e_spin) and np.isfinite(e_2ch))
        ok = all((ok_shape, ok_site, ok_h, ok_g, ok_v_range, ok_edges,
                  ok_nn, ok_frag, prepared, candidates_ok))
        if not ok:
            failures.append(f'6x3 structural model {i}')
        rows.append(dict(index=i, ok=bool(ok), shape=ok_shape, site=ok_site,
                         h_symmetric=ok_h, eri_eightfold=ok_g,
                         V_nn=float(V), V_in_range=ok_v_range,
                         edges=list(edges), edges_ok=ok_edges,
                         neighbour_repulsion=ok_nn, fragments=ok_frag,
                         hf_prepared=prepared, candidates_ok=candidates_ok,
                         flow_spin=e_spin, flow_two_channel=e_2ch,
                         seconds=round(time.time() - t, 3)))
    out['six_site_three_orbital'] = rows
    print(f'6x3 structure: {sum(r["ok"] for r in rows)}/3 passed', flush=True)

    # 3. Explicit V_nn=0 vs 1.0 on the same RNG state: h unchanged, g differs only
    #    in inter-site direct terms, and the low-filling exact energy increases.
    r0 = np.random.default_rng([1, 7])
    m0 = lattice_extended(r0, sites=6, orbitals=3, extra=0.0, level=0.5,
                          spread=0.0, nel=2, U=1.0, J=(0.0, 0.0), V_nn=0.0)
    r1 = np.random.default_rng([1, 7])
    m1 = lattice_extended(r1, sites=6, orbitals=3, extra=0.0, level=0.5,
                          spread=0.0, nel=2, U=1.0, J=(0.0, 0.0), V_nn=1.0)
    same_h = np.array_equal(m0.h, m1.h)
    dg = m1.g - m0.g
    mask_ok = True
    for p in range(18):
        for q in range(18):
            if p == q or m0.site[p] == m0.site[q]:
                if abs(dg[p, p, q, q]) > 1e-14:
                    mask_ok = False
            elif abs(int(m0.site[p]) - int(m0.site[q])) == 1:
                if abs(dg[p, p, q, q] - 1.0) > 1e-14:
                    mask_ok = False
            elif abs(dg[p, p, q, q]) > 1e-14:
                mask_ok = False
    t = time.time()
    e0 = s2.exact_energy(m0)
    e1 = s2.exact_energy(m1)
    ok_fci = np.isfinite(e0) and np.isfinite(e1) and e1 >= e0 - 1e-10
    out['v_switch'] = dict(same_h=bool(same_h), g_mask_ok=bool(mask_ok),
                           E_FCI_V0=float(e0), E_FCI_V1=float(e1),
                           delta_E_FCI=float(e1 - e0), fci_ok=bool(ok_fci),
                           seconds=round(time.time() - t, 3))
    if not (same_h and mask_ok and ok_fci):
        failures.append('V_nn switch/FCI check')
    print('V_nn switch:', out['v_switch'], flush=True)

    out['failures'] = failures
    json.dump(out, open('test_model_ext_results.json', 'w'), indent=1)
    open('test_model_ext.log', 'w').write(
        'Stage 2 extended lattice generator checks\n'
        f"reference equivalence: {equiv}\n"
        f"6x3 structural: {sum(r['ok'] for r in rows)}/3 passed\n"
        f"V_nn switch/FCI: {out['v_switch']}\n"
        f"failures: {failures}\n")
    print('written test_model_ext_results.json/.log', flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
