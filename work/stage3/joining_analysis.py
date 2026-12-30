#!/usr/bin/env python3
"""Stage 3 task 3 preliminary joining analysis on exact reference models.

Compares the unweighted excitation form (spin_channel), old pair form, corrected
pair form (off-diagonal empty-orbital hopping), the shared second-order part,
and the simple joined combination  E_exc + E_pair - E_2nd  on:
  * the on-atom one-pair plus M-empty-orbital reference system;
  * the L1-L5 random lattice laws (design seed 1).
"""
import json
import time
import numpy as np

from pair_form_corrected import (laws, old_pair_form, corrected_pair_form,
                                 second_order_energy)


def _stats(err, miss):
    err = np.asarray(err); miss = np.asarray(miss)
    return dict(n=len(err),
                error_percent=float(100 * abs(err).mean() / miss.mean()),
                bias_percent=float(100 * err.mean() / miss.mean()),
                worst_percent=float(100 * abs(err).max() / miss.mean()),
                mae_kcal=float(abs(err).mean()))


def on_atom_model(M, J, hop):
    """Physical realisation of the one-pair plus M-empty-orbital reference."""
    n = M + 1
    h = np.diag([0.0] + [1.0] * M)
    g = np.zeros((n,) * 4)
    for a in range(1, n):
        g[0, a, 0, a] = g[a, 0, a, 0] = J
    for a in range(1, n):
        for b in range(1, n):
            if a != b:
                g[a, b, a, b] = g[b, a, b, a] = hop * J
    return laws.Model(h, g, np.zeros(n, int), 2, dict(M=M, J=J, hop=hop))


def main():
    t0 = time.time()
    out = {}
    # Reference systems: one occupied pair with M empty orbitals.
    ref_rows = []
    for M in (1, 3, 5):
        for hop in (0.0, 0.5):
            for J in (0.1, 0.3, 1.0):
                m = on_atom_model(M, J, hop)
                assert m.prepare()
                exact = laws.exact_energy(m)
                miss = m.e_hf - exact
                e_old = old_pair_form(m)
                e_pair = corrected_pair_form(m)
                e_exc = laws.spin_channel(m)
                e2 = second_order_energy(m)
                e_join = e_exc + e_pair - e2
                ref_rows.append(dict(
                    M=M, hop=hop, J=J, n_occ=int(m.occ.shape[1]),
                    n_virt=int(m.virt.shape[1]), missing_HF=float(miss),
                    old_pair=float(e_old), corrected_pair=float(e_pair),
                    excitation=float(e_exc), second_order=float(e2),
                    joined=float(e_join),
                    old_err=float(miss + e_old),
                    pair_err=float(miss + e_pair),
                    exc_err=float(miss + e_exc),
                    joined_err=float(miss + e_join)))
    out['on_atom_reference'] = ref_rows
    print('on-atom reference (selected):', flush=True)
    for r in ref_rows:
        if (r['M'], r['hop'], r['J']) in ((3, 0.5, 0.3), (3, 0.5, 1.0),
                                          (3, 0.0, 1.0), (5, 0.5, 0.3)):
            print(f"  M={r['M']} hop={r['hop']} J={r['J']} miss={r['missing_HF']:.5f} "
                  f"pair={r['pair_err']:+.2e} exc={r['exc_err']:+.2e} "
                  f"join={r['joined_err']:+.2e}", flush=True)

    # L1-L5 lattice laws, design seed 1.
    law_rows = []
    for name in ['L1-bond', 'L2-polar', 'L3-chain', 'L4-poor', 'L4-rich', 'L5-shell']:
        text, make, count, gate = laws.LAWS[name]
        rng = np.random.default_rng([1, sorted(laws.LAWS).index(name)])
        errors = {k: [] for k in ('old', 'pair', 'exc', 'joined')}
        misses = []
        nocc = set(); nvirt = set()
        for _ in range(max(4, count)):
            m = make(rng)
            if not m.prepare():
                continue
            exact = laws.exact_energy(m)
            miss = m.e_hf - exact
            if miss <= 0:
                continue
            e_old = old_pair_form(m)
            e_pair = corrected_pair_form(m)
            e_exc = laws.spin_channel(m)
            e2 = second_order_energy(m)
            e_join = e_exc + e_pair - e2
            misses.append(miss)
            errors['old'].append(miss + e_old)
            errors['pair'].append(miss + e_pair)
            errors['exc'].append(miss + e_exc)
            errors['joined'].append(miss + e_join)
            nocc.add(int(m.occ.shape[1])); nvirt.add(int(m.virt.shape[1]))
        row = dict(law=name, models=len(misses),
                   n_occ_range=[min(nocc), max(nocc)],
                   n_virt_range=[min(nvirt), max(nvirt)])
        for k in errors:
            row[k] = _stats(errors[k], misses)
        law_rows.append(row)
        print(f"{name:10s} no={sorted(nocc)} nv={sorted(nvirt)} "
              f"old={row['old']['error_percent']:.2f}% "
              f"pair={row['pair']['error_percent']:.2f}% "
              f"exc={row['exc']['error_percent']:.2f}% "
              f"join={row['joined']['error_percent']:.2f}%", flush=True)
    out['law_rows'] = law_rows
    out['elapsed_seconds'] = round(time.time() - t0, 2)
    json.dump(out, open('joining_analysis_results.json', 'w'), indent=1)
    lines = ['Stage 3 joining analysis (design seed 1, preliminary)',
             'On-atom reference: pair form corrected exact; excitation fails with M;',
             'joined = excitation + pair - second order.',
             'Law summary:']
    for r in law_rows:
        lines.append(f"{r['law']}: n={r['models']} no={r['n_occ_range']} nv={r['n_virt_range']} "
                     f"old={r['old']['error_percent']:.2f}% "
                     f"pair={r['pair']['error_percent']:.2f}% "
                     f"exc={r['exc']['error_percent']:.2f}% "
                     f"join={r['joined']['error_percent']:.2f}%")
    open('joining_analysis_results.log', 'w').write('\n'.join(lines) + '\n')
    print(f"done in {time.time()-t0:.1f}s")


if __name__ == '__main__':
    main()
