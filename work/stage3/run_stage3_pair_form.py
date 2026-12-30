#!/usr/bin/env python3
"""Apply the corrected pair form to BH, BF and Li2 minimal-basis models."""
import json
import pathlib
import time
import numpy as np
from pyscf import lib

lib.param.MAX_MEMORY = 100

from pair_form_corrected import (laws, minimal_basis_model_safe,
                                 old_pair_form, corrected_pair_form,
                                 orbital_choice_spread)

K = 627.5095
FCI_CACHE = 'molecules-fci.json'


def main():
    t0 = time.time()
    fci = json.load(open(pathlib.Path(laws.__file__).parent / 'molecules-fci.json'))
    targets = ['BH', 'BF', 'Li2']
    rows = []
    for name in targets:
        for scale in (1.0, 1.3, 1.7):
            m = minimal_basis_model_safe(name, scale)
            ok = bool(m.prepare())
            if not ok:
                raise RuntimeError(f'{name} x{scale}: Hartree-Fock did not converge')
            x = fci[f'{name} x{scale}']
            e_old = old_pair_form(m)
            e_new = corrected_pair_form(m)
            hf_err = K * (m.e_hf - x)
            old_err = K * (m.e_hf + e_old - x)
            new_err = K * (m.e_hf + e_new - x)
            rows.append(dict(
                name=name, scale=scale, prepared=ok,
                E_HF=float(m.e_hf), E_FCI=float(x),
                E_corr_exact_kcal=float(K * (x - m.e_hf)),
                old_corr_kcal=float(K * e_old), corrected_corr_kcal=float(K * e_new),
                orbital_choice_spread_kcal=float(K * orbital_choice_spread(m)),
                HF_error_kcal=float(hf_err),
                old_error_kcal=float(old_err),
                corrected_error_kcal=float(new_err),
                absolute_improved=bool(abs(new_err) < abs(old_err))))

    # Full minimal-basis L7 check for context.
    all_rows = []
    for name in laws.MOLECULES:
        for scale in (1.0, 1.3, 1.7):
            m = minimal_basis_model_safe(name, scale)
            if not m.prepare():
                continue
            x = fci[f'{name} x{scale}']
            e_old = old_pair_form(m)
            e_new = corrected_pair_form(m)
            all_rows.append((K * (m.e_hf - x),
                             K * (m.e_hf + e_old - x),
                             K * (m.e_hf + e_new - x)))
    all_arr = np.array(all_rows)
    miss = all_arr[:, 0]
    def l7_stats(err):
        return dict(error_percent=float(100 * abs(err).mean() / miss.mean()),
                    bias_percent=float(100 * err.mean() / miss.mean()),
                    worst_percent=float(100 * abs(err).max() / miss.mean()),
                    mae_kcal=float(abs(err).mean()),
                    max_abs_kcal=float(abs(err).max()))
    l7 = dict(
        models=int(len(all_arr)),
        old=l7_stats(all_arr[:, 1]),
        corrected=l7_stats(all_arr[:, 2]),
        improved_count=int(np.sum(np.abs(all_arr[:, 2]) < np.abs(all_arr[:, 1]))),
        worsened_count=int(np.sum(np.abs(all_arr[:, 2]) >= np.abs(all_arr[:, 1]))),
    )
    target_stats = dict(
        n=len(rows),
        absolute_improved=sum(r['absolute_improved'] for r in rows),
        equilibrium_improved=sum(r['absolute_improved'] for r in rows
                                 if r['scale'] == 1.0),
    )
    out = dict(
        targets=targets, scales=[1.0, 1.3, 1.7],
        target_rows=rows, target_stats=target_stats,
        l7_summary=l7, elapsed_seconds=round(time.time() - t0, 2),
    )
    json.dump(out, open('pair_form_molecules_results.json', 'w'), indent=1)
    lines = ['Stage 3 corrected pair form on minimal-basis BH, BF and Li2',
             'name, scale, HF_error_kcal, old_error_kcal, corrected_error_kcal, old_corr_kcal, corrected_corr_kcal']
    for r in rows:
        lines.append(f"{r['name']}, {r['scale']:.1f}, {r['HF_error_kcal']:.3f}, "
                     f"{r['old_error_kcal']:.3f}, {r['corrected_error_kcal']:.3f}, "
                     f"{r['old_corr_kcal']:.3f}, {r['corrected_corr_kcal']:.3f}")
    lines.append(f"target absolute improved: {target_stats['absolute_improved']}/{target_stats['n']} "
                 f"(equilibrium {target_stats['equilibrium_improved']}/3)")
    lines.append(f"L7 old error% {l7['old']['error_percent']:.4f} bias% {l7['old']['bias_percent']:.4f} "
                 f"worst% {l7['old']['worst_percent']:.4f}")
    lines.append(f"L7 corrected error% {l7['corrected']['error_percent']:.4f} "
                 f"bias% {l7['corrected']['bias_percent']:.4f} "
                 f"worst% {l7['corrected']['worst_percent']:.4f}")
    lines.append(f"L7 improved/worsened: {l7['improved_count']}/{l7['worsened_count']} of {l7['models']}")
    open('pair_form_molecules_results.log', 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(f'done in {time.time()-t0:.1f}s')


if __name__ == '__main__':
    main()
