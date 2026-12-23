"""Write the task-2 markdown report: eps calibration on the two-atom model,
the weighted fragment scan, and the hypothesis-3 fragment test."""
import json
import os

import numpy as np


def calib_table(recs, ref='full'):
    eps_list = []
    for r in recs:
        if r['eps'] not in eps_list:
            eps_list.append(r['eps'])
    rows = []
    for eps in eps_list:
        rr = [r for r in recs if r['eps'] == eps]
        rows.append(dict(
            eps=eps,
            sum=float(np.mean([abs(r[f'dE0_{ref}_eV'])+abs(r[f'dT1_{ref}_eV'])+abs(r[f'dS1_{ref}_eV'])
                               for r in rr])),
            dE0=float(np.mean([abs(r[f'dE0_{ref}_eV']) for r in rr])),
            dT1=float(np.mean([abs(r[f'dT1_{ref}_eV']) for r in rr])),
            dS1=float(np.mean([abs(r[f'dS1_{ref}_eV']) for r in rr]))))
    return rows


def main():
    d = 'results'
    scan = json.load(open(f'{d}/task2/task2_scan_local_1024.json'))
    c_rhf = calib_table(json.load(open(f'{d}/two_atom/two_atom_calib16.json')), 'full')
    c_rks = calib_table(json.load(open(f'{d}/two_atom/two_atom_calib16_rks.json')), 'full')
    import glob
    h3 = []
    for fn in sorted(glob.glob(f'{d}/task2/task2_h3_*.json')):
        h3 += json.load(open(fn))
    L = []
    L += ['# Task 2: occupation weight exp(-(E - E_min)/eps)', '',
          '## Weighted fragment scan (N = 1024, local currents, two seeds)',
          '',
          'dE = E(AB) - 2 E(A); dexc = lowest excitation in the pair minus alone (eV).',
          '']
    L += ['| functional | eps (Ha) | dE seed 1 / 2 | dexc seed 1 / 2 | Neff (pair, seed 1) |',
          '|---|---|---|---|---|']
    for xc in ['lc_blyp', 'pbe']:
        for eps in [None, 0.5, 0.3, 0.2, 0.15, 0.1, 0.075, 0.05, 0.04, 0.03, 0.02, 0.01]:
            rr = [r for r in scan if r['xc'] == xc and r['eps'] == eps and r['ns'] == 1024]
            if len(rr) < 2:
                continue
            rr = sorted(rr, key=lambda r: r['seed'])
            L.append(f"| {xc} | {'inf' if eps is None else eps} | "
                     f"{rr[0]['dE_ground']:+.3f} / {rr[1]['dE_ground']:+.3f} | "
                     f"{rr[0]['dexc']:+.3f} / {rr[1]['dexc']:+.3f} | {rr[0]['neff_two']:.0f} |")
    L += ['', 'Gate: |dE| < 0.02 eV and |dexc| < 0.03 eV for LC-BLYP and PBE. No eps in the scan meets it.',
          '',
          '## Two-atom model calibration (H2, 6-31G, two active orbitals)',
          '',
          'Neutral two-electron determinant manifold (M_S = 0), UKS determinant energies at grid level 1,',
          'weighted spin-free 1+2-body fit; exact reference: full-basis FCI of H2 in 6-31G (ground state,',
          'lowest triplet, first excited singlet), averaged absolute errors over R = 0.74, 1.0, 1.6, 2.0,',
          '2.5 A and both functionals LC-BLYP and PBE (eV).  Column sum = |dE0| + |dT1| + |dS1|.',
          '',
          '| eps (Ha) | RHF orbitals: sum (dE0, dT1, dS1) | RKS orbitals: sum (dE0, dT1, dS1) |',
          '|---|---|---|']
    for a, b in zip(c_rhf, c_rks):
        e = 'inf' if a['eps'] is None else a['eps']
        L.append(f"| {e} | {a['sum']:.3f} ({a['dE0']:.3f}, {a['dT1']:.3f}, {a['dS1']:.3f}) | "
                 f"{b['sum']:.3f} ({b['dE0']:.3f}, {b['dT1']:.3f}, {b['dS1']:.3f}) |")
    L += ['',
          'Quadrature check: 16x16 and 24x24 angle grids give identical errors to 0.001 eV (R = 1.6 A,',
          'LC-BLYP, RHF orbitals).',
          '',
          'Choice: the two-atom model error is smallest at eps = infinity (weight 1) for RHF orbitals and',
          'flat at eps = 0.5 Ha for RKS orbitals (0.840 vs 0.852 eV); the excitation errors (dT1, dS1) grow',
          'monotonically as eps decreases.  eps is fixed to infinity: no occupation weighting.  A finite',
          'weight does not pass the fragment test either (table above).',
          '',
          '## Hypothesis 3: fragment fit with Coulomb coupling (local currents)',
          '',
          '| functional | N | seed | fragments | dE by construction (eV) | dexc by construction (eV) | dE independent samples (eV) | dexc independent samples (eV) |',
          '|---|---|---|---|---|---|---|---|']
    for r in sorted(h3, key=lambda r: (r['ns'], r['xc'], r['seed'])):
        L.append(f"| {r['xc']} | {r['ns']} | {r['seed']} | {r['frags']} | {r['dE_ground_same']:+.1e} | "
                 f"{r['dexc_same']:+.1e} | {r['dE_ground']:+.4f} | {r['dexc']:+.4f} |")
    L += ['',
          'The by-construction columns use the same fragment operator in the pair and in the isolated',
          'molecule (the method fits fragments separately).  The independent-sample columns fit each',
          'fragment from the pair determinants alone, so their deviation from zero is sampling noise of',
          'the N = 1024 Sobol sample.']
    os.makedirs('results/task2', exist_ok=True)
    with open('results/task2/task2_table.md', 'w') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
