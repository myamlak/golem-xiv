"""Summarise the task-3 convergence table (two independent samples per N)."""
import json
import sys


def main(path='results/task3/convergence_lc_blyp.json', out='results/task3/convergence_table.md'):
    d = json.load(open(path))
    recs, rows = d['records'], d['comparison']
    L = ['# Sampling convergence (LC-BLYP, 6-31G or def2-SVP, automatic active space)', '',
         'Two independent scrambled-Sobol samples (seeds 1 and 2) at each N; current-weighted',
         'rotations, static screening, unweighted fit (eps = infinity).  Excitation energies of',
         'the lowest six excited roots of the active-space FCI spectrum (ground state of each',
         'sample included in the ground-state difference).', '',
         '| molecule | N | ground diff (eV) | max exc diff (eV) | rms exc diff (eV) | largest-doubles state (eV) | doubles weight | its diff (eV) |',
         '|---|---|---|---|---|---|---|---|']
    for r in rows:
        L.append(f"| {r['molecule']} | {r['N']} | {r['ground_diff']:.4f} | {r['max_exc_diff']:.4f} | "
                 f"{r['rms_exc_diff']:.4f} | {r['double_exc_a']:.3f} | {r['double_doubles_a']:.2f} | "
                 f"{r['double_diff']:.4f} |")
    L += ['', '## Active spaces and sample root lists', '']
    for mol in sorted(set(r['molecule'] for r in recs)):
        rr = [r for r in recs if r['molecule'] == mol]
        r0 = rr[0]
        L.append(f"### {mol} (k={r0['k']}, nel={r0['nel']}, active orbitals {r0['act']}, "
                 f"kappa_std {[round(x, 2) for x in r0['kappa_std']]})")
        L.append('')
        L.append('| N | seed | rms fit (eV) | ground energy (Ha) | excited roots (eV, S/T, doubles weight) |')
        L.append('|---|---|---|---|---|')
        for r in rr:
            roots = ' '.join(f"{'SxTxQ'[m-1]}{e:.2f}({d:.2f})" for e, m, d in
                             zip(r['exc'][:-1], r['mult'][:-1], r['doubles'][:-1]))
            L.append(f"| {r['N']} | {r['seed']} | {r['rms']:.3f} | {r['e0']:.6f} | {roots} |")
        L.append('')
    L += ['## Gate check', '']
    for N in sorted(set(r['N'] for r in rows)):
        mx = max(r['max_exc_diff'] for r in rows if r['N'] == N)
        mg = max(r['ground_diff'] for r in rows if r['N'] == N)
        L.append(f"- N = {N}: largest excitation difference {mx:.4f} eV, largest ground-state difference {mg:.4f} eV")
    open(out, 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L[:len(rows)+12]))


if __name__ == '__main__':
    main(*sys.argv[1:])
