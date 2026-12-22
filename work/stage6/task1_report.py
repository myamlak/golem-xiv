"""Write the task-1 markdown table and the residual-by-charge figure."""
import json
import os

import numpy as np


def main(path='results/task1/task1_summary.json', outdir='results/task1'):
    R = json.load(open(path))
    lines = ['# Fragment test: reproduction and fit residual by fragment charge',
             '',
             'N = 1024 scrambled Sobol samples per mode and seed, H2 at 1.6 A, pair at 50 A.',
             '',
             '## Probe output (eV)',
             '',
             '| functional | mode | seed | E(AB)-2E(A) | exc alone | exc pair | rms one | rms pair |',
             '|---|---|---|---|---|---|---|---|']
    for r in R:
        lines.append(f"| {r['xc']} | {r['mode']} | {r['seed']} | {r['dE_ground']:+.3f} | "
                     f"{r['exc_one']:.3f} | {r['exc_two']:.3f} | {r['fit_rms_one']:.3f} | "
                     f"{r['fit_rms_two']:.3f} |")
    lines += ['', '## Fit residual RMS by fragment charge q (local currents, eV; seed 1 / seed 2)',
              '', 'Determinant energy offset from the neutral mean in parentheses (eV).', '']
    for xc in ['lc_blyp', 'pbe']:
        runs = [r for r in R if r['xc'] == xc and r['mode'] == 'local']
        for sysname, key in (('one H2', 'charge_one'), ('H2 pair', 'charge_two')):
            qs = sorted(set(x['q'] for r in runs for x in r[key]))
            lines.append(f'**{xc}, {sysname}**')
            lines.append('')
            lines.append('| q | n | rms (seed 1) | rms (seed 2) | share of squared residual |')
            lines.append('|---|---|---|---|---|')
            for q in qs:
                vals = []
                ns = []
                for r in runs:
                    for x in r[key]:
                        if abs(x['q']-q) < 1e-6:
                            tot = sum(y['ss'] for y in r[key])
                            vals.append(x['rms'])
                            ns.append(x['n'])
                share = []
                for r in runs:
                    tot = sum(y['ss'] for y in r[key])
                    for x in r[key]:
                        if abs(x['q']-q) < 1e-6:
                            share.append(x['ss']/tot)
                lines.append(f"| {q:+.0f} | {np.mean(ns):.0f} | {vals[0]:.3f} | {vals[1]:.3f} | "
                             f"{100*np.mean(share):.1f}% |")
            lines.append('')
        lines.append('Determinant energy offsets of the pair by charge: ' +
                     ', '.join(f"q={x['q']:+.0f} {x['dE_eV']:+.1f} eV" for x in runs[0]['charge_energy_two']))
        lines.append('')
    with open(os.path.join(outdir, 'task1_table.md'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('wrote', os.path.join(outdir, 'task1_table.md'))


if __name__ == '__main__':
    main()
