"""Plot the fit residual by fragment charge from the task-1 summary JSON."""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main(path='results/task1/task1_summary.json', out='results/task1/task1_residual_by_charge.svg'):
    R = json.load(open(path))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, xc in zip(axes, ['lc_blyp', 'pbe']):
        for sysname, key, col, mk in (('one H2', 'charge_one', 'C0', 'o'),
                                      ('H2 pair', 'charge_two', 'C3', 's')):
            runs = [r for r in R if r['xc'] == xc and r['mode'] == 'local']
            qs = sorted(set(x['q'] for r in runs for x in r[key]))
            y = []
            n = []
            for q in qs:
                vals = [x['rms'] for r in runs for x in r[key] if abs(x['q']-q) < 1e-6]
                cnt = [x['n'] for r in runs for x in r[key] if abs(x['q']-q) < 1e-6]
                y.append(np.mean(vals) if vals else np.nan)
                n.append(int(np.mean(cnt)) if cnt else 0)
            ax.plot(qs, y, col+'-'+mk, label=sysname)
            for q, yy, nn in zip(qs, y, n):
                if np.isfinite(yy):
                    ax.annotate(str(nn), (q, yy), textcoords='offset points', xytext=(0, 5),
                                ha='center', fontsize=7, color=col)
        ax.set_title(xc + ' (local currents, N=1024, 2 seeds)')
        ax.set_xlabel('fragment charge q')
        ax.set_xticks([-2, -1, 0, 1, 2])
        ax.grid(alpha=.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel('fit residual RMS (eV)')
    fig.tight_layout()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out)
    print('wrote', out)


if __name__ == '__main__':
    main(*sys.argv[1:])
