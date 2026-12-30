"""Stage 6, task 3: sampling convergence with the number of determinants.

Two independent samples (scrambled Sobol seeds) of 1,024, 4,096 and 16,384
determinants for butadiene, formaldehyde and glyoxal, with the automatic orbital
choice of the supplied probes, static screening, current-weighted rotations and
the unweighted fit (eps = infinity from the two-atom model calibration).

Usage: python task3.py [--xc lc_blyp] [--Ns 1024,4096,16384] [--seeds 1,2]
"""
import argparse
import json
import os
import time

import numpy as np

import requant as RQ

HA = 27.2114
MOLS = {
    'butadiene': ('C 0 0.611 1.855; C 0 -0.091 0.706; C 0 0.091 -0.706; C 0 -0.611 -1.855;'
                  'H 0 1.7 1.827; H 0 -0.106 2.696; H 0 -1.18 0.73; H 0 1.18 -0.73;'
                  'H 0 0.106 -2.696; H 0 -1.7 -1.827', '6-31g', 4, 4),
    'CH2O': ('C 0 0 0; O 0 0 1.208; H 0 0.949 -0.587; H 0 -0.949 -0.587', 'def2-svp', 'auto', 2),
    'glyoxal': ('C 0 0.763 0; C 0 -0.763 0; O 1.0325 1.388 0; O -1.0325 -1.388 0; '
                'H -0.998 1.234 0; H 0.998 -1.234 0', 'def2-svp', 'auto', 2),
}


def run_molecule(name, xc, Ns, seeds, nstates=8, level=1, out='results/task3'):
    at, basis, nel, k = MOLS[name]
    t0 = time.time()
    ctx = RQ.prepare(at, basis, xc, nel, k, level=level, screen=True, mode='current')
    prep = time.time() - t0
    print(f"== {name} {xc}: k {ctx['k']} nel {ctx['nel']} act {ctx['act']} "
          f"kappa_std {np.round(ctx['rot']['kappa_std'], 2)} prepare {prep:.0f}s", flush=True)
    recs = []
    for N in Ns:
        for s in seeds:
            t = time.time()
            r = RQ.evaluate(ctx, N, s, eps=None, nstates=nstates)
            e0 = r['spectrum'][0]['e']
            exc = [float((x['e']-e0)*HA) for x in r['spectrum'][1:]]
            rec = dict(molecule=name, xc=xc, N=int(N), seed=int(s),
                       seconds=time.time()-t, prepare_seconds=prep,
                       act=list(map(int, r['act'])), k=int(r['k']), nel=int(r['nel']),
                       e0=float(e0), e_scf=float(r['e_scf']), exc=exc,
                       mult=[int(x['mult']) for x in r['spectrum'][1:]],
                       doubles=[float(x['w'][2]) for x in r['spectrum'][1:]],
                       rms=float(r['r']*HA), neff=float(r['neff']),
                       kappa_std=r['rot']['kappa_std'])
            recs.append(rec)
            print(f"  N={N:6d} seed {s}: rms {rec['rms']:.3f} eV | "
                  + ' '.join(f"{'SxTxQ'[m-1]}{x:.2f}[{d:.2f}]" for x, m, d in zip(exc[:-1], rec['mult'][:-1], rec['doubles'][:-1]))
                  + f" | {rec['seconds']:.0f}s", flush=True)
    return recs


def compare(recs, ncomp=6):
    """Pair the two seeds at each N and compare excitation energies and ground state."""
    rows = []
    keys = sorted(set((r['molecule'], r['N']) for r in recs))
    for mol, N in keys:
        rr = [r for r in recs if r['molecule'] == mol and r['N'] == N]
        if len(rr) < 2:
            continue
        a, b = rr[0], rr[1]
        na = min(ncomp, len(a['exc']), len(b['exc']))
        diffs = [abs(a['exc'][i]-b['exc'][i]) for i in range(na)]
        # the root with the largest doubles weight
        ia = int(np.argmax(a['doubles'])); ib = int(np.argmax(b['doubles']))
        dd = abs(a['exc'][ia]-b['exc'][ib]) if ia == ib else float('nan')
        rows.append(dict(molecule=mol, xc=a['xc'], N=N, seeds=(a['seed'], b['seed']),
                         ground_diff=abs(a['e0']-b['e0'])*HA,
                         max_exc_diff=max(diffs), rms_exc_diff=float(np.sqrt(np.mean(np.array(diffs)**2))),
                         exc_diffs=diffs, double_index=ia, double_diff=dd,
                         double_exc_a=a['exc'][ia], double_doubles_a=a['doubles'][ia],
                         rms_a=a['rms'], rms_b=b['rms']))
    return rows


def table(rows, ncomp=6):
    lines = ['| molecule | N | ground diff (eV) | max exc diff (eV) | rms exc diff (eV) | '
             'double-state exc A (eV) | double weight | double diff (eV) |',
             '|---|---|---|---|---|---|---|---|']
    for r in rows:
        lines.append(f"| {r['molecule']} | {r['N']} | {r['ground_diff']:.4f} | {r['max_exc_diff']:.4f} | "
                     f"{r['rms_exc_diff']:.4f} | {r['double_exc_a']:.3f} | {r['double_doubles_a']:.2f} | "
                     f"{r['double_diff']:.4f} |")
    return '\n'.join(lines) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mols', default='butadiene,CH2O,glyoxal')
    ap.add_argument('--xc', default='lc_blyp')
    ap.add_argument('--Ns', default='1024,4096,16384')
    ap.add_argument('--seeds', default='1,2')
    ap.add_argument('--nstates', type=int, default=8)
    ap.add_argument('--out', default='results/task3')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    recs = []
    for name in args.mols.split(','):
        recs += run_molecule(name, args.xc, [int(x) for x in args.Ns.split(',')],
                             [int(x) for x in args.seeds.split(',')],
                             nstates=args.nstates, out=args.out)
    rows = compare(recs)
    with open(os.path.join(args.out, f'convergence_{args.xc}.json'), 'w') as f:
        json.dump(dict(records=recs, comparison=rows), f, indent=1)
    with open(os.path.join(args.out, f'convergence_table_{args.xc}.md'), 'w') as f:
        f.write(table(rows))
    print(table(rows))


if __name__ == '__main__':
    main()
