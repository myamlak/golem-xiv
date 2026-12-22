"""Stage 6, task 2: scan the occupation weight exp(-(E - E_min)/eps) on the fragment test.

For each functional and design seed the determinant samples of the single H2 and the
H2 pair (local current-weighted rotations) are built once and the weighted fit is
repeated for a list of eps.  Reports the ground-state additivity error
E(AB) - 2 E(A) and the difference of the lowest excitation alone and in the pair.

Usage: python task2_scan.py [--ns 1024] [--xcs lc_blyp,pbe] [--seeds 1,2] [--mode local]
"""
import argparse
import json
import os
import time

import numpy as np

import c_local as CL

R_BOND = 1.6
R_FRAG = 50.0
ONE = f'H 0 0 0; H 0 0 {R_BOND}'
TWO = ONE + f'; H {R_FRAG} 0 0; H {R_FRAG} 0 {R_BOND}'
EPS_GRID = [None, 0.5, 0.3, 0.2, 0.15, 0.1, 0.075, 0.05, 0.04, 0.03, 0.02, 0.01, 0.005]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ns', type=int, default=1024)
    ap.add_argument('--xcs', default='lc_blyp,pbe')
    ap.add_argument('--seeds', default='1,2')
    ap.add_argument('--mode', default='local')
    ap.add_argument('--out', default='results/task2')
    ap.add_argument('--save', action='store_true')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    occ1, occ2 = CL.pattern_lists()
    recs = []
    for xc in args.xcs.split(','):
        for seed in [int(s) for s in args.seeds.split(',')]:
            t = time.time()
            d1 = CL.sample(ONE, 2, 2, args.mode, occ1, seed, xc, args.ns)
            d2 = CL.sample(TWO, 4, 4, args.mode, occ2, seed, xc, args.ns)
            if args.save:
                np.savez_compressed(os.path.join(args.out, f'samples_{xc}_{args.mode}_{seed}.npz'),
                                    A1=d1['A'], b1=d1['b'], q1=d1['q'],
                                    A2=d2['A'], b2=d2['b'], q2=d2['q'])
            print(f"== {xc} {args.mode} seed {seed} N={args.ns} ({time.time()-t:.0f}s sampling)", flush=True)
            for eps in EPS_GRID:
                sol1, res1 = CL.fit_solve(d1, eps)
                sol2, res2 = CL.fit_solve(d2, eps)
                e1 = CL.diagonalise(sol1, 2, 2)
                e2 = CL.diagonalise(sol2, 4, 4)
                dE = float((e2[0] - 2*e1[0])*CL.HA)
                ex1 = float((e1[1] - e1[0])*CL.HA)
                ex2 = float((e2[1] - e2[0])*CL.HA)
                w2 = np.ones(len(d2['b'])) if eps is None else np.exp(-(d2['b'] - d2['b'].min())/eps)
                neff2 = float(w2.sum()**2/(w2**2).sum())
                row = dict(xc=xc, mode=args.mode, seed=seed, ns=args.ns,
                           eps=None if eps is None else float(eps),
                           dE_ground=dE, exc_one=ex1, exc_two=ex2, dexc=ex2-ex1,
                           fit_rms_one=float(np.std(res1)), fit_rms_two=float(np.std(res2)),
                           neff_two=neff2,
                           e_two=(e2*CL.HA).tolist())
                recs.append(row)
                print(f"  eps {str(eps):>6s}: dE {dE:+.3f} exc alone {ex1:.3f} pair {ex2:.3f} "
                      f"diff {ex2-ex1:+.3f} | rms {row['fit_rms_one']:.3f} {row['fit_rms_two']:.3f} "
                      f"Neff {neff2:.0f}", flush=True)
    with open(os.path.join(args.out, f'task2_scan_{args.mode}_{args.ns}.json'), 'w') as f:
        json.dump(recs, f, indent=1)


if __name__ == '__main__':
    main()
