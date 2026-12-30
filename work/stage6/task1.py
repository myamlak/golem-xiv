"""Stage 6, task 1: reproduce the fragment probe and resolve the fit error by charge.

For each functional, sampling mode and seed, samples a single H2 and a pair of H2
molecules 50 A apart with the same determinant distributions as the supplied probe,
fits the spin-free 1+2-body operator by least squares, and reports:

  * E(AB) - 2 E(A) and the lowest excitation energy alone and in the pair (probe output);
  * the fit residual per determinant binned by the fragment charge q = 2 - n_A,
    where n_A is the electron number of the active orbitals of the first molecule.

Usage: python task1.py [--ns 1024] [--xcs lc_blyp,pbe] [--seeds 1,2] [--out results/task1]
"""
import argparse
import csv
import json
import os
import time

import numpy as np

import c_local as CL

R_BOND = 1.6        # H2 bond length, A
R_FRAG = 50.0       # distance between the two molecules, A
ONE = f'H 0 0 0; H 0 0 {R_BOND}'
TWO = ONE + f'; H {R_FRAG} 0 0; H {R_FRAG} 0 {R_BOND}'
HAAR = {'one': [((0,), (0,)), ((0, 1), ())],
        'two': [((0, 1), (0, 1)), ((0, 1, 2), (0,))]}


def charge_energies(q, b):
    """Mean determinant energy per integer fragment charge, relative to q = 0."""
    qr = np.round(q)
    lo = np.abs(q - qr) < 1e-3
    out = []
    q0 = np.abs(q) < 1e-3
    if not q0.any():
        return out
    e0 = float(np.mean(b[q0]))
    for v in sorted(set(qr[lo].tolist())):
        m = lo & (qr == v)
        out.append(dict(q=float(v), n=int(m.sum()),
                        dE_eV=float((np.mean(b[m]) - e0)*CL.HA)))
    return out


def run_pair(xc, seed, ns, mode):
    occ1, occ2 = CL.pattern_lists()
    if mode == 'haar':
        o1, o2 = HAAR['one'], HAAR['two']
    else:
        o1, o2 = occ1, occ2
    d1 = CL.sample(ONE, 2, 2, mode, o1, seed, xc, ns)
    sol1, res1 = CL.fit_solve(d1)
    c1 = CL.compact(d1, sol1, res1)
    d2 = CL.sample(TWO, 4, 4, mode, o2, seed, xc, ns)
    sol2, res2 = CL.fit_solve(d2)
    c2 = CL.compact(d2, sol2, res2)
    out = dict(xc=xc, seed=seed, mode=mode, ns=ns,
               e_one=list(c1['energies']), e_two=list(c2['energies']),
               exc_one=float(c1['exc'][0]), exc_two=float(c2['exc'][0]),
               dE_ground=float((c2['energies'][0] - 2*c1['energies'][0])*CL.HA),
               fit_rms_one=c1['fit_rms'], fit_rms_two=c2['fit_rms'],
               charge_one=CL.charge_table(d1['q'], res1),
               charge_two=CL.charge_table(d2['q'], res2),
               nA_two=dict(mean=float(d2['nA'].mean()), std=float(d2['nA'].std()),
                           integer_fraction=float(np.mean(np.abs(d2['nA']-np.round(d2['nA'])) < 1e-6))),
               M_eigs_one=list(map(float, d1['M_eigs'])),
               M_eigs_two=list(map(float, d2['M_eigs'])),
               indA=d2['indA'].tolist() if d2['indA'] is not None else None,
               energy_range_two=dict(min=float(d2['b'].min()), max=float(d2['b'].max()),
                                     spread_eV=float((d2['b'].max()-d2['b'].min())*CL.HA)),
               charge_energy_two=charge_energies(d2['q'], d2['b']))
    out['res_one'] = res1.tolist()
    out['res_two'] = res2.tolist()
    out['q_one'] = d1['q'].tolist()
    out['q_two'] = d2['q'].tolist()
    out['b_two_eV'] = ((d2['b'] - d2['b'].min())*CL.HA).tolist()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ns', type=int, default=1024)
    ap.add_argument('--xcs', default='lc_blyp,pbe')
    ap.add_argument('--seeds', default='1,2')
    ap.add_argument('--modes', default='haar,local')
    ap.add_argument('--out', default='results/task1')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    results = []
    rows = []
    log = []
    for xc in args.xcs.split(','):
        for mode in args.modes.split(','):
            for seed in [int(s) for s in args.seeds.split(',')]:
                t = time.time()
                r = run_pair(xc, seed, args.ns, mode)
                r['seconds'] = time.time() - t
                results.append(r)
                line = (f"{xc} {mode:5s} seed {seed} N={args.ns}: "
                        f"E(AB)-2E(A) = {r['dE_ground']:+.3f} eV | lowest local excitation: "
                        f"alone {r['exc_one']:.3f}, in pair {r['exc_two']:.3f} | "
                        f"fit rms {r['fit_rms_one']:.3f} {r['fit_rms_two']:.3f} eV | "
                        f"{r['seconds']:.0f}s")
                print(line, flush=True)
                log.append(line)
                for system, key in (('one', 'charge_one'), ('two', 'charge_two')):
                    tot = sum(x['ss'] for x in r[key]) or 1.0
                    for x in r[key]:
                        rows.append(dict(xc=xc, mode=mode, seed=seed, ns=args.ns,
                                         system=system, q=x['q'], n=x['n'],
                                         rms_eV=f"{x['rms']:.4f}", mean_eV=f"{x['mean']:+.4f}",
                                         maxabs_eV=f"{x['maxabs']:.4f}",
                                         ss_share=f"{x['ss']/tot:.4f}"))
    with open(os.path.join(args.out, 'task1_summary.json'), 'w') as f:
        json.dump([{kk: vv for kk, vv in r.items()
                    if kk not in ('res_one', 'res_two', 'q_one', 'q_two', 'b_two_eV')}
                   for r in results], f, indent=1)
    with open(os.path.join(args.out, 'task1_charge_table.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    np.savez(os.path.join(args.out, 'task1_samples.npz'),
             **{f'{r["xc"]}_{r["mode"]}_{r["seed"]}_{k}': np.array(r[k])
                for r in results for k in ('res_one', 'res_two', 'q_one', 'q_two', 'b_two_eV')})
    with open(os.path.join(args.out, 'task1.log'), 'w') as f:
        f.write('\n'.join(log) + '\n')


if __name__ == '__main__':
    main()
