"""Per-seed fragment-gate report following the per-seed decision rule.

Reads JSON records produced by ``frag_gate.py`` and reports, for each
functional, separation and seed: raw dE0 and dExc, mean, two-point sample
standard deviation |x1-x2|/sqrt(2), range, absolute per-seed pass flags, the
separate seed-agreement <= 0.03 eV test, and the intermediate-distance curve.
No averages are used to rescue a failing seed.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re

HA = 27.2114
SEPS = [3.5, 6.0, 10.0, 20.0, 50.0]


def _load(path):
    if not os.path.exists(path):
        return None
    return json.load(open(path))


def _tag(xc, N, seed, sigma, delta, ridge):
    return f'{xc}_N{N}_s{seed}_sg{sigma:g}_d{delta:g}_r{ridge:g}'


def _gaps(rec, nlow=2):
    e = rec['energies']
    return [(e[i] - e[0]) * HA for i in range(1, min(len(e), nlow + 1))]


def build_report(outdir, xcs=('lc_blyp', 'pbe'), N=16384, seeds=(1, 2),
                 sigma=3.0, delta=1e-3, ridge=1e-3):
    out = {}
    for xc in xcs:
        func = {}
        monos = {}
        for s in seeds:
            rec = _load(os.path.join(outdir, 'mono_' + _tag(xc, N, s, sigma, delta, ridge) + '.json'))
            if rec is not None:
                monos[s] = rec
        if len(monos) < len(seeds):
            func['error'] = f"missing monomers: {sorted(monos)}"
            out[xc] = func
            continue
        # local excitation roots of monomers (first two available roots)
        mon_gaps = {s: _gaps(monos[s], 2) for s in seeds}
        rows = []
        for L in SEPS:
            pairs = {}
            for s in seeds:
                rec = _load(os.path.join(outdir,
                                         f'pair_L{L:g}_' + _tag(xc, N, s, sigma, delta, ridge) + '.json'))
                if rec is not None:
                    pairs[s] = rec
            if len(pairs) < len(seeds):
                rows.append(dict(L=L, error=f"missing pairs: {sorted(pairs)}"))
                continue
            row = dict(L=float(L), seeds={})
            vals = {}
            for s in seeds:
                # dE0 and first excitation relative to the same-seed monomer
                dE0 = (pairs[s]['energies'][0] - 2.0 * monos[s]['energies'][0]) * HA
                pg = _gaps(pairs[s], 4)
                mg = mon_gaps[s]
                dExc = (pg[0] - mg[0]) if pg and mg else None
                # two near-degenerate local roots when present
                pair_roots = pg[:2] if len(pg) >= 2 else pg
                centroid = (sum(pair_roots) / len(pair_roots) - mg[0]) if pair_roots and mg else None
                split = (pair_roots[1] - pair_roots[0]) if len(pair_roots) >= 2 else None
                vals[s] = dict(dE0=float(dE0), dExc=float(dExc),
                               dExc_centroid=(None if centroid is None else float(centroid)),
                               pair_local_split_eV=(None if split is None else float(split)),
                               pair_gaps_eV=[float(x) for x in pg[:4]],
                               monomer_gaps_eV=[float(x) for x in mg])
            if len(seeds) >= 2:
                s1, s2 = seeds[0], seeds[1]
                def stats(key):
                    x1, x2 = vals[s1][key], vals[s2][key]
                    if x1 is None or x2 is None:
                        return None
                    return dict(seed=s1, values=[x1, x2], mean=0.5*(x1+x2),
                                sample_std=abs(x1-x2)/(2.0**0.5),
                                range=abs(x1-x2), agree=bool(abs(x1-x2) <= 0.03))
                row['dE0'] = stats('dE0')
                row['dExc'] = stats('dExc')
                row['dExc_centroid'] = stats('dExc_centroid')
                row['pair_local_split_eV'] = stats('pair_local_split_eV')
                # per-seed absolute limits
                for s in seeds:
                    e0_lim = 0.02 if abs(L-20.0) < 1e-6 else (0.03 if abs(L-50.0) < 1e-6 else None)
                    exc_lim = 0.03
                    v = vals[s]
                    v['abs_threshold_dE0'] = e0_lim
                    v['abs_threshold_dExc'] = exc_lim
                    v['pass_dE0'] = None if e0_lim is None else bool(abs(v['dE0']) <= e0_lim)
                    v['pass_dExc'] = bool(abs(v['dExc']) <= exc_lim)
                row['gate'] = None
                if abs(L-20.0) < 1e-6 or abs(L-50.0) < 1e-6:
                    abs_pass = all(vals[s]['pass_dE0'] and vals[s]['pass_dExc'] for s in seeds)
                    agree_pass = (row['dE0']['agree'] and row['dExc']['agree'])
                    row['gate'] = dict(absolute_per_seed_pass=bool(abs_pass),
                                       seed_agreement_pass=bool(agree_pass),
                                       passed=bool(abs_pass and agree_pass))
                row['seeds'] = {str(s): vals[s] for s in seeds}
            else:
                row['seeds'] = {str(s): vals[s] for s in seeds}
            rows.append(row)
        func['N'] = int(N)
        func['seeds'] = list(seeds)
        func['sigma'] = sigma
        func['delta'] = delta
        func['ridge'] = ridge
        func['monomers'] = {str(s): dict(E0=float(monos[s]['energies'][0]),
                                         gaps_eV=[float(x) for x in mon_gaps[s]],
                                         energies=[float(x) for x in monos[s]['energies']],
                                         mult=[int(x) for x in monos[s]['mult']])
                            for s in seeds}
        func['rows'] = rows
        out[xc] = func
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--outdir', default='results/frag_gate')
    ap.add_argument('--xcs', default='lc_blyp,pbe')
    ap.add_argument('--N', type=int, default=16384)
    ap.add_argument('--seeds', default='1,2')
    ap.add_argument('--sigma', type=float, default=3.0)
    ap.add_argument('--delta', type=float, default=1e-3)
    ap.add_argument('--ridge', type=float, default=1e-3)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    rep = build_report(args.outdir, tuple(args.xcs.split(',')), args.N,
                       tuple(map(int, args.seeds.split(','))), args.sigma,
                       args.delta, args.ridge)
    for xc, f in rep.items():
        print(f'== {xc} ==')
        if 'error' in f:
            print(' ', f['error'])
            continue
        for r in f['rows']:
            if 'error' in r:
                print(f"  L={r['L']:g}: {r['error']}")
                continue
            de = r.get('dE0')
            dx = r.get('dExc')
            print(f"  L={r['L']:g}: "
                  + (f"dE0 {de['values'][0]:+.4f}/{de['values'][1]:+.4f} "
                     f"range {de['range']:.4f} agree {de['agree']}" if de else 'dE0 n/a')
                  + (f" | dExc {dx['values'][0]:+.4f}/{dx['values'][1]:+.4f} "
                     f"range {dx['range']:.4f} agree {dx['agree']}" if dx else ' | dExc n/a')
                  + (f" | gate {r['gate']}" if r.get('gate') is not None else ''))
    if args.out:
        json.dump(rep, open(args.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
