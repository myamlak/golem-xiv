"""Fragment gate: two H2 molecules (1.6 A bond) at separation L, 6-31G, level 1.

Run index `seed` uses monomer seed `seed` and pair seed `seed + 10` (the convention of
the prototype pair.py).  Results are stored per job in results/frag_gate/ so a killed
run can resume.
"""
import argparse
import json
import os
import time

import numpy as np

import requant as RQ

HA = RQ.HA
R = 1.6


def atoms(L):
    a = [('H', (0.0, 0.0, 0.0)), ('H', (0.0, 0.0, R))]
    if L:
        a += [('H', (L, 0.0, 0.0)), ('H', (L, 0.0, R))]
    return a


def tag(xc, N, seed, sigma, delta, ridge):
    return f'{xc}_N{N}_s{seed}_sg{sigma:g}_d{delta:g}_r{ridge:g}'


def run_monomer(xc, N, seed, outdir, sigma=3.0, delta=1e-3, ridge=1e-3, nstates=4):
    path = os.path.join(outdir, 'mono_' + tag(xc, N, seed, sigma, delta, ridge) + '.json')
    if os.path.exists(path):
        return json.load(open(path))
    t = time.time()
    ctx = RQ.prepare(atoms(0), '6-31g', xc, 'auto', 2, level=1, screen=True,
                     mode='orbit', full=True)
    r = RQ.orbit_fit(ctx, N, seed, sigma=sigma, delta=delta, ridge=ridge,
                     nstates=nstates)
    rec = dict(kind='monomer', xc=xc, L=0.0, N=N, seed=seed, sigma=sigma, delta=delta,
               ridge=ridge, rms=float(r['rms']),
               energies=[float(x['e']) for x in r['spectrum']],
               mult=[int(x['mult']) for x in r['spectrum']],
               seconds=round(time.time() - t, 1))
    tmp = path + '.tmp'
    json.dump(rec, open(tmp, 'w'), indent=1)
    os.replace(tmp, path)
    print('mono', tag(xc, N, seed, sigma, delta, ridge), 'E0', round(rec['energies'][0], 6),
          'exc1', round((rec['energies'][1]-rec['energies'][0])*HA, 4), rec['seconds'], 's',
          flush=True)
    return rec


def run_pair(xc, L, N, seed, outdir, sigma=3.0, delta=1e-3, ridge=1e-3, nstates=14):
    path = os.path.join(outdir, 'pair_' + f'L{L:g}_' + tag(xc, N, seed, sigma, delta, ridge) + '.json')
    if os.path.exists(path):
        return json.load(open(path))
    t = time.time()
    ctx = RQ.prepare(atoms(L), '6-31g', xc, 'auto', 4, level=1, screen=True,
                     mode='orbit', full=True)
    r = RQ.orbit_fit(ctx, N, seed + 10, sigma=sigma, delta=delta, ridge=ridge,
                     nstates=nstates)
    rec = dict(kind='pair', xc=xc, L=L, N=N, seed=seed, pair_seed=seed + 10,
               sigma=sigma, delta=delta, ridge=ridge, rms=float(r['rms']),
               energies=[float(x['e']) for x in r['spectrum']],
               mult=[int(x['mult']) for x in r['spectrum']],
               seconds=round(time.time() - t, 1))
    tmp = path + '.tmp'
    json.dump(rec, open(tmp, 'w'), indent=1)
    os.replace(tmp, path)
    print('pair', f'L{L:g}', tag(xc, N, seed, sigma, delta, ridge),
          'E0', round(rec['energies'][0], 6),
          'exc1', round((rec['energies'][1]-rec['energies'][0])*HA, 4), rec['seconds'], 's',
          flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['mono', 'pair'], required=True)
    ap.add_argument('--xc', default='lc_blyp')
    ap.add_argument('--L', type=float, default=None)
    ap.add_argument('--N', type=int, default=16384)
    ap.add_argument('--seeds', default='1,2')
    ap.add_argument('--sigma', type=float, default=3.0)
    ap.add_argument('--delta', type=float, default=1e-3)
    ap.add_argument('--ridge', type=float, default=1e-3)
    ap.add_argument('--nstates', type=int, default=None)
    ap.add_argument('--outdir', default='results/frag_gate')
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    for seed in map(int, args.seeds.split(',')):
        if args.mode == 'mono':
            run_monomer(args.xc, args.N, seed, args.outdir, args.sigma, args.delta,
                        args.ridge, args.nstates or 4)
        else:
            run_pair(args.xc, args.L, args.N, seed, args.outdir, args.sigma, args.delta,
                     args.ridge, args.nstates or 14)


if __name__ == '__main__':
    main()
