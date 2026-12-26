"""Sensitivity of butadiene and formaldehyde excitations to delta and ridge."""
import argparse
import json
import os
import time

import numpy as np

import bench as B
import requant as RQ
import task4 as T4

HA = RQ.HA


def target_exc(mults, irrep, mult=1):
    cand = [m for m in mults if m['mult'] == mult and m['irrep'] == irrep]
    if not cand:
        return None
    m = max(cand, key=lambda x: x['w2'])
    return dict(exc=float(m['exc']), w2=float(m['w2']), deg=int(m['deg']),
                e=float(m['e']))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--N', type=int, default=1024)
    ap.add_argument('--xc', default='lc_blyp')
    ap.add_argument('--seeds', default='1,2')
    ap.add_argument('--mols', default='Butadiene,Formaldehyde')
    ap.add_argument('--out', default='results/sensitivity.json')
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    settings = [(1e-3, 1e-3), (3e-4, 1e-3), (3e-3, 1e-3),
                (1e-3, 3e-4), (1e-3, 3e-3)]
    targets = {'Butadiene': ('Ag', 1), 'Formaldehyde': ('A1', 1)}
    seeds = list(map(int, args.seeds.split(',')))
    res = {}
    if os.path.exists(args.out) and not args.force:
        res = json.load(open(args.out))
    for name in args.mols.split(','):
        at = T4.geometry(name)
        t = time.time()
        ctx, sinfo = B.parse_ctx(at, '6-31+g*', args.xc)
        irrep, mult = targets[name]
        print(f'== {name} active {ctx["nel"]}e {ctx["k"]}o {sinfo["orb_labels"]} prep {time.time()-t:.0f}s',
              flush=True)
        for delta, ridge in settings:
            key = f'{name}|{delta:g}|{ridge:g}|N{args.N}|{args.xc}'
            if key in res and not args.force:
                continue
            exs = []
            t = time.time()
            for seed in seeds:
                r = B.run_seed(ctx, sinfo, args.N, seed, 3.0, delta, ridge, 40,
                               symmetrize=True, detail=True)
                tt = target_exc(r['mults'], irrep, mult)
                exs.append(tt)
            mean_exc = float(np.mean([e['exc'] for e in exs]))
            rec = dict(molecule=name, xc=args.xc, N=args.N, seeds=seeds, delta=delta,
                       ridge=ridge, irrep=irrep, mult=mult, exc=mean_exc,
                       exc_seeds=[e['exc'] for e in exs],
                       w2=[e['w2'] for e in exs], seconds=round(time.time()-t, 1))
            res[key] = rec
            json.dump(res, open(args.out, 'w'), indent=1)
            print(f'  d {delta:g} r {ridge:g} exc {mean_exc:.4f} '
                  f'(seeds {exs[0]["exc"]:.4f}/{exs[1]["exc"]:.4f}) {rec["seconds"]}s',
                  flush=True)
        nom = res.get(f'{name}|0.001|0.001|N{args.N}|{args.xc}')
        if nom:
            for key, rec in res.items():
                if rec['molecule'] == name and rec['xc'] == args.xc and rec['N'] == args.N:
                    rec['move_eV'] = rec['exc'] - nom['exc']
            json.dump(res, open(args.out, 'w'), indent=1)
            print('  moves', {k.split('|')[1]+'/'+k.split('|')[2]: round(v['move_eV'], 4)
                               for k, v in res.items()
                               if v['molecule'] == name and v['xc'] == args.xc
                               and v['N'] == args.N}, flush=True)


if __name__ == '__main__':
    main()
