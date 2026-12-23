"""Stage 6, task 4: double-excitation benchmark from the published 2024 set.

Reference values: Kossoski, Boggio-Pasqua, Loos, Jacquemin, J. Chem. Theory
Comput. 20, 5655 (2024), Table 1 (TBE in three bases; geometries from the
Supporting Information, converted from bohr to angstrom).

Usage: python task4.py --mols Be,Nitroxyl,Formaldehyde --basis 6-31+g* --xc lc_blyp
"""
import argparse
import json
import os
import time

import numpy as np

import requant as RQ

HA = 27.2114
BOHR = 0.529177210903
ELEMENTS = ('C', 'H', 'N', 'O', 'F', 'S', 'B')
GEO = json.load(open('refdata/geometries.json'))['geometries']
REF = json.load(open('refdata/benchmark.json'))['states']


def geometry(name):
    atoms = []
    for row in GEO[name]:
        atoms.append((row[0], tuple(float(v)*BOHR for v in row[1:])))
    return atoms


def states_of(molecule):
    return [s for s in REF if s['molecule'] == molecule]


def run_molecule(name, xc, basis, nst, nsamp, seed, level, nstates, screen=True):
    at = geometry(name)
    t0 = time.time()
    ctx = RQ.prepare(at, basis, xc, 'auto', nst, level=level, screen=screen, mode='current')
    prep = time.time() - t0
    t = time.time()
    r = RQ.evaluate(ctx, nsamp, seed, eps=None, nstates=nstates)
    samp = time.time() - t
    e0 = r['spectrum'][0]['e']
    roots = [dict(e=float(x['e']), mult=int(x['mult']),
                  exc=float((x['e']-e0)*HA), w=[float(v) for v in x['w']])
             for x in r['spectrum'][1:]]
    rec = dict(molecule=name, xc=xc, basis=basis, nst=nst, nsamp=nsamp, seed=seed,
               level=level, k=int(r['k']), nel=int(r['nel']), act=list(map(int, r['act'])),
               kappa_std=r['rot']['kappa_std'] if r.get('rot') else None,
               e0=float(e0), e_scf=float(r['e_scf']), rms=float(r['r']*HA),
               neff=float(r['neff']), roots=roots,
               prepare_seconds=prep, sample_seconds=samp,
               reference=states_of(name))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mols', default='Be,Nitroxyl,Formaldehyde,Ethylene')
    ap.add_argument('--xc', default='lc_blyp')
    ap.add_argument('--basis', default='6-31+g*')
    ap.add_argument('--nst', type=int, default=2)
    ap.add_argument('--nsamp', type=int, default=1024)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--level', type=int, default=1)
    ap.add_argument('--nstates', type=int, default=10)
    ap.add_argument('--noscreen', action='store_true')
    ap.add_argument('--out', default='results/task4')
    ap.add_argument('--tag', default='')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    recs = []
    for name in args.mols.split(','):
        try:
            rec = run_molecule(name, args.xc, args.basis, args.nst, args.nsamp, args.seed,
                               args.level, args.nstates, screen=not args.noscreen)
        except Exception as ex:
            print(f"FAILED {name}: {type(ex).__name__}: {ex}", flush=True)
            recs.append(dict(molecule=name, failed=f'{type(ex).__name__}: {ex}'))
            continue
        recs.append(rec)
        print(f"== {name} {args.xc}/{args.basis} k {rec['k']} nel {rec['nel']} act {rec['act']} "
              f"rms {rec['rms']:.3f} prep {rec['prepare_seconds']:.0f}s samp {rec['sample_seconds']:.0f}s", flush=True)
        print('   ' + ' | '.join(f"{'SxTxQ'[x['mult']-1]}{x['exc']:.2f}[d {x['w'][2]:.2f}]" for x in rec['roots'][:8]), flush=True)
        for s in rec['reference']:
            print(f"   ref {s['state']} {s['kind']} {s['percent_T1']}% : pople {s['tbe_pople']:.3f} avdz {s['tbe_avdz']:.3f} avtz {s['tbe_avtz']:.3f}", flush=True)
        with open(os.path.join(args.out, f'task4_pilot{args.tag}.json'), 'w') as f:
            json.dump(recs, f, indent=1)


if __name__ == '__main__':
    main()
