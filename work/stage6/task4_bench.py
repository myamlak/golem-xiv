"""Stage 6, task 4: run the double-excitation benchmark molecules.

Protocol fixed before the broad run: basis 6-31+G* (the "Pople" basis of the
published TBE table), functional LC-BLYP, automatic active space from the
supplied rule (state-averaged TDA NTOs, nst = 2, threshold 0.12, kmax = 5),
static screening, current-weighted rotations, unweighted fit (eps = infinity
from the two-atom model).  Reference energies: TBE/Pop from
refdata/benchmark.json.  Results are appended to a JSON file after every
molecule so the run can be resumed.
"""
import argparse
import json
import os
import time

import numpy as np

import requant as RQ
import task4

HA = 27.2114


def orbital_character(ctx):
    mol, C, act = ctx['mol'], ctx['C'], ctx['act']
    Ca = C[:, act]
    S = mol.intor('int1e_ovlp')
    labs = mol.ao_labels(fmt=None)
    out = []
    for j in range(Ca.shape[1]):
        c = Ca[:, j]
        pop = c*(S@c)
        order = np.argsort(-np.abs(pop))[:3]
        parts = [f"{labs[i][1]}{labs[i][0]+1} {labs[i][2]}{labs[i][3]} {pop[i]:+.2f}" for i in order]
        out.append(dict(index=int(act[j]), energy=float(ctx['moe'][act[j]]), top=parts))
    return out


def run_molecule(name, xc, basis, nst, nsamp, seed, level, nstates, screen=True):
    at = task4.geometry(name)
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
    return dict(molecule=name, xc=xc, basis=basis, nst=nst, nsamp=nsamp, seed=seed,
                level=level, k=int(r['k']), nel=int(r['nel']), act=list(map(int, r['act'])),
                orbitals=orbital_character(ctx),
                kappa_std=r['rot']['kappa_std'] if r.get('rot') else None,
                e0=float(e0), e_scf=float(r['e_scf']), rms=float(r['r']*HA),
                neff=float(r['neff']), roots=roots,
                prepare_seconds=prep, sample_seconds=samp,
                reference=task4.states_of(name))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mols', required=True)
    ap.add_argument('--xc', default='lc_blyp')
    ap.add_argument('--basis', default='6-31+g*')
    ap.add_argument('--nst', type=int, default=2)
    ap.add_argument('--nsamp', type=int, default=1024)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--level', type=int, default=1)
    ap.add_argument('--nstates', type=int, default=12)
    ap.add_argument('--outfile', default='results/task4/bench.json')
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.outfile), exist_ok=True)
    recs = []
    if os.path.exists(args.outfile):
        try:
            recs = json.load(open(args.outfile))
        except Exception:
            recs = []
    done = {r.get('molecule') for r in recs if 'failed' not in r}
    for name in args.mols.split(','):
        if name in done:
            print(f'skip {name} (already done)', flush=True)
            continue
        try:
            rec = run_molecule(name, args.xc, args.basis, args.nst, args.nsamp, args.seed,
                               args.level, args.nstates)
        except Exception as ex:
            print(f"FAILED {name}: {type(ex).__name__}: {ex}", flush=True)
            recs.append(dict(molecule=name, failed=f'{type(ex).__name__}: {ex}',
                             xc=args.xc, basis=args.basis, nst=args.nst, nsamp=args.nsamp,
                             seed=args.seed, reference=task4.states_of(name)))
            json.dump(recs, open(args.outfile, 'w'), indent=1)
            continue
        recs.append(rec)
        json.dump(recs, open(args.outfile, 'w'), indent=1)
        print(f"== {name} {args.xc}/{args.basis} k {rec['k']} nel {rec['nel']} act {rec['act']} "
              f"rms {rec['rms']:.3f} prep {rec['prepare_seconds']:.0f}s samp {rec['sample_seconds']:.0f}s", flush=True)
        print('   ' + ' | '.join(f"{'SxTxQ'[x['mult']-1]}{x['exc']:.2f}[d{x['w'][2]:.2f}]" for x in rec['roots'][:9]), flush=True)
        for s in rec['reference']:
            print(f"   ref {s['state']} {s['kind']} {s['percent_T1']}% : pople {s['tbe_pople']:.3f}", flush=True)


if __name__ == '__main__':
    main()
