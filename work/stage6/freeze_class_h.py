"""Freeze class-H W values and list from bare CASCI before a benchmark run.

Bare CASCI spectrum in the rule-U active space (physical frozen-core
Hamiltonian, no DFA fit and no static screening).  The W projector probability
of each bare multiplet is matched to the reference rows by multiplicity, irrep
and double character using the same one-to-one rule as bench.py.  W < 0.5 is
class H.

Usage: python freeze_class_h.py --set test --out results/class_h_frozen_test.json --jobs 3
"""
import argparse
import json
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool

import numpy as np
from scipy.optimize import linear_sum_assignment

import bench as B
import symmetry as SYM
import task4 as T4

HA = B.HA


def _wd(r):
    return B.target_double_weight(r)


def frozen_molecule(name, basis='6-31+g*', xc='lc_blyp', level=1,
                    nstates=40, delta_H=1e-3):
    at = T4.geometry(name)
    ctx, sinfo = B.parse_ctx(at, basis, xc, level=level, screen=False,
                             delta_H=delta_H)
    bi = B.bare_class_h(ctx, sinfo, nstates, delta_H=delta_H)
    bare_sp = bi['bare_sp']
    mults = SYM.assign_multiplets(bare_sp, sinfo['Us'], ctx['k'], sinfo['info'])
    e0 = mults[0]['e']
    for m in mults:
        m['exc'] = float((m['e'] - e0) * HA)
        Ws = [bare_sp[j].get('W') for j in m['states']]
        vals = [float(w) for w in Ws if w is not None]
        m['W_list'] = Ws
        m['W'] = float(np.mean(vals)) if vals else None
        m['W_min'] = float(min(vals)) if vals else None
        m['W_max'] = float(max(vals)) if vals else None
    refs = [s for s in B.STATES if s['molecule'] == name]
    out = {}
    by_key = {}
    for m in mults:
        by_key.setdefault((int(m['mult']), m['irrep']), []).append(m)
    groups = {}
    for r in refs:
        groups.setdefault((r['mult'], B.reference_irrep(name, r['irrep'])), []).append(r)
    for r in refs:
        out[int(r['id'])] = dict(
            target_id=int(r['id']), molecule=name, state=r['state'],
            mult=int(r['mult']), irrep=B.reference_irrep(name, r['irrep']),
            tbe=float(r['tbe']),
            status='not_represented', W=None, W_list=None, class_H=None)
    for key, rs in groups.items():
        cand = [m for m in by_key.get(key, [])
                if not (m['mult'] == 1 and abs(m['exc']) < 1e-4)]
        if not cand:
            continue
        C = np.zeros((len(rs), len(cand)))
        for i, r in enumerate(rs):
            wd = _wd(r)
            for j, m in enumerate(cand):
                C[i, j] = abs(m['exc'] - r['tbe']) + 10.0 * (m['w2'] - wd)**2
        ri, ci = linear_sum_assignment(C)
        for i, j in zip(ri, ci):
            r, m = rs[i], cand[j]
            W = None if m['W'] is None else float(m['W'])
            out[int(r['id'])] = dict(
                target_id=int(r['id']), molecule=name, state=r['state'],
                mult=int(r['mult']), irrep=r['irrep'], tbe=float(r['tbe']),
                status='matched', bare_exc_eV=float(m['exc']),
                bare_irrep=m['irrep'], bare_dim=int(m['dim']),
                bare_deg=int(m['deg']), bare_w2=float(m['w2']),
                bare_w1=float(m['w1']), bare_w0=float(m['w0']),
                bare_char_err=float(m['char_err']),
                W=W, W_list=[None if x is None else float(x) for x in m['W_list']],
                W_min=None if m['W_min'] is None else float(m['W_min']),
                W_max=None if m['W_max'] is None else float(m['W_max']),
                class_H=None if W is None else bool(W < 0.5))
    meta = dict(molecule=name, active=dict(
        nel=int(ctx['nel']), norb=int(ctx['k']),
        irreps=list(sinfo['orb_labels']),
        occ_weights=[float(x) for x in (ctx.get('space') or {}).get('occ_weights', [])],
        virt_weights=[float(x) for x in (ctx.get('space') or {}).get('virt_weights', [])]),
        class_h_definition=bi['meta'])
    return meta, [out[int(r['id'])] for r in refs]


def _worker(task):
    name, basis, xc, level, nstates, delta_H = task
    t = time.time()
    try:
        meta, recs = frozen_molecule(name, basis=basis, xc=xc, level=level,
                                     nstates=nstates, delta_H=delta_H)
        return name, meta, recs, time.time() - t, None
    except Exception as ex:
        return name, dict(error=f'{type(ex).__name__}: {ex}',
                          seconds=round(time.time() - t, 1)), [], \
            time.time() - t, traceback.format_exc()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='test')
    ap.add_argument('--mols', default=None)
    ap.add_argument('--basis', default='6-31+g*')
    ap.add_argument('--xc', default='lc_blyp')
    ap.add_argument('--level', type=int, default=1)
    ap.add_argument('--nstates', type=int, default=40)
    ap.add_argument('--delta-H', type=float, default=1e-3)
    ap.add_argument('--out', default=None)
    ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    if args.mols:
        mols = args.mols.split(',')
    else:
        mols = []
        for s in B.STATES:
            if args.set in ('all', s['set']) and s['molecule'] not in mols:
                mols.append(s['molecule'])
    outpath = args.out or f'results/class_h_frozen_{args.set}.json'
    res = {}
    if os.path.exists(outpath) and not args.force:
        try:
            res = json.load(open(outpath))
        except Exception:
            res = {}
    rows = res.setdefault('rows', {})
    metas = res.setdefault('molecules', {})
    res['schema'] = 'class-h-frozen/1'
    res['basis'] = args.basis
    res['functional'] = args.xc
    res['level'] = args.level
    res['delta_H'] = args.delta_H
    res['rule'] = 'U/2'
    res['class_h_threshold'] = 0.5
    todo = [name for name in mols
            if args.force or name not in metas or metas[name].get('error')]
    tasks = [(name, args.basis, args.xc, args.level, args.nstates, args.delta_H)
             for name in todo]
    if args.jobs > 1 and len(tasks) > 1:
        broken = False
        # One fresh worker per molecule frees PySCF/TDA memory after each task
        # and isolates a transient allocation failure from the other workers.
        ex = ProcessPoolExecutor(max_workers=args.jobs, max_tasks_per_child=1)
        try:
            futs = [ex.submit(_worker, task) for task in tasks]
            for fut in as_completed(futs):
                try:
                    name, meta, recs, dt, err = fut.result()
                except BrokenProcessPool as ex_:
                    print(f'WORKER_POOL_BROKEN: {ex_}', flush=True)
                    broken = True
                    break
                if err:
                    print(err, flush=True)
                    metas[name] = meta
                    print(f'FAILED {name} {meta["error"]}', flush=True)
                else:
                    metas[name] = meta
                    for r in recs:
                        rows[str(r['target_id'])] = r
                        print(f"  {r['target_id']:02d} {name:24s} {r['state']:10s} "
                              f"{r['irrep']:10s} {r['status']:16s} "
                              f"W {None if r['W'] is None else round(r['W'], 4)} "
                              f"H {r['class_H']} ({dt:.0f}s)", flush=True)
                    print(f'done {name} {dt:.0f}s -> {outpath}', flush=True)
                tmp = outpath + '.tmp'
                json.dump(res, open(tmp, 'w'), indent=1, default=float)
                os.replace(tmp, outpath)
        except BrokenProcessPool as ex_:
            print(f'WORKER_POOL_BROKEN: {ex_}', flush=True)
            broken = True
        if broken:
            for p in list(getattr(ex, '_processes', {}).values()):
                try:
                    p.terminate()
                except Exception:
                    pass
            ex.shutdown(wait=False, cancel_futures=True)
            done = {n for n in todo if n in metas and not metas[n].get('error')}
            print('completed before worker failure:', sorted(done), flush=True)
            print('missing:', sorted(set(todo) - done), flush=True)
        else:
            ex.shutdown(wait=True)
    else:
        for name, meta, recs, dt, err in map(_worker, tasks):
            if err:
                print(err, flush=True)
                metas[name] = meta
                print(f'FAILED {name} {meta["error"]}', flush=True)
            else:
                metas[name] = meta
                for r in recs:
                    rows[str(r['target_id'])] = r
                    print(f"  {r['target_id']:02d} {name:24s} {r['state']:10s} "
                          f"{r['irrep']:10s} {r['status']:16s} "
                          f"W {None if r['W'] is None else round(r['W'], 4)} "
                          f"H {r['class_H']} ({dt:.0f}s)", flush=True)
                print(f'done {name} {dt:.0f}s -> {outpath}', flush=True)
            tmp = outpath + '.tmp'
            json.dump(res, open(tmp, 'w'), indent=1, default=float)
            os.replace(tmp, outpath)


if __name__ == '__main__':
    main()
