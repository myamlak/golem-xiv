"""Release-gate validation of the matrix-free static screening.

Runs exact four-centre and/or density-fitting comparisons against the dense
``prepare`` oracle on butadiene / 6-31G / full pi (4e, 4o) at fixed RKS
reference, orbitals, grid and SOBR sample.

Usage:
    python validate_screen.py --xc lc_blyp --mode exact|df|both [--nsamp 64]
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import time

import numpy as np

import requant as RQ
import screen_iter as SI

BUTADIENE = ('C 0 0.611 1.855; C 0 -0.091 0.706; C 0 0.091 -0.706; C 0 -0.611 -1.855;'
             'H 0 1.7 1.827; H 0 -0.106 2.696; H 0 -1.18 0.73; H 0 1.18 -0.73;'
             'H 0 0.106 -2.696; H 0 -1.7 -1.827')


def compare_arrays(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    diff = np.abs(a - b)
    denom = max(1.0, float(np.max(np.abs(a))), float(np.max(np.abs(b))))
    return dict(max_abs=float(diff.max()), max_rel=float(diff.max() / denom),
                norm_a=float(np.linalg.norm(a)), norm_b=float(np.linalg.norm(b)))


def _solve_channel(rc, uc, um, diag_c, diag_s, tol, cycle=16):
    t = time.time()
    sol = SI.solve_sources(rc, uc, um, tol=tol, precond='dense',
                           prec_c=diag_c, prec_s=diag_s, progress=True,
                           cycle=cycle, atol=2e-10)
    return sol, time.time() - t


def run_butadiene(xc='lc_blyp', mode='exact', nsamp=64, nstates=8,
                  level=1, seed=1, tol=1e-10, batch_size=16, cache=None,
                  auxbasis=None, cycle=16):
    t0 = time.time()
    if cache and os.path.exists(cache):
        ctx = pickle.load(open(cache, 'rb'))
        # PySCF's pickle drops the _opt cache; restore an empty one.
        ctx['m']._opt = {}
        prep_s = 0.0
        print(f'loaded cache: {cache}', flush=True)
    else:
        ctx = RQ.prepare(BUTADIENE, '6-31g', xc, 4, 4, level=level,
                         screen=True, mode='current', screen_store=True)
        prep_s = time.time() - t0
        if cache:
            tmp = cache + '.tmp'
            pickle.dump(ctx, open(tmp, 'wb'))
            os.replace(tmp, cache)
            print(f'saved cache: {cache}', flush=True)
    print(f'prepare: xc={xc} act={ctx["act"]} k={ctx["k"]} nel={ctx["nel"]} '
          f'occ={len(ctx["occ"])} vir={len(ctx["vir"])} '
          f'converged={ctx["converged"]} {prep_s:.2f}s', flush=True)
    sd = ctx['screen_dense']
    p0 = SI.projection(ctx)
    nov = p0['nov']
    print(f'projection: nov={nov} Fov_full={p0["Fov_full_norm"]:.3e} '
          f'Fov_inact={p0["Fov_inact_norm"]:.3e} '
          f'Foo_offdiag={p0["Foo_offdiag"]:.3e} Fvv_offdiag={p0["Fvv_offdiag"]:.3e}',
          flush=True)
    # Shared dense oracle data.
    Xc_d = sd['uc'].T @ np.linalg.solve(sd['Mc'], sd['uc'])
    Xs_d = sd['um'].T @ np.linalg.solve(sd['Ms'], sd['um'])
    eig_c = np.linalg.eigvalsh(sd['Mc'])
    eig_s = np.linalg.eigvalsh(sd['Ms'])
    diag_c = np.diag(sd['Mc']).copy()
    diag_s = np.diag(sd['Ms']).copy()
    Ds, e_det = RQ.sample_context(ctx, nsamp, seed, mode='current')
    pairs_dense = list(zip(*np.triu_indices(ctx['k'])))
    es_d = SI.screening_es(pairs_dense, Ds, Xc_d, Xs_d, D0=ctx['D0'])
    ctx_dense = dict(ctx)
    ctx_dense['Xc'], ctx_dense['Xs'] = Xc_d, Xs_d
    r_d = RQ.evaluate(ctx_dense, nsamp, seed, eps=None, nstates=nstates)
    ed = np.array([s['e'] for s in r_d['spectrum']])
    rng = np.random.default_rng(12345)
    X = rng.standard_normal((nov, 3))
    out = dict(xc=xc, mode=mode, act=list(map(int, ctx['act'])),
               nov=int(nov), prepare_seconds=prep_s,
               dense=dict(eig_c=dict(min=float(eig_c[0]), max=float(eig_c[-1])),
                          eig_s=dict(min=float(eig_s[0]), max=float(eig_s[-1])),
                          diag_min=dict(c=float(diag_c.min()), s=float(diag_s.min())),
                          ctx_Xc=compare_arrays(Xc_d, ctx['Xc']),
                          ctx_Xs=compare_arrays(Xs_d, ctx['Xs']),
                          roots=ed.tolist()))
    print('dense eigenvalues c:', out['dense']['eig_c'], 's:', out['dense']['eig_s'],
          'diag_min', out['dense']['diag_min'], flush=True)

    def check(label, use_df):
        t1 = time.time()
        rc = SI.make_response(ctx, use_df=use_df, max_memory=1200,
                              batch_size=batch_size,
                              auxbasis=auxbasis if use_df else None)
        p = rc['p']
        res = dict(use_df=bool(use_df))
        if use_df:
            res['df_meta'] = rc['df_meta']
            print('DF meta:', json.dumps(rc['df_meta'], sort_keys=True), flush=True)
        Mc_act = SI.apply_Mc(rc, X)
        Ms_act = SI.apply_Ms(rc, X)
        res['op_c'] = compare_arrays(Mc_act, sd['Mc'] @ X)
        res['op_s'] = compare_arrays(Ms_act, sd['Ms'] @ X)
        res['sym_c'] = SI.bilinear_symmetry(lambda z: SI.apply_Mc(rc, z), nov, nvec=2)
        res['sym_s'] = SI.bilinear_symmetry(lambda z: SI.apply_Ms(rc, z), nov, nvec=2)
        pairs, uc, um = SI.pair_sources(rc, batch_size=batch_size)
        res['source_c'] = compare_arrays(uc, sd['uc'])
        res['source_m'] = compare_arrays(um, sd['um'])
        print(label, 'operator c/s:', res['op_c']['max_rel'], res['op_s']['max_rel'],
              'sym:', res['sym_c']['max_rel'], res['sym_s']['max_rel'],
              'source:', res['source_c']['max_rel'], res['source_m']['max_rel'],
              flush=True)
        sol, solve_s = _solve_channel(rc, uc, um, diag_c, diag_s, tol, cycle=cycle)
        res['solve_seconds'] = solve_s
        res['solve'] = {k: sol[k] for k in ('max_iter_c', 'max_iter_s', 'max_res_c',
                                            'max_res_s', 'max_abs_res_c',
                                            'max_abs_res_s', 'all_converged_c',
                                            'all_converged_s', 'seconds')}
        res['Xc'] = compare_arrays(sol['Xc'], Xc_d)
        res['Xs'] = compare_arrays(sol['Xs'], Xs_d)
        es_i = SI.screening_es(pairs, Ds, sol['Xc'], sol['Xs'], D0=ctx['D0'])
        res['es'] = compare_arrays(es_i, es_d)
        ctx_i = dict(ctx)
        ctx_i['Xc'], ctx_i['Xs'] = sol['Xc'], sol['Xs']
        r_i = RQ.evaluate(ctx_i, nsamp, seed, eps=None, nstates=nstates)
        ei = np.array([s['e'] for s in r_i['spectrum']])
        res['roots'] = compare_arrays(ei, ed)
        res['rms'] = dict(dense=float(r_d['r']), iterative=float(r_i['r']))
        res['seconds'] = time.time() - t1
        print(label, 'solve:', res['solve'], 'Xc:', res['Xc']['max_abs'],
              'Xs:', res['Xs']['max_abs'], 'es max abs:', res['es']['max_abs'],
              'roots max abs:', res['roots']['max_abs'], flush=True)
        return res

    if mode in ('exact', 'both'):
        out['exact'] = check('exact', False)
    if mode in ('df', 'both'):
        out['df'] = check('df', True)
    out['seconds'] = time.time() - t0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--xc', default='lc_blyp')
    ap.add_argument('--mode', choices=['exact', 'df', 'both'], default='exact')
    ap.add_argument('--df', action='store_true', help='alias for --mode df')
    ap.add_argument('--nsamp', type=int, default=64)
    ap.add_argument('--nstates', type=int, default=8)
    ap.add_argument('--level', type=int, default=1)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--tol', type=float, default=1e-10)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--cycle', type=int, default=16)
    ap.add_argument('--auxbasis', default=None)
    ap.add_argument('--cache', default=None)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    mode = 'df' if args.df else args.mode
    res = run_butadiene(args.xc, mode=mode, nsamp=args.nsamp,
                        nstates=args.nstates, level=args.level, seed=args.seed,
                        tol=args.tol, batch_size=args.batch_size,
                        cache=args.cache, auxbasis=args.auxbasis,
                        cycle=args.cycle)
    print(json.dumps(res, indent=2, sort_keys=True))
    if args.out:
        with open(args.out, 'w') as f:
            json.dump(res, f, indent=2, sort_keys=True)


if __name__ == '__main__':
    main()
