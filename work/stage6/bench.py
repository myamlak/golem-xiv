"""Stage 6 determinant-fit benchmark (orbit ensemble, rule U, symmetry).

Usage: python bench.py --mols Glyoxal --xc lc_blyp --N 4096 --seeds 1,2 \
           --outdir results/bench [--sigma 3 --delta 1e-3 --ridge 1e-3] [--nosym]

Resumable: results/bench/<xc>/<molecule>.json is written after both seeds; an existing
file is kept unless --force.
"""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import time

import numpy as np
import pyscf
from pyscf import gto
from scipy.optimize import linear_sum_assignment

import fastxc as XC
import requant as RQ
import screen_iter as SI
import symmetry as SYM
import class_h as CH
import main_orbitals as MO
import task4 as T4

HA = RQ.HA
BOHR = 0.529177210903
PYSCF_VERSION = pyscf.__version__


def load_states():
    """The 47 states of the design and test sets and, when the file exists, the states
    of the final test (refdata/states_final.csv, same columns, ids from 100)."""
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'refdata')
    rows = []
    for name in ('states47.csv', 'states_final.csv'):
        path = os.path.join(folder, name)
        if os.path.exists(path):
            with open(path, newline='') as fh:
                rows += list(csv.DictReader(fh))
    ids = [int(r['id']) for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError('refdata: a state id appears twice')
    out = []
    for r in rows:
        st = r['state']
        i = 0
        while i < len(st) and st[i].isdigit():
            i += 1
        mult = int(st[:i])
        irrep = st[i:]
        pct = r['percent_T1'].strip()
        out.append(dict(id=int(r['id']), molecule=r['molecule'], state=st, mult=mult,
                        irrep=irrep, cls=r['class'],
                        percent_T1=(float(pct) if pct != '' else None),
                        tbe=float(r['TBE_6-31+G*']), tbe_avdz=float(r['TBE_avdz']),
                        tbe_avtz=float(r['TBE_avtz']), set=r['set']))
    return out


STATES = load_states()
MAIN_ORBITALS, MAIN_ORBITALS_SHA256 = MO.load_table()

# Reference-table symmetry label aliases.  The benchmark table labels the
# totally symmetric state of the planar centrosymmetric diazete (C2h in the
# supplied geometry) as 1A1 rather than Ag; alias it for matching only and
# keep the table's label in the record.
REF_IRREP_ALIAS = {'Diazete': {'A1': 'Ag'}}


def reference_irrep(molecule, irrep):
    return REF_IRREP_ALIAS.get(molecule, {}).get(irrep, irrep)


def target_double_weight(r):
    """Target double character for one-to-one state matching.

    Normal states use 1 - percent_T1/100.  The table's exceptions (Be 31%,
    nitrous acid 50%, cyclopentadienone 1A1 74%) are listed as genuine; keep
    their class label and treat them as genuine doubles (weight 0.95).
    """
    cls = r.get('cls', r.get('class'))
    pct = r.get('percent_T1')
    if pct is None:
        return 0.95 if cls == 'genuine' else 0.4
    pct = float(pct)
    if cls == 'genuine' and pct > 25.0:
        return 0.95
    if cls == 'partial' and pct < 25.0:
        return 0.4
    return max(0.0, min(1.0, 1.0 - pct / 100.0))


def load_safe():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'refdata', 'table2_safe.csv')
    out = {}
    if os.path.exists(path):
        for r in csv.DictReader(open(path)):
            out[(r['molecule'], r['state'])] = (r['safe'].strip().upper() == 'Y')
    return out


SAFE = load_safe()


def git_state():
    """Commit of this file's repository and the uncommitted Python files in it."""
    here = os.path.dirname(os.path.abspath(__file__))

    def git(*args):
        return subprocess.check_output(['git', '-C', here, *args], text=True)
    changed = [x[3:] for x in git('status', '--porcelain', '--', '*.py').splitlines()]
    return dict(commit=git('rev-parse', 'HEAD').strip(), uncommitted=sorted(changed))


def geo_hash(name):
    return hashlib.sha256(json.dumps(T4.GEO[name], sort_keys=True).encode()).hexdigest()


def basis_hash(basis, name):
    """SHA-256 of the exponents and coefficients that the molecule uses."""
    elements = sorted({row[0] for row in T4.GEO[name]})
    data = {e: gto.basis.load(basis, e) for e in elements}
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def bare_class_h(ctx, info, nstates, delta_H=1e-3):
    """Bare CASCI spectrum and class-H W before any DFA determinant fit."""
    bare, bare_sp = CH.bare_spectrum(ctx, nstates=nstates, detail=True,
                                     delta_H=delta_H)
    meta = dict(
        definition='bare CASCI projector probability',
        hamiltonian='frozen-core physical h_eff + active (pq|rs); no DFA correction or screening',
        delta_H=float(delta_H), d_H=int(bare['d_H']), d_B=int(bare['d_B']),
        H_idx=list(map(int, bare['H_idx'])), B_idx=list(map(int, bare['B_idx'])),
        e_homo=float(bare['e_homo']), e_H=[float(x) for x in bare['e_H']],
        gap_below=bare['gap_below'], gap_above=bare['gap_above'],
        active_occ_pos=list(map(int, bare['active_occ_pos'])),
        active_vir_pos=list(map(int, bare['active_vir_pos'])),
        occ_leak=float(bare['occ_leak']), vir_leak=float(bare['vir_leak']),
        core_leak=float(bare['core_leak']),
        e_const=float(bare['ecore']),
        states=[dict(e=float(s['e']), mult=int(s['mult']), W=float(s['W']),
                     W_info=dict(W=float(s['W_info']['W']),
                                 d_H=int(s['W_info']['d_H']),
                                 optimization=s['W_info'].get('optimization'),
                                 grid_max=s['W_info'].get('grid_max'),
                                 residual=float(s['W_info'].get('residual', 0.0)),
                                 u=s['W_info'].get('u'),
                                 ncalls=int(s['W_info'].get('ncalls', 0))))
                for s in bare_sp],
    )
    return dict(bare=bare, bare_sp=bare_sp, meta=meta)


def active_classes(ctx, sinfo, atoms):
    """Class (pi, n, pi*, s*, ryd or the atomic shell) of every active orbital."""
    k, nd = ctx['k'], ctx['nel']//2
    return MO.orbital_classes(sinfo['info'], atoms, sinfo['Us'], sinfo['orb_labels'],
                              [p < nd for p in range(k)],
                              MO.valence_weights(ctx['mol'], ctx['Ca']))


def attach_types(mults, spectrum, k, classes):
    """Attach the share of every configuration type to the multiplets."""
    for m in mults:
        m['types'] = MO.mean_types([MO.ci_types(spectrum[j]['c'], *spectrum[j]['st'],
                                                k, classes) for j in m['states']])


def attach_bare_W(mults, spectrum, bare_sp):
    """Attach bare-CASCI W to fitted multiplets by CI-subspace overlap matching.

    W is defined on the fixed bare CASCI states, never on the fitted FCI state.
    Fitted and bare states are matched within each multiplicity by the modulus
    squared CI overlap (Hungarian assignment); the multiplets receive the mean
    and the full per-state list of the matched bare W values."""
    W_fit = [None] * len(spectrum)
    ov_fit = [0.0] * len(spectrum)
    mults_unique = sorted({int(s['mult']) for s in spectrum} |
                          {int(s['mult']) for s in bare_sp})
    for m in mults_unique:
        fi = [i for i, s in enumerate(spectrum) if int(s['mult']) == m]
        bi = [j for j, s in enumerate(bare_sp) if int(s['mult']) == m]
        if not fi or not bi:
            continue
        C = np.zeros((len(fi), len(bi)))
        for a, i in enumerate(fi):
            ci = np.asarray(spectrum[i]['c']).ravel()
            for b, j in enumerate(bi):
                cj = np.asarray(bare_sp[j]['c']).ravel()
                n1, n2 = np.linalg.norm(ci), np.linalg.norm(cj)
                C[a, b] = abs(float(ci @ cj) / max(1e-300, n1*n2))**2
        ri, ci = linear_sum_assignment(-C)
        for a, b in zip(ri, ci):
            i, j = fi[a], bi[b]
            W_fit[i] = bare_sp[j].get('W')
            ov_fit[i] = float(C[a, b])
    for mm in mults:
        ids = mm['states']
        Ws = [W_fit[i] for i in ids]
        vals = [float(w) for w in Ws if w is not None]
        mm['W_list'] = Ws
        mm['W'] = float(np.mean(vals)) if vals else None
        mm['W_min'] = float(min(vals)) if vals else None
        mm['W_max'] = float(max(vals)) if vals else None
        mm['W_overlap'] = float(min(ov_fit[i] for i in ids))
    return W_fit, ov_fit


def parse_ctx(at, basis, xc, level=1, screen=True, mode='orbit',
              tau_sym=1e-6, delta_H=1e-3, screen_method='dense',
              screen_df=False, screen_auxbasis=None, screen_max_memory=1200,
              screen_batch_size=8, screen_tol=1e-10):
    """Prepare context + symmetry group; returns (ctx, sinfo) where sinfo holds
    Us, group info, orbital labels, closure/leakage, Fock stationarity and
    reference stability."""
    t = time.time()
    info = SYM.analyze_group(at)
    space = dict(sym_closure=True, symmetry=info, tau_sym=tau_sym)
    ctx = RQ.prepare(at, basis, xc, 'auto', 2, level=level, screen=screen,
                     mode=mode, space=space, screen_method=screen_method,
                     screen_df=screen_df, screen_auxbasis=screen_auxbasis,
                     screen_max_memory=screen_max_memory,
                     screen_batch_size=screen_batch_size,
                     screen_tol=screen_tol)
    prep_s = time.time() - t
    Us, closure, aores = SYM.active_group_matrices(ctx['mol'], ctx['Ca'], info['ops'],
                                                   info['center'])
    energies = np.asarray(ctx['moe'])[ctx['act']]
    orb_labels, orb_blocks = SYM.orbital_irreps(Us, ctx['k'], info, energies)
    sp = ctx.get('space') or {}
    tda_e = [e for t_ in sp.get('tda', []) for e in t_['energies_eV']]
    ref_stable = bool(min(tda_e) > 0.0) if tda_e else True
    try:
        proj = SI.projection(ctx)
        stat = dict(Fov_full_norm=proj['Fov_full_norm'],
                    Fov_inact_norm=proj['Fov_inact_norm'],
                    Foo_offdiag=proj['Foo_offdiag'],
                    Fvv_offdiag=proj['Fvv_offdiag'])
    except Exception as ex:
        stat = dict(error=f'{type(ex).__name__}: {ex}')
    symdiag = sp.get('symmetry_closure')
    try:
        grid_info = dict(level=int(level), n_points=int(len(ctx['m'].grids.coords)))
    except Exception:
        grid_info = dict(level=int(level), n_points=None)
    sinfo = dict(info=info, Us=Us, closure=float(closure), aores=float(aores),
                 grid=grid_info,
                 orb_labels=orb_labels, orb_blocks=[{k_: v_ for k_, v_ in b_.items()
                                                     if k_ != 'orbitals'} for b_ in orb_blocks],
                 ref_stable=ref_stable, tda_min_eV=(float(min(tda_e)) if tda_e else None),
                 prep_seconds=prep_s, stationarity=stat,
                 symmetry_leakage=(symdiag.get('leakage_after') if symdiag else None),
                 symmetry_diagnostics=symdiag,
                 screen_meta=ctx.get('screen_meta'),
                 reference_symmetrization=ctx.get('reference_symmetrization'),
                 screen_method=screen_method, screen_df=bool(screen_df),
                 screen_auxbasis=screen_auxbasis)
    return ctx, sinfo


def run_seed(ctx, sinfo, N, seed, sigma, delta, ridge, nstates, symmetrize=True,
             detail=True, bare_info=None, workers=1, classes=None):
    sym = sinfo['Us'] if symmetrize else None
    r = RQ.orbit_fit(ctx, N, seed, sigma=sigma, delta=delta, ridge=ridge,
                     nstates=nstates, sym=sym, symmetrize=symmetrize, detail=detail,
                     workers=workers)
    mults = SYM.assign_multiplets(r['spectrum'], sinfo['Us'], ctx['k'], sinfo['info'])
    if classes is not None:
        attach_types(mults, r['spectrum'], ctx['k'], classes)
    for m in mults:
        st = [r['spectrum'][j] for j in m['states']]
        m['vecs'] = np.array([x['c'].ravel() for x in st])
        m['states_detail'] = st
        m['e_abs_list'] = [float(x['e']) for x in st]
        m['w2_list'] = [float(x['w'][2]) for x in st]
    if bare_info is not None:
        attach_bare_W(mults, r['spectrum'], bare_info['bare_sp'])
    else:
        for m in mults:
            m['W'] = None
            m['W_list'] = [None] * len(m['states'])
    e0 = mults[0]['e']
    for m in mults:
        m['exc'] = float((m['e'] - e0) * HA)
    return dict(rms=float(r['rms']), mults=mults, e0=float(e0),
                spectrum_mults=[int(x['mult']) for x in r['spectrum']])


def match_seed_multiplets(m1, m2):
    """Match multiplets of two seeds by (mult, irrep) and CI subspace overlap.
    Returns list of (a, b, overlap, seed_diff_eV)."""
    out = []
    keys = sorted({(m['mult'], m['irrep']) for m in m1} |
                  {(m['mult'], m['irrep']) for m in m2})
    for key in keys:
        A = [m for m in m1 if (m['mult'], m['irrep']) == key]
        B = [m for m in m2 if (m['mult'], m['irrep']) == key]
        if not A or not B:
            continue
        C = np.zeros((len(A), len(B)))
        for i, a in enumerate(A):
            for j, b in enumerate(B):
                s = np.linalg.svd(a['vecs'] @ b['vecs'].T, compute_uv=False)
                C[i, j] = float(np.mean(s*s))
        ri, ci = linear_sum_assignment(-C)
        for i, j in zip(ri, ci):
            a, b = A[i], B[j]
            out.append(dict(a=a, b=b, overlap=float(C[i, j]),
                            seed_diff_eV=float(abs(a['exc'] - b['exc']))))
    return out


def match_reference(molecule, matched_pairs, rule='orbitals'):
    """Assign computed (seed-averaged) multiplets to reference rows.

    rule 'orbitals' uses the main orbitals of the states (main_orbitals.py) and never
    the reference energy.  rule 'energy' is the rule of the runs before it, kept so
    that the old numbers can be formed again as a comparison.
    Returns [(reference row, state or None, note)]."""
    refs = [s for s in STATES if s['molecule'] == molecule]
    # averaged multiplets (use seed1/seed2 matched pairs)
    # classify computed multiplets by (mult, irrep)
    by_key = {}
    for p in matched_pairs:
        a, b = p['a'], p['b']
        if float(a.get('exc', 1.0)) < 1e-4 and float(b.get('exc', 1.0)) < 1e-4:
            continue
        Wa, Wb = a.get('W'), b.get('W')
        if Wa is not None and Wb is not None:
            Wavg = 0.5 * (Wa + Wb)
        else:
            Wavg = Wa if Wa is not None else Wb
        la, lb = a.get('W_list'), b.get('W_list')
        if la is not None and lb is not None and len(la) == len(lb):
            W_list = [None if (x is None or y is None) else 0.5*(x+y)
                      for x, y in zip(la, lb)]
        else:
            W_list = la if la is not None else lb
        rec = dict(mult=a['mult'], irrep=a['irrep'], dim=a['dim'], deg=a['deg'],
                   e=0.5*(a['e'] + b['e']), exc=0.5*(a['exc'] + b['exc']),
                   seed_diff=p['seed_diff_eV'], overlap=p['overlap'],
                   w0=0.5*(a['w0'] + b['w0']), w1=0.5*(a['w1'] + b['w1']),
                   w2=0.5*(a['w2'] + b['w2']), W=Wavg, W_list=W_list,
                   W_min=(min([x for x in W_list if x is not None])
                          if W_list and any(x is not None for x in W_list) else None),
                   W_max=(max([x for x in W_list if x is not None])
                          if W_list and any(x is not None for x in W_list) else None),
                   W_overlap=min(a.get('W_overlap', 0.0), b.get('W_overlap', 0.0))
                   if (a.get('W_overlap') is not None and b.get('W_overlap') is not None)
                   else None,
                   comps=[(x - 0.5*(a['e'] + b['e'])) * HA
                          for x in a['e_list']],
                   char_err=max(a['char_err'], b['char_err']))
        if a.get('types') is not None and b.get('types') is not None:
            rec['types'] = MO.mean_types([a['types'], b['types']])
        by_key.setdefault((a['mult'], a['irrep']), []).append(rec)
    if rule == 'orbitals':
        rows = [dict(r, irrep=reference_irrep(molecule, r['irrep'])) for r in refs]
        got = MO.match(rows, [c for v in by_key.values() for c in v], MAIN_ORBITALS)
        return [(r, *got[int(r['id'])]) for r in refs]
    if rule != 'energy':
        raise ValueError(f'unknown matching rule {rule!r}')
    out = []
    for r in refs:
        key = (r['mult'], reference_irrep(molecule, r['irrep']))
        cand = by_key.get(key, [])
        out.append((r, cand))
    # group by key for ranking
    status = {}
    groups = {}
    for idx, (r, cand) in enumerate(out):
        groups.setdefault((r['mult'], reference_irrep(molecule, r['irrep'])), []).append(idx)
    res = [None]*len(out)
    for key, idxs in groups.items():
        refs_k = [out[i][0] for i in idxs]
        cand = out[idxs[0]][1]
        if not cand:
            for ri in range(len(refs_k)):
                res[idxs[ri]] = (refs_k[ri], None)
            continue
        C = np.zeros((len(refs_k), len(cand)))
        for i, r in enumerate(refs_k):
            wd = target_double_weight(r)
            for j, c in enumerate(cand):
                cost = abs(float(c['exc']) - float(r['tbe']))
                diff = float(c['w2']) - wd
                cost += 10.0 * diff * diff
                C[i, j] = cost
        ri_idx, ci_idx = linear_sum_assignment(C)
        assigned = {int(i): int(j) for i, j in zip(ri_idx, ci_idx)}
        for i, r in enumerate(refs_k):
            j = assigned.get(i)
            res[idxs[i]] = (r, cand[j] if j is not None else None)
    return [(r, c, dict(rule='energy')) for r, c in res]


def molecule_run(name, xc, basis='6-31+g*', N=4096, seeds=(1, 2), sigma=3.0, delta=1e-3,
                 ridge=1e-3, nstates=40, symmetrize=True, level=1, screen=True,
                 delta_H=1e-3, screen_method='dense', screen_df=False,
                 screen_auxbasis=None, workers=1):
    at = T4.geometry(name)
    t0 = time.time()
    try:
        ctx, sinfo = parse_ctx(at, basis, xc, level=level, screen=screen,
                               delta_H=delta_H, screen_method=screen_method,
                               screen_df=screen_df,
                               screen_auxbasis=screen_auxbasis)
    except Exception as ex:
        return dict(molecule=name, functional=xc, error=f'{type(ex).__name__}: {ex}',
                    failed=True, seconds=round(time.time() - t0, 1))
    sp = ctx.get('space') or {}
    try:
        bare_info = bare_class_h(ctx, sinfo, nstates, delta_H=delta_H)
    except Exception as ex:
        return dict(molecule=name, functional=xc,
                    error=f'bare CASCI: {type(ex).__name__}: {ex}',
                    failed=True, seconds=round(time.time() - t0, 1))
    classes = active_classes(ctx, sinfo, at)
    seeds_out = []
    for seed in seeds:
        t = time.time()
        try:
            r = run_seed(ctx, sinfo, N, seed, sigma, delta, ridge, nstates,
                         symmetrize=symmetrize, detail=True, bare_info=bare_info,
                         workers=workers, classes=classes)
        except Exception as ex:
            return dict(molecule=name, functional=xc, error=f'seed {seed}: {type(ex).__name__}: {ex}',
                        failed=True, seconds=round(time.time() - t0, 1))
        r['seconds'] = round(time.time() - t, 1)
        seeds_out.append(r)
        print(f'  {name} {xc} seed {seed} rms {r["rms"]:.3f} {r["seconds"]}s', flush=True)
    if len(seeds_out) >= 2:
        pairs = match_seed_multiplets(seeds_out[0]['mults'], seeds_out[1]['mults'])
    else:
        pairs = [dict(a=m, b=m, overlap=1.0, seed_diff_eV=0.0) for m in seeds_out[0]['mults']]
    refmatch = match_reference(name, pairs)
    by_energy = {int(r['id']): c for r, c, _ in match_reference(name, pairs, 'energy')}
    active = dict(nel=int(ctx['nel']), norb=int(ctx['k']), rule=sp.get('rule', 'U/2'),
                  occ_weights=[float(x) for x in sp.get('occ_weights', [])],
                  virt_weights=[float(x) for x in sp.get('virt_weights', [])],
                  irreps=list(sinfo['orb_labels']), classes=list(classes),
                  tda_converged=bool(sp.get('tda_converged', True)),
                  reference_stable=bool(sinfo['ref_stable']),
                  tda_min_eV=sinfo['tda_min_eV'],
                  closure=sinfo['closure'],
                  symmetry_leakage=sinfo.get('symmetry_leakage'),
                  symmetry_diagnostics=sinfo.get('symmetry_diagnostics'),
                  stationarity=sinfo.get('stationarity'),
                  screen_meta=sinfo.get('screen_meta'),
                  reference_symmetrization=sinfo.get('reference_symmetrization'),
                  screen_method=sinfo.get('screen_method'),
                  screen_df=sinfo.get('screen_df'),
                  screen_auxbasis=sinfo.get('screen_auxbasis'),
                  orb_blocks=sinfo['orb_blocks'],
                  rule_parameters=dict(delta_E=sp.get('delta_E'),
                                       delta_w=sp.get('delta_w'),
                                       tau_sym=sp.get('tau_sym'), thr=sp.get('thr'),
                                       pool_thr=sp.get('pool_thr'),
                                       kmax=sp.get('kmax'),
                                       kmax_exceeded=sp.get('kmax_exceeded')))
    sampling = dict(law='orbit', sigma=sigma, delta=delta, ridge=ridge, N=N,
                    seeds=list(seeds), symmetrised=bool(symmetrize),
                    fit_rms_eV=[float(r['rms']) for r in seeds_out])
    code = dict(git_state(), pyscf=PYSCF_VERSION, numpy=np.__version__,
                xc_backend=XC.backend())
    records = []
    for r, c, note in refmatch:
        rec = dict(schema='stage6-doubles/1', target_id=int(r['id']),
                   molecule=name, state=r['state'],
                   **{'class': r['cls']}, percent_T1=r['percent_T1'], set=r['set'])
        if c is None:
            rec['class_H'] = None
            rec['W_below_homo'] = None
            rec['W'] = None
            rec['result'] = dict(status=('not_represented' if sinfo['ref_stable']
                                         else 'reference_unstable'),
                                 energy_eV=None, seed_difference_eV=None,
                                 irrep=r['irrep'], multiplicity=r['mult'],
                                 doubles_weight=None)
        else:
            W = c.get('W')
            rec['class_H'] = None if W is None else bool(W < 0.5)
            rec['W_below_homo'] = None if W is None else float(W)
            rec['W'] = None if W is None else float(W)
            status = 'matched' if sinfo['ref_stable'] else 'reference_unstable'
            rec['result'] = dict(status=status, energy_eV=float(c['exc']),
                                 seed_difference_eV=float(c['seed_diff']),
                                 irrep=c['irrep'], multiplicity=c['mult'],
                                 doubles_weight=float(c['w2']),
                                 singles_weight=float(c['w1']),
                                 ci_overlap=float(c['overlap']),
                                 component_spread_eV=float(max(c['comps']) - min(c['comps'])),
                                 deg=int(c['deg']),
                                 W_below_homo=None if W is None else float(W),
                                 W_list=c.get('W_list'), W_min=c.get('W_min'),
                                 W_max=c.get('W_max'),
                                 W_bare_overlap=c.get('W_overlap'))
        e = by_energy[int(r['id'])]
        rec['matching'] = dict(note, table_sha256=MAIN_ORBITALS_SHA256,
                               types=None if c is None else c['types'],
                               energy_rule_eV=None if e is None else float(e['exc']))
        rec['geometry_sha256'] = geo_hash(name)
        rec['basis'] = basis
        rec['basis_sha256'] = basis_hash(basis, name)
        rec['method'] = 'determinant-fit'
        rec['functional'] = xc
        rec['grid'] = dict(sinfo.get('grid', dict(level=level)))
        rec['active'] = active
        rec['sampling'] = sampling
        rec['reference'] = dict(tbe_eV=r['tbe'], basis='6-31+G*',
                                safe=SAFE.get((name, r['state'])),
                                tbe_avtz_eV=r['tbe_avtz'])
        rec['pprpa'] = None
        rec['class_h_definition'] = bare_info['meta']
        rec['code'] = code
        records.append(rec)
    # extra diagnostics
    summary = dict(molecule=name, functional=xc, records=records,
                   multiplets=[dict(mult=m['mult'], irrep=m['irrep'], deg=m['deg'],
                                    dim=m['dim'], e_exc=float(m['exc']),
                                    w0=float(m['w0']), w1=float(m['w1']),
                                    w2=float(m['w2']),
                                    W=None if m.get('W') is None else float(m['W']),
                                    W_list=m.get('W_list'),
                                    W_min=m.get('W_min'), W_max=m.get('W_max'),
                                    W_overlap=m.get('W_overlap'),
                                    char_err=float(m['char_err']), types=m.get('types'),
                                    states=list(map(int, m['states'])))
                               for m in seeds_out[0]['mults']],
                   seed_matches=[dict(mult=p['a']['mult'], irrep=p['a']['irrep'],
                                      e1=p['a']['exc'], e2=p['b']['exc'],
                                      seed_diff=p['seed_diff_eV'], overlap=p['overlap'])
                                 for p in pairs],
                   active=active, sampling=sampling,
                   class_h_definition=bare_info['meta'], code=code,
                   seconds=round(time.time() - t0, 1))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mols', required=True)
    ap.add_argument('--xc', default='lc_blyp')
    ap.add_argument('--basis', default='6-31+g*')
    ap.add_argument('--N', type=int, default=4096)
    ap.add_argument('--seeds', default='1,2')
    ap.add_argument('--sigma', type=float, default=3.0)
    ap.add_argument('--delta', type=float, default=1e-3)
    ap.add_argument('--ridge', type=float, default=1e-3)
    ap.add_argument('--nstates', type=int, default=40)
    ap.add_argument('--level', type=int, default=1)
    ap.add_argument('--delta-H', type=float, default=1e-3)
    ap.add_argument('--screen-method', choices=['dense', 'iter'], default='dense')
    ap.add_argument('--screen-df', action='store_true')
    ap.add_argument('--screen-auxbasis', default=None)
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--noscreen', action='store_true')
    ap.add_argument('--nosym', action='store_true')
    ap.add_argument('--outdir', default='results/bench')
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    outdir = os.path.join(args.outdir, args.xc)
    os.makedirs(outdir, exist_ok=True)
    seeds = tuple(map(int, args.seeds.split(',')))
    for name in args.mols.split(','):
        path = os.path.join(outdir, name + '.json')
        if os.path.exists(path) and not args.force:
            print('skip existing', path, flush=True)
            continue
        print(f'== {name} {args.xc} N={args.N}', flush=True)
        rec = molecule_run(name, args.xc, basis=args.basis, N=args.N, seeds=seeds,
                           sigma=args.sigma, delta=args.delta, ridge=args.ridge,
                           nstates=args.nstates, symmetrize=not args.nosym,
                           level=args.level, screen=not args.noscreen,
                           delta_H=args.delta_H,
                           screen_method=args.screen_method,
                           screen_df=args.screen_df,
                           screen_auxbasis=args.screen_auxbasis,
                           workers=args.workers)
        tmp = path + '.tmp'
        json.dump(rec, open(tmp, 'w'), indent=1, default=float)
        os.replace(tmp, path)
        if rec.get('failed'):
            print('FAILED', name, rec.get('error'), flush=True)
            continue
        print(f'== {name} done {rec["seconds"]}s active {rec["active"]["nel"]}e '
              f'{rec["active"]["norb"]}o irr {rec["active"]["irreps"]} closure {rec["active"]["closure"]:.1e}',
              flush=True)
        for rr in rec['records']:
            res = rr['result']
            if res['status'] == 'matched':
                print(f"   {rr['state']:12s} {rr['class']:8s} e {res['energy_eV']:8.3f} "
                      f"ref {rr['reference']['tbe_eV']:8.3f} err {res['energy_eV']-rr['reference']['tbe_eV']:+.3f} "
                      f"sd {res['seed_difference_eV']:.3f} w2 {res['doubles_weight']:.2f} "
                      f"W {rr['W_below_homo'] if rr['W_below_homo'] is not None else float('nan'):.2f}",
                      flush=True)
            else:
                print(f"   {rr['state']:12s} {rr['class']:8s} NOT REPRESENTED", flush=True)


if __name__ == '__main__':
    main()
