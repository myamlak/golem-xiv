#!/usr/bin/env python3
"""Stage 2 Task 4 early deliverable: relaxed L4-poor/L4-rich repair comparison.

For seed 1 and half model sets (20 models per law), compare:
  clip_relax   original max(raw_gap, 2e-3) rule with analytic orbital relaxation;
  shift_relax  Repair 2 common fragment shift with analytic orbital relaxation;
  repair1      full-matrix Aufbau SCF diagnostic.
Errors use the HF-reference law denominator mean(E_HF - E_FCI);
individual model failures are preserved and reported.
"""
import argparse, glob, json, os, pathlib, time
import numpy as np

import laws_stage2 as s2
import relax_stage2 as rs

LAWS = ('L4-poor', 'L4-rich')
CANDIDATES = (('flow_spin', 'spin'), ('flow_two_channel', 'two_channel'))
SHARED = (False, True)
NMODELS = 20


def _model(law, idx):
    rng = np.random.default_rng([1, s2.LAW_IDS[law]])
    m = None
    for _ in range(idx + 1):
        m = s2.LAWS[law][1](rng)
    return m


def _clean_record(r):
    return {k: v for k, v in r.items() if k not in ('C', 'P')}


def _summary_relax(res):
    sel = res['selected']
    recs = [_clean_record(r) for r in res['records']]
    return dict(selected_start=None if sel is None else sel['start_name'],
                selected=None if sel is None else _clean_record(sel),
                n_converged=res['n_converged'], n_starts=res['n_starts'],
                records=recs)


def _summary_repair1(recs):
    clean = [_clean_record(r) for r in recs]
    good = [r for r in clean if r.get('converged') and np.isfinite(r.get('energy_total', float('nan')))]
    sel = min(good, key=lambda r: r['energy_total']) if good else None
    return dict(selected_start=None if sel is None else sel['start'],
                selected=sel, n_converged=len(good), n_starts=len(clean),
                records=clean)


def run_part(part, nparts, maxiter):
    out = []
    tasks = [(law, idx) for law in LAWS for idx in range(NMODELS)]
    for ti, (law, idx) in enumerate(tasks):
        if ti % nparts != part:
            continue
        m0 = _model(law, idx)
        e_fci = float(s2.exact_energy(m0))
        # Base missing-HF denominator is independent of the exchange average for the same
        # Hamiltonian only if prepare is identical; recompute per shared choice below.
        for shared in SHARED:
            s2.SHARED_EXCHANGE = shared
            m = _model(law, idx)
            if not m.prepare():
                out.append(dict(law=law, index=idx, shared_exchange=shared,
                                candidate=None, method=None, ok=False,
                                error='prepare_failed'))
                continue
            missing_hf = float(m.e_hf - e_fci)
            for cname, kind in CANDIDATES:
                fn = s2.flow_spin if cname == 'flow_spin' else s2.flow_two_channel
                for method in ('clip_relax', 'shift_relax', 'repair1'):
                    t = time.time()
                    try:
                        s2.GAP_POLICY = 'clip' if method == 'repair1' else (
                            'shift' if method == 'shift_relax' else 'clip')
                        if method == 'repair1':
                            recs = s2.repair1_aufbau_scf(m, fn, shared=shared)
                            summ = _summary_repair1(recs)
                        else:
                            res = rs.relax_stage2(m, fn, kind=kind, policy=s2.GAP_POLICY,
                                                  shared=shared, maxiter=maxiter, gtol=1e-5)
                            summ = _summary_relax(res)
                        sel = summ['selected']
                        ok = sel is not None and np.isfinite(sel.get('energy_total', float('nan')))
                        energy = float(sel['energy_total']) if ok else None
                        row = dict(law=law, index=idx, shared_exchange=shared,
                                   candidate=cname, method=method, ok=bool(ok),
                                   E_FCI=e_fci, E_HF=m.e_hf, missing_HF=missing_hf,
                                   energy_total=energy,
                                   error=float(energy - e_fci) if ok else None,
                                   n_converged=summ['n_converged'],
                                   n_starts=summ['n_starts'],
                                   selected_start=summ['selected_start'],
                                   selected=sel, records=summ['records'],
                                   seconds=round(time.time() - t, 2))
                    except Exception as exc:
                        row = dict(law=law, index=idx, shared_exchange=shared,
                                   candidate=cname, method=method, ok=False,
                                   error=repr(exc), E_FCI=e_fci, E_HF=m.e_hf,
                                   missing_HF=missing_hf, energy_total=None,
                                   seconds=round(time.time() - t, 2))
                    out.append(row)
    pathlib.Path('_l4_parts').mkdir(exist_ok=True)
    f = pathlib.Path('_l4_parts') / f'part{part}.json'
    json.dump(out, open(f, 'w'), indent=1, default=float)
    print('written', f, 'rows', len(out), flush=True)


def merge(globpat, json_out, log_out):
    rows = []
    for f in sorted(glob.glob(globpat)):
        rows.extend(json.load(open(f)))
    groups = {}
    for r in rows:
        key = (r['law'], r['shared_exchange'], r.get('candidate'), r.get('method'))
        groups.setdefault(key, []).append(r)
    summary = []
    lines = []
    for key in sorted(groups):
        law, shared, cand, method = key
        g = sorted(groups[key], key=lambda x: x['index'])
        okrows = [r for r in g if r.get('ok') and r.get('energy_total') is not None]
        if okrows:
            miss = np.array([r['missing_HF'] for r in okrows])
            mean_miss_ok = float(np.mean(miss))
            errs = np.array([r['energy_total'] - r['E_FCI'] for r in okrows])
            error_pct = float(100.0 * np.mean(np.abs(errs)) / mean_miss_ok)
            bias_pct = float(100.0 * np.mean(errs) / mean_miss_ok)
            worst_pct = float(100.0 * np.max(np.abs(errs)) / mean_miss_ok)
            median_pct = float(100.0 * np.median(np.abs(errs) / np.maximum(miss, 1e-9)))
        else:
            error_pct = bias_pct = worst_pct = median_pct = float('nan')
        srow = dict(law=law, shared_exchange=shared, candidate=cand, method=method,
                    n_models=len(g), n_ok=len(okrows), n_failed=len(g) - len(okrows),
                    n_converged_models=sum(1 for r in g if r.get('ok')),
                    n_start_converged=sum(int(r.get('n_converged', 0)) for r in g),
                    n_start_total=sum(int(r.get('n_starts', 0)) for r in g),
                    error_percent=error_pct, bias_percent=bias_pct,
                    worst_percent=worst_pct, median_relative_percent=median_pct)
        summary.append(srow)
        line = (f"{law:8s} sh={int(shared)} {str(cand):16s} {method:12s} "
                f"ok={srow['n_ok']:2d}/{srow['n_models']:2d} "
                f"starts={srow['n_start_converged']:2d}/{srow['n_start_total']:2d} "
                f"err={error_pct:7.2f} bias={bias_pct:+7.2f} worst={worst_pct:7.2f} "
                f"median={median_pct:7.2f}")
        print(line, flush=True); lines.append(line)
    json.dump(dict(summary=summary, rows=rows), open(json_out, 'w'), indent=1, default=float)
    open(log_out, 'w').write('\n'.join(lines) + '\n')
    print('written', json_out, log_out, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--part', type=int, default=None)
    p.add_argument('--nparts', type=int, default=1)
    p.add_argument('--maxiter', type=int, default=30)
    p.add_argument('--glob', default='_l4_parts/part*.json')
    p.add_argument('--json', default='stage2_l4_repairs_seed1.json')
    p.add_argument('--log', default='stage2_l4_repairs_seed1.log')
    a = p.parse_args()
    if a.part is None:
        merge(a.glob, a.json, a.log)
    else:
        run_part(a.part, a.nparts, a.maxiter)
