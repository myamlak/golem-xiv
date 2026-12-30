"""Aggregate Stage 6 design/test benchmark results into tables, JSONL and metrics."""
import argparse
import collections
import glob
import hashlib
import json
import os

import numpy as np
from scipy.optimize import linear_sum_assignment

import bench as B

HA = 27.2114
FUNC_LABEL = {'lc_blyp': 'LC-BLYP', 'pbe0': 'PBE0', 'pbe': 'PBE', 'b3lyp': 'B3LYP'}


def _refs(mol):
    return [s for s in B.STATES if s['molecule'] == mol]


def load_results(outdir):
    """Load molecule result files; return list of records with target_id attached."""
    recs = []
    for path in sorted(glob.glob(os.path.join(outdir, '*', '*.json'))):
        d = json.load(open(path))
        if d.get('failed'):
            # A failed molecule stays in every denominator.
            for ref in _refs(d.get('molecule')):
                recs.append(dict(
                    target_id=int(ref['id']), molecule=ref['molecule'], state=ref['state'],
                    set=ref['set'], functional=d.get('functional'), class_H=None, W=None,
                    reference=dict(tbe_eV=ref['tbe'], tbe_avtz_eV=ref['tbe_avtz'],
                                   safe=B.SAFE.get((ref['molecule'], ref['state']))),
                    result=dict(status='failed', energy_eV=None, reason=d.get('error')),
                    **{'class': ref['cls']}))
            continue
        xc = d.get('functional', os.path.basename(os.path.dirname(path)))
        rows = d.get('records', [])
        refs = _refs(d.get('molecule'))
        for i, r in enumerate(rows):
            rr = dict(r)
            if 'target_id' not in rr:
                rr['target_id'] = int(refs[i]['id']) if i < len(refs) else None
            rr.setdefault('functional', xc)
            rr['_summary'] = dict(active=d.get('active'), sampling=d.get('sampling'),
                                  code=d.get('code'), seconds=d.get('seconds'))
            recs.append(rr)
    return recs


def load_class_h_frozen(path):
    """Load frozen class-H rows keyed by target id."""
    if not path or not os.path.exists(path):
        return {}
    d = json.load(open(path))
    rows = d.get('rows', d) if isinstance(d, dict) else d
    values = rows.values() if isinstance(rows, dict) else rows
    out = {}
    for r in values:
        if r.get('target_id') is not None:
            out[int(r['target_id'])] = r
    return out


def _state_fields(target_id):
    """Return the reference fields of one target id."""
    ref = next(s for s in B.STATES if int(s['id']) == int(target_id))
    return ref


def _attach_state(r, target_id):
    """Point a benchmark record at a target row."""
    ref = _state_fields(target_id)
    r['target_id'] = int(target_id)
    r['molecule'] = ref['molecule']
    r['state'] = ref['state']
    r['class'] = ref['cls']
    r['percent_T1'] = ref['percent_T1']
    r['set'] = ref['set']
    old = dict(r.get('reference') or {})
    old.update(tbe_eV=float(ref['tbe']), basis='6-31+G*',
               safe=B.SAFE.get((ref['molecule'], ref['state'])),
               tbe_avtz_eV=float(ref['tbe_avtz']))
    r['reference'] = old


def apply_class_h_frozen(records, frozen):
    """Attach test records to the pre-run frozen class-H rows.

    The freeze matched each reference row to a bare CASCI state before the
    DFA fit.  The test run matched fitted multiplets to reference rows by
    fitted excitation energy, which can invert two same-symmetry rows (Borole
    1A1, cyclopentadienone 1A1).  Rebuild the assignment inside each
    (molecule, multiplicity, irrep) group from the bare-state W carried on
    every fitted multiplet, then override class-H labels and W from the
    frozen rows.
    """
    info = dict(rows=len(frozen), joined=0, matched=0, changed_class_H=0,
                max_abs_W_diff=0.0, missing=[], W_mismatch=[],
                status_mismatch=[], remapped=[], remap_groups=0,
                remap_incomplete=[], unjoined_frozen=[])
    frozen_groups = collections.defaultdict(list)
    for tid, f in frozen.items():
        if f.get('status') == 'matched' and f.get('W') is not None:
            key = (f['molecule'], int(f['mult']),
                   B.reference_irrep(f['molecule'], f['irrep']))
            frozen_groups[key].append((int(tid), float(f['W'])))
    record_groups = collections.defaultdict(list)
    for r in records:
        if r.get('set') != 'test':
            continue
        if (r.get('matching') or {}).get('rule') == B.MO.RULE:
            # Both sides used the main orbitals: nothing to exchange afterwards.
            continue
        res = r.get('result') or {}
        if res.get('status') != 'matched' or r.get('W') is None:
            continue
        irrep = res.get('irrep')
        if irrep is None:
            irrep = next(s for s in B.STATES
                         if int(s['id']) == int(r['target_id']))['irrep']
        key = (r['molecule'], int(res.get('multiplicity')),
               B.reference_irrep(r['molecule'], irrep))
        record_groups[key].append(r)
    for key, fr in frozen_groups.items():
        rg = record_groups.get(key, [])
        if not rg:
            continue
        if len(rg) > len(fr):
            info['remap_incomplete'].append(
                dict(molecule=key[0], mult=key[1], irrep=key[2],
                     frozen=len(fr), records=len(rg)))
            continue
        if len(fr) > 1 and len(rg) > 1:
            info['remap_groups'] += 1
        cost = np.zeros((len(fr), len(rg)))
        for i, (_, wf) in enumerate(fr):
            for j, r in enumerate(rg):
                cost[i, j] = abs(wf - float(r['W']))
        ri, ci = linear_sum_assignment(cost)
        for i, j in zip(ri, ci):
            tid, wf = fr[i]
            r = rg[j]
            old_tid = int(r['target_id'])
            if old_tid != tid:
                info['remapped'].append(dict(
                    molecule=key[0], old_target_id=old_tid, new_target_id=tid,
                    benchmark_W=float(r['W']), frozen_W=wf,
                    old_state=r.get('state'),
                    new_state=_state_fields(tid)['state']))
                _attach_state(r, tid)
            r['_frozen_W_diff'] = abs(float(r['W']) - wf)
    seen_targets = set()
    for r in records:
        if r.get('set') != 'test':
            continue
        tid = r.get('target_id')
        if tid is None or int(tid) not in frozen:
            info['missing'].append(None if tid is None else int(tid))
            continue
        seen_targets.add(int(tid))
        f = frozen[int(tid)]
        info['joined'] += 1
        rec_status = (r.get('result') or {}).get('status')
        if f.get('status') != rec_status:
            info['status_mismatch'].append(
                dict(target_id=int(tid), benchmark=rec_status,
                     frozen=f.get('status')))
        if f.get('status') == 'matched' and rec_status == 'matched':
            info['matched'] += 1
            wr = r.pop('_frozen_W_diff', None)
            if wr is None:
                raw = r.get('W', r.get('W_below_homo'))
                wr = None if raw is None or f.get('W') is None else abs(float(raw) - float(f['W']))
            if wr is not None:
                info['max_abs_W_diff'] = max(info['max_abs_W_diff'], wr)
                if wr > 1e-6:
                    info['W_mismatch'].append(
                        dict(target_id=int(tid), frozen=float(f['W']),
                             abs_diff=wr))
        if r.get('class_H') != f.get('class_H'):
            info['changed_class_H'] += 1
        r['class_H'] = f.get('class_H')
        r['W'] = f.get('W')
        r['W_below_homo'] = f.get('W')
    info['unjoined_frozen'] = sorted(set(frozen) - seen_targets)
    return info


def load_pprpa(path):
    """Load pp-RPA matched rows keyed by (functional_lower, target_id)."""
    out = {}
    if not path or not os.path.exists(path):
        return out
    d = json.load(open(path))
    for k, v in d.items():
        xc = str(v.get('functional', '')).lower()
        tid = v.get('target_id')
        if tid is None:
            try:
                tid = int(str(k).split('|')[0])
            except Exception:
                continue
        status = v.get('status', 'not_run')
        rec = dict(functional=FUNC_LABEL.get(xc, xc.upper()),
                   functional_key=xc, n_minus_2='lowest',
                   status=('matched' if status == 'matched' else
                           'not_represented' if status == 'not_represented' else
                           status),
                   energy_eV=v.get('energy_eV'),
                   d=v.get('d'), d_raw=v.get('d_raw'), d_frac=v.get('d_frac'),
                   irrep=v.get('irrep'), mult=v.get('mult'),
                   char_err=v.get('char_err'), irrep_weight=v.get('irrep_weight'),
                   reference_symmetry=v.get('reference_symmetry'),
                   converged=v.get('converged'), aux=v.get('aux'),
                   solver=v.get('solver'))
        out[(xc, int(tid))] = rec
    return out


def energy_rule_records(records):
    """The same records with the energies that the earlier rule would have chosen."""
    out = []
    for r in records:
        note = r.get('matching') or {}
        if 'energy_rule_eV' not in note:
            return None
        e = note['energy_rule_eV']
        res = dict(r['result'], energy_eV=e)
        if e is None and res.get('status') == 'matched':
            res['status'] = 'not_represented'
        elif e is not None and res.get('status') == 'not_represented':
            res['status'] = 'matched'
        out.append(dict(r, result=res))
    return out


def scope_rows(records, xc, sets=None, classes=None, class_H=None):
    rows = []
    for r in records:
        if str(r.get('functional', '')).lower() != xc.lower():
            continue
        if sets is not None and r.get('set') not in sets:
            continue
        if classes is not None and r.get('class') not in classes:
            continue
        if class_H is not None and bool(r.get('class_H')) != class_H:
            continue
        rows.append(r)
    return rows


def _matched(r):
    return r['result'].get('status') == 'matched' and r['result'].get('energy_eV') is not None


def metrics(records, xc, sets=None, classes=None, class_H=None, safe_only=False):
    rows = scope_rows(records, xc, sets=sets, classes=classes, class_H=class_H)
    if safe_only:
        rows = [r for r in rows if r.get('reference', {}).get('safe')]
    if not rows:
        return dict(n=0, matched=0, coverage=None)
    mrows = [r for r in rows if _matched(r)]
    err = np.array([r['result']['energy_eV'] - r['reference']['tbe_eV'] for r in mrows])
    sd = np.array([r['result']['seed_difference_eV'] for r in mrows])
    return dict(n=len(rows), matched=len(mrows),
                coverage=len(mrows) / len(rows),
                mae=float(np.mean(np.abs(err))) if len(err) else None,
                mean=float(np.mean(err)) if len(err) else None,
                maxabs=float(np.max(np.abs(err))) if len(err) else None,
                max_seed_diff=float(sd.max()) if len(sd) else None,
                median_seed_diff=float(np.median(sd)) if len(sd) else None)


def pprpa_metrics(records, ppr, xc, ppr_xc=None, sets=None, classes=None,
                  class_H=None, safe_only=False):
    rows = scope_rows(records, xc, sets=sets, classes=classes, class_H=class_H)
    if safe_only:
        rows = [r for r in rows if r.get('reference', {}).get('safe')]
    ppr_xc = (ppr_xc or xc).lower()
    s = []
    for r in rows:
        p = ppr.get((ppr_xc, int(r['target_id'])))
        if not p:
            s.append(dict(status='not_run'))
        else:
            s.append(p)
    matched = [(r, p) for r, p in zip(rows, s)
               if p.get('status') == 'matched' and p.get('energy_eV') is not None]
    if not rows:
        return dict(n=0, matched=0, coverage=None, mae=None)
    err = np.array([p['energy_eV'] - r['reference']['tbe_eV'] for r, p in matched])
    return dict(n=len(rows), matched=len(matched),
                coverage=len(matched) / len(rows),
                mae=float(np.mean(np.abs(err))) if len(err) else None,
                mean=float(np.mean(err)) if len(err) else None,
                maxabs=float(np.max(np.abs(err))) if len(err) else None)


def paired_bootstrap(records, ppr, xc, xc_pp, sets=None, classes=None, class_H=None,
                     safe_only=False, nboot=10000, seed=20261225):
    rows = scope_rows(records, xc, sets=sets, classes=classes, class_H=class_H)
    if safe_only:
        rows = [r for r in rows if r.get('reference', {}).get('safe')]
    pairs = []
    for r in rows:
        if not _matched(r):
            continue
        p = ppr.get((xc_pp.lower(), int(r['target_id'])))
        if not p or p.get('status') != 'matched' or p.get('energy_eV') is None:
            continue
        tbe = r['reference']['tbe_eV']
        pairs.append((abs(r['result']['energy_eV'] - tbe),
                      abs(p['energy_eV'] - tbe)))
    if not pairs:
        return dict(n=0)
    a = np.array(pairs)
    e_det, e_pp = a[:, 0], a[:, 1]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(nboot, len(a)))
    diff = np.abs(e_pp[idx]).mean(axis=1) - np.abs(e_det[idx]).mean(axis=1)
    return dict(n=len(a),
                mae_det=float(np.mean(e_det)),
                mae_pp=float(np.mean(e_pp)),
                diff_mean=float(np.mean(np.abs(e_pp)) - np.mean(np.abs(e_det))),
                ci_low=float(np.percentile(diff, 2.5)),
                ci_high=float(np.percentile(diff, 97.5)),
                nboot=int(nboot), seed=int(seed))


def table_markdown(records, ppr, ppr_pbe, functionals):
    lines = [
        '| id | Mol | State | Set | Class | H | Safe | TBE(6-31+G*) | ' +
        ' | '.join(f'{FUNC_LABEL.get(x, x)} det (err, sd)' for x in functionals) +
        ' | ppRPA B3LYP (err) | ppRPA PBE (err) | w2 | W | irrep/mult |',
        '|---:|---|---|---|---:|:---:|:---:|---:|' +
        '---|' * len(functionals) + '---:|---:|---:|---|']
    ref_by_id = {int(s['id']): s for s in B.STATES}
    keys = sorted({(int(r['target_id']), str(r['functional']).lower())
                   for r in records if r.get('target_id') is not None})
    f0 = functionals[0].lower() if functionals else 'lc_blyp'
    seen = set()
    for tid, xc in keys:
        if xc != f0 or tid in seen:
            continue
        seen.add(tid)
        ref = ref_by_id[tid]
        r0 = next((r for r in records if int(r['target_id']) == tid and
                   str(r['functional']).lower() == f0), None)
        if r0 is None:
            continue
        cells = []
        for f in functionals:
            r = next((x for x in records if int(x['target_id']) == tid and
                      str(x['functional']).lower() == f.lower()), None)
            if r is None or not _matched(r):
                st = r['result']['status'] if r is not None else 'not_run'
                cells.append(f'— ({st})' if st != 'not_run' else '—')
            else:
                res = r['result']
                cells.append(f"{res['energy_eV']:.3f} "
                             f"({res['energy_eV']-r['reference']['tbe_eV']:+.3f}, "
                             f"{res['seed_difference_eV']:.3f})")
        p = ppr.get(('b3lyp', tid))
        pcell = ('—' if not p or p.get('status') != 'matched'
                 else f"{p['energy_eV']:.3f} ({p['energy_eV']-ref['tbe']:+.3f})")
        pp = ppr_pbe.get(('pbe', tid))
        ppcell = ('—' if not pp or pp.get('status') != 'matched'
                  else f"{pp['energy_eV']:.3f} ({pp['energy_eV']-ref['tbe']:+.3f})")
        res = r0['result']
        w2 = '—' if res.get('doubles_weight') is None else f"{res['doubles_weight']:.2f}"
        W = r0.get('W', r0.get('W_below_homo'))
        Ws = '—' if W is None else f"{W:.2f}"
        ir = f"{res.get('multiplicity', ref['mult'])}{res.get('irrep', ref['irrep'])}"
        lines.append(
            f"| {tid} | {ref['molecule']} | {ref['state']} | {ref['set']} | "
            f"{ref['cls']} | {'Y' if r0.get('class_H') else 'N'} | "
            f"{'Y' if r0.get('reference', {}).get('safe') else 'N'} | "
            f"{ref['tbe']:.3f} | " + ' | '.join(cells) +
            f" | {pcell} | {ppcell} | {w2} | {Ws} | {ir} |")
    return '\n'.join(lines) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--outdir', default='results/bench')
    ap.add_argument('--pprpa', default='results/pprpa/pprpa_matched.json')
    ap.add_argument('--class-h-frozen', default=None)
    ap.add_argument('--table', default=None)
    ap.add_argument('--jsonl', default=None)
    ap.add_argument('--summary', default=None)
    ap.add_argument('--bootstrap', type=int, default=10000)
    args = ap.parse_args()
    recs = load_results(args.outdir)
    ppr = load_pprpa(args.pprpa)
    ppr_pbe_extra = {k: v for k, v in ppr.items() if k[0] == 'pbe'}
    functionals = sorted({str(r.get('functional', '')).lower() for r in recs})
    print('records', len(recs), 'functionals', functionals)
    frozen_info = None
    if args.class_h_frozen:
        frozen = load_class_h_frozen(args.class_h_frozen)
        frozen_info = apply_class_h_frozen(recs, frozen)
        frozen_info['path'] = args.class_h_frozen
        frozen_info['sha256'] = hashlib.sha256(
            open(args.class_h_frozen, 'rb').read()).hexdigest()
        print('class-H frozen', {k: v for k, v in frozen_info.items()
                                 if k not in ('W_mismatch', 'status_mismatch')})
        if frozen_info['W_mismatch'] or frozen_info['status_mismatch']:
            print('class-H frozen mismatches', frozen_info['W_mismatch'],
                  frozen_info['status_mismatch'])
    summary = dict(schema='stage6-summary/1', functionals=functionals,
                   class_h_frozen=frozen_info,
                   metrics={}, pprpa={}, bootstrap={})
    for xc in functionals:
        print(f'== {xc}')
        blocks = {
            'design genuine': dict(sets=['design'], classes=['genuine']),
            'design all': dict(sets=['design']),
            'design genuine safe': dict(sets=['design'], classes=['genuine'], safe_only=True),
            'test all': dict(sets=['test']),
            'test genuine': dict(sets=['test'], classes=['genuine']),
            'test partial': dict(sets=['test'], classes=['partial']),
            'test all classH': dict(sets=['test'], class_H=True),
            'test all nonH': dict(sets=['test'], class_H=False),
            'test all safe': dict(sets=['test'], safe_only=True),
            'final all': dict(sets=['final']),
            'final genuine': dict(sets=['final'], classes=['genuine']),
            'final partial': dict(sets=['final'], classes=['partial']),
            'all': dict(),
        }
        old = energy_rule_records([r for r in recs
                                   if (r.get('result') or {}).get('status') != 'failed'])
        if old is not None:
            summary.setdefault('sensitivity_energy_rule', {})[xc] = {
                label: metrics(old, xc, **kw) for label, kw in blocks.items()}
        summary['metrics'][xc] = {}
        for label, kw in blocks.items():
            m = metrics(recs, xc, **kw)
            summary['metrics'][xc][label] = m
            print(f'  {label:20s}', {k: (round(v, 4) if isinstance(v, float) else v)
                                       for k, v in m.items()})
        # pp-RPA companion metrics for each functional key matching pp-ra
        ppr_key = 'b3lyp' if xc == 'lc_blyp' else xc
        summary['pprpa'][xc] = {}
        for label, kw in blocks.items():
            pm = pprpa_metrics(recs, ppr, xc, ppr_key, **kw)
            summary['pprpa'][xc][label] = pm
            print(f'  ppRPA {label:14s}',
                  {k: (round(v, 4) if isinstance(v, float) else v)
                   for k, v in pm.items()})
        summary['bootstrap'][xc] = {}
        for label, kw in blocks.items():
            if kw.get('sets') != ['test'] and label != 'all':
                continue
            summary['bootstrap'][xc][label] = paired_bootstrap(
                recs, ppr, xc, ppr_key, nboot=args.bootstrap, **kw)
    if args.table:
        with open(args.table, 'w', encoding='utf-8') as fh:
            fh.write(table_markdown(recs, ppr, ppr_pbe_extra, functionals))
        print('wrote', args.table)
    if args.summary:
        json.dump(summary, open(args.summary, 'w'), indent=1, default=float)
        print('wrote', args.summary)
    if args.jsonl:
        ref_by_id = {int(s['id']): s for s in B.STATES}
        with open(args.jsonl, 'w') as fh:
            for r in sorted(recs, key=lambda x: (int(x['target_id'] or -1),
                                                 str(x.get('functional', '')))):
                tid = int(r['target_id']) if r.get('target_id') is not None else None
                ref = ref_by_id.get(tid, {})
                out = {k: v for k, v in r.items() if k != '_summary'}
                out['functional'] = FUNC_LABEL.get(str(r.get('functional', '')).lower(),
                                                   r.get('functional'))
                out.setdefault('W', r.get('W', r.get('W_below_homo')))
                out.setdefault('W_below_homo', r.get('W_below_homo', r.get('W')))
                out['pprpa'] = ppr.get(('b3lyp', tid))
                out['pprpa_pbe'] = ppr.get(('pbe', tid))
                fh.write(json.dumps(out, default=float) + '\n')
        print('wrote', args.jsonl)


if __name__ == '__main__':
    main()
