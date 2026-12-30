"""Stage 6, task 4 report: match computed active-space states to the published
double-excitation benchmark and compare with published pp-RPA values."""
import glob
import json
import os

import numpy as np

REF = json.load(open('refdata/benchmark.json'))['states']
PP = json.load(open('refdata/pprpa_yu2025.json'))['states']


def load_records():
    recs = {}
    files = sorted(glob.glob('results/task4/bench*.json')) + \
        ['results/task4/task4_pilot.json', 'results/task4/task4_pilot_pilot2.json']
    for fn in files:
        if not os.path.exists(fn):
            continue
        try:
            data = json.load(open(fn))
        except Exception:
            continue
        for r in data:
            mol = r.get('molecule')
            if mol is None:
                continue
            if 'failed' in r:
                recs.setdefault(mol, r)
                continue
            cur = recs.get(mol)
            if cur is None or cur.get('failed') or r.get('nsamp', 0) > cur.get('nsamp', 0):
                recs[mol] = r
    return recs


def match_molecule(rec):
    """Match published states to computed roots.

    G (genuine) states -> roots of the same spin multiplicity with doubles weight
    w2 > 0.8; P (mixed) states -> roots of the same multiplicity with
    0.05 < w2 < 0.8 and singles weight w1 > w2.  Within a class and
    multiplicity the published states (sorted by TBE) are paired with the
    computed roots sorted by energy, taking the lowest computed ones.
    """
    roots = rec.get('roots', [])
    out = []
    refs = rec.get('reference', [])
    for kind in ('G', 'P'):
        for mult in (1, 3):
            pub = sorted([s for s in refs if s['kind'] == kind and
                          ((3 if s['state'].startswith('3') else 1) == mult)],
                         key=lambda s: s['tbe_pople'])
            if not pub:
                continue
            if kind == 'G':
                cand = [(i, x) for i, x in enumerate(roots)
                        if x['mult'] == mult and x['w'][2] > 0.8]
            else:
                cand = [(i, x) for i, x in enumerate(roots)
                        if x['mult'] == mult and 0.05 < x['w'][2] < 0.8 and x['w'][1] > x['w'][2]]
            cand.sort(key=lambda t: t[1]['exc'])
            for j, s in enumerate(pub):
                row = dict(molecule=rec['molecule'], state=s['state'], kind=kind, mult=mult,
                           percent_T1=s['percent_T1'], tbe_pople=s['tbe_pople'],
                           tbe_avtz=s['tbe_avtz'], tbe_pop_all=s['tbe_pople'])
                if j < len(cand):
                    idx, x = cand[j]
                    row.update(root_index=idx+1, computed=x['exc'], error=x['exc']-s['tbe_pople'],
                               doubles=x['w'][2], singles=x['w'][1], mult_calc=x['mult'],
                               basis=rec.get('basis'), nsamp=rec.get('nsamp'), xc=rec.get('xc'))
                else:
                    row.update(root_index=None, computed=None, error=None, doubles=None,
                               singles=None, basis=rec.get('basis'), nsamp=rec.get('nsamp'),
                               xc=rec.get('xc'))
                out.append(row)
    return out


def main():
    recs = load_records()
    rows = []
    failed = []
    for s in REF:
        mol = s['molecule']
        if mol not in recs:
            failed.append((mol, 'not run'))
    for mol, rec in recs.items():
        if 'failed' in rec:
            for s in rec.get('reference', []):
                rows.append(dict(molecule=mol, state=s['state'], kind=s['kind'],
                                 percent_T1=s['percent_T1'], tbe_pople=s['tbe_pople'],
                                 computed=None, error=None, root_index=None, failed=rec['failed']))
        else:
            rows += match_molecule(rec)
    # deduplicate per (molecule, state, kind, tbe) preferring largest nsamp
    best = {}
    for r in rows:
        key = (r['molecule'], r['state'], r['kind'], r['tbe_pople'])
        cur = best.get(key)
        if cur is None or (r.get('computed') is not None and
                           (cur.get('computed') is None or (r.get('nsamp', 0) > cur.get('nsamp', 0)))):
            best[key] = r
    rows = list(best.values())
    matched = [r for r in rows if r.get('computed') is not None]
    unmatched = [r for r in rows if r.get('computed') is None]
    L = ['# Stage 6 task 4: double-excitation benchmark', '',
         'Protocol: Kossoski 2024 set, basis 6-31+G* (Pople), LC-BLYP, automatic active space',
         '(state-averaged TDA NTOs, nst = 2, threshold 0.12), static screening, current-weighted',
         'rotations, unweighted fit (eps = infinity).  Reference: TBE/Pop (Table 1 of Kossoski',
         'et al. 2024).  Matching rule: G states to roots with doubles weight > 0.8, P states to',
         'roots with 0.05 < doubles weight < 0.8 and singles weight > doubles weight; within a',
         'class and multiplicity published states (by TBE) pair with computed roots (by energy).', '',
         f'- states in the published set: {len(REF)}',
         f'- molecules run: {len([m for m, r in recs.items() if "failed" not in r])}',
         f'- matched states: {len(matched)}; unmatched or failed: {len(unmatched)}', '']
    L += ['## Benchmark table', '',
          '| molecule | state | class | TBE/Pop (eV) | computed (eV) | error (eV) | doubles weight | active space (k, nel, orbitals) |',
          '|---|---|---|---|---|---|---|---|']
    for r in sorted(rows, key=lambda r: (r['molecule'], r['tbe_pople'])):
        rec = recs.get(r['molecule'], {})
        act = ''
        if 'failed' not in rec:
            act = f"k={rec.get('k')}, nel={rec.get('nel')}, act={rec.get('act')}"
        if r.get('computed') is None:
            why = r.get('failed', 'no matching root in the automatic active space')
            L.append(f"| {r['molecule']} | {r['state']} | {r['kind']} | {r['tbe_pople']:.3f} | - | - | - | {act}; {why} |")
        else:
            L.append(f"| {r['molecule']} | {r['state']} | {r['kind']} | {r['tbe_pople']:.3f} | "
                     f"{r['computed']:.3f} | {r['error']:+.3f} | {r['doubles']:.2f} | {act} |")
    err = np.array([r['error'] for r in matched])
    if len(err):
        L += ['', '## Error statistics (matched states)', '',
              f'- all matched ({len(err)}): ME {err.mean():+.3f} eV, MAE {np.abs(err).mean():.3f} eV, '
              f'RMS {np.sqrt((err**2).mean()):.3f} eV, max |err| {np.abs(err).max():.3f} eV']
        for k in ('G', 'P'):
            e = np.array([r['error'] for r in matched if r['kind'] == k])
            if len(e):
                L.append(f'- class {k} ({len(e)}): ME {e.mean():+.3f} eV, MAE {np.abs(e).mean():.3f} eV, '
                         f'RMS {np.sqrt((e**2).mean()):.3f} eV')
        for mm in (1, 3):
            e = np.array([r['error'] for r in matched if r['mult'] == mm])
            if len(e):
                L.append(f'- multiplicity {mm} ({len(e)}): ME {e.mean():+.3f} eV, MAE {np.abs(e).mean():.3f} eV')
    L += ['', '## Active orbitals used', '']
    for mol in sorted(recs):
        rec = recs[mol]
        if 'failed' in rec:
            L.append(f"- {mol}: failed ({rec['failed']})")
            continue
        L.append(f"- {mol}: k={rec['k']}, nel={rec['nel']}, orbitals " +
                 '; '.join(f"{o['index']} [{' ; '.join(o['top'])}]" for o in rec.get('orbitals', [])))
    L += ['', '## Comparison with published particle-particle RPA (Yu et al. 2025)', '',
          'pp-RPA values are published in aug-cc-pVTZ against TBE/AVTZ; our values are in',
          '6-31+G* against TBE/Pop.  Overlap is by molecule, class and ordering of the',
          'published states of that class.', '']
    # match ours to pp rows by molecule + kind + ordered TBE within (molecule,kind)
    by_mk = {}
    for r in matched:
        by_mk.setdefault((r['molecule'], r['kind']), []).append(r)
    for k in by_mk:
        by_mk[k].sort(key=lambda r: r['tbe_pople'])
    pp_by_mk = {}
    for r in PP:
        pp_by_mk.setdefault((r['molecule'], r['kind']), []).append(r)
    for k in pp_by_mk:
        pp_by_mk[k].sort(key=lambda r: r['tbe_avtz'])
    pairs = []
    for key, ours in by_mk.items():
        pps = pp_by_mk.get(key, [])
        for i in range(min(len(ours), len(pps))):
            pairs.append((ours[i], pps[i]))
    L += ['| molecule | class | TBE basis | our computed | our error | ppRPA@B3LYP | ppRPA error | ppRPA@CAM-B3LYP | ppRPA CAM error |',
          '|---|---|---|---|---|---|---|---|---|']
    for o, p in pairs:
        b3 = p['ppRPA_B3LYP']; cam = p['ppRPA_CAM_B3LYP']
        b3s = '' if b3 is None else f"{b3:.3f}"
        b3e = '' if b3 is None else f"{b3-p['tbe_avtz']:+.3f}"
        cams = '' if cam is None else f"{cam:.3f}"
        came = '' if cam is None else f"{cam-p['tbe_avtz']:+.3f}"
        L.append(f"| {o['molecule']} | {o['kind']} | Pop/AVTZ | {o['computed']:.3f} | {o['error']:+.3f} | "
                 f"{b3s} | {b3e} | {cams} | {came} |")
    L += ['', 'Overlap-based error summary (same rows as the table above):', '']
    for label, f in (('our error', lambda o, p: o['error']),
                     ('ppRPA@B3LYP', lambda o, p: (p['ppRPA_B3LYP']-p['tbe_avtz']) if p['ppRPA_B3LYP'] is not None else None),
                     ('ppRPA@CAM-B3LYP', lambda o, p: (p['ppRPA_CAM_B3LYP']-p['tbe_avtz']) if p['ppRPA_CAM_B3LYP'] is not None else None)):
        for k in ('all', 'G', 'P'):
            vals = [f(o, p) for o, p in pairs if k == 'all' or o['kind'] == k]
            vals = [v for v in vals if v is not None]
            if vals:
                L.append(f'- {label}, {k} ({len(vals)}): MAE {np.mean(np.abs(vals)):.3f} eV')
    os.makedirs('results/task4', exist_ok=True)
    open('results/task4/benchmark_table.md', 'w').write('\n'.join(L) + '\n')
    json.dump(dict(rows=rows, matched=len(matched), unmatched=len(unmatched)),
              open('results/task4/benchmark_rows.json', 'w'), indent=1)
    print('\n'.join(L[:40]))
    print('...')
    print('\n'.join(L[-30:]))


if __name__ == '__main__':
    main()
