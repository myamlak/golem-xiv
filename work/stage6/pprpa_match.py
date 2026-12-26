"""Match pp-RPA multiplets to the benchmark reference states.

Multiplicity first, then spatial irrep, then the double-excitation character
coordinate d (raw sum_{a,b>0}|Y_ab|^2 together with its normalized fraction).
Assignment is one-to-one within each (multiplicity, irrep) block; unmatched
targets are recorded explicitly.  The common excitation zero omega_0 is set
by the solver and shared between spin channels.
"""
import glob
import json
import os
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

import bench as B


def _dval(m):
    if 'd_raw' in m:
        return float(m['d_raw'])
    return float(m.get('d', 0.0))


def _dchar(m):
    """Double-character coordinate used in matching (normalized fraction if present)."""
    if 'd_frac' in m:
        return float(m['d_frac'])
    return float(m.get('d', 0.0))


def _target_double_weight(r):
    return B.target_double_weight(r)


def match_molecule(rec, refs):
    mults = []
    for mu, mult in (('s', 1), ('t', 3)):
        for m in rec.get(mu, {}).get('multiplets', []):
            # exclude the lowest singlet pp root (the excitation zero); a
            # triplet root is never excluded by the zero convention.
            if mult == 1 and abs(float(m.get('e_abs_eV', 1.0))) < 1e-3:
                continue
            if m.get('irrep') == 'mixed':
                continue
            if float(m.get('irrep_weight', 1.0)) < 0.9:
                continue
            mm = dict(m)
            mm['mult'] = mult
            mults.append(mm)
    out = {}
    by_key = {}
    for m in mults:
        by_key.setdefault((m['mult'], m['irrep']), []).append(m)
    groups = {}
    for r in refs:
        groups.setdefault((r['mult'], B.reference_irrep(rec.get('molecule'),
                                                        r['irrep'])), []).append(r)
    for r in refs:
        out[int(r['id'])] = dict(
            status='not_represented', molecule=r['molecule'], state=r['state'],
            target_id=int(r['id']), multiplicity=r['mult'],
            irrep=B.reference_irrep(rec.get('molecule'), r['irrep']))
    for key, rs in groups.items():
        cand = by_key.get(key, [])
        if not cand:
            continue
        C = np.zeros((len(rs), len(cand)))
        for i, r in enumerate(rs):
            wd = _target_double_weight(r)
            for j, m in enumerate(cand):
                de = abs(float(m.get('e_abs_eV', 0.0)) - float(r['tbe']))
                dd = _dchar(m) - wd
                C[i, j] = de + 10.0 * dd * dd
        ri, ci = linear_sum_assignment(C)
        for i, j in zip(ri, ci):
            r = rs[i]
            m = cand[j]
            out[int(r['id'])] = dict(
                energy_eV=float(m.get('e_abs_eV')),
                omega_eV=float(m.get('omega_eV', 0.0)),
                d=float(_dval(m)),
                d_raw=float(m.get('d_raw', _dval(m))),
                d_frac=float(m.get('d_frac', 0.0)),
                deg=int(m.get('deg', 1)), dim=int(m.get('dim', 1)),
                irrep=m['irrep'], mult=m['mult'],
                char_err=float(m.get('char_err', 0.0)),
                irrep_weight=float(m.get('irrep_weight', 1.0)),
                irrep_best=m.get('irrep_best', m['irrep']),
                lead=m.get('lead'),
                target_id=int(r['id']),
                status='matched')
    return out


def main(outdir='results/pprpa'):
    res = {}
    for xc in ['b3lyp', 'pbe']:
        files = glob.glob(os.path.join(outdir, xc, '*.json'))
        for path in sorted(files):
            rec = json.load(open(path))
            if rec.get('failed'):
                continue
            mol = rec['molecule']
            refs = [s for s in B.STATES if s['molecule'] == mol]
            if not refs:
                continue
            matched = match_molecule(rec, refs)
            for r in refs:
                key = f"{int(r['id']):02d}|{mol}|{r['state']}|{xc}"
                v = matched.get(int(r['id']), dict(status='not_run'))
                v.update(molecule=mol, state=r['state'], functional=xc,
                         target_id=int(r['id']),
                         converged=rec.get('converged'),
                         aux=rec.get('aux'), solver=rec.get('solver'),
                         reference_symmetry=rec.get('reference_symmetry'))
                res[key] = v
    json.dump(res, open(os.path.join(outdir, 'pprpa_matched.json'), 'w'), indent=1)
    ref_by_id = {int(s['id']): s for s in B.STATES}
    for xc in ['b3lyp', 'pbe']:
        rows = [(k, v) for k, v in res.items() if v['functional'] == xc]
        nm = sum(1 for k, v in rows if v['status'] == 'matched')
        print(xc, 'matched', nm, '/', len(rows), flush=True)
        for k, v in sorted(rows):
            r = ref_by_id[int(v['target_id'])]
            mol = v['molecule']
            st = v['state']
            if v['status'] == 'matched':
                print(f"  {int(r['id']):02d} {mol:24s} {st:12s} {r['cls']:8s} "
                      f"{r['set']:6s} ppRPA {v['energy_eV']:7.3f} "
                      f"TBE {r['tbe']:7.3f} err {v['energy_eV']-r['tbe']:+.3f} "
                      f"d_raw {v['d_raw']:.2f} d_frac {v['d_frac']:.2f} "
                      f"irrep_w {v.get('irrep_weight', 1.0):.2f}")
            else:
                print(f"  {int(r['id']):02d} {mol:24s} {st:12s} {r['cls']:8s} "
                      f"{r['set']:6s} NOT REPRESENTED")


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'results/pprpa')
