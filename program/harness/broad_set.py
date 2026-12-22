#!/usr/bin/env python3
"""Broad atomisation-energy test on all closed-shell molecules of the G2/97 set.

  python3 broad_set.py export DIR            geometries (xyz) and reference energies (json); needs `pip install ase`
  python3 broad_set.py score energies.json   energies.json = {"H2O": hartree, ..., "atoms": {"H": hartree, ...}}

The references are experimental enthalpies converted to electronic atomisation energies with the zero-point and thermal
corrections stored in ase.  Do not use the result to choose a parameter; use it to accept or reject a stage."""
import sys, json, pathlib
import numpy as np

def references():
    from ase.data.g2 import data, molecule_names
    from ase.symbols import Symbols, symbols2numbers
    out = {}
    for n in molecule_names:
        d = data[n]; Z = symbols2numbers(d['symbols']); el = [str(s) for s in Symbols(Z)]
        if sum(Z) % 2 or d['magmoms'] is not None: continue
        h0 = d['enthalpy']-d['thermal correction']+sum(data[x]['thermal correction'] for x in el)
        out[n] = dict(elements=el, xyz=[list(map(float, p)) for p in d['positions']], reference_kcal=float(sum(data[x]['enthalpy'] for x in el)-h0+d['ZPE']))
    return out

def score(path):
    E = json.loads(pathlib.Path(path).read_text()); A = E.pop('atoms'); R = references(); names = [n for n in R if n in E and np.isfinite(E[n])]
    err = np.array([627.5095*(sum(A[x] for x in R[n]['elements'])-E[n])-R[n]['reference_kcal'] for n in names]); el = sorted({x for n in names for x in R[n]['elements']})
    M = np.array([[R[n]['elements'].count(x) for x in el] for n in names], float); shift = np.linalg.lstsq(M, err, rcond=None)[0]; rest = err-M@shift
    print(f'{len(names)} molecules, {len(R)-len(names)} missing\nerror of atomisation energies: mean {err.mean():+.1f}, mean absolute {abs(err).mean():.1f}, largest {abs(err).max():.1f} kcal/mol')
    print(f'after removing one constant per element: mean absolute {abs(rest).mean():.2f} kcal/mol  (this measures the chemistry; the constants measure the atoms)')
    print('constants: '+', '.join(f'{x} {s:+.1f}' for x, s in zip(el, shift))); o = np.argsort(-abs(rest))[:10]; print('largest remaining: '+', '.join(f'{names[i]} {rest[i]:+.1f}' for i in o))
    json.dump(dict(mean=err.mean(), mae=abs(err).mean(), largest=abs(err).max(), mae_after_shifts=abs(rest).mean(), errors=dict(zip(names, err.round(3).tolist()))), open(path.replace('.json', '-score.json'), 'w'), indent=1)

if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == 'export':
        d = pathlib.Path(sys.argv[2]); d.mkdir(parents=True, exist_ok=True); R = references(); (d/'references.json').write_text(json.dumps(R, indent=1))
        for n, r in R.items(): (d/f'{n}.xyz').write_text(f"{len(r['elements'])}\n{n}\n"+''.join(f'{a} {x:.8f} {y:.8f} {z:.8f}\n' for a, (x, y, z) in zip(r['elements'], r['xyz'])))
        print(len(R), 'molecules written to', d)
    elif len(sys.argv) == 3 and sys.argv[1] == 'score': score(sys.argv[2])
    else: print(__doc__)
