#!/usr/bin/env python3
"""Minimal-basis molecules with optimised orbitals: relax_molecules.py NAME[,NAME] [candidate]"""
import sys, json, pathlib, laws
fci = json.loads((pathlib.Path(laws.__file__).parent/'molecules-fci.json').read_text())
if '--shared-exchange' in sys.argv: sys.argv.remove('--shared-exchange'); laws.SHARED_EXCHANGE = True
fns = [laws.CANDIDATES[c] for c in (sys.argv[2:] or ['flow_spin', 'flow_two_channel'])]
for name in sys.argv[1].split(','):
    for scale in (1., 1.3, 1.7):
        m = laws.minimal_basis_model(name, scale)
        if not m.prepare(): continue
        X = fci[f'{name} x{scale}']; k = 627.5095
        print(f'{name:9s} x{scale}: HF {k*(m.e_hf-X):7.1f} | '+' | '.join(f'{f.__name__} at HF orbitals {k*(m.e_hf+f(m)-X):7.1f}, optimised {k*(m.e_hf+laws.relax(m, f, 25)-X):7.1f}' for f in fns)+' kcal/mol', flush=True)
