"""prints reference cases for bond_flow_test: minimal-basis molecules, python laws.bond_flow"""
import sys, pathlib, numpy as np; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]/'harness')); import laws
for n in ('CO', 'H2O', 'HCN', 'BH3', 'CH4', 'H6 ring'):
    m = laws.minimal_basis_model(n, 1.1); assert m.prepare(); s = m.site; a = [(int(np.argmax(s == x)), int((s == x).sum())) for x in sorted(set(s))]
    print(len(s), len(a), *[v for r in a for v in r]); np.savetxt(sys.stdout, m.density, fmt='%.17g'); np.savetxt(sys.stdout, laws.bond_flow(m), fmt='%.17g')
