"""Round one, item 3: pair-gas correlation energies of atoms He..Ar in a quadruple-zeta basis.

Basis: aug-cc-pVQZ (Dunning correlation-consistent, quadruple zeta with diffuse
functions); grid level 4; RHF for closed shells, UHF for open shells.
Hartree-Fock orbitals; mu = 0 (full interaction) and 0.4.

Literature reference correlation energies (all-electron, nonrelativistic,
magnitudes in mHa) from Chakravorty & Davidson, J. Phys. Chem. 100, 6167 (1996),
Table I (checked values rounded to 1 mHa in the published table):
He 42.0, Li 45.3, Be 94.3, B 124.9, C 156.4, N 188.3, O 257.9, F 324.5,
Ne 390.5, Na 395.7, Mg 438.3, Al 469.6, Si 505.0, P 540.4, S 604.8, Cl 666.0,
Ar 722.2 (the decimals follow the Davidson-group table; H has zero correlation).
"""
import json, time, sys
import numpy as np
from pairgas import system, PairTableJ

PT = PairTableJ()
Z = {'H': 1, 'He': 0, 'Li': 1, 'Be': 0, 'B': 1, 'C': 2, 'N': 3, 'O': 2,
     'F': 1, 'Ne': 0, 'Na': 1, 'Mg': 0, 'Al': 1, 'Si': 2, 'P': 3, 'S': 2,
     'Cl': 1, 'Ar': 0}
REF = {'H': 0.0, 'He': 42.0, 'Li': 45.3, 'Be': 94.3, 'B': 124.9, 'C': 156.4,
       'N': 188.3, 'O': 257.9, 'F': 324.5, 'Ne': 390.5, 'Na': 395.7, 'Mg': 438.3,
       'Al': 469.6, 'Si': 505.0, 'P': 540.4, 'S': 604.8, 'Cl': 666.0, 'Ar': 722.2}
BAS = sys.argv[1] if len(sys.argv) > 1 else 'aug-cc-pvqz'
LEVEL = int(sys.argv[2]) if len(sys.argv) > 2 else 4
out = {}
for a in Z:
    t = time.time()
    r = system(a, spin=Z[a], uhf=Z[a] > 0, basis=BAS, level=LEVEL,
               conv_tol=1e-10, PT=PT)
    r['time'] = time.time() - t
    out[a] = r
    k2 = -1e3 * r['k2.0_0.0']
    k2_04 = -1e3 * r['k2.0_0.4']
    err = 100.0 * (k2 / REF[a] - 1) if REF[a] else 0.0
    print(f"{a:3s} ref {REF[a]:6.1f} k2(mu0) {k2:7.2f} ({err:+5.1f}%) "
          f"k2(mu.4) {k2_04:7.2f} pair {1e3*r['pair0.0']:7.2f} gas {1e3*r['gas0.0']:8.2f} "
          f"t {r['time']:.1f}s conv {r['conv']}", flush=True)
errs = [abs(100.0 * (-1e3 * out[a]['k2.0_0.0'] / REF[a] - 1)) for a in Z if REF[a]]
print('MAE% 17 atoms (He..Ar, mu=0 k2):', round(float(np.mean(errs)), 2),
      'max', round(float(np.max(errs)), 2))
out['_meta'] = dict(basis=BAS, level=LEVEL, references=REF, mae_pct=float(np.mean(errs)))
json.dump(out, open(f'atoms_qz_{BAS}_{LEVEL}.json', 'w'), indent=1, default=float)
