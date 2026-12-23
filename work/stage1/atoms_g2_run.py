"""Pair-gas correlation energies of the G2/97 elements at def2-TZVP."""
import json, time, sys
import numpy as np
from pairgas import system, PairTableJ
Z = {'H': 1, 'Li': 1, 'Be': 0, 'B': 1, 'C': 2, 'N': 3, 'O': 2, 'F': 1,
     'Na': 1, 'Mg': 0, 'Al': 1, 'Si': 2, 'P': 3, 'S': 2, 'Cl': 1}
BAS = sys.argv[1] if len(sys.argv) > 1 else 'def2-tzvp'
LEVEL = int(sys.argv[2]) if len(sys.argv) > 2 else 3
PT = PairTableJ()
out = {}
for a, sp in Z.items():
    t = time.time(); r = system(a, spin=sp, uhf=sp > 0, basis=BAS, level=LEVEL,
                               conv_tol=1e-9, PT=PT); r['time'] = time.time() - t
    out[a] = r
    print(f"{a:3s} t {r['time']:.1f}s k2_0.0 {r['k2.0_0.0']:+.6f} k2_0.4 {r['k2.0_0.4']:+.6f}", flush=True)
json.dump(out, open(f'atoms_g2_pg_{BAS}_L{LEVEL}.json', 'w'), indent=1, default=float)
