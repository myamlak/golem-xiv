"""Round one: L9 one-pair test for the pair-gas functional (mu = 0)."""
import json, numpy as np
from pairgas import system, PairTableJ
PT = PairTableJ()
systems = [('H-', 'H', -1, 'aug-cc-pvqz', -0.527751),
           ('He', 'He', 0, 'aug-cc-pvqz', -2.903724),
           ('Li+', 'Li', 1, 'cc-pvqz', -7.279913),
           ('Be2+', 'Be', 2, 'cc-pvqz', -13.655566),
           ('H2', 'H 0 0 0;H 0 0 .7414', 0, 'aug-cc-pvqz', -1.174476)]
out = {}
for lab, at, q, bas, ex in systems:
    r = system(at, charge=q, basis=bas, level=4, conv_tol=1e-10, PT=PT)
    ec_exact = ex - r['E_HF']
    model = r['k2.0_0.0']
    err = 100 * abs(model / ec_exact - 1)
    out[lab] = dict(Ec_exact=float(ec_exact), model=float(model), err_pct=float(err),
                    E_HF=r['E_HF'], conv=r['conv'])
    print(f'{lab:5s} exact {1e3*ec_exact:8.2f} model {1e3*model:8.2f} mHa err {err:5.1f}%', flush=True)
json.dump(out, open('l9_pairgas.json', 'w'), indent=1, default=float)
