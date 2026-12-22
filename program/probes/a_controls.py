"""Control for probe A: is the L0/L1 accuracy physics or just trial-space size?
(i) random ov subspace of the same rank as L1 (with the dipole vectors added);
(ii) L0 with a much larger auxiliary basis (more local functions f, no backflow)."""
import sys, json, numpy as np
sys.argv = [sys.argv[0]]
from a_sma_c6 import run, galerkin, alpha_exact, c6, quad
us, ws = quad()
systems = {'Ne': 'Ne 0 0 0', 'N2': 'N 0 0 0; N 0 0 1.0977',
           'H2O': 'O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692'}
rng = np.random.default_rng(7)
out = {}
for name, geom in systems.items():
    mol, mf, D, d, G0, G1 = run(geom, 'aug-cc-pvtz', 'aug-cc-pvtz-ri')
    ex = np.array([alpha_exact(D, d, u) for u in us]); e6 = c6(ex, ex, us, ws)
    l1, n1 = galerkin(np.hstack([G0, G1]), D, d, us)
    R = np.hstack([d, rng.standard_normal((len(D), n1 - 3))])
    lr, nr = galerkin(R, D, d, us)
    _, _, _, _, G0big, _ = run(geom, 'aug-cc-pvtz', 'aug-cc-pvqz-ri')
    G0x = np.hstack([G0big, G0])
    lb, nb = galerkin(G0x, D, d, us)
    out[name] = {'ov': len(D), 'C6_exact': e6, 'L1': [n1, c6(l1, l1, us, ws) / e6 - 1],
                 'random_same_rank': [nr, c6(lr, lr, us, ws) / e6 - 1], 'L0_big_aux': [nb, c6(lb, lb, us, ws) / e6 - 1]}
    print(name, json.dumps(out[name]), flush=True)
json.dump(out, open('a_controls.json', 'w'), indent=1)
