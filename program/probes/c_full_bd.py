"""Converged full-CISD reference roots for butadiene/6-31G (frozen core 4), for comparison with c_two_boson.py."""
import json, numpy as np
from pyscf import gto, scf, ci
from pyscf.ci import cisd
bd = ('C 0.0000 0.6110 1.8550; C 0.0000 -0.0910 0.7060; C 0.0000 0.0910 -0.7060; C 0.0000 -0.6110 -1.8550;'
      'H 0.0000 1.7000 1.8270; H 0.0000 -0.1060 2.6960; H 0.0000 -1.1800 0.7300; H 0.0000 1.1800 -0.7300;'
      'H 0.0000 0.1060 -2.6960; H 0.0000 -1.7000 -1.8270')
mol = gto.M(atom=bd, basis='6-31g', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-11)
myci = ci.CISD(mf); myci.frozen = 4; myci.nroots = 8; myci.max_space = 120; myci.max_cycle = 300; myci.conv_tol = 1e-8
myci.lindep = 1e-14
e, cv = myci.kernel()
nmo, nocc = myci.nmo, myci.nocc
out = []
for k, v in enumerate(cv):
    c0, c1, c2 = myci.cisdvec_to_amplitudes(v)
    v2 = cisd.amplitudes_to_cisdvec(0.0, 0 * c1, c2); nrm = cisd.dot(v, v, nmo, nocc)
    out.append([(e[k] - e[0]) * 27.2114, cisd.dot(v2, v2, nmo, nocc) / nrm, myci.converged[k] if hasattr(myci.converged, '__len__') else bool(myci.converged)])
print(out)
json.dump(out, open('c_full_bd.json', 'w'), default=float)
