"""Diagnose symmetry of each rule-U weight-matrix stage for one molecule."""
import sys
import time

import numpy as np
from pyscf import dft

import symmetry as SYM
import task4 as T4

name = sys.argv[1] if len(sys.argv) > 1 else 'Carbon_trimer'
xc = sys.argv[2] if len(sys.argv) > 2 else 'lc_blyp'
at = T4.geometry(name)
info = SYM.analyze_group(at)
t = time.time()
from pyscf import gto
mol = gto.M(atom=at, basis='6-31+g*', verbose=0)
mol.max_memory = 200
m = dft.RKS(mol)
m.xc = xc
m.grids.level = 1
m.conv_tol = 1e-10
m.kernel()
no = mol.nelectron//2
C0 = m.mo_coeff
print('rks', time.time()-t, 'converged', m.converged, flush=True)
A_list, aores = SYM.ao_representations(mol, info['ops'], info['center'])
S = mol.intor('int1e_ovlp')
Uo = [C0[:, :no].T@S@(A.T@C0[:, :no]) for A in A_list]
Uv = [C0[:, no:].T@S@(A.T@C0[:, no:]) for A in A_list]
print('canonical U orth err', max(np.abs(U.T@U-np.eye(no)).max() for U in Uo),
      max(np.abs(U.T@U-np.eye(mol.nao-no)).max() for U in Uv), flush=True)


def symres(W, Us):
    return max(np.abs(U.T@W@U - W).max() for U in Us)


nst, nlow, ddeg = 6, 2, 0.02
Wo = np.zeros((no, no))
Wv = np.zeros((mol.nao-no, mol.nao-no))
Po = np.zeros_like(Wo)
Pv = np.zeros_like(Wv)
for sg in (False, True):
    td = m.TDA()
    td.singlet = sg
    td.nstates = nst
    td.positive_eig_threshold = -10.0
    td.max_cycle = 300
    td.kernel()
    e = np.array(td.e)*27.2114
    print('TDA singlet', sg, 'conv', td.converged, 'e', np.round(e, 6).tolist(),
          'splits', np.round(np.diff(np.sort(e)), 6).tolist(), flush=True)
    last = nlow
    while last < nst and e[last] - e[last-1] < ddeg:
        last += 1
    print('  last', last, flush=True)
    for q, (x, _) in enumerate(td.xy):
        x = x/np.linalg.norm(x)
        Po += x@x.T/(2*nst)
        Pv += x.T@x/(2*nst)
        if q < last:
            Wo += x@x.T/(2*last)
            Wv += x.T@x/(2*last)
print('Po sym', symres(Po, Uo), 'Pv sym', symres(Pv, Uv), flush=True)
print('Wo before doubles sym', symres(Wo, Uo), 'Wv', symres(Wv, Uv), flush=True)
a, u = np.linalg.eigh(-Po)
b, v = np.linalg.eigh(-Pv)
print('Po eigs', np.round(-a[:8], 5).tolist(), 'Pv eigs', np.round(-b[:8], 5).tolist(), flush=True)
Oc = C0[:, :no]@u
Vc = C0[:, no:]@v
ks = dft.UKS(mol)
ks.xc = m.xc
ks.grids = m.grids
P0 = C0[:, :no]@C0[:, :no].T
hcore = m.get_hcore()
pool_o = [i for i in range(no) if -a[i] > 0.02][:6]
pool_v = [i for i in range(mol.nao-no) if -b[i] > 0.02][:7]
print('pool_o', pool_o, 'pool_v', pool_v, flush=True)
doubles = []
for i in pool_o:
    for c in pool_v:
        P = P0 - np.outer(Oc[:, i], Oc[:, i]) + np.outer(Vc[:, c], Vc[:, c])
        D = np.array([P, P])
        doubles.append((float(ks.energy_elec(D, hcore, ks.get_veff(mol, D))[0]*27.2114), i, c))
doubles.sort(key=lambda x: x[0])
print('doubles', [(round(e - doubles[0][0], 4), i, c) for e, i, c in doubles], flush=True)
sel = [x for x in doubles if x[0] < doubles[0][0] + 5.0]
for i in {x[1] for x in sel}:
    Wo += np.outer(u[:, i], u[:, i])
for c in {x[2] for x in sel}:
    Wv += np.outer(v[:, c], v[:, c])
print('Wo after doubles sym', symres(Wo, Uo), 'Wv', symres(Wv, Uv), flush=True)
a2, u2 = np.linalg.eigh(-Wo)
b2, v2 = np.linalg.eigh(-Wv)
no_a = int((-a2 > 0.12).sum())
nv_a = int((-b2 > 0.12).sum())
print('Wo eigs', np.round(-a2[:8], 4).tolist(), 'Wv', np.round(-b2[:8], 4).tolist(),
      'no_a', no_a, 'nv_a', nv_a, flush=True)
Pacto = u2[:, :no_a]@u2[:, :no_a].T
Pactv = v2[:, :nv_a]@v2[:, :nv_a].T
print('active projectors sym', symres(Pacto, Uo), symres(Pactv, Uv), flush=True)
# leakage per op
for U in Uo[:4]:
    print('  |U^T Pact U - Pact|', np.abs(U.T@Pacto@U - Pacto).max())
