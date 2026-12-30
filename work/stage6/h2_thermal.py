"""Two-atom model (H2, two active orbitals): energy-weighted requantisation.

Reproduces `program/probes/bc_h2_thermal.py`: determinants in span{sigma_g, sigma_u}
of the RKS orbitals, alpha and beta spinors parameterised by angles on the torus,
energies from UKS, bilinear fit with weight exp(-beta (E - E_min)), spectrum compared
with the exact H2 of the same basis (FCI).  Extended with a configurable angle grid,
basis, bond lengths and arbitrary eps = 1/beta.

Usage: python h2_thermal.py [--basis cc-pvtz] [--n 16] [--scans ...]
"""
import argparse
import json
import os
import time

import numpy as np
from pyscf import gto, scf, dft, fci, ao2mo

HA = 27.2114
S = [np.eye(2), np.array([[0, 1], [1, 0.]]), np.diag([1., -1])]


def diag(c):
    H = sum(c[m, n]*np.kron(S[m], S[n]) for m in range(3) for n in range(3))
    e, U = np.linalg.eigh(H)
    sw = np.zeros((4, 4))
    for i in range(2):
        for j in range(2):
            sw[2*i+j, 2*j+i] = 1
    par = [U[:, k]@sw@U[:, k] for k in range(4)]
    return sorted([x for x, p in zip(e, par) if p > 0]), sorted([x for x, p in zip(e, par) if p < 0])


def fci_ref(mol, basis):
    m = scf.RHF(mol).run()
    C = m.mo_coeff
    h = C.T@m.get_hcore()@C
    g = ao2mo.restore(1, ao2mo.kernel(mol, C), mol.nao)
    s = fci.direct_spin1.FCI()
    s.nroots = 10
    s.pspace_size = 4000
    e, c = s.kernel(h, g, mol.nao, (1, 1))
    e = np.sort(np.atleast_1d(e)) + mol.energy_nuc()
    sing = []
    trip = []
    for ei, ci in zip(e, c):
        ss = fci.spin_op.spin_square0(np.asarray(ci).reshape(1, -1), mol.nao, (1, 1))[0]
        (trip if ss > .5 else sing).append(ei)
    return np.array(sing), np.array(trip)


def energies(mol, xc, C2, n, level=1):
    m = dft.RKS(mol)
    m.xc = xc
    m.grids.level = level
    m.conv_tol = 1e-10
    m.kernel()
    if C2 is None:
        C2 = m.mo_coeff[:, :2]
    u = dft.UKS(mol)
    u.xc = xc
    u.grids = m.grids
    th = 2*np.pi*np.arange(n)/n
    E = np.zeros((n, n))
    for a in range(n):
        for b in range(a+1):
            d = [np.outer(C2@v, C2@v) for v in (np.array([np.cos(th[a]/2), np.sin(th[a]/2)]),
                                                np.array([np.cos(th[b]/2), np.sin(th[b]/2)]))]
            E[a, b] = E[b, a] = u.energy_tot(dm=np.array(d))
    return m, E, th


def fit_bands(E, th, eps):
    n = len(th)
    F = np.array([np.ones(n), np.sin(th), np.cos(th)])
    A = np.einsum('mi,nj->ijmn', F, F).reshape(n*n, 9)
    if eps is None:
        w = np.ones(n*n)
    else:
        w = np.exp(-(E - E.min()).ravel()/eps)
    sw = np.sqrt(w)
    c = np.linalg.lstsq(A*sw[:, None], E.ravel()*sw, rcond=1e-12)[0].reshape(3, 3)
    s, t = diag(c)
    return s, t


def scan(Rs, xcs, basis, n, eps_list, level=1):
    recs = []
    for R in Rs:
        mol = gto.M(atom=f'H 0 0 0; H 0 0 {R}', basis=basis, verbose=0)
        fs, ft = fci_ref(mol, basis)
        for xc in xcs:
            t0 = time.time()
            m, E, th = energies(mol, xc, None, n, level)
            for eps in eps_list:
                s, t = fit_bands(E, th, eps)
                row = dict(R=R, xc=xc, basis=basis, n=n, eps=eps,
                           E_min=float(E.min()),
                           fit_s=[float(x) for x in s], fit_t=[float(x) for x in t],
                           dE0_eV=float((s[0]-fs[0])*HA),
                           dgap_eV=float(((t[0]-s[0]) - (ft[0]-fs[0]))*HA),
                           fci_s=[float(x) for x in fs[:4]], fci_t=[float(x) for x in ft[:2]])
                recs.append(row)
                print(f"{xc} R={R} eps {str(eps):>6s}: S0 err {row['dE0_eV']:+.3f} eV  "
                      f"gap err {row['dgap_eV']:+.3f} eV  S* {np.round(np.array(s)-s[0], 3)} eV", flush=True)
            print(f"  [{time.time()-t0:.0f}s]", flush=True)
    return recs


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--basis', default='cc-pvtz')
    ap.add_argument('--n', type=int, default=16)
    ap.add_argument('--Rs', default='0.74,1.5')
    ap.add_argument('--xcs', default='pbe,lc_blyp')
    ap.add_argument('--level', type=int, default=1)
    ap.add_argument('--out', default='results/two_atom')
    ap.add_argument('--tag', default='_thermal')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    eps_list = [None, 0.2, 0.1, 0.075, 0.05, 0.04, 0.03, 0.02, 0.01]
    recs = scan([float(x) for x in args.Rs.split(',')], args.xcs.split(','), args.basis, args.n, eps_list, args.level)
    with open(os.path.join(args.out, f'h2_thermal{args.tag}.json'), 'w') as f:
        json.dump(recs, f, indent=1)
