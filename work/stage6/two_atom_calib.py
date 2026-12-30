"""Calibrate eps on the exact two-atom model: H2, two atoms, two active orbitals.

The determinant ensemble is the neutral two-electron manifold of the two-orbital
active space, as in `bc_h2_thermal.py` and the molecule pipeline: alpha and beta
spinors on the torus (M_S = 0) plus the M_S = 1 determinant, equal measure.
Determinant energies come from UKS (grid level 1) in the same active orbitals;
the spin-free 1+2-body fit is weighted by exp(-(E - E_min)/eps).  The fitted
spectrum is compared with the exact H2 of the same basis (full-basis FCI, and
CASCI(2,2) for reference).

Usage: python two_atom_calib.py [--ns 24] [--basis 6-31g] [--out results/two_atom]
"""
import argparse
import json
import os
import time

import numpy as np
from pyscf import gto, scf, dft, fci, ao2mo

import c_local as CL

HA = CL.HA


def exact_spectrum(mol):
    """Full-basis FCI lowest singlets and triplets (nuclear repulsion included)."""
    m = scf.RHF(mol).run()
    C = m.mo_coeff
    h = C.T@m.get_hcore()@C
    g = ao2mo.restore(1, ao2mo.kernel(mol, C), mol.nao)
    s = fci.direct_spin1.FCI()
    s.nroots = 10
    s.pspace_size = 4000
    e, c = s.kernel(h, g, mol.nao, (1, 1))
    e = np.atleast_1d(e) + mol.energy_nuc()
    el = []
    for ei, ci in zip(e, c):
        ss = fci.spin_op.spin_square0(np.asarray(ci).reshape(1, -1), mol.nao, (1, 1))[0]
        el.append((float(ei), int(round(np.sqrt(1+4*abs(ss))))))
    el.sort()
    return el


def casci_spectrum(mol, C2):
    h = C2.T@mol.intor('int1e_nuc')@C2
    h = h + C2.T@mol.intor('int1e_kin')@C2
    g = ao2mo.restore(1, ao2mo.kernel(mol, C2), 2)
    s = fci.direct_spin1.FCI()
    s.nroots = 8
    s.pspace_size = 1000
    e, c = s.kernel(h, g, 2, (1, 1))
    e = np.atleast_1d(e) + mol.energy_nuc()
    el = []
    for ei, ci in zip(e, c):
        ss = fci.spin_op.spin_square0(np.asarray(ci).reshape(1, -1), 2, (1, 1))[0]
        el.append((float(ei), int(round(np.sqrt(1+4*abs(ss))))))
    el.sort()
    return el


def fitted_spectrum(sol):
    h, g = CL.unpack(sol, 2)
    s = fci.direct_spin1.FCI()
    s.pspace_size = 1000
    s.nroots = 8
    e, c = s.kernel(h, g, 2, (1, 1))
    el = []
    for ei, ci in zip(e, c):
        ss = fci.spin_op.spin_square0(np.asarray(ci).reshape(1, -1), 2, (1, 1))[0]
        el.append((float(sol[0] + ei), int(round(np.sqrt(1+4*abs(ss))))))
    el.sort()
    return el


def build_ensemble(R, basis, xc, n, level=1, orbs='rhf'):
    mol = gto.M(atom=f'H 0 0 0; H 0 0 {R}', basis=basis, verbose=0)
    m = scf.RHF(mol).run()
    k = dft.UKS(mol, xc=xc)
    k.grids.level = level
    k.grids.build()
    if orbs == 'rks':
        kr = dft.RKS(mol)
        kr.xc = xc
        kr.grids.level = level
        kr.kernel()
        C2 = kr.mo_coeff[:, :2]
    else:
        C2 = m.mo_coeff[:, :2]
    hcore = k.get_hcore()
    nuc = mol.energy_nuc()
    th = 2*np.pi*np.arange(n)/n
    A = []
    b = []
    meas = []
    Dlist = []
    for a in range(n):
        va = np.array([np.cos(th[a]/2), np.sin(th[a]/2)])
        for bb in range(n):
            vb = np.array([np.cos(th[bb]/2), np.sin(th[bb]/2)])
            D = [np.outer(C2@va, C2@va), np.outer(C2@vb, C2@vb)]
            # active-basis projectors for features
            Da = np.outer(va, va)
            Db = np.outer(vb, vb)
            P = np.array(D)
            v = k.get_veff(mol, P)
            e = np.einsum('ij,sji->', hcore, P) + v.ecoul + v.exc + nuc
            A.append(CL.feats(Da, Db))
            b.append(e)
            meas.append(1.0/(n*n))
    return mol, C2, np.array(A), np.array(b), np.array(meas)


def run_case(R, basis, xc, n, eps_grid, orbs='rhf'):
    mol, C2, A, b, meas = build_ensemble(R, basis, xc, n, orbs=orbs)
    full = exact_spectrum(mol)
    cas = casci_spectrum(mol, C2)
    fs, _ = zip(*[(e, m) for e, m in full if m == 1])
    ft, _ = zip(*[(e, m) for e, m in full if m == 3])
    E0f, T1f, S1f = full[0][0], ft[0], fs[1]
    cs, _ = zip(*[(e, m) for e, m in cas if m == 1])
    ct, _ = zip(*[(e, m) for e, m in cas if m == 3])
    E0c, T1c, S1c = cas[0][0], ct[0], cs[1]
    out = []
    for eps in eps_grid:
        w = meas*(np.ones(len(b)) if eps is None else np.exp(-(b - b.min())/eps))
        sw = np.sqrt(w)
        sol = np.linalg.lstsq(A*sw[:, None], b*sw, rcond=1e-4)[0]
        sp = fitted_spectrum(sol)
        fsing = [e for e, mu in sp if mu == 1]
        ftrip = [e for e, mu in sp if mu == 3]
        e0 = sp[0][0]
        t1 = ftrip[0] if ftrip else np.nan
        s1 = fsing[1] if len(fsing) > 1 else np.nan
        rec = dict(R=R, basis=basis, xc=xc, n=n, orbs=orbs, eps=eps,
                   e0_fit=float(e0),
                   dE0_full_eV=float((e0 - E0f)*HA),
                   dT1_full_eV=float(((t1 - e0) - (T1f - E0f))*HA),
                   dS1_full_eV=float(((s1 - e0) - (S1f - E0f))*HA),
                   dE0_casci_eV=float((e0 - E0c)*HA),
                   dT1_casci_eV=float(((t1 - e0) - (T1c - E0c))*HA),
                   dS1_casci_eV=float(((s1 - e0) - (S1c - E0c))*HA),
                   neff=float(w.sum()**2/(w**2).sum()),
                   E_min=float(b.min()))
        out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=24)
    ap.add_argument('--basis', default='6-31g')
    ap.add_argument('--xcs', default='lc_blyp,pbe')
    ap.add_argument('--Rs', default='0.74,1.0,1.6,2.0,2.5')
    ap.add_argument('--out', default='results/two_atom')
    ap.add_argument('--tag', default='_calib')
    ap.add_argument('--orbs', default='rhf')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    eps_grid = [None, 0.5, 0.3, 0.2, 0.15, 0.1, 0.075, 0.05, 0.04, 0.03, 0.02, 0.01]
    recs = []
    for xc in args.xcs.split(','):
        for R in [float(x) for x in args.Rs.split(',')]:
            t = time.time()
            rr = run_case(R, args.basis, xc, args.n, eps_grid, args.orbs)
            print(f"== {xc} R={R} basis {args.basis} n={args.n} orbs {args.orbs} ({time.time()-t:.0f}s)", flush=True)
            for r in rr:
                print(f"  eps {str(r['eps']):>5s}: vs FCI dE0 {r['dE0_full_eV']:+7.3f} dT {r['dT1_full_eV']:+7.3f} "
                      f"dS {r['dS1_full_eV']:+7.3f} | vs CASCI dE0 {r['dE0_casci_eV']:+7.3f} "
                      f"dT {r['dT1_casci_eV']:+7.3f} dS {r['dS1_casci_eV']:+7.3f} | Neff {r['neff']:.0f}", flush=True)
            recs += rr
    with open(os.path.join(args.out, f'two_atom{args.tag}.json'), 'w') as f:
        json.dump(recs, f, indent=1)


if __name__ == '__main__':
    main()
