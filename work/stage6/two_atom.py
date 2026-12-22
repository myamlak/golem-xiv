"""Two-atom model: H2 (two atoms, two active orbitals) solved exactly, used to fix eps.

The model is H2 in 6-31G with the first two RHF orbitals as the active space, the
same two orbitals as the single fragment of the fragment test.  The exact reference
is CASCI(2,2) in these orbitals.  Determinants are sampled with the same
current-weighted rotations and occupation-pattern marginal as the single-fragment
run of the fragment test.  For each bond length and functional the weighted fit
exp(-(E - E_min)/eps) is scanned in eps.

Usage: python two_atom.py [--ns 1024] [--xcs lc_blyp,pbe] [--out results/two_atom]
"""
import argparse
import json
import os
import time

import numpy as np
from pyscf import gto, scf, ao2mo, fci

import c_local as CL


def exact_casci(R, basis='6-31g'):
    """CASCI(2,2) spectrum in the first two RHF orbitals, nuclear repulsion included."""
    mol = gto.M(atom=f'H 0 0 0; H 0 0 {R}', basis=basis, verbose=0)
    m = scf.RHF(mol).run()
    C = m.mo_coeff[:, :2]
    h = C.T @ m.get_hcore() @ C
    g = ao2mo.restore(1, ao2mo.kernel(mol, C), 2)
    s = fci.direct_spin1.FCI()
    s.nroots = 8
    s.pspace_size = 1000
    e, c = s.kernel(h, g, 2, (1, 1))
    e = np.sort(np.atleast_1d(e)) + mol.energy_nuc()
    return e


def scan(R, xc, ns, seed, eps_grid):
    at = f'H 0 0 0; H 0 0 {R}'
    occ1, _ = CL.pattern_lists()
    d = CL.sample(at, 2, 2, 'local', occ1, seed, xc, ns)
    # exact reference
    ex = exact_casci(R)
    out = []
    for eps in eps_grid:
        e_inf = (eps is None) or (eps == 0) or not np.isfinite(eps)
        sol, res = CL.fit_solve(d, eps=None if e_inf else eps)
        ef = CL.diagonalise(sol, 2, 2)
        if e_inf:
            w = np.ones(len(d['b']))
        else:
            w = np.exp(-(d['b'] - d['b'].min())/eps)
        neff = float(w.sum()**2/(w**2).sum())
        de0 = float((ef[0] - ex[0])*CL.HA)
        exc_f = (ef - ef[0])*CL.HA
        exc_x = (ex - ex[0])*CL.HA
        out.append(dict(eps=None if e_inf else float(eps),
                        E0_fit=float(ef[0]), E0_exact=float(ex[0]),
                        dE0_eV=de0,
                        exc_fit=exc_f.tolist(), exc_exact=exc_x.tolist(),
                        dexc_eV=(exc_f - exc_x).tolist(),
                        fit_rms=float(np.std(res)), neff=neff))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ns', type=int, default=1024)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--xcs', default='lc_blyp,pbe')
    ap.add_argument('--Rs', default='0.74,1.0,1.6,2.0,2.5')
    ap.add_argument('--out', default='results/two_atom')
    ap.add_argument('--tag', default='')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    eps_grid = [0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, None]
    recs = []
    for xc in args.xcs.split(','):
        for R in [float(x) for x in args.Rs.split(',')]:
            t = time.time()
            r = scan(R, xc, args.ns, args.seed, eps_grid)
            ex = exact_casci(R)
            print(f"{xc} R={R} exact {np.round(ex,5)} exc {np.round((ex-ex[0])*CL.HA,3)} ({time.time()-t:.0f}s)", flush=True)
            for row in r:
                print(f"  eps {str(row['eps']):>6s} dE0 {row['dE0_eV']:+.3f} dexc {np.round(row['dexc_eV'],3)} rms {row['fit_rms']:.3f} Neff {row['neff']:.0f}", flush=True)
                recs.append(dict(xc=xc, R=R, ns=args.ns, seed=args.seed, **row))
    with open(os.path.join(args.out, f'two_atom{args.tag}.json'), 'w') as f:
        json.dump(recs, f, indent=1)


if __name__ == '__main__':
    main()
