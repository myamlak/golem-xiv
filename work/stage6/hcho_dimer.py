"""Two formaldehyde molecules at 20 A, (2e,2o) on each fragment."""
import argparse
import json
import os
import time

import numpy as np
from pyscf import dft, gto

import requant as RQ
import task4 as T4

HA = RQ.HA
L = 20.0


def shift_atoms(at, dx=L):
    out = list(at)
    for sym, (x, y, z) in at:
        out.append((sym, (x + dx, y, z)))
    return out


def monomer_rks(at, xc, basis='6-31+g*', level=1):
    mol = gto.M(atom=at, basis=basis, verbose=0)
    mol.max_memory = 1000
    m = dft.RKS(mol)
    m.xc = xc
    m.grids.level = level
    m.conv_tol = 1e-10
    m.kernel()
    return mol, m


def dimer_active(at, xc, basis='6-31+g*', level=1):
    """Return (dimer_atoms, active_idx, diagnostics) with (2e,2o) on each fragment."""
    at2 = shift_atoms(at)
    mol2, m2 = monomer_rks(at, xc, basis, level)
    no = mol2.nelectron//2
    hom = m2.mo_coeff[:, no-1]
    lum = m2.mo_coeff[:, no]
    molD, mD = monomer_rks(at2, xc, basis, level)
    CD = mD.mo_coeff
    SD = molD.intor('int1e_ovlp')
    nao = mol2.nao
    SAA = SD[:nao, :nao]
    SAB = SD[:nao, nao:]
    # embedded monomer orbitals (A on first block, B on second)
    def scores(vec):
        ob = np.concatenate([vec, np.zeros(nao)])
        pa = ob @ CD[:nao]  # (CD[:nao].T @ S @ ob) components? use C.T S ob
        # proper projection of vector embedded on B
        ob2 = np.concatenate([np.zeros(nao), vec])
        # overlap of dimer MO coefficients with embedded basis function vectors:
        # c_i^T S ob
        ovA = CD.T @ (SD @ ob)
        ovB = CD.T @ (SD @ ob2)
        # sum of squares over A and B projections for each dimer MO
        return ovA**2 + ovB**2
    so = scores(hom)
    sv = scores(lum)
    noccD = molD.nelectron//2
    occ_idx = list(np.argsort(-so[:noccD])[:2])
    vir_idx = list(noccD + np.argsort(-sv[noccD:])[:2])
    occ_idx.sort()
    vir_idx.sort()
    diag = dict(mono_no=no, dimer_no=noccD, nao=nao,
                occ_scores=so[occ_idx].tolist(), vir_scores=sv[vir_idx].tolist(),
                occ_idx=occ_idx, vir_idx=vir_idx)
    return at2, occ_idx + vir_idx, diag


def run_one(at, at2, idx, xc, N, seed, pair_seed, sigma, delta, ridge, mono_states=6,
            pair_states=12):
    t = time.time()
    ctxm = RQ.prepare(at, '6-31+g*', xc, 'auto', 2, level=1, screen=True,
                      mode='orbit', active_idx=[7, 8], nel=2)
    rm = RQ.orbit_fit(ctxm, N, seed, sigma=sigma, delta=delta, ridge=ridge,
                      nstates=mono_states)
    t1 = time.time()
    ctxd = RQ.prepare(at2, '6-31+g*', xc, 'auto', 4, level=1, screen=True,
                      mode='orbit', active_idx=idx, nel=4)
    rd = RQ.orbit_fit(ctxd, N, pair_seed, sigma=sigma, delta=delta, ridge=ridge,
                      nstates=pair_states)
    em = [float(x['e']) for x in rm['spectrum']]
    ed = [float(x['e']) for x in rd['spectrum']]
    return dict(xc=xc, N=N, seed=seed, pair_seed=pair_seed, seconds_mono=round(t1-t, 1),
                seconds_pair=round(time.time()-t1, 1),
                e_mono=em, e_pair=ed,
                dE=(ed[0]-2*em[0])*HA,
                exc_mono=[(x-em[0])*HA for x in em[1:]],
                exc_pair=[(x-ed[0])*HA for x in ed[1:]],
                mult_mono=[int(x['mult']) for x in rm['spectrum']],
                mult_pair=[int(x['mult']) for x in rd['spectrum']],
                rms_mono=float(rm['rms']), rms_pair=float(rd['rms']))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--xc', default='lc_blyp')
    ap.add_argument('--N', type=int, default=16384)
    ap.add_argument('--seeds', default='1,2')
    ap.add_argument('--sigma', type=float, default=3.0)
    ap.add_argument('--delta', type=float, default=1e-3)
    ap.add_argument('--ridge', type=float, default=1e-3)
    ap.add_argument('--outdir', default='results/hcho_dimer')
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    at = T4.geometry('Formaldehyde')
    at2, idx, diag = dimer_active(at, args.xc)
    print('active idx', idx, 'diag', diag, flush=True)
    for seed in map(int, args.seeds.split(',')):
        path = os.path.join(args.outdir, f'{args.xc}_s{seed}_N{args.N}.json')
        if os.path.exists(path):
            print('skip', path, flush=True)
            continue
        rec = run_one(at, at2, idx, args.xc, args.N, seed, seed+10, args.sigma,
                      args.delta, args.ridge)
        rec['active'] = diag
        rec['active_idx'] = idx
        tmp = path + '.tmp'
        json.dump(rec, open(tmp, 'w'), indent=1)
        os.replace(tmp, path)
        print(f'HCHO dimer {args.xc} seed {seed} dE {rec["dE"]:+.4f} eV '
              f'exc mono {rec["exc_mono"][0]:.3f} pair {rec["exc_pair"][0]:.3f} '
              f'({rec["seconds_mono"]}+{rec["seconds_pair"]}s)', flush=True)


if __name__ == '__main__':
    main()
