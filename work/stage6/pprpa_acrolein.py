"""Two separately labelled acrolein pp-RPA branches.

Canonical: the lowest-energy converged N-2 (charge +2) closed-shell reference,
handled by the uniform pp-RPA driver.  Target-adapted: a constrained two-pi-hole
Delta-SCF N-2 determinant obtained by removing both electrons from the neutral
highest occupied pi orbital and preserving its absence during SCF through an
overlap-occupation constraint.  Each branch has its own orbitals, chemical
potential and omega_0; the two are never mixed.
"""
import argparse
import json
import os
import time
import types

import numpy as np
from pyscf import dft, gto

import pprpa_run as PR
import symmetry as SYM
import task4 as T4


def pi_odd_indices(mol):
    labels = mol.ao_labels(fmt=None)
    return [i for i, l in enumerate(labels)
            if l[3] in ('z', 'xz', 'yz', 'zzz', 'xxz', 'yyz', 'xyz')]


def target_reference(name='Acrolein', xc='b3lyp', basis='6-31+g*',
                     auxbasis='def2-universal-jkfit', conv_tol=1e-9):
    at = T4.geometry(name)
    # Neutral reference identifies the occupied pi orbitals.
    mol0 = gto.M(atom=at, basis=basis, charge=0, verbose=0)
    mol0.max_memory = 1500
    m0 = dft.RKS(mol0).density_fit(auxbasis=auxbasis)
    m0.xc = xc
    m0.conv_tol = conv_tol
    m0.conv_tol_grad = 1e-6
    m0.init_guess = 'atom'
    m0.kernel()
    if not m0.converged:
        raise RuntimeError('neutral acrolein reference did not converge')
    C0 = m0.mo_coeff
    e0 = m0.mo_energy
    no0 = mol0.nelectron // 2
    S0 = mol0.intor('int1e_ovlp')
    odd = pi_odd_indices(mol0)
    wpi = (C0[odd] ** 2).sum(0) / (C0 ** 2).sum(0)
    occ_pi = [i for i in range(no0) if wpi[i] > 0.5]
    hole = int(max(occ_pi, key=lambda i: float(e0[i])))
    keep = [i for i in range(no0) if i != hole]
    # N-2 target determinant: all neutral occupied orbitals except the pi hole.
    C_t = C0[:, keep]
    other = [i for i in range(C0.shape[1]) if i not in keep]
    C_init = np.hstack([C_t, C0[:, other]])
    mol = gto.M(atom=at, basis=basis, charge=2, verbose=0)
    mol.max_memory = 1500
    m = dft.RKS(mol).density_fit(auxbasis=auxbasis)
    m.xc = xc
    m.conv_tol = 1e-8
    m.conv_tol_grad = 1e-6
    m.max_cycle = 200
    S = mol.intor('int1e_ovlp')
    nocc = mol.nelectron // 2

    def get_occ_self(self, mo_energy, mo_coeff):
        M = mo_coeff.T @ S @ C_t
        wt = (M * M).sum(axis=1)
        idx = np.argsort(-wt)[:nocc]
        occ = np.zeros(len(mo_energy))
        occ[idx] = 2.0
        return occ

    m.get_occ = types.MethodType(get_occ_self, m)
    m.mo_coeff = C_init
    mo_occ = np.zeros(C0.shape[1])
    mo_occ[:len(keep)] = 2.0
    m.mo_occ = mo_occ
    t = time.time()
    m.kernel(dm0=m.make_rdm1())
    C = m.mo_coeff
    occ = m.mo_occ > 0
    hp = C[:, occ].T @ S @ C0[:, hole]
    hole_weight = float(np.sum(np.abs(hp) ** 2))
    odd2 = pi_odd_indices(mol)
    wpi_occ = (C[odd2][:, occ] ** 2).sum(0) / (C[:, occ] ** 2).sum(0)
    meta = dict(
        hole_neutral_orbital=int(hole), hole_energy=float(e0[hole]),
        neutral_occ_pi=list(map(int, occ_pi)),
        neutral_pi_weights=[float(wpi[i]) for i in occ_pi],
        target_occ_pi_count=int((wpi_occ > 0.5).sum()),
        target_occ_pi_weights=[float(x) for x in wpi_occ],
        hole_occupation_projection=hole_weight,
        hole_occupation_estimate=float(2.0 * hole_weight),
        constraint='maximum occupied-subspace overlap with neutral occupied subspace excluding the pi hole',
        e_target=float(m.e_tot), converged=bool(m.converged),
        seconds=round(time.time() - t, 1),
    )
    return mol, m, meta


def analyze_reference(name, xc, mol, m, info, nroot, max_vec, max_iter,
                      residue, auxbasis, solver='davidson'):
    t0 = time.time()
    no, nmo = mol.nelectron // 2, mol.nao
    nvir = nmo - no
    pr = PR.make_solver(m, solver=solver, nroot=nroot, max_vec=max_vec,
                        max_iter=max_iter, residue=residue, auxbasis=auxbasis)
    A_list, aores = SYM.ao_representations(mol, info['ops'], info['center'])
    Uo = PR.orbital_rep(mol, m.mo_coeff[:, :no], A_list)
    Uv = PR.orbital_rep(mol, m.mo_coeff[:, no:], A_list)
    raw = {}
    for mu in ('s', 't'):
        exci, xy = PR.solve_spin(pr, solver, mu, no, nvir)
        idx = np.argsort(exci)
        raw[mu] = (np.asarray(exci)[idx], np.asarray(xy)[idx])
    e0 = (float(raw['s'][0].min()) if len(raw['s'][0])
          else float(raw['t'][0].min()))
    out = dict(molecule=name, functional=xc, solver=solver, nroot=int(nroot),
               max_vec=int(max_vec), residue_thresh=float(residue),
               charge=mol.charge, nocc=int(no), nvir=int(nvir), nao=int(nmo),
               e_n2=float(m.e_tot), converged=bool(m.converged),
               aux=PR.aux_metadata(m, auxbasis), aores=float(aores),
               reference_symmetry=PR.reference_symmetry(Uo, Uv),
               e0_common_eV=float(e0 * PR.HA), e0_zero='lowest_singlet_pp',
               e0_s_eV=float(raw['s'][0].min() * PR.HA),
               e0_t_eV=float(raw['t'][0].min() * PR.HA), channels={})
    for mu in ('s', 't'):
        exci, xy = raw[mu]
        mults = PR.analyze_states(exci, xy, no, nvir, mu, e0, info,
                                  Uo, Uv, ntop=nroot)
        out['channels'][mu] = dict(seconds=0.0, n_roots=int(len(exci)),
                                   lowest_pp_eV=float(exci.min() * PR.HA),
                                   multiplets=mults)
    out['seconds'] = round(time.time() - t0, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--xc', default='b3lyp')
    ap.add_argument('--basis', default='6-31+g*')
    ap.add_argument('--auxbasis', default='def2-universal-jkfit')
    ap.add_argument('--nroot', type=int, default=40)
    ap.add_argument('--max-vec', type=int, default=1500)
    ap.add_argument('--max-iter', type=int, default=200)
    ap.add_argument('--residue', type=float, default=1e-7)
    ap.add_argument('--outdir', default='results/pprpa/acrolein_branches')
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    info = SYM.analyze_group(T4.geometry('Acrolein'))
    t0 = time.time()
    molT, mT, metaT = target_reference('Acrolein', xc=args.xc,
                                       basis=args.basis,
                                       auxbasis=args.auxbasis)
    recT = analyze_reference('Acrolein', args.xc, molT, mT, info,
                             args.nroot, args.max_vec, args.max_iter,
                             args.residue, args.auxbasis)
    recT['branch'] = 'target_adapted_two_pi_hole'
    recT['reference_metadata'] = metaT
    fn = os.path.join(args.outdir,
                      f'Acrolein_{args.xc}_target_adapted.json')
    json.dump(recT, open(fn, 'w'), indent=1, default=float)
    print('target-adapted acrolein done', recT['seconds'], 's, total',
          round(time.time() - t0, 1), 's', flush=True)
    for mu in ('s', 't'):
        print(mu, [(m['mult'], m['irrep'], round(m['e_abs_eV'], 3),
                    round(m['d_raw'], 2))
                   for m in recT['channels'][mu]['multiplets'][:10]], flush=True)


if __name__ == '__main__':
    main()
