"""Validate the reference-Fock point-group symmetrization on benzene.

Records raw and projected occ-vir leakage, Fock off-diagonal and orbital
energy shift, and the pre/post-projection total-energy and density difference.
"""
import argparse
import json
import os
import subprocess
import time

import numpy as np
from pyscf import dft, gto

import requant as RQ
import symmetry as SYM
import task4 as T4

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'results', 'reference_fock_validation.json')


def leakage(C, A_list, S, no):
    Ds = [C.T @ S @ A.T @ C for A in A_list]
    cross = max(max(float(np.linalg.norm(D[no:, :no], 2)),
                    float(np.linalg.norm(D[:no, no:], 2))) for D in Ds)
    Po = np.zeros((C.shape[0], C.shape[0]))
    Po[:no, :no] = np.eye(no)
    leak = max(float(np.linalg.norm((np.eye(C.shape[0]) - Po) @ D @ Po, 2))
               for D in Ds)
    unit = max(float(np.abs(D.T @ D - np.eye(C.shape[0])).max()) for D in Ds)
    return dict(occ_vir_cross=cross, occupied_leakage=leak, mo_unitarity=unit)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--commit', default=None)
    args = ap.parse_args()
    if args.commit:
        commit = args.commit
    else:
        try:
            commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'],
                                             text=True).strip()
        except Exception:
            commit = 'unknown'
    geom = T4.geometry('Benzene')
    info = SYM.analyze_group(geom)
    mol = gto.M(atom=geom, basis='6-31+g*', verbose=0)
    mol.max_memory = 200
    m = dft.RKS(mol)
    m.xc = 'lc_blyp'
    m.grids.level = 1
    m.conv_tol = 1e-10
    m.conv_tol_grad = 1e-8
    t = time.time()
    m.kernel()
    scf_s = time.time() - t
    S = mol.intor('int1e_ovlp')
    no = mol.nelectron // 2
    A_list, aores = SYM.ao_representations(mol, info['ops'], info['center'])
    C0 = m.mo_coeff.copy()
    raw = leakage(C0, A_list, S, no)
    dm0 = np.asarray(m.make_rdm1()).copy()
    e0 = float(m.energy_tot(dm=dm0))
    diag = RQ.symmetrize_reference_fock(m, info)
    proj = leakage(m.mo_coeff, A_list, S, no)
    R = C0.T @ S @ m.mo_coeff
    dm1 = np.asarray(m.make_rdm1()).copy()
    e1 = float(m.energy_tot(dm=dm1))
    HA = 27.211386245988
    rec = dict(
        schema='reference-fock-validation/1', commit=commit,
        timestamp=time.strftime('%Y-%m-%d %H:%M:%S'),
        molecule='Benzene', functional='lc_blyp', basis='6-31+G*',
        scf_seconds=round(scf_s, 1), aores=float(aores),
        raw=raw, projected=proj,
        fock_symmetrization=diag,
        rotation=dict(
            occ_vir_frobenius=float(np.linalg.norm(R[:no, no:])),
            occ_vir_max=float(np.abs(R[:no, no:]).max()),
            vir_occ_frobenius=float(np.linalg.norm(R[no:, :no])),
            vir_occ_max=float(np.abs(R[no:, :no]).max())),
        total_energy_Ha=dict(before=e0, after=e1, difference=e1 - e0,
                             difference_eV=(e1 - e0)*HA),
        density=dict(
            max_abs_diff=float(np.abs(dm1 - dm0).max()),
            frobenius_diff=float(np.linalg.norm(dm1 - dm0)),
            frobenius_norm_before=float(np.linalg.norm(dm0)),
            relative_frobenius=float(np.linalg.norm(dm1 - dm0) /
                                     max(np.linalg.norm(dm0), 1e-300)),
            electrons_before=float(np.einsum('ij,ji->', dm0, S)),
            electrons_after=float(np.einsum('ij,ji->', dm1, S))),
        note=('The Fock projection rotates the canonical orbital basis '
              '(including a small occ-vir mixing that removes the grid '
              'asymmetry); prepare() uses the projected orbitals for the '
              'inactive density, rule U, determinant energies and response.'),
        pass_=bool(proj['occupied_leakage'] <= 1e-6 and
                   raw['occupied_leakage'] > 1e-5))
    with open(OUT, 'w', encoding='utf-8') as fh:
        json.dump(rec, fh, indent=1, default=float)
    print(json.dumps(rec, indent=1, default=float))


if __name__ == '__main__':
    main()
