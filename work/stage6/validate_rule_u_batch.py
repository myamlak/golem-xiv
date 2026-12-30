"""Verify the batched rule-U determinant energy scan against PySCF get_veff.

Writes results/rule_u_batch_validation.json with:
- water 6-31+G* closed-shell determinant densities for LC-BLYP, PBE0 and PBE;
- the old per-determinant ks.get_veff energy versus the batched contraction;
- the formaldehyde rule-U active space and double-scan cluster comparison.
"""
import json
import os
import subprocess
import time

import numpy as np
from pyscf import dft, gto

import requant as RQ

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'results', 'rule_u_batch_validation.json')


def water_check():
    mol = gto.M(atom='O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587',
                basis='6-31+g*', verbose=0)
    rec = {}
    for xc in ('lc_blyp', 'pbe0', 'pbe'):
        m = dft.RKS(mol)
        m.xc = xc
        m.grids.level = 1
        m.kernel()
        ks = dft.UKS(mol)
        ks.xc = xc
        ks.grids = m.grids
        C = m.mo_coeff
        no = mol.nelectron // 2
        h1 = m.get_hcore()
        P0 = C[:, :no] @ C[:, :no].T
        nov = min(3, C.shape[1] - no)
        Ps = [P0]
        for c in range(nov):
            Ps.append(P0 - np.outer(C[:, 0], C[:, 0]) +
                      np.outer(C[:, no + c], C[:, no + c]))
        for sub in (Ps[:1], Ps):
            fast = RQ._ks_det_energies(ks, mol, h1, sub)
            old = np.array([
                ks.energy_elec(np.array([P, P]), h1,
                               ks.get_veff(mol, np.array([P, P])))[0]
                for P in sub])
            rec.setdefault(xc, []).append(dict(
                n=len(sub), max_abs_diff_Ha=float(np.abs(fast - old).max()),
                diff_Ha=[float(x) for x in (fast - old)]))
    return rec


def formaldehyde_check():
    old = json.load(open(os.path.join(HERE, 'results', 'ruleU_check_new.json')))['Formaldehyde']
    new = json.load(open(os.path.join(HERE, 'results', 'ruleu_fast_test.json')))['Formaldehyde']
    keys = ['nel', 'k', 'act', 'no_a', 'nv_a', 'occ_weights', 'virt_weights',
            'tda_converged', 'doubles_selected']
    same = {k: bool(old.get(k) == new.get(k)) for k in keys}
    oc = old.get('doubles_clusters') or []
    nc = new.get('doubles_clusters') or []
    diffs = []
    if len(oc) == len(nc):
        for a, b in zip(oc, nc):
            diffs.extend([abs(a['min'] - b['min']), abs(a['max'] - b['max'])])
    return dict(all_equal=bool(all(same.values())), fields_same=same,
                doubles_cluster_max_abs_diff_eV=(float(max(diffs))
                                                 if diffs else None),
                old_doubles_clusters=old.get('doubles_clusters'),
                new_doubles_clusters=new.get('doubles_clusters'),
                old_seconds=old.get('seconds'), new_seconds=new.get('seconds'))


def main():
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    except Exception:
        commit = 'unknown'
    rec = dict(schema='rule-u-batch-validation/1', commit=commit,
               timestamp=time.strftime('%Y-%m-%d %H:%M:%S'),
               method='batched J and K omega contractions in one VHF pass plus per-determinant grid XC',
               water=water_check(), formaldehyde=formaldehyde_check())
    with open(OUT, 'w', encoding='utf-8') as fh:
        json.dump(rec, fh, indent=1, default=float)
    print(json.dumps(rec, indent=1, default=float))


if __name__ == '__main__':
    main()
