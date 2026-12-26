"""Validate exact AO symmetry representation across all benchmark molecules.

Records, for every molecule geometry of the 47-state benchmark, the AO
representation residual, maximum unitarity defect and maximum group-law
defect of A(g) on the 6-31+G* basis.  Writes results/ao_symmetry_validation.json.
"""
import json
import os
import subprocess
import time

import numpy as np
from pyscf import gto

import bench as B
import symmetry as SYM
import task4 as T4

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'results', 'ao_symmetry_validation.json')


def main():
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    except Exception:
        commit = 'unknown'
    rows = {}
    for molname in sorted({s['molecule'] for s in B.STATES}):
        geom = T4.geometry(molname)
        info = SYM.analyze_group(geom)
        mol = gto.M(atom=geom, basis='6-31+g*', charge=0, verbose=0)
        A_list, aores = SYM.ao_representations(mol, info['ops'], info['center'])
        unit = max(float(np.abs(A.T@A - np.eye(A.shape[0])).max()) for A in A_list)
        gl = 0.0
        for i, A in enumerate(A_list):
            for j, Bm in enumerate(A_list):
                C = info['ops'][i] @ info['ops'][j]
                for k, K in enumerate(info['ops']):
                    if np.abs(K - C).max() < 1e-4:
                        gl = max(gl, float(np.abs(A @ Bm - A_list[k]).max()))
                        break
        rows[molname] = dict(
            group=info['group'], nops=len(info['ops']), nao=int(mol.nao),
            aores=float(aores), max_unitarity=unit, max_group_law=gl,
            pass_=bool(aores <= 1e-6 and unit <= 1e-12 and gl <= 1e-8))
        print(f"{molname:24s} {info['group']:4s} aores {aores:.2e} "
              f"unit {unit:.2e} gl {gl:.2e} pass {rows[molname]['pass_']}",
              flush=True)
    rec = dict(schema='ao-symmetry-validation/1', commit=commit,
               timestamp=time.strftime('%Y-%m-%d %H:%M:%S'),
               method='exact Wigner-D matrices from atom permutation and shell l',
               thresholds=dict(aores=1e-6, unitarity=1e-12, group_law=1e-8),
               all_pass=bool(all(r['pass_'] for r in rows.values())),
               molecules=rows)
    with open(OUT, 'w', encoding='utf-8') as fh:
        json.dump(rec, fh, indent=1, default=float)
    print('wrote', OUT, 'all_pass', rec['all_pass'])


if __name__ == '__main__':
    main()
