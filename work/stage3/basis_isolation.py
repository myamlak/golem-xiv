#!/usr/bin/env python3
"""Isolate whether stretched BH/Li2 pair-form degradation is minimal-basis driven."""
import json
import time
import numpy as np
from pyscf import gto, scf, ao2mo, lib

lib.param.MAX_MEMORY = 200

from pair_form_corrected import (laws, old_pair_form, corrected_pair_form)

K = 627.5095


def build_general(name, scale, basis):
    atoms = [(a, tuple(scale * x for x in r))
             for a, r in gto.format_atom(laws.MOLECULES[name], unit='Ang')]
    mol = gto.M(atom=[(a, r) for a, r in atoms], unit='Bohr', basis=basis,
                charge=int(name.endswith('+')), verbose=0)
    S = mol.intor('int1e_ovlp')
    lab = mol.ao_labels(fmt=None)
    core = np.array([l[1] != 'H' and l[2] == '1s' for l in lab])
    hc = scf.hf.get_hcore(mol)
    Cc = np.eye(mol.nao)[:, core]
    if core.any():
        Cc = Cc @ np.linalg.inv(np.linalg.cholesky(Cc.T @ S @ Cc)).T
    X = np.eye(mol.nao)[:, ~core]
    X = X - Cc @ (Cc.T @ S @ X)
    e, u = np.linalg.eigh(X.T @ S @ X)
    X = X @ (u / np.sqrt(e)) @ u.T
    D = 2 * Cc @ Cc.T
    eri = mol.intor('int2e')
    J = np.einsum('pqrs,rs->pq', eri, D, optimize=True)
    Kmat = np.einsum('prqs,rs->pq', eri, D, optimize=True)
    n = X.shape[1]
    return laws.Model(
        X.T @ (hc + J - Kmat / 2) @ X,
        ao2mo.restore(1, ao2mo.kernel(mol, X), n),
        np.array([l[0] for l in lab])[~core],
        mol.nelectron - 2 * int(core.sum()),
        dict(name=name, scale=scale, basis=basis))


def main():
    t0 = time.time()
    cases = [('BH', 'sto-3g'), ('BH', '6-31g'),
             ('Li2', 'sto-3g'), ('Li2', '6-31g'), ('Li2', 'cc-pvdz')]
    rows = []
    for name, basis in cases:
        for scale in (1.0, 1.3, 1.7):
            t = time.time()
            m = build_general(name, scale, basis)
            ok = bool(m.prepare())
            exact = laws.exact_energy(m)
            old = old_pair_form(m)
            new = corrected_pair_form(m)
            rows.append(dict(
                name=name, basis=basis, scale=scale, prepared=ok,
                norb=int(len(m.h)), nocc=int(m.nel // 2),
                missing_HF_kcal=float(K * (m.e_hf - exact)),
                old_error_kcal=float(K * (m.e_hf + old - exact)),
                corrected_error_kcal=float(K * (m.e_hf + new - exact)),
                seconds=round(time.time() - t, 2)))
            r = rows[-1]
            print(f"{name:3s} {basis:7s} x{scale} norb={r['norb']} "
                  f"missing={r['missing_HF_kcal']:6.2f} "
                  f"old={r['old_error_kcal']:7.2f} "
                  f"corrected={r['corrected_error_kcal']:7.2f} "
                  f"({r['seconds']}s)", flush=True)
    out = dict(rows=rows, elapsed_seconds=round(time.time() - t0, 2))
    json.dump(out, open('basis_isolation_results.json', 'w'), indent=1)
    lines = ['Stage 3 basis isolation for stretched BH/Li2 pair-form errors',
             'name, basis, scale, norb, missing_HF_kcal, old_error_kcal, corrected_error_kcal']
    for r in rows:
        lines.append(f"{r['name']}, {r['basis']}, {r['scale']:.1f}, {r['norb']}, "
                     f"{r['missing_HF_kcal']:.3f}, {r['old_error_kcal']:.3f}, "
                     f"{r['corrected_error_kcal']:.3f}")
    open('basis_isolation_results.log', 'w').write('\n'.join(lines) + '\n')
    print(f"done in {time.time()-t0:.1f}s")


if __name__ == '__main__':
    main()
