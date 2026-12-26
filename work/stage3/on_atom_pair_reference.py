#!/usr/bin/env python3
"""Stage 3 reference system: one closed pair and M equivalent empty orbitals.

The exact reference Hamiltonian (D = 1, pair cost 2D) is

    H = [[0, J, ..., J],
         [J, 2, hop*J, ..., hop*J],
         ...]

where `hop` is the pair hopping between empty orbitals.  The old independent
mode approximation `M * mode(J)` ignores the coupling among empty orbitals.
The corrected pair-form prescription is:
  * diagonalise the particle-pair energy block including the empty-orbital
    hopping (aligning the coupling vector inside any degenerate eigenspace);
  * for each resulting pair mode with energy e and coupling c, place the pair
    chemical potential halfway between the hole-pair energy (0) and the
    particle-pair energy e, i.e. A = B = e/2 in the pair-form propagators;
  * evaluate the universal pair-form trace with the mode coupling c.
"""
import importlib.util
import json
import pathlib
import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
_PROGRAM_HARNESS = _HERE.parents[1] / 'program' / 'harness'
_spec = importlib.util.spec_from_file_location('_harness_laws', _PROGRAM_HARNESS / 'laws.py')
_laws = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_laws)
f_plus = _laws.f_plus
OMEGA = _laws.OMEGA
WEIGHT = _laws.WEIGHT


def mode(c):
    """Exact two-state pair mode with gap 2D and coupling c (D=1)."""
    s = 2.0 * np.asarray(c, float) / (1.0 + OMEGA ** 2)
    return float(np.sum(WEIGHT * f_plus(s)))


def reference_matrix(J, hop, M, D=1.0):
    H = np.full((M + 1, M + 1), hop * J)
    H[0, :] = H[:, 0] = J
    np.fill_diagonal(H, 2.0 * D)
    H[0, 0] = 0.0
    return H


def exact_energy(J, hop, M, D=1.0):
    return float(np.linalg.eigvalsh(reference_matrix(J, hop, M, D))[0])


def _aligned_modes(Hp, v, tol=1e-10):
    """Eigenpairs of Hp with the coupling vector aligned inside degenerate blocks."""
    vals, vecs = np.linalg.eigh(0.5 * (Hp + Hp.T))
    scale = max(1.0, float(np.max(np.abs(vals))))
    energies = []
    couplings = []
    used = np.zeros(len(vals), dtype=bool)
    for k in range(len(vals)):
        if used[k]:
            continue
        grp = np.where((~used) & (np.abs(vals - vals[k]) <= tol * scale))[0]
        used[grp] = True
        U = vecs[:, grp]
        vp = U.T @ v
        nrm = float(np.linalg.norm(vp))
        if nrm <= 1e-14:
            continue
        q = vp / nrm
        ksz = len(grp)
        Q = np.eye(ksz)
        Q[:, 0] = q
        W, _ = np.linalg.qr(Q)
        for j in range(ksz):
            c = float(W[:, j] @ U.T @ v)
            if abs(c) > 1e-12:
                energies.append(float(vals[grp[0]]))
                couplings.append(c)
    return energies, couplings


def corrected_energy(J, hop, M, D=1.0):
    """Pair-form with diagonalised particle-pair energies and midpoint pair mu."""
    Hp = np.full((M, M), hop * J)
    np.fill_diagonal(Hp, 2.0 * D)
    v = np.full(M, J)
    energies, couplings = _aligned_modes(Hp, v)
    total = 0.0
    for e, c in zip(energies, couplings):
        # pair chemical potential: 2mu = (E_hole + e)/2, E_hole = 0
        A = B = 0.5 * e
        s = (np.sqrt(2.0 * B / (B * B + OMEGA ** 2)) * abs(c)
             * np.sqrt(2.0 * A / (A * A + OMEGA ** 2)))
        total += float(np.sum(WEIGHT * f_plus(s)))
    return total


def main():
    J_values = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 3.0, 5.0]
    rows = []
    max_rel = 0.0
    max_old_rel = 0.0
    for M in range(1, 7):
        for hop in (0.0, 0.5):
            for J in J_values:
                ex = exact_energy(J, hop, M)
                old = M * mode(J)
                cor = corrected_energy(J, hop, M)
                rel = abs(cor - ex) / max(abs(ex), 1e-30)
                max_rel = max(max_rel, rel)
                old_rel = abs(old - ex) / max(abs(ex), 1e-30)
                max_old_rel = max(max_old_rel, old_rel)
                rows.append(dict(M=M, hop=hop, J=J, exact=ex, old_independent=old,
                                 corrected=cor, old_ratio=old / ex,
                                 corrected_ratio=cor / ex,
                                 corrected_rel_error=rel))
    print('M=3, hop=0.5J corrected vs exact:')
    for r in rows:
        if r['M'] == 3 and r['hop'] == 0.5:
            print(f"  J={r['J']:5g} exact={r['exact']:10.6f} "
                  f"old_ratio={r['old_ratio']:.6f} "
                  f"corrected_ratio={r['corrected_ratio']:.9f}")
    print(f'max corrected relative error over {len(rows)} points: {max_rel:.3e}')
    print(f'max old independent-mode relative error: {max_old_rel:.3e}')
    out = dict(
        system='one closed pair and M equivalent empty orbitals; D=1, pair cost 2',
        J_values=J_values, M_values=list(range(1, 7)), hops=[0.0, 0.5],
        max_corrected_rel_error=max_rel, max_old_rel_error=max_old_rel,
        rows=rows,
    )
    json.dump(out, open('on_atom_pair_reference_results.json', 'w'), indent=1)
    lines = [
        'Stage 3 on-atom pair reference: corrected pair-form diagonalisation',
        f'points: {len(rows)} (M=1..6, hop=0/0.5, J={J_values})',
        f'max corrected relative error: {max_rel:.3e}',
        f'max old independent-mode relative error: {max_old_rel:.3e}',
        'M=3, hop=0.5J:',
    ]
    for r in rows:
        if r['M'] == 3 and r['hop'] == 0.5:
            lines.append(f"  J={r['J']:5g} exact={r['exact']:10.6f} "
                         f"old_ratio={r['old_ratio']:.6f} "
                         f"corrected_ratio={r['corrected_ratio']:.9f}")
    open('on_atom_pair_reference.log', 'w').write('\n'.join(lines) + '\n')
    print('written on_atom_pair_reference_results.json/.log')
    if max_rel > 1e-6:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
