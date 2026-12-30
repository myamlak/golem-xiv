#!/usr/bin/env python3
"""Corrected pair form for Stage 3 molecular checks.

The reference program harness is read-only.  This module provides:
  * ``minimal_basis_model_safe``: the same minimal-basis model as
    ``laws.minimal_basis_model`` but constructing J/K from the small two-electron
    integral array directly (the PySCF J/K allocation can be much larger than
    these small molecules need under memory pressure);
  * ``old_pair_form``: the reference pair-form formula from
    ``program/harness/pair_form.py``;
  * ``corrected_pair_form``: the pair form with the particle-pair energy block
    diagonalised including empty-orbital pair interaction, and the pair
    chemical potential placed halfway between the hole-pair and particle-pair
    energies for each mode pair.
"""
import importlib.util
import pathlib
import numpy as np
from pyscf import gto, scf, ao2mo

_HERE = pathlib.Path(__file__).resolve().parent
_PROGRAM_HARNESS = _HERE.parents[1] / 'program' / 'harness'
_spec = importlib.util.spec_from_file_location('_stage3_laws', _PROGRAM_HARNESS / 'laws.py')
laws = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(laws)
f_plus = laws.f_plus
OMEGA = laws.OMEGA
WEIGHT = laws.WEIGHT
FLOOR = 2e-3


def minimal_basis_model_safe(name, scale):
    """Exact copy of laws.minimal_basis_model using int2e for J/K."""
    atoms = [(a, tuple(scale * x for x in r))
             for a, r in gto.format_atom(laws.MOLECULES[name], unit='Ang')]
    mol = gto.M(atom=[(a, r) for a, r in atoms], unit='Bohr', basis='sto-3g',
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
    K = np.einsum('prqs,rs->pq', eri, D, optimize=True)
    n = X.shape[1]
    return laws.Model(
        X.T @ (hc + J - K / 2) @ X,
        ao2mo.restore(1, ao2mo.kernel(mol, X), n),
        np.array([l[0] for l in lab])[~core],
        mol.nelectron - 2 * int(core.sum()),
        dict(name=name, scale=scale))


def _old_energy(m, O, V):
    """Reference pair_form._energy formula (program/harness/pair_form.py)."""
    no, nv = O.shape[1], V.shape[1]
    g = np.einsum('pqrs,pi,qa,rj,sb->ijab', m.g, O, V, O, V, optimize=True)
    x = g.transpose(0, 1, 3, 2)
    mu = (m.eo.max() + m.ev.min()) / 2
    total = 0.0
    for sign, spin in ((1, 1), (-1, 3)):
        k = 0 if sign == 1 else 1
        i, j = np.triu_indices(no, k)
        a, b = np.triu_indices(nv, k)
        if not spin or not len(i) or not len(a):
            continue
        w = (g + sign * x)[i, j][:, a, b]
        if sign == 1:
            w = (w * np.where(i == j, .5 ** .5, 1)[:, None]
                 * np.where(a == b, .5 ** .5, 1))
        A = np.maximum(m.ev[a] + m.ev[b] - 2 * mu, FLOOR)
        B = np.maximum(2 * mu - m.eo[i] - m.eo[j], FLOOR)
        for u, q in zip(OMEGA, WEIGHT):
            s = np.linalg.svd(
                np.sqrt(2 * B / (B * B + u * u))[:, None] * w
                * np.sqrt(2 * A / (A * A + u * u)), compute_uv=False)
            total += spin * q * f_plus(s).sum()
    return float(total)


def old_pair_form(m):
    return _old_energy(m, m.occ, m.virt)


def second_order_energy(m):
    """Weak-coupling limit shared by the excitation and pair forms."""
    O, V = m.occ, m.virt
    no, nv = O.shape[1], V.shape[1]
    g = np.einsum('pqrs,pi,qa,rj,sb->ijab', m.g, O, V, O, V, optimize=True)
    x = g.transpose(0, 1, 3, 2)
    mu = (m.eo.max() + m.ev.min()) / 2
    total = 0.0
    for sign, spin in ((1, 1), (-1, 3)):
        k = 0 if sign == 1 else 1
        i, j = np.triu_indices(no, k)
        a, b = np.triu_indices(nv, k)
        if not spin or not len(i) or not len(a):
            continue
        w = (g + sign * x)[i, j][:, a, b]
        if sign == 1:
            w = (w * np.where(i == j, .5 ** .5, 1)[:, None]
                 * np.where(a == b, .5 ** .5, 1))
        A = np.maximum(m.ev[a] + m.ev[b] - 2 * mu, FLOOR)
        B = np.maximum(2 * mu - m.eo[i] - m.eo[j], FLOOR)
        for u, q in zip(OMEGA, WEIGHT):
            s = np.linalg.svd(
                np.sqrt(2 * B / (B * B + u * u))[:, None] * w
                * np.sqrt(2 * A / (A * A + u * u)), compute_uv=False)
            total -= spin * q * (0.5 * s * s).sum()
    return float(total)


def corrected_pair_form(m):
    """Pair form with diagonalised particle-pair block and midpoint pair mu."""
    O, V = m.occ, m.virt
    eo, ev = m.eo, m.ev
    no, nv = O.shape[1], V.shape[1]
    g = np.einsum('pqrs,pi,qa,rj,sb->ijab', m.g, O, V, O, V, optimize=True)
    tv = np.einsum('pqrs,pa,qb,rc,sd->abcd', m.g, V, V, V, V, optimize=True)
    G = tv.transpose(0, 2, 1, 3)       # G[(ab),(cd)] = (a c | b d)
    total = 0.0
    for sign, spin in ((1, 1), (-1, 3)):
        k = 0 if sign == 1 else 1
        ip = np.array([(i, j) for i in range(no) for j in range(i + k, no)], int)
        ap = np.array([(a, b) for a in range(nv) for b in range(a + k, nv)], int)
        if not spin or len(ip) == 0 or len(ap) == 0:
            continue
        ni = (np.array([.5 ** .5 if i == j else 1.0 for i, j in ip])
              if sign == 1 else np.ones(len(ip)))
        na = (np.array([.5 ** .5 if a == b else 1.0 for a, b in ap])
              if sign == 1 else np.ones(len(ap)))
        w = ((g[ip[:, 0], ip[:, 1]][:, ap[:, 0], ap[:, 1]]
              + sign * g[ip[:, 0], ip[:, 1]][:, ap[:, 1], ap[:, 0]])
             * ni[:, None] * na[None, :])
        Eh = np.array([eo[i] + eo[j] for i, j in ip])
        Ep = np.array([ev[a] + ev[b] for a, b in ap])
        W = np.zeros((len(ap), len(ap)))
        for r, (a, b) in enumerate(ap):
            for c, (cc, dd) in enumerate(ap):
                # Pair hopping connects distinct empty pair states; diagonal
                # pair energies remain the local-potential pair energies.  Adding
                # diagonal self-interaction would break the exact one-bond limit
                # (and the reference h matrix has no diagonal empty-empty term).
                if r != c:
                    W[r, c] = ((G[a, b, cc, dd] + sign * G[a, b, dd, cc])
                               * na[r] * na[c])
        ep, Up = np.linalg.eigh(np.diag(Ep) + W)
        wmodes = w @ Up
        delta = np.maximum(ep[None, :] - Eh[:, None], FLOOR)
        A = 0.5 * delta
        B = A
        for u, q in zip(OMEGA, WEIGHT):
            fac = np.sqrt(2 * B / (B * B + u * u)) * np.sqrt(2 * A / (A * A + u * u))
            s = np.linalg.svd(wmodes * fac, compute_uv=False)
            total += spin * q * f_plus(s).sum()
    return float(total)


def _degenerate_blocks(energies, tolerance):
    blocks = [[0]]
    for i in range(1, len(energies)):
        if energies[i] - energies[i - 1] < tolerance:
            blocks[-1].append(i)
        else:
            blocks.append([i])
    return [b for b in blocks if len(b) > 1]


def orbital_choice_spread(m, samples=8, tolerance=1e-6, seed=0):
    """Range of the corrected pair energy over rotations within degenerate orbitals.

    The pair hopping leaves out the diagonal elements W_PP. Which elements are
    diagonal depends on the orbitals, so inside a degenerate level the energy
    depends on the eigenvectors that the eigensolver happens to return. The
    result is in hartree; zero means that the value is well defined.
    """
    virtual, occupied = m.virt, m.occ
    blocks = (_degenerate_blocks(m.ev, tolerance), _degenerate_blocks(m.eo, tolerance))
    if not any(blocks):
        return 0.0
    rng = np.random.default_rng(seed)
    values = [corrected_pair_form(m)]
    try:
        for _ in range(samples):
            turned = []
            for C, bs in zip((virtual, occupied), blocks):
                C = C.copy()
                for b in bs:
                    C[:, b] = C[:, b] @ np.linalg.qr(rng.normal(size=(len(b), len(b))))[0]
                turned.append(C)
            m.virt, m.occ = turned
            values.append(corrected_pair_form(m))
    finally:
        m.virt, m.occ = virtual, occupied
    return float(np.ptp(values))
