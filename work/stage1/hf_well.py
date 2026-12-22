"""Closed-shell RHF and UHF in the real harmonic-oscillator basis of the well.

Real basis from ho_integrals.HOBasis (l <= 2, N = 2n+l <= Nmax), eri in chemists'
notation (pq|rs) = int phi_p*(1)phi_q(1) 1/r12 phi_r*(2)phi_s(2), one-body h1
diagonal E_N (scaled by w).  Used for the four-electron references in task 2.
"""
import numpy as np
from scipy.linalg import eigh
from ho_integrals import HOBasis


def integrals(Nmax, lmax=2, nr=160, mq=70):
    b = HOBasis(Nmax, lmax)
    eri, _, _ = b.eri(nr=nr, mq=mq)
    return b, eri


def _jk(eri, P):
    J = np.einsum('pqrs,rs->pq', eri, P, optimize=True)
    K = np.einsum('prqs,rs->pq', eri, P, optimize=True)
    return J, K


def det_energy_closed(h1diag, eri, Cocc):
    """Energy of a closed-shell determinant with orthonormal spatial orbitals Cocc."""
    P = 2.0 * Cocc @ Cocc.T
    J, K = _jk(eri, P)
    return float(np.sum(np.diag(h1diag) * P) + 0.5 * np.sum(P * J) - 0.25 * np.sum(P * K))


def rhf(h1diag, eri, nocc=2, nstarts=12, seed=0, tol=1e-11, maxit=500, mix=0.4):
    """Restricted Hartree-Fock (closed shell).  Returns best dict(E, C, P, eps)."""
    n = len(h1diag)
    h = np.diag(h1diag)
    rng = np.random.default_rng(seed)
    best = None
    # deterministic guess from diagonalisation of h
    e, U = eigh(h)
    starts = [U]
    for _ in range(nstarts):
        # random orthogonal matrix from QR of Gaussian
        A = rng.normal(size=(n, n))
        Q, _ = np.linalg.qr(A)
        starts.append(Q)
    for C0 in starts:
        C = C0.copy()
        # ensure first nocc are the lowest diagonal h orbitals at start
        P = None
        converged = False
        for it in range(maxit):
            Cocc = C[:, :nocc]
            Praw = 2.0 * Cocc @ Cocc.T
            if P is None:
                P = Praw
            else:
                P = mix * Praw + (1 - mix) * P
            J, K = _jk(eri, P)
            F = h + J - 0.5 * K
            eps, U = eigh(F)
            Cnew = U
            C = Cnew
            Pnew = 2.0 * C[:, :nocc] @ C[:, :nocc].T
            if np.max(np.abs(Pnew - P)) < tol:
                P = Pnew
                converged = True
                break
        if not converged:
            continue
        E = det_energy_closed(h1diag, eri, C[:, :nocc])
        if best is None or E < best['E'] - 1e-10:
            eps, U = eigh(h + _jk(eri, P)[0] - 0.25 * 0 + 0*0)  # not used
            best = dict(E=E, C=C, P=P, converged=True)
    if best is None:
        return None
    F = h + _jk(eri, best['P'])[0] - 0.5 * _jk(eri, best['P'])[1]
    best['eps'] = np.linalg.eigvalsh(F)
    return best


def uhf(h1diag, eri, na=3, nb=1, nstarts=12, seed=0, tol=1e-10, maxit=500, mix=0.4):
    """Unrestricted Hartree-Fock with na alpha and nb beta electrons."""
    n = len(h1diag)
    h = np.diag(h1diag)
    rng = np.random.default_rng(seed)
    best = None
    e, U = eigh(h)
    starts = [(U, U)]
    for _ in range(nstarts):
        A = rng.normal(size=(n, n)); Q, _ = np.linalg.qr(A)
        B = rng.normal(size=(n, n)); R, _ = np.linalg.qr(B)
        starts.append((Q, R))
    for (Ca, Cb) in starts:
        Pa = Pb = None
        converged = False
        for it in range(maxit):
            Pa_raw = Ca[:, :na] @ Ca[:, :na].T
            Pb_raw = Cb[:, :nb] @ Cb[:, :nb].T
            if Pa is None:
                Pa, Pb = Pa_raw, Pb_raw
            else:
                Pa = mix * Pa_raw + (1 - mix) * Pa
                Pb = mix * Pb_raw + (1 - mix) * Pb
            P = Pa + Pb
            J, _ = _jk(eri, P)
            _, Ka = _jk(eri, Pa)
            _, Kb = _jk(eri, Pb)
            Fa = h + J - Ka
            Fb = h + J - Kb
            ea, Ua = eigh(Fa); eb, Ub = eigh(Fb)
            Ca, Cb = Ua, Ub
            Pa_new = Ca[:, :na] @ Ca[:, :na].T
            Pb_new = Cb[:, :nb] @ Cb[:, :nb].T
            if max(np.max(np.abs(Pa_new - Pa)), np.max(np.abs(Pb_new - Pb))) < tol:
                Pa, Pb = Pa_new, Pb_new
                converged = True
                break
        if not converged:
            continue
        # energy
        P = Pa + Pb
        J, _ = _jk(eri, P)
        _, Ka = _jk(eri, Pa)
        _, Kb = _jk(eri, Pb)
        E = float(np.sum(np.diag(h1diag) * P) + 0.5 * np.sum(Pa * (J - Ka))
                  + 0.5 * np.sum(Pb * (J - Kb)) + 0.0)
        # equivalent: 1/2 sum_sigma Tr(P_sigma (h+F_sigma))
        E2 = float(0.5 * (np.sum(Pa * (h + h + J - Ka)) + np.sum(Pb * (h + h + J - Kb))))
        if best is None or E < best['E'] - 1e-10:
            best = dict(E=E, E2=E2, Ca=Ca, Cb=Cb, Pa=Pa, Pb=Pb)
    return best
