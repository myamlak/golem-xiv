#!/usr/bin/env python3
"""Independent 2D m=0 relative-coordinate reference for anisotropic two-electron wells.

The two-electron Hamiltonian in a harmonic trap with transverse frequency wp and
axial frequency wz separates into centre-of-mass and relative motion.  The relative
Hamiltonian for the m=0 ground state is

    H_rel = -d^2/drho^2 - (1/rho) d/drho - d^2/dz^2
            + (1/4) (wp^2 rho^2 + wz^2 z^2) + 1/sqrt(rho^2+z^2).

Here it is solved in spherical coordinates with an even-l spherical-harmonic
expansion and a uniform radial finite-difference grid; a self-consistent restricted
HF orbital in the same representation gives the RHF energy to subtract.  No
Gaussian basis from the existing series is used.
"""
import math
import numpy as np
from scipy.special import roots_legendre, eval_legendre
from scipy.sparse import coo_matrix, eye
from scipy.sparse.linalg import eigsh, splu
from scipy.integrate import cumulative_trapezoid


def angular_basis(lmax):
    ls = list(range(0, lmax + 1, 2)); nl = len(ls)
    nmu = max(2 * lmax + 12, 30)
    mu, wmu = roots_legendre(nmu)
    p = np.array([math.sqrt((2 * l + 1) / 2.0) * eval_legendre(l, mu) for l in ls])
    Y = p / math.sqrt(2.0 * math.pi)          # normalized full-sphere Y_l0
    C = (Y * (2.0 * math.pi * wmu)[None, :]) @ (mu[:, None] ** 2 * Y.T)
    return ls, mu, wmu, Y, C


def _radial_coupling(rows, cols, data, N, nl, a, b, vector):
    """Add a diagonal-in-r angular coupling between l blocks a and b."""
    for i in range(N):
        ii = i * nl + a; jj = i * nl + b
        val = vector[i]
        rows.append(ii); cols.append(jj); data.append(val)
        if a != b:
            rows.append(jj); cols.append(ii); data.append(val)


def relative_energy(wp, wz, lmax=36, N=4000, fac=1.4, tol=1e-10, sigma=0.0):
    """Lowest relative-motion eigenvalue of the anisotropic two-electron well."""
    ls, _, _, _, C = angular_basis(lmax); nl = len(ls)
    L = 9.0 / math.sqrt(min(wp, wz)) * fac
    h = L / (N + 1); r = np.arange(1, N + 1) * h
    rows, cols, data = [], [], []
    cA = 0.25 * (wz * wz - wp * wp)
    for a, l in enumerate(ls):
        diag = (2.0 / h ** 2 + l * (l + 1) / r ** 2 + 1.0 / r
                + 0.25 * wp * wp * r ** 2)
        for i in range(N):
            idx = i * nl + a
            rows.append(idx); cols.append(idx); data.append(diag[i])
            if i + 1 < N:
                rows.append(idx); cols.append((i + 1) * nl + a); data.append(-1.0 / h ** 2)
                rows.append((i + 1) * nl + a); cols.append(idx); data.append(-1.0 / h ** 2)
        if cA != 0.0:
            for b in range(a, nl):
                cc = cA * C[a, b]
                if abs(cc) > 1e-16:
                    _radial_coupling(rows, cols, data, N, nl, a, b, cc * r ** 2)
    A = coo_matrix((data, (rows, cols)), shape=(N * nl, N * nl)).tocsc()
    lu = splu(A - sigma * eye(A.shape[0], format='csc'))
    vals, vec = eigsh(A, k=1, sigma=sigma, which='LM', tol=tol, maxiter=2000)
    return float(vals[0]), dict(ls=ls, r=r, h=h, vector=vec[:, 0])


def cm_energy(wp, wz):
    """Ground centre-of-mass energy of two electrons in the anisotropic trap."""
    return wp + 0.5 * wz


def _one_body_matrix(wp, wz, r, h, ls, C):
    """Sparse one-electron Fock core matrix: kinetic + trap, in (r_i, l) order."""
    N = len(r); nl = len(ls)
    rows, cols, data = [], [], []
    cA = 0.5 * (wz * wz - wp * wp)
    for a, l in enumerate(ls):
        diag = (1.0 / h ** 2 + l * (l + 1) / (2.0 * r ** 2)
                + 0.5 * wp * wp * r ** 2)
        for i in range(N):
            idx = i * nl + a
            rows.append(idx); cols.append(idx); data.append(diag[i])
            if i + 1 < N:
                rows.append(idx); cols.append((i + 1) * nl + a); data.append(-0.5 / h ** 2)
                rows.append((i + 1) * nl + a); cols.append(idx); data.append(-0.5 / h ** 2)
        if cA != 0.0:
            for b in range(a, nl):
                cc = cA * C[a, b]
                if abs(cc) > 1e-16:
                    _radial_coupling(rows, cols, data, N, nl, a, b, cc * r ** 2)
    return coo_matrix((data, (rows, cols)), shape=(N * nl, N * nl)).tocsc()


def hf_energy(wp, wz, lmax=12, N=800, fac=1.4, alpha=0.5, tol=1e-8,
              maxiter=60, mixing=True):
    """Restricted HF energy of two electrons in the anisotropic trap.

    The orbital is a single spatial orbital in the same even-l spherical-harmonic
    radial finite-difference representation.  The Hartree potential is evaluated
    by the axisymmetric multipole expansion on the radial grid.
    """
    ls, mu, wmu, Y, C = angular_basis(lmax); nl = len(ls)
    L = 9.0 / math.sqrt(min(wp, wz)) * fac
    h = L / (N + 1); r = np.arange(1, N + 1) * h
    H0 = _one_body_matrix(wp, wz, r, h, ls, C)
    lu = splu(H0)
    vals, vec = eigsh(H0, k=1, sigma=0.0, which='LM', tol=1e-10, maxiter=1000)
    c = np.real(vec[:, 0]); c /= np.linalg.norm(c)
    w2 = 2.0 * math.pi * wmu
    Ks = list(range(0, 2 * lmax + 1, 2))
    pK = np.array([math.sqrt((2 * K + 1) / 2.0) * eval_legendre(K, mu) for K in Ks])
    YK = pK / math.sqrt(2.0 * math.pi)

    def density_potential(coeff):
        Cmat = coeff.reshape(N, nl)
        ang = Cmat @ Y                                 # (N, nmu)
        rho = (ang ** 2) / (h * (r[:, None] ** 2))
        # angular expansion coefficients of the density
        nK = (rho * w2[None, :]) @ YK.T                # (N, nK)
        VK = np.zeros((N, len(Ks)))
        rg = np.r_[0.0, r]
        for ki, K in enumerate(Ks):
            f_low = nK[:, ki] * r ** (K + 2)
            low = np.interp(r, rg, cumulative_trapezoid(np.r_[0.0, f_low], rg, initial=0.0))
            f_high = nK[:, ki] * r ** (1 - K)
            cum_high = cumulative_trapezoid(f_high, r, initial=0.0)
            rev = cum_high[-1] - cum_high
            VK[:, ki] = (4.0 * math.pi / (2.0 * K + 1.0)) * (
                r ** (-(K + 1)) * low + r ** K * rev)
        Vq = VK @ YK                                   # (N, nmu)
        VH = np.einsum('aq,iq,bq,q->iab', Y, Vq, Y, w2, optimize=True)
        return rho, Vq, VH

    for it in range(maxiter):
        rho, Vq, VH = density_potential(c)
        rows, cols, data = [], [], []
        H0 = _one_body_matrix(wp, wz, r, h, ls, C)
        co = H0.tocoo()
        rows.extend(co.row.tolist()); cols.extend(co.col.tolist()); data.extend(co.data.tolist())
        for i in range(N):
            for a in range(nl):
                for b in range(nl):
                    val = VH[i, a, b]
                    if abs(val) > 1e-15 or a == b:
                        rows.append(i * nl + a); cols.append(i * nl + b); data.append(val)
        F = coo_matrix((data, (rows, cols)), shape=(N * nl, N * nl)).tocsc()
        lu = splu(F)
        vals, vec = eigsh(F, k=1, sigma=0.0, which='LM', tol=1e-9, maxiter=1000)
        cn = np.real(vec[:, 0]); cn /= np.linalg.norm(cn)
        if np.dot(cn, c) < 0:
            cn = -cn
        diff = float(np.max(np.abs(cn - c)))
        if diff < tol:
            c = cn; break
        c = (1 - alpha) * c + alpha * cn; c /= np.linalg.norm(c)
    rho, Vq, VH = density_potential(c)
    H0 = _one_body_matrix(wp, wz, r, h, ls, C)
    h1 = float(c @ (H0 @ c))
    J = float(2.0 * math.pi * h * np.sum((r[:, None] ** 2) * rho * wmu[None, :] * Vq))
    norm = float(2.0 * math.pi * h * np.sum((r[:, None] ** 2) * rho * wmu[None, :]))
    E = 2.0 * h1 + J
    return dict(E_HF=E, h1=h1, J=J, orbital_energy=float(vals[0]),
                iterations=it + 1, diff=diff, norm=norm,
                r=r, h=h, c=c, ls=ls)
