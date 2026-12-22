"""Stage 1, task 1: two electrons in a 3D harmonic well.

Conventions
-----------
Well:  H = sum_i [-1/2 lap_i + 1/2 w^2 r_i^2] + W(r12).
The two-body problem separates exactly into the centre-of-mass oscillator
(E_CM = 3/2 w) and the relative s-wave radial problem
    H_rel = -d^2/dr^2 + w^2 r^2 / 4 + W(r),   r > 0.
Interaction W:
    mu = 0 (full):            W(r) = 1/r
    mu > 0 (long range):      W(r) = erf(mu r)/r
(the short-range part is the complement 1/r - erf(mu r)/r).

Restricted Hartree-Fock: one spatial orbital phi(r) = u(r)/(r sqrt(4 pi)),
normalised int_0^inf u^2 dr = 1.  Its one-direction variance is
    s = <x^2> = (1/3) int r^2 u^2 dr.
The HF equation is [ -1/2 d^2/dr^2 + 1/2 w^2 r^2 + Vhalf(r) ] u = eps u with
    Vhalf(r) = int_0^inf u(r')^2 K(r, r') dr',
K the angular average of W:
    mu = 0:  K = 1/max(r, r')
    mu > 0:  K = [F(r+r') - F(|r-r'|)] / (2 r r'),  F(x) = x erf(mu x) + exp(-mu^2 x^2)/(mu sqrt(pi)).
The HF energy is E_HF = 2 <T + V_well> + J_11, J_11 = int int u^2 u'^2 K dr dr'.

The HF orbital is expanded in the radial s states of the harmonic oscillator of
the same frequency w (n = 0..nmax-1, eigenvalues (2n+3/2)w); the discretisation
error is controlled by nmax (converged to 1e-12 by nmax=14 over the whole range
used).  The kink of K at r = r' is treated exactly by splitting the radial
integrals at r' = r and using Gauss-Legendre quadrature on each side.

e_pair(s, mu) is the correlation energy with the long-range part removed at
fixed density: E_c(full; s) - E_c(long range; mu, s), where the pair density is
described by its HF variance s.  For each full-problem width w the target s is
the HF variance of the full problem; the long-range correlation energy at that
same density is evaluated by finding the long-range well width w'(s, mu) whose
HF orbital has the same variance s.  At mu = 0 the subtraction is zero and
e_pair(s, 0) = e_pair_full(s) (the long-range interaction vanishes).
"""
import math
import numpy as np
from scipy.linalg import eigh, eigh_tridiagonal
from scipy.special import erf, genlaguerre, gamma, roots_legendre
from scipy.interpolate import CubicSpline

# ---------------------------------------------------------------- exact
def exact_pair(w, mu=0.0, n=24000, fac=1.4):
    """Exact ground-state energy of two electrons in the well (CM + relative radial)."""
    L = 9.0 / np.sqrt(w) * fac
    r = np.linspace(0.0, L, n + 2)[1:-1]
    h = r[1] - r[0]
    v = (1.0 / r if mu == 0.0 else erf(mu * r) / r) + w * w * r * r / 4.0
    e = eigh_tridiagonal(2.0 / h ** 2 + v, -np.ones(n - 1) / h ** 2,
                         select='i', select_range=(0, 0))[0][0]
    return float(e + 1.5 * w)

# ---------------------------------------------------------------- HF (harmonic-oscillator basis, split quadrature)
def _angular_kernel(r1, r2, mu):
    if mu <= 0.0:
        return 1.0 / np.maximum(r1, r2)
    pref = 1.0 / (mu * np.sqrt(np.pi))
    F = lambda x: x * erf(mu * x) + np.exp(-(mu * x) ** 2) * pref
    return (F(r1 + r2) - F(np.abs(r1 - r2))) / (2.0 * r1 * r2)

def _ho_orbitals(nmax, w, r):
    """Radial u_n(r) = r R_{n0}(r) of the 3D oscillator of frequency w, n = 0..nmax-1."""
    rr = np.asarray(r, float)
    x = w * rr * rr
    out = np.empty((nmax,) + rr.shape)
    for n in range(nmax):
        norm = math.sqrt(2.0 * w ** 1.5 * math.factorial(n) / gamma(n + 1.5))
        out[n] = norm * rr * np.exp(-0.5 * x) * genlaguerre(n, 0.5)(x)
    return out

def hf_pair(w, mu=0.0, nmax=20, nr=80, m=40):
    """Restricted HF of two electrons in the well.

    Returns dict(E=E_HF, s=variance, eps=orbital energy, it=iterations).
    """
    rmax = 22.0 / np.sqrt(w)
    t, wt = roots_legendre(nr)
    r = 0.5 * rmax * (t + 1.0)
    wr = 0.5 * rmax * wt
    ts, ws = roots_legendre(m)
    lo = 0.5 * r[:, None] * (ts[None, :] + 1.0)
    wlo = 0.5 * r[:, None] * ws[None, :]
    hi = r[:, None] + 0.5 * (rmax - r[:, None]) * (ts[None, :] + 1.0)
    whi = 0.5 * (rmax - r[:, None]) * ws[None, :]
    Uo = _ho_orbitals(nmax, w, r)
    Ulo = _ho_orbitals(nmax, w, lo)
    Uhi = _ho_orbitals(nmax, w, hi)
    Klo = _angular_kernel(r[:, None], lo, mu) * wlo
    Khi = _angular_kernel(r[:, None], hi, mu) * whi
    # orthonormalise the basis in the radial quadrature metric
    S = (Uo * wr) @ Uo.T
    Minv = np.linalg.inv(np.linalg.cholesky(S))
    Uo2 = Minv @ Uo
    Ulo2 = np.einsum('ab,bij->aij', Minv, Ulo)
    Uhi2 = np.einsum('ab,bij->aij', Minv, Uhi)
    hdiag = (2.0 * np.arange(nmax) + 1.5) * w
    c = np.zeros(nmax)
    c[0] = 1.0
    eps = np.zeros(nmax)
    for it in range(300):
        ulo = np.tensordot(c, Ulo2, axes=(0, 0))
        uhi = np.tensordot(c, Uhi2, axes=(0, 0))
        vh = (np.einsum('ij,ij->i', Klo, ulo * ulo)
              + np.einsum('ij,ij->i', Khi, uhi * uhi))
        F = np.diag(hdiag) + (Uo2 * wr) @ (Uo2 * vh).T
        F = 0.5 * (F + F.T)
        eps, vec = eigh(F)
        cn = vec[:, 0]
        if cn[0] < 0:
            cn = -cn
        if np.max(np.abs(cn - c)) < 1e-13:
            c = cn
            break
        c = 0.5 * cn + 0.5 * c
        c /= np.linalg.norm(c)
    u = c @ Uo2
    ulo = np.tensordot(c, Ulo2, axes=(0, 0))
    uhi = np.tensordot(c, Uhi2, axes=(0, 0))
    vh = (np.einsum('ij,ij->i', Klo, ulo * ulo)
          + np.einsum('ij,ij->i', Khi, uhi * uhi))
    J = float((wr * u * u * vh).sum())
    h_exp = float(np.sum(c * c * hdiag))
    return dict(E=2.0 * h_exp + J, s=float((wr * r * r * u * u).sum() / 3.0),
                eps=float(eps[0]), it=it)

# ---------------------------------------------------------------- fixed-density subtraction
def variance_table(mu, w_min, w_max, npts=48, nmax=20):
    w = np.geomspace(w_min, w_max, npts)
    s = np.array([hf_pair(float(x), mu, nmax)['s'] for x in w])
    return w, s

def solve_width(target_s, mu, w_tab, s_tab, nmax=20):
    """Width w whose HF variance equals target_s for interaction mu."""
    spl = CubicSpline(np.log(s_tab[::-1]), np.log(w_tab[::-1]))
    w = float(np.exp(spl(np.log(target_s))))
    for _ in range(30):
        h = hf_pair(w, mu, nmax)
        f = h['s'] - target_s
        if abs(f) <= 1e-11 * target_s:
            return w, h
        # local log-log slope from the table spline
        slope = float(spl.derivative()(np.log(target_s)))  # d ln w / d ln s
        # d ln s / d ln w = 1/slope ; Newton in ln w
        dw = -slope * (f / target_s)
        if abs(dw) > 0.2:
            dw = np.sign(dw) * 0.2
        w *= np.exp(dw)
    return w, hf_pair(w, mu, nmax)
