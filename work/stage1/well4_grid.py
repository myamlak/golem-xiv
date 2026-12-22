"""Quadrature of the four-electron closed-shell RHF determinant in the well.

Uses the real oscillator basis (ho_integrals.HOBasis, reduced unit w = 1) and a
tensor-product spherical Gauss grid: radial Gauss-Legendre on [0, rmax],
cos(theta) Gauss-Legendre, uniform phi.  Computes the task-3 averaged hole
variance field sBar_ab(x) in reduced coordinates and the whole-density variance
V = (1/(3 N)) int n(x) |x|^2 dx.  Physical variances at well width w are
sBar_phys = sBar / w and V_phys = V / w.
"""
import numpy as np
from scipy.special import roots_legendre
from ho_integrals import HOBasis, real_harmonics


def make_grid(nr=100, ntheta=16, nphi=32, rmax=25.0):
    t, wt = roots_legendre(nr)
    r = 0.5 * rmax * (t + 1.0)
    wr = 0.5 * rmax * wt
    ct, ctw = roots_legendre(ntheta)
    phi = np.linspace(0.0, 2.0 * np.pi, nphi, endpoint=False)
    dphi = 2.0 * np.pi / nphi
    # grid shape (nr, ntheta, nphi)
    R = np.broadcast_to(r[:, None, None], (nr, ntheta, nphi)).copy()
    CT = np.broadcast_to(ct[None, :, None], (nr, ntheta, nphi)).copy()
    PH = np.broadcast_to(phi[None, None, :], (nr, ntheta, nphi)).copy()
    ST = np.sqrt(np.maximum(0.0, 1.0 - CT ** 2))
    X = R * ST * np.cos(PH)
    Y = R * ST * np.sin(PH)
    Z = R * CT
    W = np.broadcast_to(wr[:, None, None] * ctw[None, :, None] * dphi, (nr, ntheta, nphi)).copy() * R ** 2
    rflat = R.ravel(); ctflat = CT.ravel(); phflat = PH.ravel()
    coords = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    return dict(coords=coords, weights=W.ravel(), r=rflat, ct=ctflat, phi=phflat)


def basis_on_grid(basis, grid):
    """Real oscillator orbitals on the grid, shape (ngrid, norb)."""
    r = grid['r']
    Yall = real_harmonics(basis.lmax, grid['ct'], grid['phi'])
    ng = len(r)
    vals = np.empty((ng, basis.norb))
    # radial cache by (n,l)
    rad = {}
    for p, (n, l, m) in enumerate(basis.states):
        key = (n, l)
        if key not in rad:
            rad[key] = basis.radial(r, n, l)
        vals[:, p] = rad[key] * Yall[(l, m)]
    return vals


def moments_from_grid(basis, grid, Phi=None):
    if Phi is None:
        Phi = basis_on_grid(basis, grid)
    r = grid['coords']; w = grid['weights']
    norb = basis.norb
    # dipole (3,norb,norb) and second (3,3,norb,norb)
    dipole = np.empty((3, norb, norb))
    second = np.empty((3, 3, norb, norb))
    for a in range(3):
        dipole[a] = (Phi * (w * r[:, a])[:, None]).T @ Phi
        for b in range(a, 3):
            second[a, b] = (Phi * (w * r[:, a] * r[:, b])[:, None]).T @ Phi
            second[b, a] = second[a, b]
    return Phi, dipole, second


def hole_field_closed(Cocc, grid, dipole, second, weights):
    """Averaged hole variance sBar_ab at grid points for closed-shell orbitals Cocc (norb x nocc)."""
    Phi = grid['phi_occ'] if 'phi_occ' in grid else None
    raise NotImplementedError
