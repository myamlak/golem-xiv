"""Spherical 3D harmonic-oscillator basis and two-electron Coulomb integrals.

Orbitals |n,l,m> with radial quantum number n, angular momentum l <= 2, and
principal shell N = 2n + l.  Reduced units (w = 1): the well is
    H0 = sum_i [-1/2 lap_i + 1/2 r_i^2],   levels E_N = N + 3/2.
For a general well frequency w the orbitals scale as phi_w(r) = w^{3/4} phi_1(sqrt(w) r),
the one-body Hamiltonian is w H0, and two-electron integrals scale as sqrt(w).

Multiplication table: the radial part uses
    R_{nl}(r) = sqrt(2 n! / Gamma(n+l+3/2)) r^l e^{-r^2/2} L_n^{l+1/2}(r^2)
(already normalised at w = 1), and the angular part real spherical harmonics
l = 0, 1, 2 for the basis and l = 0..4 for the multipole expansion of 1/r12:
    1/r12 = sum_{k=0}^4 sum_{m=-k}^k (4 pi/(2k+1)) r_<^k/r_>^{k+1} Y_km(O1) Y_km(O2).
Two-electron integrals use split Gauss-Legendre radial quadrature at r = r'
(the kink of r_<^k/r_>^{k+1}); angular Gaunt coefficients are evaluated on a
Gauss-Legendre x uniform-azimuth spherical grid exact for the polynomial degree.
"""
import math
import numpy as np
from scipy.special import gamma, genlaguerre, roots_legendre


def real_harmonics(lmax, cos_t, phi):
    """Real orthonormal spherical harmonics Y_{lm} for l = 0..lmax on (cos_t, phi).

    Returns dict (l, m) -> array of shape cos_t.shape; m runs -l..l, with m = 0, positive and negative labels (standard real combinations).
    """
    # complex Y_l^m via scipy for arbitrary l could be imported; build from
    # scipy.special.sph_harm_y for generality
    from scipy.special import sph_harm_y
    theta = np.arccos(np.clip(cos_t, -1.0, 1.0))
    out = {}
    for l in range(lmax + 1):
        for m in range(-l, l + 1):
            pass
        # complex values
        yc = {m: sph_harm_y(l, m, theta, phi) for m in range(-l, l + 1)}
        out[(l, 0)] = np.real(yc[0])
        for m in range(1, l + 1):
            # standard real combinations, orthonormal
            out[(l, m)] = np.real(math.sqrt(2.0) * ((-1) ** m) * yc[m])
            out[(l, -m)] = np.real(math.sqrt(2.0) * ((-1) ** m) * (-1j) * yc[m]) * 1.0
    return out


class HOBasis:
    """Basis of |n,l,m> with l <= lmax and 2n+l <= Nmax."""
    def __init__(self, Nmax, lmax=2):
        self.Nmax = Nmax
        self.lmax = lmax
        self.states = []   # (n, l, m)
        for N in range(Nmax + 1):
            for l in range(min(lmax, N) + 1):
                if (N - l) % 2:
                    continue
                n = (N - l) // 2
                for m in range(-l, l + 1):
                    self.states.append((n, l, m))
        self.norb = len(self.states)

    def radial(self, r, n, l):
        x = r * r
        norm = math.sqrt(2.0 * math.factorial(n) / gamma(n + l + 1.5))
        return norm * (r ** l) * np.exp(-0.5 * x) * genlaguerre(n, l + 0.5)(x)

    def eri(self, nr=100, mq=40, rmax=22.0):
        """Two-electron integrals (pq|rs) at w = 1, chemists' notation."""
        # radial Gauss-Legendre grid and split nodes
        t, wt = roots_legendre(nr)
        r = 0.5 * rmax * (t + 1.0)
        wr = 0.5 * rmax * wt
        ts, ws = roots_legendre(mq)
        lo = 0.5 * r[:, None] * (ts[None, :] + 1.0)
        wlo = 0.5 * r[:, None] * ws[None, :]
        hi = r[:, None] + 0.5 * (rmax - r[:, None]) * (ts[None, :] + 1.0)
        whi = 0.5 * (rmax - r[:, None]) * ws[None, :]
        # radial orbitals on grids
        norb = self.norb
        Rgrid = np.array([self.radial(r, n, l) for (n, l, m) in self.states])
        Rlo = np.array([self.radial(lo, n, l) for (n, l, m) in self.states])
        Rhi = np.array([self.radial(hi, n, l) for (n, l, m) in self.states])
        # pairs (p<=q) of basis functions; f_pq(r) = R_p R_q r^2
        pairs = [(p, q) for p in range(norb) for q in range(p, norb)]
        npair = len(pairs)
        # radial pair functions on the outer grid and split grids
        # shape (npair, nr), (npair, nr, mq)
        Fg = np.empty((npair, nr))
        Flo = np.empty((npair, nr, mq))
        Fhi = np.empty((npair, nr, mq))
        for i, (p, q) in enumerate(pairs):
            Fg[i] = Rgrid[p] * Rgrid[q] * r * r
            Flo[i] = Rlo[p] * Rlo[q] * lo * lo
            Fhi[i] = Rhi[p] * Rhi[q] * hi * hi
        # radial integrals Rk[(pq),(rs)] for k = 0..4
        Rk = np.empty((5, npair, npair))
        for k in range(5):
            # (T_k f)(r_i) = int_0^{r_i} r'^k/r_i^{k+1} f dr' + int_{r_i}^inf r_i^k/r'^{k+1} f dr'
            # inner integral for each F[rs] at each r_i
            # low side kernel: lo^k / r_i^{k+1}; high side: r_i^k / hi^{k+1}
            klo = (lo ** k) * (r[:, None] ** (-(k + 1))) * wlo     # (nr,mq)
            khi = (r[:, None] ** k) * (hi ** (-(k + 1))) * whi
            T = np.empty((npair, nr))
            for i in range(nr):
                T[:, i] = (Flo[:, i, :] * klo[i, None, :]).sum(1) + (Fhi[:, i, :] * khi[i, None, :]).sum(1)
            Rk[k] = (Fg * wr[None, :]) @ T.T
        # angular Gaunt coefficients
        nt, nphi = 10, 24
        ct_nodes, ct_w = roots_legendre(nt)
        phi = np.linspace(0.0, 2.0 * np.pi, nphi, endpoint=False)
        dphi = 2.0 * np.pi / nphi
        CT, PH = np.meshgrid(ct_nodes, phi, indexing='ij')
        W = np.outer(ct_w, np.full(nphi, dphi))  # dOmega = dcos(theta) dphi
        Y = real_harmonics(4, CT.ravel(), PH.ravel())
        Wf = W.ravel()
        # check orthonormality of basis harmonics
        def g(l1, m1, l2, m2, l3, m3):
            return float(((Y[(l1, m1)] * Y[(l2, m2)] * Y[(l3, m3)]) * Wf).sum())
        # angular coefficients A[km][i_pair] = int Y_a Y_b Y_{km}
        A = {}
        for k in range(5):
            for mm in range(-k, k + 1):
                vals = np.empty(npair)
                for i, (p, q) in enumerate(pairs):
                    lp, mp = self.states[p][1], self.states[p][2]
                    lq, mq_ = self.states[q][1], self.states[q][2]
                    if abs(lp - lq) <= k <= lp + lq and (lp + lq + k) % 2 == 0:
                        vals[i] = g(lp, mp, lq, mq_, k, mm)
                    else:
                        vals[i] = 0.0
                A[(k, mm)] = vals
        # integrals in pair space
        Ipair = np.zeros((npair, npair))
        for k in range(5):
            ck = 4.0 * np.pi / (2.0 * k + 1.0)
            for mm in range(-k, k + 1):
                v = A[(k, mm)]
                if np.abs(v).max() == 0.0:
                    continue
                Ipair += ck * np.outer(v, v) * Rk[k]
        # expand to 4-index tensor in chemists' notation eri[p,q,r,s] = (pq|rs)
        eri = np.zeros((norb, norb, norb, norb))
        idx = {}
        for i, (p, q) in enumerate(pairs):
            idx[(p, q)] = i
            idx[(q, p)] = i
        for (p, q) in pairs:
            i = idx[(p, q)]
            for (rr, ss) in pairs:
                j = idx[(rr, ss)]
                val = Ipair[i, j]
                eri[p, q, rr, ss] = val
                eri[q, p, rr, ss] = val
                eri[p, q, ss, rr] = val
                eri[q, p, ss, rr] = val
        return eri, pairs, Ipair
