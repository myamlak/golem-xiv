"""Real spherical harmonic-oscillator basis of general angular cutoff.

Generalises ho_integrals.HOBasis to arbitrary lmax: basis states
|n,l,m> with l <= lmax and 2n+l <= Nmax, real harmonics, Coulomb integrals
in chemists' notation at w = 1.  The multipole expansion runs to k = 2 lmax.
"""
import math
import numpy as np
from scipy.special import gamma, genlaguerre, roots_legendre, sph_harm_y


def real_harmonics(lmax, cos_t, phi):
    theta = np.arccos(np.clip(cos_t, -1.0, 1.0))
    out = {}
    for l in range(lmax + 1):
        yc = {m: sph_harm_y(l, m, theta, phi) for m in range(-l, l + 1)}
        out[(l, 0)] = np.real(yc[0])
        for m in range(1, l + 1):
            out[(l, m)] = np.real(math.sqrt(2.0) * ((-1) ** m) * yc[m])
            out[(l, -m)] = np.real(math.sqrt(2.0) * ((-1) ** m) * (-1j) * yc[m])
    return out


class HOBasisGen:
    def __init__(self, Nmax, lmax=4):
        self.Nmax = Nmax; self.lmax = lmax
        self.states = []
        for N in range(Nmax + 1):
            for l in range(min(lmax, N) + 1):
                if (N - l) % 2:
                    continue
                n = (N - l) // 2
                for m in range(-l, l + 1):
                    self.states.append((n, l, m))
        self.norb = len(self.states)
        self.E1 = np.array([2 * n + l + 1.5 for (n, l, m) in self.states])

    @staticmethod
    def radial(r, n, l):
        x = r * r
        norm = math.sqrt(2.0 * math.factorial(n) / gamma(n + l + 1.5))
        return norm * (r ** l) * np.exp(-0.5 * x) * genlaguerre(n, l + 0.5)(x)

    def eri(self, nr=160, mq=70, rmax=22.0, nt=28, nphi=48, verbose=False):
        norb = self.norb; states = self.states; lmax = self.lmax
        kmax = 2 * lmax
        # unique radial states and their unordered pairs
        rad_states = sorted(set((n, l) for (n, l, m) in states))
        rof = {s: i for i, s in enumerate(rad_states)}
        rstate_of_orb = np.array([rof[(n, l)] for (n, l, m) in states])
        nrad = len(rad_states)
        rpairs = [(a, b) for a in range(nrad) for b in range(a, nrad)]
        rpidx = {}
        for i, (a, b) in enumerate(rpairs):
            rpidx[(a, b)] = i; rpidx[(b, a)] = i
        npr = len(rpairs)
        t, wt = roots_legendre(nr)
        r = 0.5 * rmax * (t + 1.0); wr = 0.5 * rmax * wt
        ts, ws = roots_legendre(mq)
        lo = 0.5 * r[:, None] * (ts[None, :] + 1.0); wlo = 0.5 * r[:, None] * ws[None, :]
        hi = r[:, None] + 0.5 * (rmax - r[:, None]) * (ts[None, :] + 1.0)
        whi = 0.5 * (rmax - r[:, None]) * ws[None, :]
        Rg = [self.radial(r, *s) for s in rad_states]
        Rlo = [self.radial(lo, *s) for s in rad_states]
        Rhi = [self.radial(hi, *s) for s in rad_states]
        Fg = np.empty((npr, nr)); Flo = np.empty((npr, nr, mq)); Fhi = np.empty((npr, nr, mq))
        for i, (a, b) in enumerate(rpairs):
            Fg[i] = Rg[a] * Rg[b] * r * r
            Flo[i] = Rlo[a] * Rlo[b] * lo * lo
            Fhi[i] = Rhi[a] * Rhi[b] * hi * hi
        Rk = np.empty((kmax + 1, npr, npr))
        for k in range(kmax + 1):
            klo = (lo ** k) * (r[:, None] ** (-(k + 1))) * wlo
            khi = (r[:, None] ** k) * (hi ** (-(k + 1))) * whi
            T = np.empty((npr, nr))
            for i in range(nr):
                T[:, i] = (Flo[:, i, :] * klo[i, None, :]).sum(1) + (Fhi[:, i, :] * khi[i, None, :]).sum(1)
            Rk[k] = (Fg * wr[None, :]) @ T.T
        if verbose: print('radial done', self.norb, npr, flush=True)
        # only unordered orbital pairs
        opairs = [(p, q) for p in range(norb) for q in range(p, norb)]
        op_index = {}
        for i, (p, q) in enumerate(opairs):
            op_index[(p, q)] = i; op_index[(q, p)] = i
        nop = len(opairs)
        op_rp = np.array([rpidx[(rstate_of_orb[p], rstate_of_orb[q])] for (p, q) in opairs])
        # angular grid (sufficient for products up to degree 2*lmax + 2*lmax)
        ct, ctw = roots_legendre(nt)
        phi = np.linspace(0, 2 * np.pi, nphi, endpoint=False)
        dphi = 2 * np.pi / nphi
        CT, PH = np.meshgrid(ct, phi, indexing='ij')
        W = np.outer(ctw, np.full(nphi, dphi)).ravel()
        PHf = PH.ravel()
        Ytab = real_harmonics(kmax, CT.ravel(), PHf)
        # angular coefficients G[k, q_abs+mapping, op]
        qoff = kmax
        width = 2 * kmax + 1
        G = np.zeros((kmax + 1, width, nop))
        for ip, (p, q) in enumerate(opairs):
            (n1, l1, m1), (n2, l2, m2) = states[p], states[q]
            for k in range(abs(l1 - l2), min(kmax, l1 + l2) + 1, 2):
                for mm in range(-k, k + 1):
                    val = ((Ytab[(l1, m1)] * Ytab[(l2, m2)] * Ytab[(k, mm)]) * W).sum()
                    if abs(val) > 1e-14:
                        G[k, mm + qoff, ip] = val
        if verbose: print('angular done', flush=True)
        rpidx_pair = op_rp[:, None] * npr + op_rp[None, :]
        Rk_flat = Rk.reshape(kmax + 1, npr * npr)
        Ipair = np.zeros((nop, nop))
        for k in range(kmax + 1):
            ck = 4.0 * np.pi / (2.0 * k + 1.0)
            for qi in range(width):
                v = G[k, qi]
                if np.abs(v).max() == 0:
                    continue
                Ipair += ck * np.outer(v, v) * Rk_flat[k][rpidx_pair]
        eri = np.zeros((norb, norb, norb, norb))
        for i, (p, q) in enumerate(opairs):
            for j, (rr, ss) in enumerate(opairs):
                val = Ipair[i, j]
                if val == 0:
                    continue
                eri[p, q, rr, ss] = val; eri[q, p, rr, ss] = val
                eri[p, q, ss, rr] = val; eri[q, p, ss, rr] = val
        if verbose: print('assembled', flush=True)
        return eri
