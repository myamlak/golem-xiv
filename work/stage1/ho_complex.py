"""Complex spherical 3D harmonic-oscillator basis |n,l,m> (l <= 2) and Coulomb ERIs.

Reduced units as ho_integrals.py: w = 1; one-body energies E_N = N + 3/2 with N = 2n + l;
for a general well frequency w scale h by w and ERIs by sqrt(w).
Orbitals phi_{nlm}(r) = R_{nl}(r) Y_l^m(Omega) (scipy normalisation of Y).
The multipole expansion
    1/r12 = sum_k (r_<^k/r_>^{k+1}) (4 pi/(2k+1)) sum_q Y_{kq}*(Omega1) Y_{kq}(Omega2)
gives (ab|cd) = sum_{k,q} 4 pi/(2k+1) G1[a,b;k,q] G2[c,d;k,q] R_k[ab,cd].
G1 = int Y_a* Y_b Y_kq* dOmega, G2 = int Y_c* Y_d Y_kq dOmega.  Radial
integrals use split Gauss-Legendre quadrature at r = r'.
"""
import math
import numpy as np
from scipy.special import gamma, genlaguerre, roots_legendre, sph_harm_y


class HOBasisC:
    def __init__(self, Nmax, lmax=2):
        self.Nmax = Nmax
        self.lmax = lmax
        self.states = []
        for N in range(Nmax + 1):
            for l in range(min(lmax, N) + 1):
                if (N - l) % 2:
                    continue
                n = (N - l) // 2
                for m in range(-l, l + 1):
                    self.states.append((n, l, m))
        self.norb = len(self.states)
        self.mvals = np.array([s[2] for s in self.states])
        self.lvals = np.array([s[1] for s in self.states])
        self.E1 = np.array([2 * n + l + 1.5 for (n, l, m) in self.states])

    @staticmethod
    def radial(r, n, l):
        x = r * r
        norm = math.sqrt(2.0 * math.factorial(n) / gamma(n + l + 1.5))
        return norm * (r ** l) * np.exp(-0.5 * x) * genlaguerre(n, l + 0.5)(x)

    def eri(self, nr=100, mq=40, rmax=22.0, nt=28, nphi=48):
        norb = self.norb
        states = self.states
        # radial integral table over ordered radial states (n,l)
        rad_states = sorted(set((n, l) for (n, l, m) in states))
        rof = {s: i for i, s in enumerate(rad_states)}
        rstate_of_orb = np.array([rof[(n, l)] for (n, l, m) in states])
        nrad = len(rad_states)
        # unordered radial pairs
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
        Rk = np.empty((5, npr, npr))
        for k in range(5):
            klo = (lo ** k) * (r[:, None] ** (-(k + 1))) * wlo
            khi = (r[:, None] ** k) * (hi ** (-(k + 1))) * whi
            T = np.empty((npr, nr))
            for i in range(nr):
                T[:, i] = (Flo[:, i, :] * klo[i, None, :]).sum(1) + (Fhi[:, i, :] * khi[i, None, :]).sum(1)
            Rk[k] = (Fg * wr[None, :]) @ T.T
        # ordered orbital pair list
        opairs = [(p, q) for p in range(norb) for q in range(norb)]
        nop = len(opairs)
        op_rp = np.array([rpidx[(rstate_of_orb[p], rstate_of_orb[q])] for (p, q) in opairs])
        # angular table
        ct, ctw = roots_legendre(nt)
        phi = np.linspace(0, 2 * np.pi, nphi, endpoint=False)
        dphi = 2 * np.pi / nphi
        CT, PH = np.meshgrid(ct, phi, indexing='ij')
        W = np.outer(ctw, np.full(nphi, dphi)).ravel()
        TH = np.arccos(np.clip(CT.ravel(), -1, 1)); PHf = PH.ravel()
        Ytab = {}
        for l in range(5):
            for m in range(-l, l + 1):
                Ytab[(l, m)] = sph_harm_y(l, m, TH, PHf)
        # G arrays indexed (k, q offset, orbital pair)
        G1 = np.zeros((5, 11, nop), complex)
        G2 = np.zeros((5, 11, nop), complex)
        for ip, (p, q) in enumerate(opairs):
            (n1, l1, m1), (n2, l2, m2) = states[p], states[q]
            for k in range(5):
                if not (abs(l1 - l2) <= k <= l1 + l2 and (l1 + l2 + k) % 2 == 0):
                    continue
                qq = m2 - m1
                if abs(qq) <= k:
                    G1[k, qq + 5, ip] = (np.conj(Ytab[(l1, m1)]) * Ytab[(l2, m2)]
                                         * np.conj(Ytab[(k, qq)]) * W).sum()
                qq2 = m1 - m2
                if abs(qq2) <= k:
                    G2[k, qq2 + 5, ip] = (np.conj(Ytab[(l1, m1)]) * Ytab[(l2, m2)]
                                          * Ytab[(k, qq2)] * W).sum()
        # assemble 4-index tensor
        rpidx_pair = op_rp[:, None] * npr + op_rp[None, :]  # (nop,nop) index into Rk.reshape(5,-1)
        Rk_flat = Rk.reshape(5, npr * npr)
        eri_flat = np.zeros((nop, nop), complex)
        for k in range(5):
            ck = 4.0 * np.pi / (2.0 * k + 1.0)
            for qi in range(11):
                v1 = G1[k, qi]; v2 = G2[k, qi]
                if np.abs(v1).max() == 0 and np.abs(v2).max() == 0:
                    continue
                eri_flat += ck * np.outer(v1, v2) * Rk_flat[k][rpidx_pair]
        eri = eri_flat.reshape(norb, norb, norb, norb)
        return eri

    def h1(self, w=1.0):
        return np.diag(w * self.E1)


if __name__ == '__main__':
    import time
    b = HOBasisC(5, 2)
    t = time.time(); eri = b.eri(nr=80, mq=30); print('time', time.time() - t)
    err1 = np.abs(eri - eri.transpose(2, 3, 0, 1)).max()
    err2 = np.abs(eri - np.conj(eri.transpose(1, 0, 3, 2))).max()
    print('HS1 (cd|ab)', err1, 'HS2 conj(ba|dc)', err2)
    i0 = b.states.index((0, 0, 0))
    print('1s J', eri[i0, i0, i0, i0], 'sqrt(2/pi)', np.sqrt(2 / np.pi))
