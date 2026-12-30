"""Stage 1 task 4: candidate N(r) functions and the short-range correlation energy.

All candidates share the closed-shell formula of PHASE2-programs.md section 2.6,
    E_c,short = int n(r)/2 * N(r) * e_pair(sBar(r), mu) dr,
with sBar(r) the averaged exchange-hole variance (task 3) and s = tr sBar / 3.
For a spin-polarised one-electron system the opposite-spin pair factor
(1 - zeta^2) = 4 n_up n_down / n^2 multiplies the integrand; it is 1 for a
closed shell and 0 for one electron (the L8 condition).  The programme's section
2.6 writes the closed-shell formula only; the factor is the spin extension used
to make the functional one-electron-free (cf. the 1 - tau_W/tau factor for
short-range PBE correlation).
"""
import numpy as np


N_UEG_GUESS = 3.0882352941178057   # integral int G^2 of the UEG exchange hole (r3_pairs definition of N)


def N_one(n, s, V, **kw):
    return np.ones_like(n)


def N_local_density(n, s, V, n_ueg=N_UEG_GUESS):
    """Candidate 2: local density of partners.

    y = n(r) / n_peak(s(r)), n_peak(s) = 2 (2 pi s)^(-3/2): peak density of a
    single Gaussian pair with variance s.  For one Gaussian pair y = exp(-r^2/(2s))
    in (0, 1] and N = 1; for many pairs y > 1.  We take the simplest monotone
    continuation N = 1 for y <= 1, N = min(y, N_UEG) for y > 1.  N_UEG is the
    uniform-gas value of the number of partners (r3_pairs integral).
    """
    s_safe = np.maximum(s, 1e-12)
    n_peak = 2.0 * (2.0 * np.pi * s_safe) ** (-1.5)
    y = n / n_peak
    return np.where(y <= 1.0, 1.0, np.minimum(y, n_ueg))


def N_corr_hole(n, s, V, **kw):
    """Candidate 3: correlation hole (provisional implementation)."""
    return N_ones_placeholder(n)


def N_ones_placeholder(n):
    return np.ones_like(n)


class TwoPairTable:
    """Candidate 1: N from the four-electron well (filled from task 2)."""
    def __init__(self, path='nmap_two_pairs.json'):
        import json
        self.ready = False
        try:
            d = json.load(open(path))
            self.x = np.array(d['x'])
            self.N = np.array(d['N'])
            o = np.argsort(self.x)
            self.x, self.N = self.x[o], self.N[o]
            self.ready = True
        except Exception:
            pass

    def __call__(self, n, s, V, **kw):
        if not self.ready:
            raise RuntimeError('two-pair N map not built yet')
        x = s / np.maximum(V, 1e-30)
        # linear interpolation, clamp to anchors: N(1)=1 at x=1 for one pair
        xs = np.concatenate([[self.x[0]], self.x, [1.0], [self.x[-1] + 1e6]])
        # build safe interpolation over provided points plus (1,1)
        xx = np.concatenate([self.x, [1.0]])
        yy = np.concatenate([self.N, [1.0]])
        o = np.argsort(xx)
        return np.interp(x, xx[o], yy[o])


def energy_density(n, s, mu, Nval, pt, spin_factor=None):
    """(n/2) * N * e_pair(s, mu) * spin_factor, per grid volume."""
    ep = pt(s, mu)
    val = 0.5 * n * Nval * ep
    if spin_factor is not None:
        val = val * spin_factor
    return val
