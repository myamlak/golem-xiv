"""Pair form: the same second-order couplings, arranged as hole pair (ij) -> particle pair (ab).
Singular values are never negative, so only F is needed; one pair with M empty orbitals is one mode of strength sqrt(M) J."""
import numpy as np
from laws import OMEGA, WEIGHT, bond_flow, f_plus

def _energy(m, O, V, triplet=True):
    no, nv = O.shape[1], V.shape[1]; g = np.einsum('pqrs,pi,qa,rj,sb->ijab', m.g, O, V, O, V, optimize=True); x = g.transpose(0, 1, 3, 2)
    mu = (m.eo.max()+m.ev.min())/2; total = 0.
    for sign, spin in ((1, 1), (-1, 3 if triplet else 0)):
        k = 0 if sign == 1 else 1; i, j = np.triu_indices(no, k); a, b = np.triu_indices(nv, k)
        if not spin or not len(i) or not len(a): continue
        w = (g+sign*x)[i, j][:, a, b]
        if sign == 1: w = w*np.where(i == j, .5**.5, 1)[:, None]*np.where(a == b, .5**.5, 1)
        A = np.maximum(m.ev[a]+m.ev[b]-2*mu, 2e-3); B = np.maximum(2*mu-m.eo[i]-m.eo[j], 2e-3)
        for u, q in zip(OMEGA, WEIGHT):
            s = np.linalg.svd(np.sqrt(2*B/(B*B+u*u))[:, None]*w*np.sqrt(2*A/(A*A+u*u)), compute_uv=False); total += spin*q*f_plus(s).sum()
    return float(total)

def pair_form(m): return _energy(m, m.occ, m.virt)
def flow_pair_form(m): L = bond_flow(m); return _energy(m, L@m.occ, L@m.virt)
