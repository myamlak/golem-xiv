#!/usr/bin/env python3
"""Two limits of the two-channel formula, checked numerically.
1. weak interaction: equals second-order perturbation theory (opposite-spin and same-spin) for general two-electron integrals
2. strong interaction: two atoms with two orbitals and Hund exchange; exact correlation energy against -Tr K"""
import numpy as np
from laws import *

def second_order(m):
    no, nv = len(m.eo), len(m.ev); J = m.direct.reshape(no, nv, no, nv); D = m.gaps.reshape(no, nv); den = D[:, :, None, None]+D[None, None]
    return -(J*(2*J-J.transpose(0, 3, 2, 1))/den).sum()

def bonding(m):
    """the determinant with both bonding orbitals filled: stationary by symmetry, though not the lowest Hartree-Fock state for strong interaction"""
    m.occ = np.array([[1, 0], [0, 1], [1, 0], [0, 1]])/2**.5; m.virt = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]])/2**.5; P = m.density = m.occ@m.occ.T; F = m.h+2*np.einsum('pqrs,rs->pq', m.g, P)-np.einsum('prqs,rs->pq', m.g, P); m.e_hf = np.sum(P*(m.h+F))
    m.eo, m.ev = np.full(2, -1.), np.full(2, 1.); m.gaps = np.full(4, 2.); O, V = m.occ, m.virt; m.exchange = np.einsum('pqrs,pi,qb,rj,sa->iajb', m.g, O, V, O, V).reshape(4, 4); m.direct = np.einsum('pqrs,pi,qa,rj,sb->iajb', m.g, O, V, O, V).reshape(4, 4)

if __name__ == '__main__':
    rng = np.random.default_rng(3); worst = 0.; count = 0
    for _ in range(20):
        m = lattice(rng, 3, orbitals=2, level=1., J=(.05, .25), U=.02); n = len(m.h); a = rng.normal(size=(8, n, n)); a = a+a.transpose(0, 2, 1); m.g = m.g+2e-4*np.einsum('kpq,krs->pqrs', a, a)   # general positive integrals
        assert m.prepare()
        if m.gaps.min() < .1: continue
        x = .75*trace(m, m.exchange, lambda s: -s*s/2)+.25*trace(m, 2*m.direct-m.exchange, lambda s: -s*s/2); y = second_order(m); worst = max(worst, abs(x/y-1)); count += 1
    print(f'weak limit: {count} models, largest relative deviation from second order {worst:.1e}')
    for U in (20, 80, 320):
        m = lattice(np.random.default_rng(1), 2, orbitals=2, level=0., spread=0., J=(.1, .1), U=U); m.h = np.zeros((4, 4)); m.h[0, 2] = m.h[2, 0] = m.h[1, 3] = m.h[3, 1] = -1.; bonding(m)
        print(f'strong limit: U/t {U:4d}: exact correlation energy / (-Tr K) = {(exact_energy(m)-m.e_hf)/(-np.trace(m.exchange)):.4f};  two-channel / (-Tr K) = {two_channel(m)/(-np.trace(m.exchange)):.4f}')
