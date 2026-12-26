"""Exact-quadrature additivity check (orbit-ensemble prototype additivity.py).

One H2 (1.6 A, 6-31G, two active orbitals) on a 16-point angle grid per spin, all
electron numbers; two H2 infinitely apart with E(AB) = E(A) + E(B).  Fits under
several determinant ensembles and feature sets.  The rows "independent fragments"
and "orbit of the reference determinant, integral prior" must give 0/0.
"""
import itertools
import sys

import numpy as np
from pyscf import ao2mo, fci, scf

import c_local as CL

HA = CL.HA


def run(xc):
    NG = 16
    st = CL.setup('H 0 0 0; H 0 0 1.6', 2, xc)
    mol, C, k = st['mol'], st['C'], st['k']
    std = CL.SC*np.sqrt(st['M'][0, 0])
    h = k.get_hcore()
    th = np.arange(NG)*np.pi/NG
    wr = sum(np.exp(-(th + j*np.pi)**2/2/std**2) for j in range(-6, 7))
    wr /= wr.sum()
    spin = [(0, np.zeros((2, 2)), 1., 0.)] + \
           [(1, np.outer(v, v), 0., 0.) for v in np.c_[np.cos(th), np.sin(th)]] + \
           [(2, np.eye(2), 1., 0.)]
    pat = np.array([1.] + [wr[i] + wr[(i + NG//2) % NG] for i in range(NG)] + [1.])
    orb = np.array([0.] + list(wr) + [0.])
    S = [(a, b) for a in range(NG + 2) for b in range(NG + 2)]
    n = np.array([(spin[a][0], spin[b][0]) for a, b in S])
    E = []
    for a, b in S:
        P = np.array([C@spin[a][1]@C.T, C@spin[b][1]@C.T])
        v = k.get_veff(mol, P)
        E.append(np.einsum('ij,sji->', h, P) + v.ecoul + v.exc + mol.energy_nuc())
    E = np.array(E)
    iu = np.triu_indices(4)
    fr = np.array([0, 1, 0, 1])
    idx = np.array(list(itertools.product(range(4), repeat=4)))
    cross = (fr[idx[:, 0]] != fr[idx[:, 1]]) | (fr[idx[:, 2]] != fr[idx[:, 3]])

    def embed(a, b, off):
        D = [np.zeros((4, 4)), np.zeros((4, 4))]
        ix = np.ix_([off, off + 2], [off, off + 2])
        D[0][ix] = spin[a][1]
        D[1][ix] = spin[b][1]
        return D

    def solve(rows, b, w, mask=None):
        sw = np.sqrt(w)
        A = rows*sw[:, None]
        if mask is not None:
            A = A*mask
        G = A.T@A
        x, u = np.linalg.eigh(G)
        g = x > 1e-11*x[-1]
        s = (u[:, g]/x[g])@(u[:, g].T@(A.T@(b*sw)))
        return s*(mask if mask is not None else 1)

    def low(sol, na, ne):
        e = CL.diagonalise(sol, na, ne)
        return e[0], (e[1] - e[0])*HA, (e[2] - e[0])*HA

    wa = pat[[a for a, _ in S]]*pat[[b for _, b in S]]
    wo = orb[[a for a, _ in S]]*orb[[b for _, b in S]]
    h1 = C.T@h@C
    g1 = ao2mo.restore(1, ao2mo.kernel(mol, C), 2)
    p1 = np.r_[mol.energy_nuc(), h1[np.triu_indices(2)], g1.ravel()]
    h2 = np.zeros((4, 4))
    g2 = np.zeros((4,)*4)
    for o in (0, 1):
        ii = [o, o + 2]
        h2[np.ix_(ii, ii)] = h1
        g2[np.ix_(ii, ii, ii, ii)] = g1
    p2 = np.r_[2*mol.energy_nuc(), h2[iu], g2.ravel()]

    def run_row(name, wfull, wsingle, mask=False, eps=None, prior=False):
        A1 = np.array([CL.feats(spin[a][1], spin[b][1]) for a, b in S])
        e0 = E[(wsingle > 0)].min()
        W1 = wsingle*(np.exp(-(E - e0)/eps) if eps else 1)
        E1 = E - A1@p1*prior
        s1 = solve(A1, E1, W1) + p1*prior
        r1 = low(s1, 2, 2)
        Er = E1
        G = 0
        y = 0
        for i in np.where(wa > 0)[0]:
            w = np.array([wfull(i, j) for j in range(len(S))])
            J = np.where(w > 1e-14)[0]
            if len(J) == 0:
                continue
            Di = embed(*S[i], 0)
            R = []
            for j in J:
                Dj = embed(*S[j], 1)
                R.append(CL.feats(Di[0] + Dj[0], Di[1] + Dj[1]))
            R = np.array(R)
            e = E[i] + E[J]
            ww = w[J]*(np.exp(-(e - 2*e0)/eps) if eps else 1)
            G = G + (R*ww[:, None]).T@R
            y = y + R.T@(ww*(Er[i] + Er[J] - 2*e0*(not prior)))
        m = np.ones(len(y))
        if mask:
            m[1 + len(iu[0]):][cross] = 0
        G = G*np.outer(m, m)
        y = y*m
        x, u = np.linalg.eigh(G)
        g = x > 1e-11*x[-1]
        s = (u[:, g]/x[g])@(u[:, g].T@y)
        s = s + p2*prior
        s[0] += 2*e0*(not prior)
        r2 = low(s, 4, 4)
        print(f'{xc:8s} {name:58s} one: exc {r1[1]:.3f} {r1[2]:.3f} | '
              f'E(AB)-2E(A) {(r2[0]-2*r1[0])*HA:+.4f}  d exc {r2[1]-r1[1]:+.4f} eV',
              flush=True)

    N = lambda i, j: (n[i] + n[j] == 2).all()
    cn = np.array([1., 2., 1.])
    marg = wa*cn[n[:, 0]]*cn[n[:, 1]]
    m = fci.FCI(scf.RHF(mol).run())
    m.nroots = 4
    e = m.kernel()[0]
    print('full CI excitations (eV)', ((e[1:] - e[0])*HA).round(3), flush=True)
    F = lambda i, j: wa[i]*wa[j]*N(i, j)
    run_row('present: fixed total N, all features', F, marg)
    run_row('fixed total N, no products phi_A phi_B in g', F, marg, mask=True)
    run_row('independent fragments (total N varies), all features',
            lambda i, j: wa[i]*wa[j], wa)
    run_row('neutral fragments (n_A=2, spin still correlated)',
            lambda i, j: F(i, j)*(n[i].sum() == 2), marg*(n.sum(1) == 2))
    for eps in (.3, .1):
        run_row(f'present + weight eps={eps}', F, marg, eps=eps)
        run_row(f'no phi_A phi_B + weight eps={eps}', F, marg, mask=True, eps=eps)
    run_row('orbit of the reference determinant, integral prior',
            lambda i, j: wo[i]*wo[j], wo, prior=True)
    ha = np.array([0.] + [1./NG]*NG + [0.])
    wh = ha[[a for a, _ in S]]*ha[[b for _, b in S]]
    run_row('same, uniform angles', lambda i, j: wh[i]*wh[j], wh, prior=True)
    run_row('same, uniform angles + weight eps=0.3',
            lambda i, j: wh[i]*wh[j], wh, prior=True, eps=.3)


if __name__ == '__main__':
    xc = sys.argv[1] if len(sys.argv) > 1 else 'lc_blyp'
    run(xc)
