"""Cumulant (fragment) form of C: fit fragments separately and couple by Coulomb.

The active-orbital current matrix M decides the partition: orbitals p and q are
connected when the diagonal current strength c_pq = M_{(pq),(pq)} exceeds a small
fraction of the largest pair current (smooth affinity c^2/(c^2 + (tol*max)^2) > 1/2);
fragments are the connected components.  For separated fragments c_pq vanishes
between them, for a connected molecule every pair has a finite current.

Each fragment's operator is fitted to the fragment's own DFA determinant energies
(whole-molecule evaluation with the density restricted to the fragment's active
orbitals, with the other fragments' nuclear attraction and nuclear repulsion
removed).  The fragments are then coupled only by the classical Coulomb
interaction between their charge densities: cross one-body nuclear attraction of
the other fragments' nuclei, cross two-body integrals (pq|rs) between fragment
orbitals, and the inter-fragment nuclear repulsion.  Additive by construction.
"""
import itertools
import numpy as np
from pyscf import ao2mo

import c_local as CL


def fragment_partition(M, pr, k, tol=1e-4):
    """Connected components of the active orbitals from the current covariance M."""
    c = np.zeros((k, k))
    for i, (p, q) in enumerate(pr):
        c[p, q] = c[q, p] = max(float(M[i, i]), 0.0)
    cmax = float(c.max())
    if cmax <= 0:
        return [list(range(k))], c
    thr2 = (tol*cmax)**2
    affinity = c**2/(c**2 + thr2 + 1e-300)
    adj = affinity > 0.5
    seen = [False]*k
    frags = []
    for s in range(k):
        if seen[s]:
            continue
        stack = [s]
        seen[s] = True
        comp = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in range(k):
                if adj[u, v] and not seen[v]:
                    seen[v] = True
                    stack.append(v)
        frags.append(sorted(comp))
    return frags, c


def nuc_repulsion(mol, atoms):
    coords = mol.atom_coords()
    Z = mol.atom_charges()
    e = 0.0
    for i in range(len(atoms)):
        for j in range(i+1, len(atoms)):
            a, b = atoms[i], atoms[j]
            e += Z[a]*Z[b]/np.linalg.norm(coords[a]-coords[b])
    return float(e)


def nuclear_attraction(mol, C_sub, atoms):
    """Matrix of -sum_{i in atoms} Z_i/|r-R_i| in the orbitals C_sub (AO coeffs)."""
    coords = mol.atom_coords()
    Z = mol.atom_charges()
    V = np.zeros((mol.nao, mol.nao))
    for i in atoms:
        with mol.with_rinv_origin(coords[i]):
            V += -Z[i]*mol.intor('int1e_rinv')
    return C_sub.T@V@C_sub


def atom_assignment(pop, frags):
    """Assign each atom to the fragment whose active orbitals carry most of its population."""
    natm = pop.shape[0]
    assign = []
    for a in range(natm):
        scores = [pop[a, ix].sum() for ix in frags]
        assign.append(int(np.argmax(scores)))
    return assign


def active_eri(mol, C):
    eri = ao2mo.restore(1, mol.intor('int2e', aosym='s8'), mol.nao)
    return np.einsum('pqrs,pi,qj,rk,sl->ijkl', eri, C, C, C, C, optimize=True)


def assemble(sols, frags, k, h_nuc_other, g_exact, e_nuc_cross, kFs):
    """Build the total spin-free operator coefficients from fragment fits."""
    iu = np.triu_indices(k)
    npq = len(iu[0])
    h = np.zeros((k, k))
    g = np.zeros((k,)*4)
    c = e_nuc_cross
    for f, (sol, ix, kF) in enumerate(zip(sols, frags, kFs)):
        hF, gF = CL.unpack(sol, kF)
        c += sol[0]
        h[np.ix_(ix, ix)] += hF + h_nuc_other[f]
        g[np.ix_(ix, ix, ix, ix)] += gF
    for f in range(len(frags)):
        for g2 in range(len(frags)):
            if f == g2:
                continue
            ixF, ixG = frags[f], frags[g2]
            for p in ixF:
                for q in ixF:
                    for r in ixG:
                        for s in ixG:
                            g[p, q, r, s] = g_exact[p, q, r, s]
    sol_tot = np.zeros(1 + npq + k**4)
    sol_tot[0] = c
    sol_tot[1:1+npq] = h[iu]
    sol_tot[1+npq:] = g.ravel()
    return sol_tot, h, g, c


def fit_pair_fragments(d2, frags, pop, tol=1e-4):
    """Fit each fragment operator on the projected pair determinants.

    Returns list of (sol_F, residual rms eV) and assembly ingredients.
    """
    mol = d2['mol']
    C = d2['C']
    kobj = d2['k']
    k = d2['na']
    atom_frag = atom_assignment(pop, frags)
    atoms_F = [[a for a in range(mol.natm) if atom_frag[a] == f] for f in range(len(frags))]
    e_nuc_mol = float(mol.energy_nuc())
    e_nuc_F = [nuc_repulsion(mol, at) for at in atoms_F]
    e_nuc_cross = e_nuc_mol - sum(e_nuc_F)
    # nuclear attraction of the other fragments' nuclei in each fragment's active orbitals
    h_nuc_other = {}
    for f, ix in enumerate(frags):
        others = [a for a in range(mol.natm) if atom_frag[a] != f]
        h_nuc_other[f] = nuclear_attraction(mol, C[:, ix], others)
    g_exact = active_eri(mol, C)
    h = kobj.get_hcore()
    kFs = [len(ix) for ix in frags]
    n = len(d2['Ds'])
    bF = [np.zeros(n) for _ in frags]
    for i, D in enumerate(d2['Ds']):
        for f, ix in enumerate(frags):
            Da = np.zeros((k, k))
            Db = np.zeros((k, k))
            Da[np.ix_(ix, ix)] = D[0][np.ix_(ix, ix)]
            Db[np.ix_(ix, ix)] = D[1][np.ix_(ix, ix)]
            P = np.array([C@Da@C.T, C@Db@C.T])
            v = kobj.get_veff(mol, P)
            e_whole = np.einsum('ij,sji->', h, P) + v.ecoul + v.exc + e_nuc_mol
            hno = float(np.sum(h_nuc_other[f]*(D[0][np.ix_(ix, ix)] + D[1][np.ix_(ix, ix)])))
            bF[f][i] = e_whole - (e_nuc_mol - e_nuc_F[f]) - hno
    sols = []
    rmss = []
    Afs = []
    for f, ix in enumerate(frags):
        A = np.array([CL.feats(D[0][np.ix_(ix, ix)], D[1][np.ix_(ix, ix)]) for D in d2['Ds']])
        sol = np.linalg.lstsq(A, bF[f], rcond=1e-4)[0]
        sols.append(sol)
        rmss.append(float(np.std((A@sol - bF[f])*CL.HA)))
        Afs.append(A)
    return dict(sols=sols, rmss=rmss, frags=frags, h_nuc_other=h_nuc_other,
                g_exact=g_exact, e_nuc_cross=e_nuc_cross, kFs=kFs,
                atoms_F=atoms_F, atom_frag=atom_frag, bF=bF, Afs=Afs)


def run_fragment_test(xc, seed, ns, mode='local'):
    """Fragment test with hypothesis 3; returns the probe quantities and diagnostics."""
    occ1, occ2 = CL.pattern_lists()
    ONE = 'H 0 0 0; H 0 0 1.6'
    TWO = ONE + '; H 50 0 0; H 50 0 1.6'
    d1 = CL.sample(ONE, 2, 2, mode, occ1, seed, xc, ns)
    sol1, res1 = CL.fit_solve(d1)
    e1 = CL.diagonalise(sol1, 2, 2)
    d2 = CL.sample(TWO, 4, 4, mode, occ2, seed, xc, ns)
    frags, c = fragment_partition(d2['M'], d2['pr'], 4)
    fit = fit_pair_fragments(d2, frags, d2['pop'])
    sol_tot, h_tot, g_tot, c_tot = assemble(fit['sols'], frags, 4, fit['h_nuc_other'],
                                            fit['g_exact'], fit['e_nuc_cross'], fit['kFs'])
    e2 = CL.diagonalise(sol_tot, 4, 4)
    # same-seed variant: embed the isolated H2 fit for both fragments
    nfrag = len(frags)
    sols_iso = [sol1]*nfrag
    sol_iso, _, _, _ = assemble(sols_iso, frags, 4, fit['h_nuc_other'],
                                fit['g_exact'], fit['e_nuc_cross'], fit['kFs'])
    e_iso = CL.diagonalise(sol_iso, 4, 4)
    # check assembled operator against the pair determinant energies
    pred = d2['A'] @ sol_tot
    res_asm = (pred - d2['b'])*CL.HA
    return dict(xc=xc, seed=seed, ns=ns, mode=mode,
                frags=frags, current_strength=c.tolist(),
                atom_frag=fit['atom_frag'],
                dE_ground=float((e2[0] - 2*e1[0])*CL.HA),
                exc_one=float((e1[1] - e1[0])*CL.HA),
                exc_two=float((e2[1] - e2[0])*CL.HA),
                dexc=float((e2[1] - e2[0] - (e1[1] - e1[0]))*CL.HA),
                dE_ground_same=float((e_iso[0] - 2*e1[0])*CL.HA),
                dexc_same=float((e_iso[1] - e_iso[0] - (e1[1] - e1[0]))*CL.HA),
                e_two=e2.tolist(), e_iso=e_iso.tolist(),
                e_one=e1.tolist(), fragment_rms=fit['rmss'],
                assembled_rms=float(np.std(res_asm)),
                assembled_rms_plain=float(np.sqrt(np.mean(res_asm**2))),
                pair_rms_unweighted=float(np.std((d2['A'] @ np.linalg.lstsq(d2['A'], d2['b'], rcond=1e-4)[0] - d2['b'])*CL.HA)))
