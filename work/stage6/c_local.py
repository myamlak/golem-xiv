"""C fragment test: two separate molecules in current-weighted determinant sampling.

Instrumented reproduction of `program/probes/r3_c_local.py`.  The probe is copied
unchanged in its numerical steps; this module adds per-determinant bookkeeping
(fragment electron number, energy and least-squares residual) and an optional
energy weight exp(-(E - E_min)/eps) in the fit.

Active space: the first `na` RHF orbitals localised by Boys (`scf.RHF`, basis
6-31G), two per H2 for the pair of H2 molecules 50 A apart.  In this basis the
orbital pairs of the two fragments are (0, 2) and (1, 3).
"""
import itertools
import numpy as np
from pyscf import gto, scf, dft, lo, fci
from scipy.linalg import expm
from scipy.stats import qmc, norm

HA = 27.2114          # eV per hartree, as in the supplied probes
SC = 20.0             # rotation scale of the current-weighted sampling


def pattern_lists():
    """Occupation patterns of the probe: the pair list and its one-fragment marginal."""
    st = lambda n, m: list(itertools.combinations(range(n), m))
    occ2 = [(a, b) for a in st(4, 2) for b in st(4, 2)]
    rng = np.random.default_rng(3)
    rng.shuffle(occ2)
    occ1 = []
    for a, b in occ2:
        occ1.append((tuple(i for i in range(2) if i < sum(q < 2 for q in a)),
                     tuple(i for i in range(2) if i < sum(q < 2 for q in b))))
    return occ1, occ2


def setup(at, na, xc):
    """As in the probe, plus the fragment each active orbital belongs to."""
    mol = gto.M(atom=at, basis='6-31g', verbose=0)
    m = scf.RHF(mol).run()
    C0 = m.mo_coeff[:, :na]
    C = lo.Boys(mol, C0).kernel(C0)
    k = dft.UKS(mol, xc=xc)
    k.grids.level = 1
    k.grids.build()
    r, w = k.grids.coords, k.grids.weights
    ao = mol.eval_gto('GTOval_sph_deriv1', r) @ C
    pr = list(itertools.combinations(range(na), 2))
    J = np.array([[ao[0][:, p]*ao[c][:, q] - ao[0][:, q]*ao[c][:, p] for c in (1, 2, 3)]
                  for p, q in pr])
    M = np.einsum('acg,bcg,g->ab', J, J, w)
    x, u = np.linalg.eigh(M)
    S = (u*np.sqrt(np.maximum(x, 0)))@u.T
    # Mulliken population of each active orbital on each atom, for fragment assignment.
    # For the pair, atoms 0,1 are the first H2 and atoms 2,3 the second.
    S_ov = mol.intor('int1e_ovlp')
    atom = np.array([int(l[0]) for l in mol.ao_labels(fmt=None)])
    pop = np.array([[float(np.sum(C[atom == a, p]*(S_ov @ C[:, p])[atom == a]))
                     for p in range(na)] for a in range(mol.natm)])
    indA = None
    if mol.natm >= 4:
        nA_atoms = mol.natm//2
        indA = np.array([1.0 if pop[:nA_atoms, p].sum() > 0.5 else 0.0 for p in range(na)])
    return dict(mol=mol, C=C, k=k, pr=pr, S=S, pop=pop, indA=indA,
                M=M, M_eigs=x.copy())


def rot(z, na, pr, S, mode):
    if mode == 'haar':
        return np.linalg.qr(z.reshape(na, na))[0]
    k = np.zeros((na, na))
    v = SC*S@z[:len(pr)]
    for (p, q), x in zip(pr, v):
        k[p, q] = x
        k[q, p] = -x
    return expm(k)


def feats(Da, Db):
    n = len(Da)
    D = Da + Db
    iu = np.triu_indices(n)
    f = lambda A: np.array([A[i, j]*(1 if i == j else 2) for i, j in zip(*iu)])
    g = np.einsum('pq,rs->pqrs', D, D)/2 - (np.einsum('ps,rq->pqrs', Da, Da)
                                            + np.einsum('ps,rq->pqrs', Db, Db))/2
    g = (g+g.transpose(1, 0, 2, 3))/2
    g = (g+g.transpose(0, 1, 3, 2))/2
    g = (g+g.transpose(2, 3, 0, 1))/2
    return np.r_[1, f(D), g.ravel()]


def unpack(sol, na):
    iu = np.triu_indices(na)
    h = np.zeros((na, na))
    h[iu] = sol[1:1+len(iu[0])]
    h = h + h.T - np.diag(np.diag(h))
    g = sol[1+len(iu[0]):].reshape((na,)*4)
    return h, g


def diagonalise(sol, na, ne):
    h, g = unpack(sol, na)
    s = fci.direct_spin1.FCI()
    s.pspace_size = 1000
    s.nroots = 8
    e, _ = s.kernel(h, g, na, (ne//2, ne//2))
    return sol[0] + np.array(e)


def sample(at, na, ne, mode, occ, seed, xc, NS):
    """Sample determinants and return energies, features and fragment charges."""
    st = setup(at, na, xc)
    mol, C, k, pr, S, indA = st['mol'], st['C'], st['k'], st['pr'], st['S'], st['indA']
    Z = norm.ppf(np.clip(qmc.Sobol(2*na*na, seed=seed).random(NS), 1e-9, 1-1e-9))
    A = []
    b = []
    q = []
    nA = []
    Ds = []
    h = k.get_hcore()
    for z, (oa, ob) in zip(Z, itertools.cycle(occ)):
        D = []
        for j, o in ((0, oa), (1, ob)):
            qq = rot(z[j*na*na:(j+1)*na*na], na, pr, S, mode)[:, list(o)]
            D.append(qq@qq.T)
        Ds.append(D)
        P = np.array([C@d@C.T for d in D])
        v = k.get_veff(mol, P)
        e = np.einsum('ij,sji->', h, P) + v.ecoul + v.exc + mol.energy_nuc()
        A.append(feats(*D))
        b.append(e)
        n = float(np.trace(D[0]+D[1]))
        if indA is not None:
            n_frag = float(np.sum(np.diag(D[0]+D[1])*indA))
        else:
            n_frag = n
        nA.append(n_frag)
        q.append(2.0 - n_frag)
    A = np.array(A)
    b = np.array(b)
    nA = np.array(nA)
    q = np.array(q)
    return dict(A=A, b=b, q=q, nA=nA, na=na, ne=ne, indA=indA,
                M_eigs=st['M_eigs'], M=st['M'], pr=st['pr'], pop=st['pop'], S=st['S'],
                mol=mol, C=C, k=k, Ds=Ds)


def fit_solve(sample_d, eps=None):
    """Least-squares fit of the sampled energies; optional weight exp(-(E-Emin)/eps)."""
    A, b = sample_d['A'], sample_d['b']
    if eps is None:
        sol = np.linalg.lstsq(A, b, rcond=1e-4)[0]
    else:
        w = np.exp(-(b - b.min())/eps)
        sw = np.sqrt(w)
        sol = np.linalg.lstsq(A*sw[:, None], b*sw, rcond=1e-4)[0]
    res = (A @ sol - b)*HA
    return sol, res


def compact(sample_d, sol, res):
    e = diagonalise(sol, sample_d['na'], sample_d['ne'])
    return dict(energies=e, exc=(e[1:]-e[0])*HA,
                fit_rms=float(np.std(res)),
                fit_rms_energy=float(np.sqrt(np.mean((sample_d['A'] @ sol - sample_d['b'])**2))*HA))


def charge_table(q, res, rtol=1e-6):
    """Residual statistics by fragment charge q (integer-valued for local sampling)."""
    rows = []
    qr = np.round(q)
    for val in sorted(set(qr.tolist())):
        m = np.abs(q - val) < 1e-3
        if not m.any():
            continue
        r = res[m]
        rows.append(dict(q=float(val), n=int(m.sum()),
                         rms=float(np.sqrt(np.mean(r**2))),
                         mean=float(np.mean(r)),
                         maxabs=float(np.max(np.abs(r))),
                         ss=float(np.sum(r**2))))
    return rows
