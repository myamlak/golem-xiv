"""Anisotropic harmonic wells for the pair-gas correlation reference systems.

One-electron basis: spherical oscillator states of auxiliary frequency w0,
l <= 2, principal shell N = 2n+l <= Nmax, in reduced units w0 = 1.
Physical Hamiltonian with well frequencies wp (x,y) and wz (z):
  H = T + 1/2 wp^2 (x^2+y^2) + 1/2 wz^2 z^2
Matrix in the w0 basis (dimensionless x' = sqrt(w0) r):
  h = w0 diag(E_N) + 1/2 [ (wp^2/w0 - w0) R2 + (wz^2 - wp^2)/w0 Z2 ]
Two-electron integrals scale as sqrt(w0).
"""
import numpy as np
from scipy.special import roots_legendre, sph_harm_y
from ho_complex import HOBasisC
from ho_integrals import HOBasis, real_harmonics
from fci4 import FCI4, _apply_one_body


def grid3d(nr=80, nt=20, nphi=40, rmax=22.0):
    t, wt = roots_legendre(nr)
    r = 0.5 * rmax * (t + 1.0); wr = 0.5 * rmax * wt
    ct, ctw = roots_legendre(nt)
    phi = np.linspace(0, 2 * np.pi, nphi, endpoint=False); dphi = 2 * np.pi / nphi
    R = np.broadcast_to(r[:, None, None], (nr, nt, nphi)).ravel()
    CT = np.broadcast_to(ct[None, :, None], (nr, nt, nphi)).ravel()
    PH = np.broadcast_to(phi[None, None, :], (nr, nt, nphi)).ravel()
    W = np.broadcast_to(wr[:, None, None] * ctw[None, :, None] * dphi,
                        (nr, nt, nphi)).ravel() * R ** 2
    return R, CT, PH, W


def moments_complex(Nmax, lmax=2):
    b = HOBasisC(Nmax, lmax)
    R, CT, PH, W = grid3d()
    TH = np.arccos(np.clip(CT, -1, 1))
    Y = {(l, m): sph_harm_y(l, m, TH, PH) for l in range(lmax + 1)
         for m in range(-l, l + 1)}
    phi = np.empty((len(R), b.norb), complex)
    rad_cache = {}
    for p, (n, l, m) in enumerate(b.states):
        if (n, l) not in rad_cache:
            rad_cache[(n, l)] = b.radial(R, n, l)
        phi[:, p] = rad_cache[(n, l)] * Y[(l, m)]
    R2 = (phi.conj() * (W * R * R)[:, None]).T @ phi
    Z2 = (phi.conj() * (W * R * R * CT * CT)[:, None]).T @ phi
    return b, R2, Z2


def moments_real(Nmax, lmax=2):
    b = HOBasis(Nmax, lmax)
    R, CT, PH, W = grid3d()
    Y = real_harmonics(lmax, CT, PH)
    phi = np.empty((len(R), b.norb))
    rad_cache = {}
    for p, (n, l, m) in enumerate(b.states):
        if (n, l) not in rad_cache:
            rad_cache[(n, l)] = b.radial(R, n, l)
        phi[:, p] = rad_cache[(n, l)] * Y[(l, m)]
    R2 = (phi * (W * R * R)[:, None]).T @ phi
    Z2 = (phi * (W * R * R * CT * CT)[:, None]).T @ phi
    b.E1 = np.array([2 * n + l + 1.5 for (n, l, m) in b.states])
    return b, R2, Z2


def one_body_complex(b, R2, Z2, wp, wz, w0):
    E = np.diag(b.E1 * w0).astype(complex)
    cR = 0.5 * (wp ** 2 / w0 - w0)
    cZ = 0.5 * (wz ** 2 - wp ** 2) / w0
    return E + cR * R2 + cZ * Z2


def one_body_real(b, R2, Z2, wp, wz, w0):
    E = np.diag(b.E1 * w0)
    cR = 0.5 * (wp ** 2 / w0 - w0)
    cZ = 0.5 * (wz ** 2 - wp ** 2) / w0
    return E + cR * R2 + cZ * Z2


def rhf_general(h, eri, nocc=2, nstarts=8, seed=0, tol=1e-11, maxit=500, mix=0.4):
    """Restricted HF in a general real spatial basis with real chemists ERIs."""
    from scipy.linalg import eigh
    n = h.shape[0]
    def jk(P):
        J = np.einsum('pqrs,rs->pq', eri, P, optimize=True)
        K = np.einsum('prqs,rs->pq', eri, P, optimize=True)
        return J, K
    def edet(C):
        P = 2.0 * C @ C.T
        J, K = jk(P)
        return float(np.sum(P * h) + 0.5 * np.sum(P * J) - 0.25 * np.sum(P * K)), P
    rng = np.random.default_rng(seed)
    e0, U0 = eigh(h)
    starts = [U0]
    for _ in range(nstarts):
        Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
        starts.append(Q)
    best = None
    for C in starts:
        P = None; ok = False
        for it in range(maxit):
            Praw = 2.0 * C[:, :nocc] @ C[:, :nocc].T
            P = Praw if P is None else mix * Praw + (1 - mix) * P
            J, K = jk(P)
            F = h + J - 0.5 * K
            eps, U = eigh(0.5 * (F + F.T))
            C = U
            Pnew = 2.0 * C[:, :nocc] @ C[:, :nocc].T
            if np.max(np.abs(Pnew - P)) < tol:
                ok = True; break
        if ok:
            E, P = edet(C[:, :nocc])
            if best is None or E < best[0] - 1e-10:
                best = (E, C[:, :nocc], P)
    return dict(E=best[0], C=best[1], P=best[2])


def build_H1_det(f, h1):
    """One-body operator in the FCI4 determinant space for a general matrix h1."""
    from scipy.sparse import csr_matrix
    from array import array
    norb = f.norb
    dim = f.dim
    rows = array('i'); cols = array('i'); vre = array('d'); vim = array('d')
    def put(j, n, amp):
        rows.append(j); cols.append(n); vre.append(float(np.real(amp))); vim.append(float(np.imag(amp)))
    for n, occ in enumerate(f.spin_occ):
        # diagonal: sum over occupied spin orbitals (spin independent h1)
        diag = sum(h1[p % norb, p % norb] for p in occ)
        put(n, n, diag)
        sp_occ = set(occ)
        for s_orb in occ:
            ps = s_orb % norb
            for r_orb in f.single_cand[s_orb]:
                if r_orb in sp_occ:
                    continue
                pa = r_orb % norb
                amp = h1[pa, ps]
                if amp == 0:
                    continue
                sign, new = _apply_one_body(tuple(occ), r_orb, s_orb)
                if sign == 0:
                    continue
                al = [x for x in new if x < norb]
                be = [x - norb for x in new if x >= norb]
                j = f.index.get(((al[0], al[1]), (be[0], be[1])))
                if j is None:
                    continue
                put(j, n, sign * amp)
    data = np.frombuffer(vre, dtype=np.float64) + 1j * np.frombuffer(vim, dtype=np.float64)
    H1 = csr_matrix((data, (np.frombuffer(rows, dtype=np.int32),
                            np.frombuffer(cols, dtype=np.int32))), shape=(dim, dim))
    return 0.5 * (H1 + H1.getH())


def aniso_rhf(Nmax, wp, wz, w0=None):
    if w0 is None:
        w0 = (wp * wp * wz) ** (1.0 / 3.0)
    b, R2, Z2 = moments_real(Nmax)
    h = one_body_real(b, R2, Z2, wp, wz, w0)
    eri, _, _ = b.eri(nr=160, mq=70)
    eri = eri * np.sqrt(w0)
    r = rhf_general(h, eri, nocc=2, nstarts=10, seed=1)
    return dict(E=r['E'], C=r['C'], w0=w0, h=h, eri=eri, basis=b)


def aniso_fci(Nmax, wp, wz, w0=None, k=2, H2_path=None):
    if w0 is None:
        w0 = (wp * wp * wz) ** (1.0 / 3.0)
    bC, R2, Z2 = moments_complex(Nmax)
    h1 = one_body_complex(bC, R2, Z2, wp, wz, w0)
    f = FCI4(Nmax, eri_kwargs=dict(nr=160, mq=70))
    if H2_path is not None:
        from scipy.sparse import load_npz
        H2 = load_npz(H2_path)
    else:
        _, H2 = f.build_matrices()
    H1 = build_H1_det(f, h1)
    H = H1 + np.sqrt(w0) * H2
    from scipy.sparse.linalg import eigsh
    vals, vecs = eigsh(H, k=k, which='SA', tol=1e-9, maxiter=5000)
    o = np.argsort(vals); vals = vals[o]; vecs = vecs[:, o]
    states = []
    for i in range(k):
        s2 = f.spin_square(vecs[:, i])
        states.append((float(vals[i]), s2))
    return dict(vals=vals, states=states, w0=w0, f=f)
