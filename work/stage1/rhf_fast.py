"""Fast closed-shell RHF in a general real basis using PySCF's dot_eri_dm."""
import numpy as np
from scipy.linalg import eigh
from pyscf.scf import hf


def jk_fast(eri, P):
    vj, vk = hf.dot_eri_dm(eri, P, hermi=1)
    return vj, vk


def rhf_fast(h, eri, nocc, nstarts=1, seed=0, tol=1e-11, maxit=300, mix=0.5):
    n = h.shape[0]
    rng = np.random.default_rng(seed)
    def edet(C):
        P = 2.0 * C @ C.T
        J, K = jk_fast(eri, P)
        return float(np.sum(P * h) + 0.5 * np.sum(P * J) - 0.25 * np.sum(P * K)), P
    e0, U0 = eigh(h)
    starts = [U0]
    for _ in range(nstarts - 1):
        Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
        starts.append(Q)
    best = None
    for C in starts:
        P = None; ok = False
        for it in range(maxit):
            Praw = 2.0 * C[:, :nocc] @ C[:, :nocc].T
            P = Praw if P is None else mix * Praw + (1 - mix) * P
            J, K = jk_fast(eri, P)
            F = h + J - 0.5 * K
            eps, U = eigh(0.5 * (F + F.T))
            C = U
            Pnew = 2.0 * C[:, :nocc] @ C[:, :nocc].T
            if np.max(np.abs(Pnew - P)) < tol:
                ok = True; break
        if ok:
            E, P = edet(C[:, :nocc])
            if best is None or E < best[0] - 1e-10:
                best = (E, C[:, :nocc], P, it + 1)
    return dict(E=best[0], C=best[1], P=best[2], it=best[3])
