"""Analytic orbital gradient for the Stage 2 restricted B candidates.

Derived from the Stage 2 technical assessment sections 4.8 and 5.  The implementation
uses the full transition-gap matrix D_g = I_o otimes F_vv - F_oo otimes I_v and
Frechet divided differences, with an explicit reverse-mode chain through P -> L(P),
weighted pairs, the local potential W[P], and the frequency trace.  No JAX dependency.
"""
import math
import numpy as np

import laws_stage2 as _ls
from laws_stage2 import (
    OMEGA, WEIGHT, f_plus, f_minus, f_odd, f_both, GAP_DELTA,
    local_potential, transition_fragment_ids, _active_transition_mask,
    _table, _spline, _sech2, _wy,
)


def sym(A):
    return 0.5 * (np.asarray(A, float) + np.asarray(A, float).T)


def apply_sym_scalar(A, f, fp):
    """Apply scalar function f and derivative fp to a symmetric matrix (matrix function)."""
    w, U = np.linalg.eigh(sym(A))
    fv = np.asarray(f(w), float)
    dfv = np.asarray(fp(w), float)
    return (U * fv) @ U.T, (U * dfv) @ U.T


def divided_difference(w, f, fp, rtol=1e-7):
    wi = w[:, None]; wj = w[None, :]
    den = wi - wj
    scale = np.maximum(1.0, np.maximum(np.abs(wi), np.abs(wj)))
    near = np.abs(den) <= rtol * scale
    shape = den.shape
    fi = np.broadcast_to(f(wi), shape); fj = np.broadcast_to(f(wj), shape)
    fpi = np.broadcast_to(fp(wi), shape); fpj = np.broadcast_to(fp(wj), shape)
    out = np.empty_like(den)
    out[~near] = (fi[~near] - fj[~near]) / den[~near]
    out[near] = 0.5 * (fpi[near] + fpj[near])
    return out


def frechet_sym(A, E, f, fp, rtol=1e-7):
    """Frechet derivative L_f(A; E) for symmetric A and symmetric E."""
    w, U = np.linalg.eigh(sym(A))
    L = divided_difference(w, f, fp, rtol=rtol)
    return U @ (L * (U.T @ sym(E) @ U)) @ U.T


# ---------------------------------------------------------------- scalar f derivatives
def f_plus_prime(sigma):
    """Derivative of f_plus (matches its quadrature expression)."""
    s = np.asarray(sigma, float)
    x = 0.5 * s[..., None] * _sech2
    r = np.sqrt(1.0 + x * x)
    term = 3.0 * x / (2.0 * r) - x ** 3 / r ** 3
    return -2.0 * (term * _wy * _sech2).sum(-1)


def f_minus_prime(sigma):
    """Derivative of f_minus on s = |sigma|; spline derivative with clipped log domain."""
    s = np.abs(np.asarray(sigma, float))
    smin, smax = _table['s'][0], _table['s'][-1]
    sc = np.clip(s, smin, smax)
    inside = (s >= smin) & (s <= smax)
    log_s = np.log(sc)
    S = _spline(log_s)
    Sp = _spline(log_s, 1)
    # S'(log s) * (d log s / ds) * s^2/(1+s) + S * d(s^2/(1+s))/ds
    # Inside the spline domain d(log s)/ds = 1/s, so the first factor is Sp/s.
    dspline = np.where(inside, Sp / sc, 0.0)
    out = dspline * s * s / (1.0 + s) + S * s * (2.0 + s) / (1.0 + s) ** 2
    return out


def f_odd_prime(sigma):
    s = np.asarray(sigma, float)
    return f_plus_prime(np.abs(s))


def f_both_prime(sigma):
    s = np.asarray(sigma, float)
    return np.where(s >= 0.0, f_plus_prime(np.abs(s)), -f_minus_prime(np.abs(s)))


# ---------------------------------------------------------------- phi_omega and derivatives
def _phi_omega(d, omega, floor=GAP_DELTA):
    dm = np.maximum(np.asarray(d, float), floor)
    return np.sqrt(2.0 * dm / (dm * dm + omega * omega))


def _dphi_omega(d, omega, floor=GAP_DELTA):
    d = np.asarray(d, float)
    dm = np.maximum(d, floor)
    q = np.sqrt(2.0 * dm / (dm * dm + omega * omega))
    # derivative of phi with respect to its argument, zero below the floor
    der = q * (omega * omega - dm * dm) / (2.0 * dm * (dm * dm + omega * omega))
    return np.where(d > floor, der, 0.0)


def _phi_matrix(D, omega):
    w, U = np.linalg.eigh(sym(D))
    return (U * _phi_omega(w, omega)) @ U.T


# ---------------------------------------------------------------- bond-flow VJP
def bond_flow_from_P(P, site, floor=1e-7):
    P = np.asarray(P, float); L = np.zeros_like(P); atoms = sorted(set(site.tolist()))
    for a in atoms:
        A = site == a; PA = P[np.ix_(A, A)]; T = PA - PA @ PA; Q = np.zeros_like(PA)
        for b in atoms:
            if b != a:
                B = site == b; Q += P[np.ix_(A, B)] @ P[np.ix_(B, B)] @ P[np.ix_(B, A)]
        t, u = np.linalg.eigh(sym(T)); keep = t > floor; u, t = u[:, keep], t[keep]
        if u.shape[1]:
            r = u / np.sqrt(t)
            nu = 0.5 * (u.T @ PA @ u + r.T @ Q @ r)
            e, v = np.linalg.eigh(sym(nu)); ec = np.clip(e, 0.0, 1.0)
            X = u @ v
            L[np.ix_(A, A)] = (X * (4.0 * ec * (1.0 - ec)) ** 0.25) @ X.T
    return L


def _h_scalar(e):
    ec = np.clip(np.asarray(e, float), 0.0, 1.0)
    return (4.0 * ec * (1.0 - ec)) ** 0.25


def _h_prime(e):
    e = np.asarray(e, float)
    inside = (e > 0.0) & (e < 1.0)
    out = np.zeros_like(e)
    ec = np.clip(e, 0.0, 1.0)
    out[inside] = (1.0 - 2.0 * ec[inside]) * (4.0 * ec[inside] * (1.0 - ec[inside])) ** -0.75
    return out


def _t_inv_sqrt_prime(t):
    t = np.asarray(t, float)
    return -0.5 * t ** -1.5


def bond_flow_vjp(P, site, barL, floor=1e-7):
    """Reverse derivative of L(P) for symmetric P; returns full matrix barP."""
    P = sym(P); barL = sym(barL)
    n = P.shape[0]; barP = np.zeros_like(P)
    atoms = sorted(set(site.tolist()))
    for a in atoms:
        ixA = np.where(site == a)[0]
        PA = P[np.ix_(ixA, ixA)]
        T = PA - PA @ PA
        Q = np.zeros_like(PA)
        ab_blocks = {}
        for b in atoms:
            if b != a:
                ixB = np.where(site == b)[0]
                AB = P[np.ix_(ixA, ixB)]; BB = P[np.ix_(ixB, ixB)]; BA = AB.T
                Q += AB @ BB @ BA
                ab_blocks[b] = (ixB, AB, BB, BA)
        G = sym(barL[np.ix_(ixA, ixA)])
        # active spectral subspace of T
        t_all, U_full = np.linalg.eigh(sym(T))
        keep = t_all > floor
        idx_act = np.where(keep)[0]
        if idx_act.size == 0:
            # fixed zero-rank branch: L_A = 0, derivative zero on this stratum
            continue
        Ua = U_full[:, idx_act]
        t = t_all[idx_act]
        R = np.diag(t ** -0.5)
        A = Ua.T @ PA @ Ua
        B = Ua.T @ Q @ Ua
        nu = 0.5 * (A + R @ B @ R)
        e, v = np.linalg.eigh(sym(nu))
        ec = np.clip(e, 0.0, 1.0)
        h = (4.0 * ec * (1.0 - ec)) ** 0.25
        X = Ua @ v
        # check L_A equals reference formula
        LA = (X * h) @ X.T
        # reverse from G; h(nu) is V diag(h) V^T, not diagonal in the T eigenbasis
        hmat = (v * h[None, :]) @ v.T
        barU = 2.0 * (G @ Ua @ hmat)
        Hmat = Ua.T @ G @ Ua
        barNu = frechet_sym(nu, sym(Hmat), _h_scalar, _h_prime)
        barNu = sym(barNu)
        barA = 0.5 * barNu
        barB = 0.5 * (R @ barNu @ R)
        C = 0.5 * (B @ R @ barNu.T + barNu.T @ R @ B)   # coefficient for dR, dE = sum C_ij dR_ij
        bart_R = _t_inv_sqrt_prime(t) * np.diag(C)     # diagonal of C times -0.5 t^-3/2
        # A = Ua^T PA Ua; B = Ua^T Q Ua
        barPA = Ua @ barA @ Ua.T
        barQ = Ua @ barB @ Ua.T
        barU += 2.0 * (PA @ Ua @ barA)
        barU += 2.0 * (Q @ Ua @ barB)
        # propagate barU and bart_R to barT via eigenpair derivatives of T
        barT = np.zeros_like(T)
        for kk, k in enumerate(idx_act):
            uk = U_full[:, k]
            # eigenvalue term
            barT += bart_R[kk] * np.outer(uk, uk)
            for m in range(len(t_all)):
                if m == k:
                    continue
                um = U_full[:, m]
                den = t_all[k] - t_all[m]
                # avoid exact singularity; nonsmooth degeneracy is documented in the plan
                if abs(den) < 1e-12:
                    continue
                coeff = float(barU[:, kk] @ um) / den
                barT += coeff * np.outer(um, uk)
        barT = sym(barT)
        # T = PA - PA^2
        barPA += barT - barT @ PA - PA @ barT
        barP[np.ix_(ixA, ixA)] += sym(barPA)
        # Q_A block derivatives: each B != A
        for b, (ixB, AB, BB, BA) in ab_blocks.items():
            GQ = sym(barQ)
            # independent full-matrix block derivatives, symmetrised at the end
            barP[np.ix_(ixA, ixB)] += GQ @ AB @ BB
            barP[np.ix_(ixB, ixA)] += BB @ BA @ GQ
            barP[np.ix_(ixB, ixB)] += BA @ GQ @ AB
    return sym(barP)


# ---------------------------------------------------------------- pair integral VJP
def pair_integral_vjp(g, O, V, G, kind):
    no, nv = O.shape[1], V.shape[1]
    G = np.asarray(G).reshape(no, nv, no, nv)
    if kind == 'K':
        GO = np.einsum('iajb,pqrs,qb,rj,sa->pi', G, g, V, O, V, optimize=True)
        GV = np.einsum('iajb,pqrs,pi,rj,sa->qb', G, g, O, O, V, optimize=True)
        GO += np.einsum('iajb,pqrs,pi,qb,sa->rj', G, g, O, V, V, optimize=True)
        GV += np.einsum('iajb,pqrs,pi,qb,rj->sa', G, g, O, V, O, optimize=True)
    elif kind == 'J':
        GO = np.einsum('iajb,pqrs,qa,rj,sb->pi', G, g, V, O, V, optimize=True)
        GV = np.einsum('iajb,pqrs,pi,rj,sb->qa', G, g, O, O, V, optimize=True)
        GO += np.einsum('iajb,pqrs,pi,qa,sb->rj', G, g, O, V, V, optimize=True)
        GV += np.einsum('iajb,pqrs,pi,qa,rj->sb', G, g, O, V, O, optimize=True)
    else:
        raise ValueError(kind)
    return GO, GV


# ---------------------------------------------------------------- full energy and gradient
def _candidate_kind(kind):
    if kind in ('spin', 'flow_spin'):
        return 'spin'
    if kind in ('two_channel', 'flow_two_channel'):
        return 'two_channel'
    raise ValueError(kind)


def cayley_retract(C, x, no):
    n = C.shape[1]; nv = n - no
    Z = np.asarray(x, float).reshape(nv, no)
    X = np.zeros((n, n)); X[no:, :no] = Z; X = X - X.T
    return C @ np.linalg.solve(np.eye(n) - X / 2.0, np.eye(n) + X / 2.0)


def cayley_X(x, n, no):
    Z = np.asarray(x, float).reshape(n - no, no)
    X = np.zeros((n, n)); X[no:, :no] = Z
    return X - X.T


def cayley_flat_gradient(gradZ, X, no):
    """Flat gradient for C(x) = C @ R(X) from tangent gradient gradZ at C @ R(X)."""
    n = X.shape[0]; nv = n - no
    A = np.eye(n) - X / 2.0
    B = np.eye(n) + X / 2.0
    P = np.linalg.inv(B)          # B^{-1}
    Q = np.linalg.inv(A)          # A^{-1}
    P_vv = P[no:, no:]; P_vo = P[no:, :no]
    Q_oo = Q[:no, :no]; Q_vo = Q[no:, :no]
    return P_vv.T @ gradZ @ Q_oo.T - Q_vo @ gradZ.T @ P_vo


def energy_grad_flat(model, C0, kind, x, policy='clip'):
    """Energy and flat gradient for an unconstrained Cayley parameterisation."""
    no = model.nel // 2; n = C0.shape[1]
    X = cayley_X(x, n, no)
    C = cayley_retract(C0, x, no)
    E, gradZ, info = raw_energy_and_grad(model, C, kind, policy=policy)
    gx = cayley_flat_gradient(gradZ, X, no)
    return E, gx, info, C


def raw_energy_and_grad(model, C, kind, policy='clip'):
    """Energy E_HF + E_B and gradient dE/dZ at determinant C (orthonormal, occupied first).

    Supports the clipping/floor policy and the single-fragment all-active Repair 2 shift.
    Returns (energy, grad_Z, info).
    """
    kind = _candidate_kind(kind)
    no = model.nel // 2; n = len(model.h); nv = n - no
    C = np.asarray(C, float)
    O, V = C[:, :no], C[:, no:]
    P = O @ O.T
    L = bond_flow_from_P(P, model.site)
    Ot, Vt = L @ O, L @ V
    m = no * nv
    K = np.einsum('pqrs,pi,qb,rj,sa->iajb', model.g, Ot, Vt, Ot, Vt, optimize=True).reshape(m, m)
    J = np.einsum('pqrs,pi,qa,rj,sb->iajb', model.g, Ot, Vt, Ot, Vt, optimize=True).reshape(m, m)
    W, x, Xmat, Jc = local_potential(model.h, model.g, model.site, P)
    Foo = O.T @ W @ O
    Fvv = V.T @ W @ V
    Dg = sym(np.kron(np.eye(no), Fvv) - np.kron(Foo, np.eye(nv)))
    if policy == 'shift':
        wg, Ug = np.linalg.eigh(Dg)
        # Match candidate_gaps: active mask and fragment assignment are defined in the
        # canonical occupied/virtual local-potential basis, not the raw C basis.
        _, Uo = np.linalg.eigh(sym(Foo))
        _, Uv = np.linalg.eigh(sym(Fvv))
        Oloc, Vloc = O @ Uo, V @ Uv
        T = np.kron(Uo, Uv)
        Kloc = T.T @ K @ T
        Jloc = T.T @ J @ T
        active = _active_transition_mask(Kloc, Jloc, kind)
        frag_ids = transition_fragment_ids(model, Oloc, Vloc)
        if not np.all(active):
            raise NotImplementedError(
                'analytic shift gradient requires all transitions active; '
                'partial active masks are not implemented')
        if np.any(frag_ids < 0) or len(np.unique(frag_ids[active])) != 1:
            raise NotImplementedError(
                'analytic shift gradient requires exactly one active fragment and no '
                'active cross-fragment transitions; per-fragment shift is not implemented')
        kappa = max(0.0, GAP_DELTA - float(wg.min()))
        u_min = Ug[:, 0]
        Dg_eff = Dg + kappa * np.eye(m)
    elif policy == 'clip':
        kappa = 0.0; u_min = None
        Dg_eff = Dg
    else:
        raise ValueError(policy)

    channels = ([(K, 'spin', 1.0, f_odd, f_odd_prime)] if kind == 'spin' else
                [(K, 'spin', 0.75, f_both, f_both_prime),
                 (2.0 * J - K, 'charge', 0.25, f_both, f_both_prime)])
    E_B = 0.0
    barK = np.zeros((m, m)); barJ = np.zeros((m, m))
    barDg_total = np.zeros((m, m))
    for M, label, ch_weight, f, fp in channels:
        barM_total = np.zeros((m, m))
        barDg_chan = np.zeros((m, m))
        for omega, wq in zip(OMEGA, WEIGHT):
            Q = _phi_matrix(Dg_eff, omega)
            A = sym(Q @ M @ Q)
            wA, UA = np.linalg.eigh(A)
            fval = np.asarray(f(wA), float)
            fpval = np.asarray(fp(wA), float)
            G_A = (UA * fpval) @ UA.T
            E_B += float(ch_weight * wq * np.sum(fval))
            barM_total += wq * (Q @ G_A @ Q)
            barQ = wq * (G_A @ Q @ M + M @ Q @ G_A)
            barDg_chan += frechet_sym(
                Dg_eff, sym(barQ),
                lambda d, om=omega: _phi_omega(d, om),
                lambda d, om=omega: _dphi_omega(d, om))
        if kind == 'spin':
            barK += barM_total
        elif label == 'spin':
            barK += 0.75 * barM_total
        else:
            barK += -0.25 * barM_total
            barJ += 0.5 * barM_total
        barDg_total += ch_weight * barDg_chan
    barDg_total = sym(barDg_total)
    if policy == 'shift' and kappa > 0.0:
        # Dg_eff = Dg + kappa I with kappa = delta - lambda_min(Dg)
        # dkappa = - u_min^T dDg u_min  (unique minimum case)
        barDg_total = sym(barDg_total - np.trace(barDg_total) * np.outer(u_min, u_min))

    # Dg = kron(I,Fvv) - kron(Foo,I)
    barDg4 = barDg_total.reshape(no, nv, no, nv)
    barFvv = sym(np.einsum('iaib->ab', barDg4))
    barFoo = sym(-np.einsum('iaja->ij', barDg4))
    # Foo = O^T W O; Fvv = V^T W V
    barO = 2.0 * (W @ O @ barFoo)
    barV = 2.0 * (W @ V @ barFvv)
    barW = sym(O @ barFoo @ O.T + V @ barFvv @ V.T)

    # W = h + 2 J[P] - diag(x[P])
    barP = 2.0 * np.einsum('pq,pqrs->rs', barW, model.g)
    barX = np.zeros_like(Xmat)
    for a in sorted(set(model.site.tolist())):
        ixs = np.where(model.site == a)[0]
        cA = -float(np.sum(np.diag(barW)[ixs]))
        own = P[np.ix_(ixs, ixs)]; TA = own - own @ own; wA = float(np.trace(TA))
        if _ls.SHARED_EXCHANGE and wA > 1e-6:
            XAA = Xmat[np.ix_(ixs, ixs)]
            xA = float(np.sum(TA * XAA) / wA)
            barX[np.ix_(ixs, ixs)] += cA * TA.T / wA
            barT = sym(cA * (XAA.T - xA * np.eye(len(ixs))) / wA)
            barP[np.ix_(ixs, ixs)] += barT - barT @ own - own @ barT
        else:
            nA = len(ixs)
            for pp in ixs:
                barX[pp, pp] += cA / nA
    barP += np.einsum('pq,prqs->rs', barX, model.g)

    # pair-ladder reverse: K, J -> weighted orbitals
    barOt, barVt = pair_integral_vjp(model.g, Ot, Vt, barK, 'K')
    GO2, GV2 = pair_integral_vjp(model.g, Ot, Vt, barJ, 'J')
    barOt += GO2; barVt += GV2
    barO += L.T @ barOt
    barV += L.T @ barVt
    barL = sym(barOt @ O.T + barVt @ V.T)
    barP += bond_flow_vjp(P, model.site, barL)
    barP = sym(barP)
    barO += 2.0 * (barP @ O)

    # E_HF gradient
    F_HF = model.h + 2.0 * Jc - Xmat
    barO += 4.0 * (F_HF @ O)
    E_HF = float(np.sum(P * (2.0 * model.h + 2.0 * Jc - Xmat)))
    gradZ = V.T @ barO - barV.T @ O
    info = dict(E_HF=E_HF, E_B=float(E_B), E_total=float(E_HF + E_B),
                kappa=kappa, min_gap_raw=float(np.linalg.eigvalsh(Dg).min()))
    return float(E_HF + E_B), gradZ, info
