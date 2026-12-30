"""Matrix-free static screening for the Stage 6 determinant-energy fit.

Implements the static second-order inactive correction using the full converged
RKS reference density and PySCF's response kernels, without constructing the
dense inactive inactive Hessian.  The dense path in ``requant.prepare`` remains
the regression oracle.

Conventions (all real, closed-shell RKS reference):

    T(X) = Co X Cv^T + Cv X^T Co^T
    Mc X = X Fvv^T - Foo X + 2 Co^T R_c[T(X)] Cv
    Ms X = X Fvv^T - Foo X + 2 Co^T R_s[T(X)] Cv

with ``R_c = gen_response(..., singlet=None, hermi=1)`` and
``R_s = gen_response(..., singlet=False, hermi=1)`` evaluated at the full
reference density ``dm0 = mf_ref.make_rdm1()``.  Right-hand sides are
``uc[:, pq] = 2 vec(Co^T R_c[Q^{pq}] Cv)``, ``um[:, pq] = 2 vec(Co^T R_s[Q^{pq}] Cv)``
with ``Q^{pq} = Ca_p Ca_q^T + (1 - delta_pq) Ca_q Ca_p^T``.
"""
from __future__ import annotations

import time

import numpy as np
from pyscf import dft
from pyscf.df.addons import make_auxbasis


def projection(ctx):
    """Return the inactive-active orbital projections and Fock diagnostics."""
    C = ctx['C']
    no = ctx['no']
    act = list(ctx['act'])
    occ = list(ctx['occ'])
    vir = list(ctx['vir'])
    Co = C[:, occ]
    Cv = C[:, vir]
    Ca = C[:, act]
    m = ctx['m']
    dm0 = m.make_rdm1()
    Fao = m.get_fock(dm=dm0)
    Foo = Co.T @ Fao @ Co
    Fvv = Cv.T @ Fao @ Cv
    Cocc_all = C[:, :no]
    Cvir_all = C[:, no:]
    Fov_full = Cocc_all.T @ Fao @ Cvir_all
    Fov_inact = Co.T @ Fao @ Cv
    return dict(
        Co=Co, Cv=Cv, Ca=Ca, occ=occ, vir=vir, act=act,
        noi=Co.shape[1], nvi=Cv.shape[1], nov=Co.shape[1]*Cv.shape[1],
        dm0=dm0, Fao=Fao, Foo=Foo, Fvv=Fvv,
        Fov_full_norm=float(np.abs(Fov_full).max()),
        Fov_inact_norm=float(np.abs(Fov_inact).max()),
        Foo_offdiag=float(np.abs(Foo - np.diag(np.diag(Foo))).max()),
        Fvv_offdiag=float(np.abs(Fvv - np.diag(np.diag(Fvv))).max()),
        eo=ctx['moe'][occ], ev=ctx['moe'][vir],
    )


def _aux_metadata(mf_resp, auxbasis):
    """Summarise the actual auxiliary basis by element and function count."""
    mol = mf_resp.mol
    with_df = mf_resp.with_df
    naux = int(with_df.get_naoaux())
    by_element = {}
    elems = sorted({a[0] for a in mol._atom})
    if isinstance(auxbasis, dict):
        for el in elems:
            b = auxbasis.get(el)
            if isinstance(b, str):
                try:
                    from pyscf import gto
                    shells = gto.basis.load(b, el)
                    nfun = int(sum((2 * s[1] + 1) for s in shells))
                    by_element[el] = dict(name=b, nfun=nfun)
                except Exception:
                    by_element[el] = dict(name=b)
            elif b is None:
                by_element[el] = dict(name=None)
            else:
                by_element[el] = dict(name='custom', nshells=len(b))
    elif isinstance(auxbasis, str):
        for el in elems:
            try:
                from pyscf import gto
                shells = gto.basis.load(auxbasis, el)
                nfun = int(sum((2 * s[1] + 1) for s in shells))
                by_element[el] = dict(name=auxbasis, nfun=nfun)
            except Exception:
                by_element[el] = dict(name=auxbasis)
    return dict(
        naux=naux,
        auxbasis_names={k: (v.get('name') if isinstance(v, dict) else str(v))
                        for k, v in by_element.items()},
        auxbasis_detail=by_element,
        df_cache=type(getattr(with_df, '_cderi', None)).__name__,
        max_memory=float(getattr(mf_resp, 'max_memory', 0.0)),
    )


def make_response(ctx, use_df=False, auxbasis=None, max_memory=1200,
                  batch_size=4):
    """Build charge/triplet response closures on the original RKS reference.

    With ``use_df=True`` a separate density-fitting RKS object is created from
    the same reference (``mf_ref.density_fit(auxbasis=...)``) without running a
    new SCF; the original ``dm0``, ``Fao``, ``Co``, ``Cv`` and ``Ca`` stay in
    force.
    """
    p = projection(ctx)
    mf_ref = ctx['m']
    dm0 = p['dm0']
    mf_resp = mf_ref
    if use_df:
        if auxbasis is None:
            auxbasis = make_auxbasis(mf_ref.mol, xc=mf_ref.xc, mp2fit=False)
        mf_resp = mf_ref.density_fit(auxbasis=auxbasis)
        mf_resp.with_df.build()
    resp_c = mf_resp.gen_response(
        dm0=dm0, singlet=None, hermi=1, max_memory=max_memory,
        with_nlc=False, grids=mf_ref.grids,
    )
    resp_s = mf_resp.gen_response(
        dm0=dm0, singlet=False, hermi=1, max_memory=max_memory,
        with_nlc=False, grids=mf_ref.grids,
    )
    out = dict(
        p=p, mf_ref=mf_ref, mf_resp=mf_resp, resp_c=resp_c, resp_s=resp_s,
        use_df=bool(use_df), batch_size=int(batch_size),
        max_memory=float(max_memory), auxbasis=auxbasis,
    )
    if use_df:
        out['df_meta'] = _aux_metadata(mf_resp, auxbasis)
    return out


def make_ov_dms(p, Xmat):
    """Map a (nov, nrhs) coefficient block to symmetric AO transition densities."""
    Xmat = np.asarray(Xmat, dtype=float)
    if Xmat.ndim == 1:
        Xmat = Xmat[:, None]
    nrhs = Xmat.shape[1]
    X = Xmat.T.reshape(nrhs, p['noi'], p['nvi'])
    D = np.einsum('mi,ria,na->rmn', p['Co'], X, p['Cv'], optimize=True)
    D += D.transpose(0, 2, 1)
    return D


def projected_response(p, resp, Xmat, batch_size=None):
    """Return 2 vec(Co^T resp[T(X)] Cv) for each column of Xmat."""
    Xmat = np.asarray(Xmat, dtype=float)
    if Xmat.ndim == 1:
        Xmat = Xmat[:, None]
    nov, nrhs = Xmat.shape
    bs = int(batch_size or nrhs or 1)
    out = np.empty((nov, nrhs))
    for k0 in range(0, nrhs, bs):
        sl = slice(k0, min(k0 + bs, nrhs))
        D = make_ov_dms(p, Xmat[:, sl])
        V = resp(D)
        Y = 2.0 * np.einsum('mi,rmn,na->ria', p['Co'], V, p['Cv'], optimize=True)
        out[:, sl] = Y.reshape(Y.shape[0], nov).T
    return out


def fock_gap(p, Xmat):
    """Apply X Fvv^T - Foo X to a (nov, nrhs) coefficient block."""
    Xmat = np.asarray(Xmat, dtype=float)
    if Xmat.ndim == 1:
        Xmat = Xmat[:, None]
    nrhs = Xmat.shape[1]
    X = Xmat.T.reshape(nrhs, p['noi'], p['nvi'])
    Y = np.einsum('ria,ab->rib', X, p['Fvv'].T, optimize=True)
    Y -= np.einsum('ij,rja->ria', p['Foo'], X, optimize=True)
    return Y.reshape(nrhs, p['nov']).T


def apply_Mc(rc, Xmat):
    p = rc['p']
    return fock_gap(p, Xmat) + projected_response(p, rc['resp_c'], Xmat,
                                                   rc.get('batch_size'))


def apply_Ms(rc, Xmat):
    p = rc['p']
    return fock_gap(p, Xmat) + projected_response(p, rc['resp_s'], Xmat,
                                                   rc.get('batch_size'))


def pair_matrices(p):
    """Return the AO pair densities Q^{pq} in the dense upper-triangle order."""
    k = p['Ca'].shape[1]
    iu = np.triu_indices(k)
    Q = np.empty((len(iu[0]), p['Co'].shape[0], p['Co'].shape[0]))
    for t, (pp, qq) in enumerate(zip(*iu)):
        Q[t] = np.outer(p['Ca'][:, pp], p['Ca'][:, qq])
        if pp != qq:
            Q[t] += np.outer(p['Ca'][:, qq], p['Ca'][:, pp])
    return list(zip(*iu)), Q


def pair_sources(rc, batch_size=None):
    """Construct uc and um columns for all active pairs."""
    p = rc['p']
    pairs, Q = pair_matrices(p)
    bs = int(batch_size or rc.get('batch_size') or 1)
    npq = len(pairs)
    uc = np.empty((p['nov'], npq))
    um = np.empty((p['nov'], npq))
    for k0 in range(0, npq, bs):
        sl = slice(k0, min(k0 + bs, npq))
        Vc = rc['resp_c'](Q[sl])
        Vs = rc['resp_s'](Q[sl])
        Uc = 2.0 * np.einsum('mi,rmn,na->ria', p['Co'], Vc, p['Cv'], optimize=True)
        Us = 2.0 * np.einsum('mi,rmn,na->ria', p['Co'], Vs, p['Cv'], optimize=True)
        uc[:, sl] = Uc.reshape(Uc.shape[0], p['nov']).T
        um[:, sl] = Us.reshape(Us.shape[0], p['nov']).T
    return pairs, uc, um


def bilinear_symmetry(apply, nov, nvec=3, seed=7):
    """Check x^T M(y) = y^T M(x) for deterministic random vectors."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((nov, nvec))
    Y = rng.standard_normal((nov, nvec))
    MX = apply(X)
    MY = apply(Y)
    out = []
    for i in range(nvec):
        for j in range(nvec):
            lhs = float(X[:, i] @ MY[:, j])
            rhs = float(Y[:, j] @ MX[:, i])
            denom = max(1.0, abs(lhs), abs(rhs))
            out.append(dict(i=i, j=j, lhs=lhs, rhs=rhs, rel=abs(lhs-rhs)/denom))
    maxrel = max(x['rel'] for x in out)
    return dict(max_rel=maxrel, pairs=out)


def lanczos_min_eig(apply, nov, nsteps=25, seed=11):
    """Short Lanczos estimate of the extreme eigenvalues (diagnostic only)."""
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(nov)
    v /= np.linalg.norm(v)
    V = np.zeros((nsteps, nov))
    alpha = np.zeros(nsteps)
    beta = np.zeros(nsteps)
    v_prev = np.zeros(nov)
    b_prev = 0.0
    for j in range(nsteps):
        V[j] = v
        w = apply(v[:, None])[:, 0]
        if j > 0:
            w -= b_prev * v_prev
        a = float(v @ w)
        alpha[j] = a
        w -= a * v
        # full reorthogonalisation against the Lanczos basis
        w -= V[:j+1].T @ (V[:j+1] @ w)
        b = float(np.linalg.norm(w))
        if j + 1 < nsteps:
            beta[j] = b
            if b < 1e-12:
                nsteps = j + 1
                break
            v_prev = v
            b_prev = b
            v = w / b
    H = np.diag(alpha[:nsteps]) + np.diag(beta[:nsteps-1], 1) + np.diag(beta[:nsteps-1], -1)
    ev = np.linalg.eigvalsh(H)
    return dict(min_eig=float(ev[0]), max_eig=float(ev[-1]),
                nsteps=int(nsteps), ritz=ev.tolist())


def pcg(apply, b, prec_inv=None, tol=1e-10, maxiter=None, atol=0.0):
    """Independent preconditioned conjugate gradients for one symmetric operator."""
    b = np.asarray(b, dtype=float)
    nb = float(np.linalg.norm(b))
    if nb == 0.0:
        return np.zeros_like(b), dict(iters=0, rel_res=0.0, converged=True,
                                      actual_rel_res=0.0, nb=0.0)
    if maxiter is None:
        maxiter = max(200, 4 * len(b))
    x = np.zeros_like(b)
    r = b.copy()
    if prec_inv is None:
        z = r.copy()
    else:
        z = prec_inv * r
    pdir = z.copy()
    rz = float(r @ z)
    if rz <= 0.0:
        return x, dict(iters=0, rel_res=float(nb / max(nb, 1e-300)),
                       converged=False, actual_rel_res=1.0, nb=nb,
                       reason='nonpositive preconditioned residual')
    rel = float(np.linalg.norm(r) / nb)
    it = 0
    for it in range(1, maxiter + 1):
        Ap = apply(pdir[:, None])[:, 0]
        denom = float(pdir @ Ap)
        if not np.isfinite(denom) or denom <= 0.0:
            return x, dict(iters=it-1, rel_res=rel, converged=False,
                           actual_rel_res=float(np.linalg.norm(b - apply(x[:, None])[:, 0]) / nb),
                           nb=nb, reason='nonpositive curvature')
        alpha = rz / denom
        x += alpha * pdir
        r -= alpha * Ap
        rn = float(np.linalg.norm(r))
        rel = rn / nb
        if rel <= tol or rn <= atol:
            break
        if prec_inv is None:
            z = r.copy()
        else:
            z = prec_inv * r
        rz_new = float(r @ z)
        if rz_new <= 0.0:
            break
        beta = rz_new / rz
        pdir = z + beta * pdir
        rz = rz_new
    r_actual = b - apply(x[:, None])[:, 0]
    ra_norm = float(np.linalg.norm(r_actual))
    actual = ra_norm / nb
    converged = bool(actual <= tol or ra_norm <= atol)
    return x, dict(iters=it, rel_res=rel, actual_rel_res=actual,
                   converged=converged, nb=nb)


def pcg_batch(apply, B, prec_inv=None, tol=1e-10, maxiter=None, atol=0.0,
              progress=False, label='', cycle=16):
    """Independent PCG recurrences for a block of RHS, with true-residual restarts.

    Each column follows its own PCG recurrence; the operator is applied to all
    still-active directions in one batched call.  Every ``cycle`` iterations the
    true residual B - A X is evaluated for the active columns, converged columns
    are retired, and the remaining recurrences restart from the true residual.
    This avoids loss-of-orthogonality stagnation at tight tolerances and makes
    the stopping test use the actual residual.
    """
    B_in = np.asarray(B, dtype=float)
    squeeze = (B_in.ndim == 1)
    B = B_in[:, None] if squeeze else B_in
    n, nrhs = B.shape
    if maxiter is None:
        maxiter = max(200, 4 * n)
    nb = np.linalg.norm(B, axis=0)
    X = np.zeros_like(B)
    done = (nb == 0.0)
    failed = np.zeros(nrhs, dtype=bool)
    iters = np.zeros(nrhs, dtype=int)
    reason = [''] * nrhs
    rel = np.where(nb > 0, 1.0, 0.0)
    pv = None
    if prec_inv is not None:
        pv = np.asarray(prec_inv, float)
        if pv.ndim == 1:
            pv = pv[:, None]
    total_it = 0
    first = True
    while total_it < maxiter and np.any(~done):
        active = np.where(~done)[0]
        # True residual for the active columns.
        if first:
            R_act = B[:, active].copy()
            first = False
        else:
            AX = apply(X[:, active])
            if AX.ndim == 1:
                AX = AX[:, None]
            R_act = B[:, active] - AX
        abs_act = np.linalg.norm(R_act, axis=0)
        rel_act = abs_act / np.maximum(nb[active], 1e-300)
        for col, t in enumerate(active):
            rel[t] = float(rel_act[col])
            if rel_act[col] <= tol or abs_act[col] <= atol:
                done[t] = True
        active = np.where((~done) & (~failed))[0]
        if len(active) == 0:
            break
        R = R_act
        if pv is None:
            Z = R.copy()
        else:
            Z = pv[:, 0:1] * R if pv.shape[1] == 1 else pv[:, active] * R
        P = Z.copy()
        rz = np.sum(R * Z, axis=0)
        nc = min(int(cycle), maxiter - total_it)
        for j in range(nc):
            total_it += 1
            Ap = apply(P)
            if Ap.ndim == 1:
                Ap = Ap[:, None]
            for col, t in enumerate(active):
                iters[t] = total_it
                a_vec = Ap[:, col]
                denom = float(P[:, col] @ a_vec)
                if not np.isfinite(denom) or denom <= 0.0:
                    failed[t] = True
                    reason[t] = 'nonpositive curvature'
                    continue
                alpha = rz[col] / denom
                X[:, t] += alpha * P[:, col]
                R[:, col] -= alpha * a_vec
                if prec_inv is None:
                    Z[:, col] = R[:, col]
                else:
                    Z[:, col] = (pv[:, 0] * R[:, col] if pv.shape[1] == 1
                                 else pv[:, t] * R[:, col])
                rz_new = float(R[:, col] @ Z[:, col])
                if rz_new <= 0.0:
                    failed[t] = True
                    reason[t] = 'nonpositive preconditioned residual'
                    continue
                if j + 1 < nc:
                    beta = rz_new / rz[col]
                    P[:, col] = Z[:, col] + beta * P[:, col]
                rz[col] = rz_new
            if progress and (total_it <= 10 or total_it % 5 == 0):
                cur = [float(np.linalg.norm(R[:, c]) / nb[t])
                       for c, t in enumerate(active)]
                print(f'  pcg[{label}] it {total_it}: active {len(active)} '
                      f'max_rel {max(cur):.3e}', flush=True)
        # loop top evaluates true residual and retires converged columns
    # Final actual residual check for all nonzero RHS.
    ACT = apply(X)
    if ACT.ndim == 1:
        ACT = ACT[:, None]
    infos = []
    for t in range(nrhs):
        if nb[t] == 0.0:
            infos.append(dict(iters=0, rel_res=0.0, actual_rel_res=0.0,
                              converged=True, nb=0.0, failed=False, reason=''))
            continue
        ra_norm = float(np.linalg.norm(B[:, t] - ACT[:, t]))
        actual = ra_norm / nb[t]
        conv = bool((not failed[t]) and
                    (actual <= tol or ra_norm <= atol))
        infos.append(dict(iters=int(iters[t]), rel_res=float(rel[t]),
                          actual_rel_res=actual, actual_abs_res=ra_norm,
                          converged=conv, nb=float(nb[t]),
                          failed=bool(failed[t]), reason=reason[t]))
    if squeeze:
        return X[:, 0], infos[0]
    return X, infos


def solve_sources(rc, uc, um, tol=1e-10, maxiter=None, precond='gap',
                  prec_c=None, prec_s=None, progress=False, atol=2e-10,
                  cycle=16):
    """Solve Mc Zc = uc and Ms Zs = um with independent PCG solves.

    The RHS columns are solved independently but grouped into equal-iteration
    batches so one AO response call processes all active directions.
    """
    p = rc['p']
    nov = p['nov']
    if precond == 'gap':
        pc = 1.0 / np.maximum((p['ev'][None, :] - p['eo'][:, None]).ravel(), 1e-12)
        ps = pc.copy()
    elif precond == 'dense':
        pc = None if prec_c is None else 1.0 / prec_c
        ps = None if prec_s is None else 1.0 / prec_s
    elif precond in ('none', None):
        pc = ps = None
    else:
        raise ValueError(f'unknown preconditioner {precond!r}')
    t0 = time.time()
    Zc, infoc = pcg_batch(lambda v: apply_Mc(rc, v), uc, prec_inv=pc,
                          tol=tol, maxiter=maxiter, atol=atol,
                          progress=progress, label='c', cycle=cycle)
    Zs, infos = pcg_batch(lambda v: apply_Ms(rc, v), um, prec_inv=ps,
                          tol=tol, maxiter=maxiter, atol=atol,
                          progress=progress, label='s', cycle=cycle)
    Xc = uc.T @ Zc
    Xs = um.T @ Zs
    if progress:
        for t in range(uc.shape[1]):
            print(f'  source {t+1}/{uc.shape[1]}: c it {infoc[t]["iters"]} '
                  f'res {infoc[t]["actual_rel_res"]:.2e}, '
                  f's it {infos[t]["iters"]} res {infos[t]["actual_rel_res"]:.2e}',
                  flush=True)
    return dict(
        Xc=Xc, Xs=Xs, Zc=Zc, Zs=Zs, uc=uc, um=um,
        info_c=infoc, info_s=infos,
        max_iter_c=max(x['iters'] for x in infoc),
        max_iter_s=max(x['iters'] for x in infos),
        max_res_c=max(x['actual_rel_res'] for x in infoc),
        max_res_s=max(x['actual_rel_res'] for x in infos),
        max_abs_res_c=max(x.get('actual_abs_res', 0.0) for x in infoc),
        max_abs_res_s=max(x.get('actual_abs_res', 0.0) for x in infos),
        all_converged_c=all(x['converged'] for x in infoc),
        all_converged_s=all(x['converged'] for x in infos),
        seconds=time.time() - t0,
    )


def check_operator(rc, channel='c', nsteps=12, nvec=2):
    """Symmetry, Lanczos extreme-eigenvalue and strict positivity diagnostics."""
    p = rc['p']
    nov = p['nov']
    apply = (lambda z: apply_Mc(rc, z)) if channel == 'c' else (lambda z: apply_Ms(rc, z))
    sym = bilinear_symmetry(apply, nov, nvec=nvec)
    lan = lanczos_min_eig(apply, nov, nsteps=min(nsteps, nov),
                          seed=11 if channel == 'c' else 12)
    return dict(channel=channel, symmetry_max_rel=sym['max_rel'],
                min_eig_ritz=lan['min_eig'], max_eig_ritz=lan['max_eig'],
                lanczos_steps=lan['nsteps'],
                positive=bool(lan['min_eig'] > 0.0))


def screening_es(pairs, Ds, Xc, Xs, D0=None):
    """Screening correction es = -2(c^T Xc c + s^T Xs s) for sampled determinants.

    ``D0`` is the reference active-space occupation matrix used by
    ``requant.evaluate`` (ones on the nominally occupied active diagonal).  If
    omitted the c vector is taken relative to zero, matching only the pure
    fluctuation component; callers comparing with ``prepare`` must pass it.
    """
    k = len({x for pair in pairs for x in pair})
    iu = np.triu_indices(k)
    out = np.empty(len(Ds))
    for i, (Da, Db) in enumerate(Ds):
        ref = 0.0 if D0 is None else D0
        c = ((Da + Db) / 2 - ref)[iu]
        s_ = ((Da - Db) / 2)[iu]
        out[i] = -2.0 * (c @ Xc @ c + s_ @ Xs @ s_)
    return out
