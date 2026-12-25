"""Stage 2 orbital relaxation with analytic gradients and explicit start records.

For the abstract model harness the objective is E_HF(C) + E_B(C).  The default second
start is the provisional restricted spatial/charge symmetry-broken guess (Option A):
a fixed alternating site field is added to the initial-guess one-electron matrix only,
then HF is converged on the original h, g.  This is NOT a spin-broken UHF determinant.
"""
import numpy as np
from scipy.optimize import minimize

import laws_stage2 as s2
import gradient as gr


def _fock_and_energy(h, g, no, C):
    n = len(h)
    A = 2.0 * g.reshape(n * n, -1) - g.transpose(0, 2, 1, 3).reshape(n * n, -1)
    def fock(P):
        return h + (A @ P.ravel()).reshape(n, n)
    P = C[:, :no] @ C[:, :no].T
    F = fock(P)
    E = float(np.sum(P * (h + F)))
    return E, F, P


def hf_from_start(h, g, no, C0, max_iter=200):
    """Converge restricted HF from one explicit orthonormal determinant."""
    n = len(h); C = np.asarray(C0, float).copy()
    E, F, P = _fock_and_energy(h, g, no, C)
    m_ov = no * (n - no)
    for _ in range(max_iter):
        O, V = C[:, :no], C[:, no:]
        A = 2.0 * g.reshape(n * n, -1) - g.transpose(0, 2, 1, 3).reshape(n * n, -1)
        F = (h + (A @ (O @ O.T).ravel()).reshape(n, n))
        G = 4.0 * (O.T @ F @ V).ravel()
        if np.max(np.abs(G)) < 1e-9:
            return float(E), C, O @ O.T, True
        ov = np.einsum('pqrs,pi,qa,rj,sb->iajb', g, O, V, O, V, optimize=True)
        oo = np.einsum('pqrs,pi,qj,ra,sb->iajb', g, O, O, V, V, optimize=True)
        H = 4.0 * (np.kron(np.eye(no), V.T @ F @ V) - np.kron(O.T @ F @ O, np.eye(n - no))) \
            + 4.0 * (4.0 * ov - ov.transpose(0, 3, 2, 1) - oo).reshape(m_ov, m_ov)
        w, U = np.linalg.eigh((H + H.T) / 2.0)
        shift = 0.0 if w[0] > 1e-3 else 0.05 - w[0]
        for _ls in range(200):
            x = -(U / (w + shift)) @ (U.T @ G)
            x *= min(1.0, 0.5 / max(abs(x).max(), 1e-300))
            X = np.zeros((n, n)); X[no:, :no] = x.reshape(no, -1).T; X -= X.T
            C2 = C @ np.linalg.solve(np.eye(n) - X / 2.0, np.eye(n) + X / 2.0)
            E2 = _fock_and_energy(h, g, no, C2)[0]
            if E2 <= E + 1e-10 or shift > 1e6:
                break
            shift = max(4.0 * shift, 0.1)
        C, E = C2, E2
    return float(E), C, C[:, :no] @ C[:, :no].T, False


def spatial_broken_symmetry_start(model, lam=0.5, shared=None):
    """Option A provisional start: fixed alternating site field in the initial guess only."""
    n = len(model.h); no = model.nel // 2
    parity = np.array([(1.0 if (int(s) % 2 == 0) else -1.0) for s in model.site])
    h_bias = model.h + np.diag(lam * parity)
    C0 = np.linalg.eigh((h_bias + h_bias.T) / 2.0)[1]
    E, C, P, ok = hf_from_start(model.h, model.g, no, C0)
    hfP = model.density
    dup = bool(np.max(np.abs(P - hfP)) < 1e-6) if hfP is not None else False
    return dict(name='broken_symmetry', C=C, energy_hf=E, P=P, converged=bool(ok),
                duplicate_hf=dup, bias_lambda=float(lam), parity=parity)


def make_starts(model, shared=None, include_h=False, lam=0.5):
    """Return explicit deterministic starts: HF, broken-symmetry, optional bare h."""
    if model.occ is None and not model.prepare():
        raise RuntimeError('model prepare failed')
    starts = [dict(name='hf', C=np.hstack([model.occ, model.virt]), converged=True)]
    bs = spatial_broken_symmetry_start(model, lam=lam, shared=shared)
    starts.append(bs)
    if include_h:
        starts.append(dict(name='h', C=np.linalg.eigh(model.h)[1], converged=True))
    return starts


def _evaluate_candidate(model, C, candidate, policy, shared=None):
    old_policy = s2.GAP_POLICY
    s2.GAP_POLICY = policy
    try:
        m_eval = model.with_orbitals(C, shared=shared)
        e_b = float(candidate(m_eval))
    finally:
        s2.GAP_POLICY = old_policy
    local = m_eval.local
    e_all = np.linalg.eigvalsh(0.5 * (local + local.T))
    no = model.nel // 2; n = len(model.h)
    min_full = float(e_all[no] - e_all[no - 1]) if 0 < no < n else 0.0
    return m_eval, e_b, min_full


def relax_single(model, C0, candidate, kind, policy='clip', shared=None,
                 start_name='start', maxiter=100, gtol=1e-5, x0=None):
    """Minimise E_HF + E_B from one start using the analytic gradient."""
    no = model.nel // 2; n = len(model.h); nv = n - no
    if x0 is None:
        x0 = np.zeros(nv * no)
    # Make the exchange-average flag consistent for the analytic objective.
    old_shared = s2.SHARED_EXCHANGE
    if shared is not None:
        s2.SHARED_EXCHANGE = shared
    rec = dict(start_name=start_name)
    try:
        def fun(x):
            E, g, info, C = gr.energy_grad_flat(model, C0, kind, x, policy=policy)
            return E, g.ravel()
        r = minimize(fun, x0, jac=True, method='L-BFGS-B',
                     options=dict(maxiter=maxiter, gtol=gtol, ftol=1e-12, maxls=40))
        C_final = gr.cayley_retract(C0, r.x, no)
        m_eval, e_b, min_full = _evaluate_candidate(model, C_final, candidate, policy, shared=shared)
        grad_inf = float(np.max(np.abs(r.jac))) if r.jac is not None else float('nan')
        grad_tol = max(1e-4, 10.0 * gtol)
        converged = bool(r.success and np.isfinite(r.fun) and np.isfinite(grad_inf)
                         and grad_inf <= grad_tol)
        term = str(r.message)
        if r.success and not converged:
            term += '; gradient_above_tolerance'
        rec.update(
            success=bool(r.success),
            converged=converged,
            termination=term, iterations=int(r.nit),
            gradient_tolerance=float(grad_tol),
            gradient_norm=float(np.linalg.norm(r.jac)) if r.jac is not None else float('nan'),
            gradient_inf=grad_inf,
            energy_hf=float(m_eval.e_hf), energy_B=float(e_b),
            energy_total=float(m_eval.e_hf + e_b),
            energy_analytic=float(r.fun),
            energy_mismatch=float((m_eval.e_hf + e_b) - r.fun),
            min_gap_raw=float(np.asarray(m_eval.raw_gaps).min()) if len(m_eval.raw_gaps) else 0.0,
            min_full_local_gap=min_full,
            kappa_by_fragment=dict(getattr(m_eval, '_last_gap_diag', {}).get('kappa_by_fragment', {})),
            C=C_final)
    except Exception as exc:
        rec.update(converged=False, termination=f'exception:{exc!r}',
                   energy_total=float('nan'), energy_hf=float('nan'), energy_B=float('nan'),
                   iterations=0, gradient_norm=float('nan'), gradient_inf=float('nan'),
                   energy_mismatch=float('nan'), min_gap_raw=float('nan'),
                   min_full_local_gap=float('nan'), kappa_by_fragment={}, error=repr(exc))
    finally:
        s2.SHARED_EXCHANGE = old_shared
    return rec


def relax_stage2(model, candidate, kind=None, policy='clip', shared=None,
                 starts=None, include_h=False, maxiter=100, gtol=1e-5):
    """Run all explicit starts, keep all records and select the lower converged total."""
    if kind is None:
        kind = 'spin' if getattr(candidate, '__name__', '') == 'flow_spin' else 'two_channel'
    if starts is None:
        starts = make_starts(model, shared=shared, include_h=include_h)
    records = []
    for st in starts:
        if isinstance(st, tuple):
            st = dict(name=st[0], C=st[1])
        if not st.get('converged', True):
            records.append(dict(start_name=st.get('name', 'start'), converged=False,
                                termination='start_not_converged',
                                energy_total=float('nan'), energy_hf=float('nan'),
                                energy_B=float('nan'), iterations=0, gradient_norm=float('nan'),
                                gradient_inf=float('nan'), energy_mismatch=float('nan'),
                                min_gap_raw=float('nan'), min_full_local_gap=float('nan'),
                                kappa_by_fragment={}))
            continue
        rec = relax_single(model, st['C'], candidate, kind, policy=policy, shared=shared,
                           start_name=st.get('name', 'start'), maxiter=maxiter, gtol=gtol)
        if 'duplicate_hf' in st:
            rec['duplicate_hf'] = st['duplicate_hf']
        if 'bias_lambda' in st:
            rec['bias_lambda'] = st['bias_lambda']
        records.append(rec)
    good = [r for r in records if r.get('converged') and np.isfinite(r.get('energy_total', float('nan')))]
    selected = min(good, key=lambda r: r['energy_total']) if good else None
    for r in records:
        r['selected'] = bool(selected is r)
    return dict(records=records, selected=selected,
                n_converged=len(good), n_starts=len(records),
                objective='E_HF + E_B', kind=kind, policy=policy,
                shared_exchange=bool(s2.SHARED_EXCHANGE if shared is None else shared))
