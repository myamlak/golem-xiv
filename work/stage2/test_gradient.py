#!/usr/bin/env python3
"""Route-by-route and full finite-difference checks for the Stage 2 analytic gradient.

Run from work/stage2 with OMP_NUM_THREADS=1:
    python test_gradient.py [--json test_gradient_results.json]
"""
import argparse, json, time, sys
import numpy as np

import laws_stage2 as s2
import gradient as gr


def _cayley(C, z, no, n):
    nv = n - no
    Z = np.asarray(z, float).reshape(nv, no)
    X = np.zeros((n, n)); X[no:, :no] = Z; X = X - X.T
    return C @ np.linalg.solve(np.eye(n) - X / 2.0, np.eye(n) + X / 2.0)


def _fd_grad(model, C, kind, policy, fn, h=1e-5):
    n = len(model.h); no = model.nel // 2; nv = n - no
    grad = np.zeros((nv, no)); z0 = np.zeros(nv * no)
    old_policy = s2.GAP_POLICY
    s2.GAP_POLICY = policy
    try:
        for k in range(nv * no):
            zp = z0.copy(); zp[k] += h
            zm = z0.copy(); zm[k] -= h
            ep = model.with_orbitals(_cayley(C, zp, no, n))
            em = model.with_orbitals(_cayley(C, zm, no, n))
            grad.ravel()[k] = ((ep.e_hf + fn(ep, policy=policy)) -
                               (em.e_hf + fn(em, policy=policy))) / (2.0 * h)
    finally:
        s2.GAP_POLICY = old_policy
    return grad


def _model(lawname, index=0, shared=False):
    s2.SHARED_EXCHANGE = shared
    rng = np.random.default_rng([1, s2.LAW_IDS[lawname]])
    m = None
    for i in range(index + 1):
        if lawname == 'L2b':
            m = s2.lattice_l2b(rng)
        else:
            m = s2.LAWS[lawname][1](rng)
    assert m.prepare()
    return m


def test_scalar_derivatives(out):
    rows = []
    for s in [0.1, 0.4, 1.3, 3.0, 8.0]:
        h = 1e-6
        for name, f, fp in [
            ('f_plus', s2.f_plus, gr.f_plus_prime),
            ('f_odd', s2.f_odd, gr.f_odd_prime),
            ('f_both+', s2.f_both, gr.f_both_prime),
            ('f_minus', lambda x: s2.f_minus(np.abs(x)) if x >= 0 else s2.f_minus(np.abs(x)),
             lambda x: gr.f_minus_prime(np.abs(x)) if x >= 0 else -gr.f_minus_prime(np.abs(x))),
        ]:
            if name == 'f_minus' and s < 0:
                continue
            fd = (f(s + h) - f(s - h)) / (2.0 * h)
            an = float(fp(s))
            rows.append(dict(function=name, sigma=s, analytic=an, fd=float(fd),
                             diff=abs(an - float(fd))))
    out['scalar_derivatives'] = rows
    return max(r['diff'] for r in rows)


def test_pair_vjp(out):
    rng = np.random.default_rng(7)
    n, no, nv = 4, 2, 2
    O = rng.normal(size=(n, no)); V = rng.normal(size=(n, nv))
    g = rng.normal(size=(n, n, n, n))
    g = (g + g.transpose(2, 3, 0, 1) + g.transpose(1, 0, 3, 2) + g.transpose(3, 2, 1, 0)
         + g.transpose(0, 1, 3, 2) + g.transpose(1, 0, 2, 3)
         + g.transpose(2, 3, 1, 0) + g.transpose(3, 2, 0, 1)) / 8.0
    rows = []
    for kind in ('K', 'J'):
        if kind == 'K':
            M = np.einsum('pqrs,pi,qb,rj,sa->iajb', g, O, V, O, V, optimize=True).reshape(no * nv, -1)
        else:
            M = np.einsum('pqrs,pi,qa,rj,sb->iajb', g, O, V, O, V, optimize=True).reshape(no * nv, -1)
        G = rng.normal(size=M.shape); G = 0.5 * (G + G.T)
        GO, GV = gr.pair_integral_vjp(g, O, V, G, kind)
        dO = rng.normal(size=O.shape); dV = rng.normal(size=V.shape)
        eps = 1e-6
        Op, Vp = O + eps * dO, V + eps * dV
        Om, Vm = O - eps * dO, V - eps * dV
        if kind == 'K':
            Mp = np.einsum('pqrs,pi,qb,rj,sa->iajb', g, Op, Vp, Op, Vp, optimize=True).reshape(no * nv, -1)
            Mm = np.einsum('pqrs,pi,qb,rj,sa->iajb', g, Om, Vm, Om, Vm, optimize=True).reshape(no * nv, -1)
        else:
            Mp = np.einsum('pqrs,pi,qa,rj,sb->iajb', g, Op, Vp, Op, Vp, optimize=True).reshape(no * nv, -1)
            Mm = np.einsum('pqrs,pi,qa,rj,sb->iajb', g, Om, Vm, Om, Vm, optimize=True).reshape(no * nv, -1)
        fd = (np.sum(G * Mp) - np.sum(G * Mm)) / (2.0 * eps)
        an = float(np.sum(GO * dO) + np.sum(GV * dV))
        rows.append(dict(kind=kind, analytic=an, fd=float(fd), diff=abs(an - float(fd))))
    out['pair_vjp'] = rows
    return max(r['diff'] for r in rows)


def test_bond_flow_vjp(out):
    rng = np.random.default_rng(11)
    site = np.repeat(np.arange(3), 2)
    n = len(site)
    A = rng.normal(size=(n, n)); A = 0.5 * (A + A.T)
    w, U = np.linalg.eigh(A)
    # full-rank interior one-spin density: fixed active rank, no zero T eigenvalues
    P = (U * (0.5 + 0.3 * np.tanh(w))) @ U.T
    P = 0.5 * (P + P.T)
    barL = rng.normal(size=(n, n)); barL = 0.5 * (barL + barL.T)
    barP = gr.bond_flow_vjp(P, site, barL)
    dP = rng.normal(size=(n, n)); dP = 0.5 * (dP + dP.T)
    eps = 1e-6
    Lp = gr.bond_flow_from_P(P + eps * dP, site)
    Lm = gr.bond_flow_from_P(P - eps * dP, site)
    fd = (np.sum(barL * Lp) - np.sum(barL * Lm)) / (2.0 * eps)
    an = float(np.sum(barP * dP))
    out['bond_flow_vjp'] = [dict(analytic=an, fd=float(fd), diff=abs(an - float(fd)),
                                 norm_barP=float(np.linalg.norm(barP)))]
    return abs(an - float(fd))


def test_frechet(out):
    rng = np.random.default_rng(13)
    m = 4
    A = rng.normal(size=(m, m)); A = 0.5 * (A + A.T)
    E = rng.normal(size=(m, m)); E = 0.5 * (E + E.T)
    omega = 1.3
    L = gr.frechet_sym(A, E, lambda d: gr._phi_omega(d, omega),
                       lambda d: gr._dphi_omega(d, omega))
    eps = 1e-6
    fd = (np.trace(gr._phi_matrix(A + eps * E, omega)) -
          np.trace(gr._phi_matrix(A - eps * E, omega))) / (2.0 * eps)
    an = float(np.trace(L))
    out['frechet'] = [dict(analytic=an, fd=float(fd), diff=abs(an - float(fd)))]
    return abs(an - float(fd))


def test_hf_gradient(out):
    m = _model('L5-shell', 1, shared=False)
    n = len(m.h); no = m.nel // 2; nv = n - no
    C = m.C
    P = C[:, :no] @ C[:, :no].T
    J = np.einsum('pqrs,rs->pq', m.g, P)
    X = np.einsum('prqs,rs->pq', m.g, P)
    F = m.h + 2.0 * J - X
    an = 4.0 * (C[:, no:].T @ F @ C[:, :no])
    fd = np.zeros_like(an)
    h = 1e-5; z0 = np.zeros(nv * no)
    for k in range(nv * no):
        zp = z0.copy(); zp[k] += h; zm = z0.copy(); zm[k] -= h
        ep = m.with_orbitals(_cayley(C, zp, no, n)).e_hf
        em = m.with_orbitals(_cayley(C, zm, no, n)).e_hf
        fd.ravel()[k] = (ep - em) / (2.0 * h)
    diff = float(np.max(np.abs(an - fd)))
    out['hf_gradient'] = [dict(max_abs_diff=diff, analytic_norm=float(np.linalg.norm(an)))]
    return diff


def test_full(out, steps=(3e-6, 1e-5, 3e-5)):
    rows = []
    cases = [
        ('L2-polar', 0, False, 'clip', 'spin'),
        ('L2-polar', 0, True, 'clip', 'two_channel'),
        ('L3-chain', 0, False, 'clip', 'two_channel'),
        ('L5-shell', 0, False, 'clip', 'spin'),
        ('L5-shell', 1, False, 'clip', 'spin'),
        ('L5-shell', 1, True, 'clip', 'two_channel'),
        ('L4-rich', 0, False, 'clip', 'spin'),
        ('L2b', 1, False, 'clip', 'spin'),
        ('L2b', 1, False, 'clip', 'two_channel'),
        ('L5-shell', 0, False, 'shift', 'spin'),
        ('L5-shell', 1, False, 'shift', 'spin'),
        ('L5-shell', 1, False, 'shift', 'two_channel'),
    ]
    for lawname, idx, shared, policy, kind in cases:
        m = _model(lawname, idx, shared=shared)
        s2.GAP_POLICY = policy
        fn = s2.flow_spin if kind == 'spin' else s2.flow_two_channel
        E_ref = m.e_hf + fn(m, policy=policy)
        try:
            E, grad, info = gr.raw_energy_and_grad(m, m.C, kind, policy=policy)
        except Exception as exc:
            rows.append(dict(law=lawname, index=idx, shared=shared, policy=policy,
                             candidate=kind, ok=False, error=repr(exc)))
            continue
        best = None
        for h in steps:
            fd = _fd_grad(m, m.C, kind, policy, fn, h=h)
            err = float(np.max(np.abs(grad - fd)))
            rel = err / max(1.0, float(np.max(np.abs(fd))))
            if best is None or err < best[0]:
                best = (err, rel, h, fd)
        rows.append(dict(law=lawname, index=idx, shared=shared, policy=policy,
                         candidate=kind, ok=True, energy_diff=float(E - E_ref),
                         max_abs_grad_error=best[0], max_rel_grad_error=best[1],
                         best_h=best[2], analytic_norm=float(np.max(np.abs(grad))),
                         info=info))
        s2.GAP_POLICY = 'clip'
    out['full_gradient'] = rows
    return max([r['max_rel_grad_error'] for r in rows if r.get('ok')] or [0.0])


def test_shift_guard(out):
    """The shift gradient must refuse partial active masks and multi-fragment shifts."""
    rows = []
    cases = []
    # Partial active mask: L2b model 10 has one active and one inactive transition.
    m = _model('L2b', 10, shared=False)
    cases.append(('partial_active', m, 'partial active masks'))
    # Multi-fragment metadata: L5-shell model 0 has all transitions active in one
    # connected lattice; splitting its two sites into fragments must refuse.
    m2 = _model('L5-shell', 0, shared=False)
    m2.fragment_of_site = np.array([0, 1], dtype=int)
    cases.append(('multi_fragment', m2, 'exactly one active fragment'))
    for name, model, expected in cases:
        try:
            gr.raw_energy_and_grad(model, model.C, 'spin', policy='shift')
            rows.append(dict(case=name, raised=False, ok=False, expected=expected))
        except NotImplementedError as exc:
            ok = expected in str(exc)
            rows.append(dict(case=name, raised=True, ok=ok, message=str(exc),
                             expected=expected))
        except Exception as exc:
            rows.append(dict(case=name, raised=True, ok=False,
                             message=repr(exc), expected=expected))
    out['shift_guard'] = rows
    return 0.0 if all(r['ok'] for r in rows) else float('inf')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--json', default='test_gradient_results.json')
    a = p.parse_args()
    out = {}; t0 = time.time()
    tests = [('scalar_derivatives', test_scalar_derivatives),
             ('pair_vjp', test_pair_vjp),
             ('bond_flow_vjp', test_bond_flow_vjp),
             ('frechet', test_frechet),
             ('hf_gradient', test_hf_gradient),
             ('full_gradient', test_full),
             ('shift_guard', test_shift_guard)]
    failures = []
    route_tol = 1e-7
    for name, fn in tests:
        t = time.time()
        try:
            err = fn(out)
        except Exception as exc:
            out[name] = dict(error=repr(exc))
            err = float('nan')
            failures.append(f'{name}: exception {exc!r}')
        if not np.isfinite(err) or err > route_tol:
            failures.append(f'{name}: error {err:.3e} above tolerance {route_tol:.1e}')
        print(f'{name:20s} max_abs_or_rel_error {err:.3e}  t {time.time()-t:.1f}s', flush=True)
    # Per-row checks: a green run cannot contain a failed full-gradient row.
    for r in out.get('full_gradient', []):
        tag = f"{r.get('law')}[{r.get('index')}] {r.get('candidate')} {r.get('shared')} {r.get('policy')}"
        if not r.get('ok'):
            failures.append(f'full_gradient {tag}: {r.get("error", "not ok")}')
            continue
        if abs(r.get('energy_diff', 0.0)) > 1e-9:
            failures.append(f'full_gradient {tag}: energy_diff {r.get("energy_diff")}')
        if r.get('max_rel_grad_error', float('inf')) > 1e-8:
            failures.append(f'full_gradient {tag}: max_rel_grad_error {r.get("max_rel_grad_error")}')
    for r in out.get('shift_guard', []):
        if not r.get('ok'):
            failures.append(f"shift_guard {r.get('case')}: {r}")
    out['seconds'] = round(time.time() - t0, 1)
    out['failures'] = failures
    json.dump(out, open(a.json, 'w'), indent=1, default=float)
    print('written', a.json, flush=True)
    if failures:
        print('FAILURES:')
        for f in failures:
            print(' ', f)
        sys.exit(1)
    print('all gradient checks passed')
    sys.exit(0)
