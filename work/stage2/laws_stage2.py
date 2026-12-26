#!/usr/bin/env python3
"""Stage 2 law tests and orbital diagnostics derived from program/harness/laws.py.

The reference harness at commit 6aad848 is kept byte-unchanged.  This module adds the
Stage 2 generators and the two gap diagnostics described in the Stage 2 plan:
  * L2b: two-centre, three-orbital, four-electron polar bond next to a lone pair;
  * explicit fragment metadata and the common fragment gap shift (Repair 2);
  * the full-matrix Aufbau self-consistency diagnostic (Repair 1);
  * records for both starts and raw/shifted gaps.
With GAP_POLICY='clip' and no Stage 2 options, the original L1-L5 model streams and
energies reproduce the reference harness.
"""
import argparse, importlib.util, json, pathlib, time
from dataclasses import dataclass, field
import numpy as np
from scipy.interpolate import CubicSpline
from pyscf import fci

_HERE = pathlib.Path(__file__).resolve().parent
_PROGRAM_HARNESS = _HERE.parents[1] / 'program' / 'harness'

# ------------------------------------------------------------------ universal functions
_y = np.arange(0, 14, 0.12); _wy = np.full(len(_y), 0.12); _wy[0] = 0.06; _sech2 = 1/np.cosh(_y)**2

def f_plus(sigma):
    """F of the exactly solved two-site bond; accepts complex arguments with a positive real part."""
    x = 0.5*np.asarray(sigma)[..., None]*_sech2
    r = np.sqrt(1+x*x)
    return -4*((x*x/r-0.5*(r-1))*_wy).sum(-1)

_table = json.loads((_PROGRAM_HARNESS/'f_minus.json').read_text())
_spline = CubicSpline(np.log(_table['s']), _table['c'], bc_type='natural')

def f_minus(sigma):
    """Branch for negative response eigenvalues, from the exact two-site, two-orbital SU(4) model."""
    s = np.abs(sigma)
    return _spline(np.log(np.clip(s, _table['s'][0], _table['s'][-1])))*s*s/(1+s)

def f_both(sigma): return np.where(sigma >= 0, f_plus(np.abs(sigma)), f_minus(sigma))
def f_odd(sigma): return np.sign(sigma)*f_plus(np.abs(sigma))
def f_rpa(sigma): return np.log(np.maximum(1+sigma, 1e-9))-sigma

_lu = np.linspace(np.log(1e-4), np.log(1e3), 48); _h = _lu[1]-_lu[0]
OMEGA = np.r_[0, np.exp(_lu)]; WEIGHT = np.r_[1e-4*_h/np.expm1(_h), np.exp(_lu)*_h]/np.pi      # integral dw/(2 pi) over the whole axis

# ------------------------------------------------------------------ models
SHARED_EXCHANGE = False      # set by --shared-exchange
GAP_POLICY = 'clip'           # 'clip' (reference control) or 'shift' (Repair 2)
GAP_DELTA = 2.0e-3            # existing trace floor and Repair 2 target

# Immutable RNG-stream identifiers: adding L2b must not change the L1-L5 model streams.
LAW_IDS = {'L1-bond': 0, 'L2-polar': 1, 'L3-chain': 2, 'L4-poor': 3, 'L4-rich': 4,
           'L5-shell': 5, 'L2b': 6}


def fragments_from_edges(n_sites, edges):
    """Connected components of an explicit site graph; returns fragment_of_site."""
    parent = list(range(n_sites))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a, b in edges:
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[rb] = ra
    roots = {}
    out = np.empty(n_sites, dtype=int)
    for a in range(n_sites):
        r = find(a)
        if r not in roots:
            roots[r] = len(roots)
        out[a] = roots[r]
    return out


def orbital_fragment_ids(model):
    """Fragment id of each orbital from site metadata (one site has one fragment)."""
    nfrag = int(np.max(model.fragment_of_site)) + 1 if len(model.fragment_of_site) else 0
    return np.asarray(model.fragment_of_site, dtype=int)[np.asarray(model.site, dtype=int)]


def transition_fragment_ids(model, occ=None, virt=None):
    """Flattened fragment id for each (i,a) transition; -1 for cross-fragment pairs."""
    occ = model.occ if occ is None else occ
    virt = model.virt if virt is None else virt
    no, nv = occ.shape[1], virt.shape[1]
    # Local orbitals are block local for disconnected fragments; determine the dominant
    # fragment of each column from its site weights.
    def col_frag(C):
        out = np.empty(C.shape[1], dtype=int)
        site_frag = np.asarray(model.fragment_of_site, dtype=int)[np.asarray(model.site, dtype=int)]
        for k in range(C.shape[1]):
            w = C[:, k] ** 2
            sums = np.zeros(int(np.max(site_frag)) + 1) if len(site_frag) else np.zeros(1)
            np.add.at(sums, site_frag, w)
            out[k] = int(np.argmax(sums))
        return out
    fo, fv = col_frag(occ), col_frag(virt)
    ids = np.empty((no, nv), dtype=int)
    for i in range(no):
        for a in range(nv):
            ids[i, a] = fo[i] if fo[i] == fv[a] else -1
    return ids.ravel()

def site_exchange(x, P, site, X, shared=None):
    """one exchange potential per atom: plain average over its orbitals, or average over its shared electrons T = P_AA - P_AA^2"""
    use_shared = SHARED_EXCHANGE if shared is None else bool(shared)
    out = np.empty(len(site))
    for a in set(site.tolist()):
        i = np.where(site == a)[0]; own = P[np.ix_(i, i)]; T = own-own@own; w = np.trace(T)
        out[i] = np.sum(T*X[np.ix_(i, i)])/w if use_shared and w > 1e-6 else x[i].mean()
    return out


def local_potential(h, g, site, P, shared=None):
    """Density-derived local potential W[P] and its exchange pieces."""
    x = np.einsum('prps,rs->p', g, P)
    X = np.einsum('prqs,rs->pq', g, P)
    x = site_exchange(x, P, site, X, shared=shared)
    J = np.einsum('pqrs,rs->pq', g, P)
    return h + 2.0 * J - np.diag(x), x, X, J


@dataclass
class Model:
    h: np.ndarray              # one-electron matrix in orthonormal site orbitals
    g: np.ndarray              # two-electron integrals (pq|rs)
    site: np.ndarray           # atom index of every orbital
    nel: int                   # number of electrons (even)
    info: dict = field(default_factory=dict)
    fragment_of_site: np.ndarray = None
    bond_edges: tuple = ()
    # filled by prepare()
    e_hf: float = 0.; occ: np.ndarray = None; virt: np.ndarray = None; eo: np.ndarray = None; ev: np.ndarray = None
    density: np.ndarray = None   # one-spin density matrix
    gaps: np.ndarray = None    # eps_a - eps_i from the local potential, pair index ia
    exchange: np.ndarray = None  # K_{ia,jb} = (ib|ja)
    direct: np.ndarray = None    # J_{ia,jb} = (ia|jb)
    C: np.ndarray = None         # orthonormal determinant basis, occupied first
    local: np.ndarray = None     # W[P]
    foo: np.ndarray = None       # O^T W O
    fvv: np.ndarray = None       # V^T W V
    raw_gaps: np.ndarray = None  # unclipped transition gaps

    def __post_init__(self):
        ns = int(np.max(self.site)) + 1 if len(self.site) else 0
        if self.fragment_of_site is None:
            self.fragment_of_site = np.zeros(ns, dtype=int)
        else:
            self.fragment_of_site = np.asarray(self.fragment_of_site, dtype=int)
        self.bond_edges = tuple(tuple(e) for e in (self.bond_edges or ()))

    def prepare(self):
        if self.occ is not None and self.density is not None:
            return True
        q = hartree_fock(self.h, self.g, self.nel//2)
        if q is None: return False
        self.e_hf, C, P = q; self.C = C; self.density = P; no = self.nel//2; h, g = self.h, self.g
        local, _, _, _ = local_potential(h, g, self.site, P)
        self.local = local
        O, V = C[:, :no], C[:, no:]
        self.eo, u = np.linalg.eigh(O.T@local@O); self.occ = O@u
        self.ev, u = np.linalg.eigh(V.T@local@V); self.virt = V@u; O, V = self.occ, self.virt; m = no*V.shape[1]
        self.gaps = (self.ev[None]-self.eo[:, None]).ravel(); self.raw_gaps = self.gaps.copy()
        self.foo = O.T@local@O; self.fvv = V.T@local@V
        self.exchange = np.einsum('pqrs,pi,qb,rj,sa->iajb', g, O, V, O, V, optimize=True).reshape(m, m)
        self.direct = np.einsum('pqrs,pi,qa,rj,sb->iajb', g, O, V, O, V, optimize=True).reshape(m, m)
        return True

    def with_orbitals(self, C, shared=None):
        """the same system described by another determinant (first nel/2 columns occupied)"""
        m = Model(self.h, self.g, self.site, self.nel, self.info,
                  fragment_of_site=self.fragment_of_site, bond_edges=self.bond_edges)
        no = self.nel//2; P = m.density = C[:, :no]@C[:, :no].T; m.C = C
        x = np.einsum('prps,rs->p', m.g, P); F = m.h+2*np.einsum('pqrs,rs->pq', m.g, P)
        m.e_hf = float(np.sum(P*(m.h+F-np.einsum('prqs,rs->pq', m.g, P))))
        x = site_exchange(x, P, m.site, np.einsum('prqs,rs->pq', m.g, P), shared=shared); local = F-np.diag(x); m.local = local
        m.eo, u = np.linalg.eigh(C[:, :no].T@local@C[:, :no]); O = m.occ = C[:, :no]@u
        m.ev, u = np.linalg.eigh(C[:, no:].T@local@C[:, no:]); V = m.virt = C[:, no:]@u
        k = no*V.shape[1]; m.gaps = (m.ev[None]-m.eo[:, None]).ravel(); m.raw_gaps = m.gaps.copy()
        m.foo = O.T@local@O; m.fvv = V.T@local@V
        m.exchange = np.einsum('pqrs,pi,qb,rj,sa->iajb', m.g, O, V, O, V, optimize=True).reshape(k, k)
        m.direct = np.einsum('pqrs,pi,qa,rj,sb->iajb', m.g, O, V, O, V, optimize=True).reshape(k, k)
        return m

def relax(model, candidate, maxiter=40):
    """minimise E_HF + E_c over the determinant; starts: Hartree-Fock orbitals and orbitals of the one-electron matrix.  Numerical gradient: for tests only."""
    from scipy.optimize import minimize
    no = model.nel//2; n = len(model.h); best = None
    for C in (np.hstack([model.occ, model.virt]), np.linalg.eigh(model.h)[1]):
        def total(x):
            X = np.zeros((n, n)); X[no:, :no] = x.reshape(n-no, no); X -= X.T; m = model.with_orbitals(C@np.linalg.solve(np.eye(n)-X/2, np.eye(n)+X/2)); return m.e_hf+candidate(m)
        r = minimize(total, 1e-3*np.random.default_rng(0).normal(size=no*(n-no)), method='BFGS', options=dict(maxiter=maxiter, gtol=1e-4, eps=1e-5))
        if best is None or r.fun < best: best = r.fun
    return float(best)-model.e_hf

def hartree_fock(h, g, no):
    """Lowest restricted solution from four starts; Newton steps with a level shift."""
    n = len(h); rng = np.random.default_rng(1); best = None; m = no*(n-no)
    A = 2*g.reshape(n*n, -1)-g.transpose(0, 2, 1, 3).reshape(n*n, -1)
    fock = lambda P: h+(A@P.ravel()).reshape(n, n)
    energy = lambda C: (lambda P: np.sum(P*(h+fock(P))))(C[:, :no]@C[:, :no].T)
    for start in range(4):
        C = np.linalg.eigh(h+(0 if start == 0 else np.diag(rng.uniform(-.5, .5, n)*g.max())))[1]; E = energy(C)
        for _ in range(200):
            O, V = C[:, :no], C[:, no:]; F = fock(O@O.T); G = 4*(O.T@F@V).ravel()
            if abs(G).max() < 1e-9: break
            ov = np.einsum('pqrs,pi,qa,rj,sb->iajb', g, O, V, O, V, optimize=True); oo = np.einsum('pqrs,pi,qj,ra,sb->iajb', g, O, O, V, V, optimize=True)
            H = 4*(np.kron(np.eye(no), V.T@F@V)-np.kron(O.T@F@O, np.eye(n-no)))+4*(4*ov-ov.transpose(0, 3, 2, 1)-oo).reshape(m, m)
            w, U = np.linalg.eigh((H+H.T)/2); shift = 0 if w[0] > 1e-3 else .05-w[0]
            while True:
                x = -(U/(w+shift))@(U.T@G); x *= min(1, .5/abs(x).max()); X = np.zeros((n, n)); X[no:, :no] = x.reshape(no, -1).T; X -= X.T
                C2 = C@np.linalg.solve(np.eye(n)-X/2, np.eye(n)+X/2); E2 = energy(C2)
                if E2 <= E+1e-10 or shift > 1e6: break
                shift = max(4*shift, .1)
            C, E = C2, E2
        else: continue
        if best is None or E < best[0]-1e-9: best = (E, C, C[:, :no]@C[:, :no].T)
    return best

def _hf_energy_from_P(model, P):
    """Restricted HF energy from a one-spin density (matches Model.with_orbitals)."""
    J = np.einsum('pqrs,rs->pq', model.g, P)
    X = np.einsum('prqs,rs->pq', model.g, P)
    return float(np.sum(P * (2.0 * model.h + 2.0 * J - X)))


def repair1_aufbau_scf(model, candidate, shared=None, starts=('hf', 'h'),
                       max_iter=200, tol_p=1e-10, tol_comm=1e-8,
                       tol_e=1e-10, energy_window=5, damp=0.5, use_diis=True):
    """Repair 1 diagnostic: full-matrix Aufbau self-consistency of W[P].

    This is not a variational minimisation of E_HF + E_B and does not guarantee a strictly
    positive gap at an exact degeneracy.  Every requested initial density is run and every
    outcome is returned.
    """
    if model.density is None and not model.prepare():
        return [dict(start='none', converged=False, termination='hf_failed')]
    no = model.nel // 2
    n = len(model.h)
    if starts == ('hf', 'h'):
        hfP = model.density.copy()
        uh = np.linalg.eigh(model.h)[1][:, :no]
        hP = uh @ uh.T
        starts_list = [('hf', hfP), ('h', hP)]
    else:
        starts_list = list(starts)
    records = []
    for start_name, P0 in starts_list:
        P = np.asarray(P0, float).copy()
        hist = []
        energy_hist = []
        converged = False
        termination = 'max_iter'
        residual_p = residual_comm = float('inf')
        iterations = 0
        for it in range(1, max_iter + 1):
            iterations = it
            W, _, _, _ = local_potential(model.h, model.g, model.site, P, shared=shared)
            e_all, U = np.linalg.eigh((W + W.T) / 2.0)
            P_new = U[:, :no] @ U[:, :no].T
            err = P_new - P
            residual_p = float(np.max(np.abs(err)))
            W_new, _, _, _ = local_potential(model.h, model.g, model.site, P_new, shared=shared)
            residual_comm = float(np.max(np.abs(W_new @ P_new - P_new @ W_new)))
            e_new = _hf_energy_from_P(model, P_new)
            energy_hist.append(e_new)
            if len(energy_hist) > energy_window:
                energy_hist.pop(0)
            # Check convergence at the Aufbau density P_new.
            if residual_p < tol_p and residual_comm < tol_comm:
                if len(energy_hist) == energy_window and max(energy_hist) - min(energy_hist) < tol_e:
                    converged = True
                    termination = 'converged'
                    P = P_new
                    break
            # Pulay mixing of output densities; fall back to damping when ill-conditioned.
            hist.append((P_new.copy(), err.ravel()))
            if len(hist) > 8:
                hist.pop(0)
            P_next = None
            if use_diis and len(hist) >= 2:
                k = len(hist)
                B = np.empty((k + 1, k + 1)); B[-1, :] = -1.0; B[:, -1] = -1.0; B[-1, -1] = 0.0
                for i in range(k):
                    for j in range(k):
                        B[i, j] = float(np.dot(hist[i][1], hist[j][1]))
                rhs = np.zeros(k + 1); rhs[-1] = -1.0
                try:
                    c = np.linalg.solve(B, rhs)
                    P_next = sum(c[i] * hist[i][0] for i in range(k))
                except np.linalg.LinAlgError:
                    P_next = None
                if P_next is not None and (not np.all(np.isfinite(P_next)) or
                                           np.max(np.abs(P_next)) > 10.0):
                    P_next = None
            if P_next is None:
                P = (1.0 - damp) * P + damp * P_new
            else:
                P = (1.0 - damp) * P + damp * P_next
        # Evaluate the final determinant using the full eigenvectors of W[P] at the last P.
        W_final, _, _, _ = local_potential(model.h, model.g, model.site, P, shared=shared)
        e_all, U_final = np.linalg.eigh((W_final + W_final.T) / 2.0)
        C_final = U_final
        m_eval = model.with_orbitals(C_final, shared=shared)
        try:
            e_b = float(candidate(m_eval))
        except Exception as exc:  # keep failed evaluations as records
            e_b = float('nan')
            termination += f'; candidate_failed:{exc!r}'
        raw = m_eval.raw_gaps
        records.append(dict(
            start=start_name, converged=bool(converged), termination=termination,
            iterations=int(iterations), residual_p=residual_p, residual_comm=residual_comm,
            energy_hf=float(m_eval.e_hf), energy_B=float(e_b),
            energy_total=float(m_eval.e_hf + e_b),
            min_gap_raw=float(raw.min()) if raw.size else 0.0,
            min_full_local_gap=float(e_all[no] - e_all[no - 1]) if 0 < no < n else 0.0,
            kappa_by_fragment=dict(getattr(m_eval, '_last_gap_diag', {}).get('kappa_by_fragment', {})),
            C=C_final, P=m_eval.density))
    return records


def exact_energy(model):
    """Lowest singlet by full CI."""
    n, k = len(model.h), model.nel//2; s = fci.direct_spin1.FCI(); s.pspace_size = 2000; s.nroots = 12
    e, c = s.kernel(model.h, model.g, n, (k, k)); e = np.atleast_1d(e); c = c if isinstance(c, (list, tuple)) else [c]; ns = fci.cistring.num_strings(n, k)
    return min(x for x, y in zip(e, c) if fci.spin_op.spin_square(np.asarray(y).reshape(ns, -1), n, (k, k))[0] < .1)

def lattice(rng, sites, orbitals=1, extra=0., level=0., spread=.4, nel=None, J=(0., 0.), U=None):
    n = sites*orbitals; site = np.repeat(np.arange(sites), orbitals); h = np.zeros((n, n)); g = np.zeros((n,)*4); hop = lambda: -rng.uniform(.4, 1.6)
    edges = []
    for a in range(sites):
        for b in range(a):
            if a-b == 1 or rng.random() < extra:
                edges.append((a, b))
                if orbitals == 1: h[a, b] = hop()
                else: h[2*a, 2*b] = hop(); h[2*a+1, 2*b+1] = .6*hop(); h[2*a, 2*b+1] = .2*hop()*rng.choice([-1, 1])
    d = rng.uniform(0, level); h = h+h.T+np.diag(rng.uniform(-d, d, sites)[site]); u = (rng.uniform(.5, 10) if U is None else U)*rng.uniform(1-spread, 1+spread, sites); j = rng.uniform(*J)
    for p in range(n):
        g[p, p, p, p] = u[site[p]]
        for q in range(n):
            if p != q and site[p] == site[q]: g[p, p, q, q] = (1-2*j)*u[site[p]]; g[p, q, p, q] = g[p, q, q, p] = j*u[site[p]]
    return Model(h, g, site, int(n if nel is None else nel), dict(U=float(np.mean(u)), J=float(j), level=float(d)),
                 fragment_of_site=fragments_from_edges(sites, edges), bond_edges=tuple(edges))


class L2BGenerationRefusal(RuntimeError):
    """A deterministic L2b model slot could not be made structurally active."""
    def __init__(self, slot, attempts, last_info, reason):
        self.slot = int(slot)
        self.attempts = int(attempts)
        self.last_info = dict(last_info)
        self.reason = str(reason)
        super().__init__(
            f'L2b generator refused slot {self.slot} after {self.attempts} attempts: '
            f'{self.reason}; last={self.last_info}')


def _add_pair_interaction(g, p, q, V, J):
    """Add the eightfold-symmetric direct/exchange interaction between distinct orbitals p, q."""
    for a, b in ((p, q), (q, p)):
        g[a, a, b, b] = V
        g[a, b, a, b] = J
        g[a, b, b, a] = J


def _l2b_one_trial(rng, slot, attempt):
    """One fixed draw of the [sigma_A, lp_A, sigma_B] four-electron model."""
    # The draw order is frozen for L2b ID 6; changes to L1-L5 streams are impossible.
    t = float(rng.uniform(0.60, 1.40))
    eps_mid = float(rng.uniform(-0.50, 0.50))
    polarity = float(rng.uniform(-0.80, 0.80))
    eps_A = eps_mid - 0.5 * polarity
    eps_B = eps_mid + 0.5 * polarity

    U0 = float(rng.uniform(0.50, 1.50))
    U_A = U0 * float(rng.uniform(0.80, 1.20))
    U_B = U0 * float(rng.uniform(0.80, 1.20))
    j = float(rng.uniform(0.05, 0.20))
    U_pb = U0 * float(rng.uniform(0.80, 1.20))
    delta_lp = float(rng.uniform(6.0, 8.0))

    site = np.array([0, 0, 1], dtype=int)
    h = np.zeros((3, 3), dtype=float)
    h[0, 2] = h[2, 0] = -t
    h[0, 0] = eps_A
    h[1, 1] = eps_A - delta_lp
    h[2, 2] = eps_B

    g = np.zeros((3, 3, 3, 3), dtype=float)
    g[0, 0, 0, 0] = U_A
    g[1, 1, 1, 1] = U_A
    g[2, 2, 2, 2] = U_B

    # On-site A sigma/lone-pair coupling and the intended intersite lp_A--sigma_B pair.
    _add_pair_interaction(g, 0, 1, (1.0 - 2.0 * j) * U_A, j * U_A)
    V_pb = (1.0 - 2.0 * j) * U_pb
    J_pb = j * U_pb
    _add_pair_interaction(g, 1, 2, V_pb, J_pb)

    info = dict(
        generator='l2b-active-v2', slot=int(slot), attempt=int(attempt),
        U=float((U_A + U_B + U_pb) / 3.0), J=float(j), level=float(abs(polarity)),
        U0=float(U0), U_A=float(U_A), U_B=float(U_B), U_pb=float(U_pb),
        j=float(j), V_pb=float(V_pb), J_pb=float(J_pb), t=float(t),
        eps_mid=float(eps_mid), polarity=float(polarity),
        eps_A=float(eps_A), eps_B=float(eps_B), delta_lp=float(delta_lp))
    return Model(h, g, site, 4, info,
                 fragment_of_site=np.array([0, 0], dtype=int), bond_edges=((0, 1),))


def _l2b_structure(model, lp_floor=0.90, bond_floor=1.0e-4, flow_floor=1.0e-4):
    """Return a quantitative structural test; no law energy enters this predicate."""
    if model.density is None:
        return False, dict(reason='not_prepared')
    P = np.asarray(model.density, float)
    lp_occ = float(P[1, 1])
    bond_density = float(abs(P[0, 2]))
    L = bond_flow(model)
    flow_norm = float(np.linalg.norm(L))
    ok = (lp_occ >= lp_floor and bond_density >= bond_floor and flow_norm >= flow_floor)
    return ok, dict(lp_occupation=lp_occ, bond_density_abs=bond_density,
                    bond_flow_frobenius=flow_norm,
                    lp_floor=float(lp_floor), bond_floor=float(bond_floor),
                    flow_floor=float(flow_floor), reason='active' if ok else 'inactive')


def lattice_l2b(rng, slot=-1, max_attempts=128):
    """Return one active L2b model or raise a named, auditable refusal.

    The retry sequence consumes only the L2b RNG stream (LAW_IDS['L2b'] == 6).
    It is deterministic for a fixed seed and never depends on candidate, policy or
    exchange-average settings.
    """
    last_info = {}
    for attempt in range(int(max_attempts)):
        m = _l2b_one_trial(rng, slot, attempt)
        last_info = dict(m.info)
        if not m.prepare():
            last_info.update(reason='rhf_prepare_failed')
            continue
        active, diagnostic = _l2b_structure(m)
        m.info['structure'] = diagnostic
        if active:
            # prepare() is idempotent below, so existing callers may keep calling it.
            m.info['accepted'] = True
            return m
        last_info.update(diagnostic)
    raise L2BGenerationRefusal(slot, max_attempts, last_info,
                               'occupied lone pair / bond density / bond-flow criterion failed')


LAWS = {   # name: (statement, generator, number of models, gate in per cent of the missing Hartree-Fock energy)
 'L1-bond':      ('exact for one symmetric two-electron bond at every strength', lambda r: lattice(r, 2, spread=0.), 20, 0.1),
 'L2-polar':     ('correct for one polar two-electron bond, any polarity', lambda r: lattice(r, 2, level=3.), 60, 5),
 'L3-chain':     ('correct for connected bonds, one electron per orbital', lambda r: lattice(r, 4, level=1.5), 40, 10),
 'L4-poor':      ('correct for fewer electrons than orbitals', lambda r: lattice(r, 4, extra=.5, level=1.5, nel=2), 40, 15),
 'L4-rich':      ('correct for more electrons than orbitals', lambda r: lattice(r, 4, extra=.5, level=1.5, nel=6), 40, 15),
 'L5-shell':     ('correct for two active orbitals per atom with Hund exchange', lambda r: lattice(r, 2, orbitals=2, level=1.5, J=(.05, .25)), 40, 15),
 'L2b':          ('polar bond with one extra lone pair on the polar atom, random pair-bond coupling', lattice_l2b, 60, 5),
}

def dispersion_pair(rng):
    """Two unpolar bonds without hopping between them; their dipole fluctuations interact.  Returns (both, first, second)."""
    a, b = lattice(rng, 2, spread=0.), lattice(rng, 2, spread=0.); v = rng.uniform(.05, .3)      # unpolar bonds: the interaction is dispersion only
    h = np.zeros((4, 4)); g = np.zeros((4,)*4); h[:2, :2], h[2:, 2:] = a.h, b.h; g[:2, :2, :2, :2], g[2:, 2:, 2:, 2:] = a.g, b.g
    for i in (0, 1):
        for j in (2, 3): s = v*(1 if i == j-2 else -1); g[i, i, j, j] = g[j, j, i, i] = s; h[i, i] -= s; h[j, j] -= s
    return Model(h, g, np.arange(4), 4, dict(v=v), fragment_of_site=np.array([0, 0, 1, 1], dtype=int)), a, b

# ------------------------------------------------------------------ real molecules in a minimal basis, same interface
MOLECULES = {   # equilibrium geometries (angstrom); every distance is also scaled by 1.3 and 1.7
 'H2': 'H 0 0 0; H 0 0 .741', 'LiH': 'Li 0 0 0; H 0 0 1.595', 'BH': 'B 0 0 0; H 0 0 1.232', 'HF': 'F 0 0 0; H 0 0 .917', 'Li2': 'Li 0 0 0; Li 0 0 2.673', 'LiF': 'Li 0 0 0; F 0 0 1.564',
 'BeO': 'Be 0 0 0; O 0 0 1.331', 'BF': 'B 0 0 0; F 0 0 1.263', 'CO': 'C 0 0 0; O 0 0 1.128', 'N2': 'N 0 0 0; N 0 0 1.098', 'C2': 'C 0 0 0; C 0 0 1.243', 'F2': 'F 0 0 0; F 0 0 1.412',
 'BeH2': 'Be 0 0 0; H 0 0 1.326; H 0 0 -1.326', 'H2O': 'O 0 0 .1173; H 0 .7572 -.4692; H 0 -.7572 -.4692', 'NH3': 'N 0 0 .1165; H 0 .9397 -.2718; H .8138 -.4699 -.2718; H -.8138 -.4699 -.2718',
 'CH4': 'C 0 0 0; H .6276 .6276 .6276; H -.6276 -.6276 .6276; H -.6276 .6276 -.6276; H .6276 -.6276 -.6276', 'HCN': 'C 0 0 -.5; N 0 0 .653; H 0 0 -1.566', 'BH3': 'B 0 0 0; H 0 1.19 0; H 1.0306 -.595 0; H -1.0306 -.595 0',
 'H4 square': 'H 0 0 0; H 1.2 0 0; H 0 1.2 0; H 1.2 1.2 0', 'H3+': 'H 0 0 0; H .87 0 0; H .435 .7534 0', 'H6 ring': '; '.join(f'H {1.0*np.cos(k*np.pi/3):.6f} {1.0*np.sin(k*np.pi/3):.6f} 0' for k in range(6))}
MOLECULE_GATE = 15

def minimal_basis_model(name, scale, fragment_of_site=None, bond_edges=()):
    """frozen core, symmetrically orthogonalised STO-3G orbitals"""
    from pyscf import gto, scf, ao2mo
    atoms = [(a, tuple(scale*x for x in r)) for a, r in gto.format_atom(MOLECULES[name], unit='Ang')]; mol = gto.M(atom=[(a, r) for a, r in atoms], unit='Bohr', basis='sto-3g', charge=int(name.endswith('+')), verbose=0)
    S = mol.intor('int1e_ovlp'); lab = mol.ao_labels(fmt=None); core = np.array([l[1] != 'H' and l[2] == '1s' for l in lab]); hc = scf.hf.get_hcore(mol)
    Cc = np.eye(mol.nao)[:, core]
    if core.any(): Cc = Cc@np.linalg.inv(np.linalg.cholesky(Cc.T@S@Cc)).T
    X = np.eye(mol.nao)[:, ~core]; X = X-Cc@(Cc.T@S@X); e, u = np.linalg.eigh(X.T@S@X); X = X@(u/np.sqrt(e))@u.T; D = 2*Cc@Cc.T; J, K = scf.hf.get_jk(mol, D); n = X.shape[1]
    if fragment_of_site is None:
        fragment_of_site = (fragments_from_edges(mol.natm, bond_edges) if bond_edges
                            else np.zeros(mol.natm, dtype=int))
    if not bond_edges and mol.natm > 1:
        bond_edges = tuple((a, a + 1) for a in range(mol.natm - 1))
    return Model(X.T@(hc+J-K/2)@X, ao2mo.restore(1, ao2mo.kernel(mol, X), n), np.array([l[0] for l in lab])[~core], mol.nelectron-2*int(core.sum()), dict(name=name, scale=scale),
                 fragment_of_site=np.asarray(fragment_of_site, dtype=int), bond_edges=tuple(bond_edges))

# ------------------------------------------------------------------ built-in candidates
def _active_transition_mask(K, J, kind):
    if kind == 'spin':
        M = K
        return np.any(M != 0.0, axis=1) | np.any(M != 0.0, axis=0)
    C = 2.0 * J - K
    return np.any((K != 0.0) | (C != 0.0), axis=1) | np.any((K != 0.0) | (C != 0.0), axis=0)


def candidate_gaps(model, K, J, kind, policy=None):
    """Transition gaps for trace under the clipping control or Repair 2.

    In shift mode, active intrafragment transitions receive one common shift per connected
    fragment: kappa_f = max(0, delta - d_min,f).  Structurally uncoupled transitions are not
    part of the minimum.  Cross-fragment transitions (fragment id -1) are not shifted; the
    owner rule for them is still open, so they are counted in the diagnostics.
    """
    policy = GAP_POLICY if policy is None else policy
    raw = np.asarray(model.gaps, float)
    if policy == 'clip':
        diag = dict(policy='clip', raw_min=float(raw.min()) if raw.size else 0.0,
                    kappa_by_fragment={}, active_count=int(raw.size),
                    cross_fragment_active=0)
        model._last_gap_diag = diag
        return np.maximum(raw, GAP_DELTA), diag
    if policy != 'shift':
        raise ValueError(f'unknown gap policy {policy!r}')
    active = _active_transition_mask(K, J, kind)
    frag_ids = transition_fragment_ids(model)
    shifted = raw.copy()
    kappas = {}
    for f in sorted(set(frag_ids[active & (frag_ids >= 0)].tolist())):
        m = active & (frag_ids == f)
        dmin = float(raw[m].min())
        kappa = max(0.0, GAP_DELTA - dmin)
        shifted[m] += kappa
        kappas[str(int(f))] = float(kappa)
        if shifted[m].min() < GAP_DELTA - 1e-12:
            raise RuntimeError('fragment gap shift failed to reach GAP_DELTA')
    cross = int(np.sum(active & (frag_ids < 0)))
    d = np.maximum(shifted, GAP_DELTA)
    diag = dict(policy='shift', raw_min=float(raw.min()) if raw.size else 0.0,
                shifted_min=float(shifted[active].min()) if np.any(active) else 0.0,
                kappa_by_fragment=kappas, active_count=int(np.sum(active)),
                cross_fragment_active=cross)
    model._last_gap_diag = diag
    return d, diag


def trace(model, matrix, f, transform=None, gaps=None):
    """integral dw/2pi of Tr f(g^1/2 M g^1/2), g = 2D/(D^2+w^2)"""
    M = matrix if transform is None else transform@matrix@transform; M = (M+M.T)/2
    d = np.maximum(model.gaps if gaps is None else gaps, GAP_DELTA); t = 0.
    for u, w in zip(OMEGA, WEIGHT): q = np.sqrt(2*d/(d*d+u*u)); t += w*f(np.linalg.eigvalsh(q[:, None]*M*q)).sum()
    return float(t)

def sharing(model, power=1):
    """W^1/2 with w(s) = [1-(1-2s)^(2 power)]/2 summed over atoms; power 1 is the number fluctuation"""
    root = lambda A: (lambda e, u: (u*np.sqrt(np.maximum(e, 0)))@u.T)(*np.linalg.eigh(A)); out = []
    for C in (model.occ, model.virt):
        W = 0
        for a in set(model.site): f = model.site == a; s, u = np.linalg.eigh(C[f].T@C[f]); W = W+(u*(1-(1-2*np.clip(s, 0, 1))**(2*power))/2)@u.T
        out.append(root(W))
    return np.kron(*out)

def bond_flow(model, floor=1e-7):
    """Vertex factors of the bond-flow weight, one symmetric matrix per atom (assembled block-diagonal).

    P is the one-spin density matrix, P_AB its block between atoms A and B.
      T_A  = P_AA - P_AA^2                      electrons of A that are shared (zero for a lone pair or an empty orbital)
      Q_A  = sum_B P_AB P_BB P_BA               filling of the partners, weighted by the bond
      nu_A = [P_AA + T_A^-1/2 Q_A T_A^-1/2]/2   filling averaged over the orbital and its bond partners
      L_A  = [4 nu_A (1 - nu_A)]^1/4            on the shared subspace, zero elsewhere
    A polar bond between two atoms has nu = 1/2 and full weight; an atom without bonds has none."""
    P = model.density; L = np.zeros_like(P); atoms = sorted(set(model.site))
    for a in atoms:
        A = model.site == a; PA = P[np.ix_(A, A)]; T = PA-PA@PA; Q = np.zeros_like(PA)
        for b in atoms:
            if b != a: B = model.site == b; Q += P[np.ix_(A, B)]@P[np.ix_(B, B)]@P[np.ix_(B, A)]
        t, u = np.linalg.eigh((T+T.T)/2); keep = t > floor; u, t = u[:, keep], t[keep]; r = u/np.sqrt(t)
        nu = .5*(u.T@PA@u+r.T@Q@r); e, v = np.linalg.eigh((nu+nu.T)/2); e = np.clip(e, 0, 1); X = u@v; L[np.ix_(A, A)] = (X*(4*e*(1-e))**.25)@X.T
    return L

def weighted_pairs(model):
    """exchange and direct pair matrices with the bond-flow factor on every leg"""
    L = bond_flow(model); O, V = L@model.occ, L@model.virt; m = len(model.gaps)
    return (np.einsum('pqrs,pi,qb,rj,sa->iajb', model.g, O, V, O, V, optimize=True).reshape(m, m), np.einsum('pqrs,pi,qa,rj,sb->iajb', model.g, O, V, O, V, optimize=True).reshape(m, m))

def flow_spin(m, policy=None):
    K = weighted_pairs(m)[0]
    d, _ = candidate_gaps(m, K, None, 'spin', policy=policy)
    return trace(m, K, f_odd, gaps=d)

def flow_two_channel(m, policy=None):
    K, J = weighted_pairs(m)
    d, _ = candidate_gaps(m, K, J, 'two_channel', policy=policy)
    return .75*trace(m, K, f_both, gaps=d)+.25*trace(m, 2*J-K, f_both, gaps=d)

def spin_channel_weighted(m): return trace(m, m.exchange, f_odd, sharing(m, 1))
def spin_channel_sharp(m): return trace(m, m.exchange, f_odd, sharing(m, 4))
def spin_channel(m): return trace(m, m.exchange, f_odd)
def two_channel(m): return .75*trace(m, m.exchange, f_both)+.25*trace(m, 2*m.direct-m.exchange, f_both)
def charge_rpa(m): return .5*trace(m, 2*m.direct, f_rpa)
def pair_channel(m):
    """the same F in the particle-particle channel; on-site interaction only"""
    n = len(m.h); U = np.einsum('pppp->p', m.g); x = np.diag(m.occ@m.occ.T); f = m.h+np.diag(U*x); O, V = m.occ, m.virt; eo, ev = np.diag(O.T@f@O), np.diag(V.T@f@V); mu = (eo.max()+ev.min())/2
    A = np.einsum('xa,xb->xab', V, V).reshape(n, -1); B = np.einsum('xi,xj->xij', O, O).reshape(n, -1); da = np.maximum((ev[:, None]+ev[None]).ravel()-2*mu, 2e-3); di = np.maximum(2*mu-(eo[:, None]+eo[None]).ravel(), 2e-3); s = np.sqrt(U); t = 0.
    for u, w in zip(OMEGA, WEIGHT): t += w*f_plus(np.linalg.eigvals(s[:, None]*((A/(da-1j*u))@A.T+(B/(di+1j*u))@B.T)*s)).sum().real
    return float(t)
CANDIDATES = {k: v for k, v in globals().items() if k in ('flow_spin', 'flow_two_channel', 'spin_channel_weighted', 'spin_channel_sharp', 'spin_channel', 'two_channel', 'charge_rpa', 'pair_channel')}

# ------------------------------------------------------------------ runner
def test_law(name, candidate, seed, scale=1.):
    text, make, count, gate = LAWS[name]
    if name not in LAW_IDS:
        raise KeyError(f'law {name!r} has no immutable stream id')
    rng = np.random.default_rng([seed, LAW_IDS[name]])
    rows, details = [], []
    skipped = refused = candidate_failed = 0
    requested = max(4, int(count * scale))

    for slot in range(requested):
        try:
            m = make(rng, slot=slot) if name == 'L2b' else make(rng)
        except L2BGenerationRefusal as exc:
            refused += 1
            details.append(dict(ok=False, refused=True, slot=slot,
                                attempts=exc.attempts, reason=exc.reason,
                                last_info=exc.last_info))
            continue

        if not m.prepare():
            skipped += 1
            if name == 'L2b':
                refused += 1
                details.append(dict(ok=False, refused=True, slot=slot,
                                    reason='accepted L2b model failed second prepare'))
            continue

        e_fci = exact_energy(m)
        try:
            e_b = float(candidate(m))
        except Exception as exc:
            candidate_failed += 1
            details.append(dict(ok=False, candidate_failed=True, slot=slot,
                                error=repr(exc), info=dict(m.info)))
            continue

        diag = dict(getattr(m, '_last_gap_diag', {}))
        raw = np.asarray(m.raw_gaps, float)
        missing = float(m.e_hf - e_fci)
        rows.append([missing, e_b, m.info.get('U', 0.0),
                     m.info.get('level', 0.0), m.info.get('J', 0.0)])
        detail = dict(ok=True, slot=slot, E_HF=float(m.e_hf), E_FCI=float(e_fci),
                      E_B=float(e_b), E_total=float(m.e_hf + e_b),
                      missing_HF=missing,
                      min_gap_raw=float(raw.min()) if raw.size else 0.0,
                      gap_diag=diag, info=dict(m.info))
        if name == 'L2b':
            active, structural = _l2b_structure(m)
            detail['structure'] = structural
            if not active:
                # This is an internal invariant failure, not another filtered row.
                refused += 1
                detail['ok'] = False
                detail['refused'] = True
        details.append(detail)

    complete = (len(rows) == requested and refused == 0 and skipped == 0
                and candidate_failed == 0)
    if not complete or not rows:
        return dict(law=name, statement=text, requested=requested, models=len(rows),
                    skipped=skipped, refused=refused, candidate_failed=candidate_failed,
                    gate_blocked=True, gate_pass=False, error_percent=float('nan'),
                    bias_percent=float('nan'), worst_percent=float('nan'),
                    median_relative_percent=float('nan'), gate_percent=gate,
                    rows=rows, details=details)

    r = np.asarray(rows, float)
    missing = r[:, 0]
    error = r[:, 0] + r[:, 1]
    mean_missing = float(missing.mean())
    return dict(law=name, statement=text, requested=requested, models=len(rows),
                skipped=skipped, refused=refused, candidate_failed=candidate_failed,
                gate_blocked=False,
                error_percent=float(100.0 * np.abs(error).mean() / mean_missing),
                bias_percent=float(100.0 * error.mean() / mean_missing),
                worst_percent=float(100.0 * np.abs(error).max() / mean_missing),
                median_relative_percent=float(100.0 * np.median(
                    np.abs(error) / np.maximum(missing, 1e-9))),
                gate_percent=gate, gate_pass=bool(
                    100.0 * np.abs(error).mean() / mean_missing <= gate),
                rows=rows, details=details)

def test_dispersion(candidate, seed, scale=1.):
    rng = np.random.default_rng([seed, 77]); X = C = 0.; ratios = []
    while len(ratios) < max(4, int(30*scale)):
        ms = dispersion_pair(rng)
        if not all(m.prepare() for m in ms): continue
        apart = np.r_[np.diag(ms[1].density), np.diag(ms[2].density)]
        if abs(np.diag(ms[0].density)-apart).max() > .05: continue      # the coupling switched the Hartree-Fock state: not a weak interaction
        x = [exact_energy(m)-m.e_hf for m in ms]; c = [candidate(m) for m in ms]; dx, dc = x[0]-x[1]-x[2], c[0]-c[1]-c[2]; X += dx; C += dc; ratios.append(dc/dx)
    return dict(law='L6-dispersion', statement='correct correlation part of the interaction between separate systems', models=len(ratios), error_percent=float(100*abs(C/X-1)), bias_percent=float(100*(1-C/X)), worst_percent=float(100*max(abs(np.array(ratios)-1))), median_relative_percent=float(100*np.median(abs(np.array(ratios)-1))), gate_percent=15, rows=np.round(ratios, 4).tolist())

def test_molecules(candidate, cache='molecules-fci.json'):
    """error in kcal/mol for every molecule and distance, and in per cent of the missing Hartree-Fock energy"""
    ref_path = _PROGRAM_HARNESS / cache
    out_path = _HERE / cache
    if ref_path.exists():
        known = json.loads(ref_path.read_text())
    elif out_path.exists():
        known = json.loads(out_path.read_text())
    else:
        known = {}
    rows = []
    for name in MOLECULES:
        for scale in (1., 1.3, 1.7):
            m = minimal_basis_model(name, scale)
            if not m.prepare(): continue
            key = f'{name} x{scale}'
            if key not in known:
                known[key] = exact_energy_large(m)
                out_path.write_text(json.dumps(known, indent=1))
            rows.append([key, 627.5095*(m.e_hf-known[key]), 627.5095*(m.e_hf+candidate(m)-known[key]), float(m.gaps.min())])
    miss = np.array([r[1] for r in rows]); err = np.array([r[2] for r in rows])
    return dict(law='L7-molecules', statement='minimal-basis molecules against full CI, three distances each', models=len(rows), error_percent=float(100*abs(err).mean()/miss.mean()), bias_percent=float(100*err.mean()/miss.mean()), worst_percent=float(100*abs(err).max()/miss.mean()), median_relative_percent=float(100*np.median(abs(err)/miss)), mae_kcal=float(abs(err).mean()), gate_percent=MOLECULE_GATE, rows=rows)

def exact_energy_large(m):
    n, k = len(m.h), m.nel//2; s = fci.direct_spin0.FCI(); s.max_cycle = 400; s.conv_tol = 1e-9; s.nroots = 1; s.pspace_size = 800; C = np.hstack([m.occ, m.virt])
    from pyscf import ao2mo
    return float(s.kernel(C.T@m.h@C, ao2mo.restore(8, ao2mo.kernel(ao2mo.restore(8, m.g, n), C), n), n, (k, k))[0])

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--candidate', default='spin_channel'); p.add_argument('--seed', type=int, default=1); p.add_argument('--laws', default='all'); p.add_argument('--scale', type=float, default=1.); p.add_argument('--list', action='store_true'); p.add_argument('--relax', action='store_true', help='optimise the orbitals for the total energy (slow)'); p.add_argument('--shared-exchange', action='store_true', help='gaps from the exchange potential of the shared electrons'); p.add_argument('--gap-policy', choices=('clip', 'shift'), default='clip', help='gap rule: clip is the reference control, shift is Repair 2'); p.add_argument('--repair1', action='store_true', help='use the full-matrix Aufbau SCF diagnostic'); a = p.parse_args(); SHARED_EXCHANGE = a.shared_exchange; GAP_POLICY = a.gap_policy
    if a.list: print('candidates:', *CANDIDATES); [print(f'{k:13s} {v[0]}') for k, v in LAWS.items()]; raise SystemExit
    if ':' in a.candidate:
        path, name = a.candidate.rsplit(':', 1); spec = importlib.util.spec_from_file_location('candidate', path); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); fn = getattr(mod, name)
    else: name, fn = a.candidate, CANDIDATES[a.candidate]
    if a.repair1:
        bare = fn
        def fn_repair1(m, bare=bare):
            recs = repair1_aufbau_scf(m, bare, shared=SHARED_EXCHANGE)
            # Report the first converged record, or the first record if none converged.
            good = [r for r in recs if r.get('converged')]
            r = good[0] if good else recs[0]
            if not np.isfinite(r.get('energy_B', float('nan'))):
                raise RuntimeError(r.get('termination', 'repair1 failed'))
            m._repair1_records = recs
            return float(r['energy_B'])
        fn = fn_repair1; name += '-repair1'
    if a.relax: bare = fn; fn = lambda m: relax(m, bare); name += '-relaxed'
    if a.shared_exchange: name += '-shared'
    if a.gap_policy != 'clip': name += '-' + a.gap_policy
    t0 = time.time(); out = []; chosen = list(LAWS)+['L6-dispersion', 'L7-molecules'] if a.laws == 'all' else a.laws.split(',')
    print(f'candidate {name}, seed {a.seed} ({"FINAL TEST" if a.seed >= 1000 else "design set"}); errors in per cent of the energy missing in Hartree-Fock\n{"law":14s}{"models":>7s}{"error":>8s}{"bias":>8s}{"median":>8s}{"worst":>8s}{"gate":>7s}')
    for law in chosen:
        r = test_dispersion(fn, a.seed, a.scale) if law.startswith('L6') else test_molecules(fn) if law.startswith('L7') else test_law(law, fn, a.seed, a.scale); r['pass'] = r['error_percent'] <= r['gate_percent']; out.append(r)
        print(f"{law:14s}{r['models']:7d}{r['error_percent']:8.1f}{r['bias_percent']:+8.1f}{r['median_relative_percent']:8.1f}{r['worst_percent']:8.0f}{r['gate_percent']:7.1f}  {'pass' if r['pass'] else 'FAIL'}", flush=True)
    fn_out = f'laws-{name}-{a.seed}.json'; pathlib.Path(fn_out).write_text(json.dumps(dict(candidate=name, seed=a.seed, scale=a.scale, seconds=round(time.time()-t0), results=out))); print('written', fn_out)
