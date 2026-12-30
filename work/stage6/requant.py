"""Requantised Kohn-Sham with current-weighted rotations and an optional energy weight.

Based on the supplied probes `program/probes/bc_requant.py` (spectrum) and
`bc_requant2.py` (static screening by the inactive electrons, spin-free design,
automatic active space).  Additions:

* mode='current': the active-orbital rotations are exp(kappa) with kappa Gaussian
  and covariance proportional to the overlap of orbital currents
  M_{pq,rs} = int (phi_p grad phi_q - phi_q grad phi_p).(phi_r grad phi_s - phi_s grad phi_r) dr,
  sampled with scrambled Sobol points; occupation patterns cycle over all
  subsets of the requested size (as in `r3_c_local.py`).
* eps: the least-squares fit of the determinant energies is weighted by
  exp(-(E - E_min)/eps), E the fitted (screened) determinant energy.

mode='haar' reproduces the uniform-rotation sampler of `bc_requant2.py`.
prepare() builds the active-space data once; evaluate() samples and fits for a
given number of points and seed, so several sample sizes reuse the setup.
"""
import itertools
import numpy as np
from pyscf import gto, scf, dft, ao2mo, fci
from scipy.linalg import expm
from scipy.stats import qmc, norm

HA = 27.2114
SC = 20.0
MAX_DENSE_FCI = 20000


def spinfree_design(k, Ds):
    iu = np.triu_indices(k)
    f = np.where(iu[0] == iu[1], 1, 2)
    npq = len(f)
    il = np.triu_indices(npq)
    rows = []
    for Da, Db in Ds:
        Dt = Da + Db
        G = np.einsum('pq,rs->pqrs', Dt, Dt)
        for d in (Da, Db):
            G = G - .5*(np.einsum('ps,rq->pqrs', d, d) + np.einsum('qs,rp->pqrs', d, d))
        g2 = .5*G[iu[0], iu[1]][:, iu[0], iu[1]]*np.outer(f, f)
        rows.append(np.concatenate([[1.], Dt[iu]*f, g2[il]*np.where(il[0] == il[1], 1, 2)]))
    return np.array(rows), iu, il, npq


def unpack(sol, k, iu, il, npq):
    h = np.zeros((k, k))
    h[iu] = sol[1:1+npq]
    h = h + h.T - np.diag(np.diag(h))
    gg = np.zeros((npq, npq))
    gg[il] = sol[1+npq:]
    gg = gg + gg.T - np.diag(np.diag(gg))
    ix = np.zeros((k, k), int)
    ix[iu] = range(npq)
    ix = np.maximum(ix, ix.T)
    return h, gg[ix][:, :, ix]


def fci_states(ec, h, g, k, nel, nroots=10, detail=False):
    """Spin-free FCI spectrum of the fitted operator.

    Returns a list of dicts with energy e, multiplicity mult, the weights w of
    determinants with 0, 1, 2 spin orbitals outside the reference string, and (if
    detail) the CI coefficient matrix c and the string list st."""
    na, nb = nel//2, nel - nel//2
    ndet = fci.cistring.num_strings(k, na)*fci.cistring.num_strings(k, nb)
    if ndet > MAX_DENSE_FCI:
        # pspace would silently keep only its lowest determinants.
        raise ValueError(f'{ndet} determinants; the dense solver takes at most {MAX_DENSE_FCI}')
    H = fci.direct_spin1.pspace(h, g, k, (na, nb), np=100000)[1]
    e, U = np.linalg.eigh(H)
    out = []
    dima = fci.cistring.num_strings(k, na)
    dimb = fci.cistring.num_strings(k, nb)
    addr = fci.direct_spin1.pspace(h, g, k, (na, nb), np=100000)[0]
    sta = fci.cistring.make_strings(range(k), na)
    stb = fci.cistring.make_strings(range(k), nb)
    refa = int(sta[0])
    refb = int(stb[0])
    nxa = np.array([bin(int(x) & ~refa).count('1') for x in sta])
    nxb = np.array([bin(int(x) & ~refb).count('1') for x in stb])
    R = nxa[:, None] + nxb[None, :]
    for i in range(min(nroots, len(e))):
        c = np.zeros((dima, dimb))
        aa, bb = addr if isinstance(addr, tuple) else divmod(addr, dimb)
        c[aa, bb] = U[:, i]
        ss = fci.spin_op.spin_square0(c, k, (na, nb))[0]
        row = dict(e=float(ec + e[i]), mult=int(round(np.sqrt(1 + 4*abs(ss)))),
                   w=[float((c[R == j]**2).sum()) for j in range(3)])
        if detail:
            row.update(c=c, st=(sta, stb), Rmax=int(R.max()))
        out.append(row)
    return out


def spectrum(ec, h, g, k, nel, nroots=10):
    return fci_states(ec, h, g, k, nel, nroots, detail=False)


def ridge_metric(k, metric):
    """Weights of the squared parameters in the ridge penalty, constant first.

    'parameter' weights every independent parameter by one. The penalty then
    depends on the choice of the active orbitals, because h_pq with p < q stands
    for two matrix elements. 'orbital' weights each parameter by the number of
    elements of h and g that it fills, so the penalty is ||dh||^2 + ||dg||^2,
    which no rotation of the active orbitals changes."""
    iu = np.triu_indices(k)
    f = np.where(iu[0] == iu[1], 1.0, 2.0)
    il = np.triu_indices(len(f))
    if metric == 'orbital':
        two = np.outer(f, f)[il]*np.where(il[0] == il[1], 1.0, 2.0)
        return np.concatenate([[0.0], f, two])
    if metric == 'parameter':
        return np.concatenate([[0.0], np.ones(len(f) + len(il[0]))])
    raise ValueError(f'unknown ridge metric {metric!r}')


def orbit_fit(ctx, ns, seed, sigma=3.0, delta=1e-3, ridge=1e-3, eps=None,
              nstates=12, sym=None, symmetrize=True, detail=False, return_Ds=False,
              workers=1, metric='parameter'):
    """Orbit sampling and the ridge fit of the correction Delta H.

    Rotates only the reference determinant, alpha and beta spins independently, with
    kappa covariance sigma^2 M (M + delta)^-1.  The prior H0 is (h1, gJ) (bare active
    Coulomb integrals in the core mean field); Delta H is fitted to the screened DFA
    determinant energies minus the prior, with a ridge lambda on the mean-square
    normalised design matrix (constant unpenalised).  If ``sym`` (list of k x k
    matrices of the point group in the active orbitals) is given and symmetrize is
    true, the fitted (h, g) is averaged over the group."""
    k, nel, iu = ctx['k'], ctx['nel'], ctx['iu']
    ni, xc, wt = ctx['ni'], ctx['xc'], ctx['wt']
    pr, PP, rc = ctx['pr'], ctx['PP'], ctx['rc']
    h1, gJ, gK = ctx['h1'], ctx['gJ'], ctx['gK']
    x, u = np.linalg.eigh(ctx['M'])
    xp = np.maximum(x, 0)
    S = (u*(sigma*np.sqrt(xp/(xp + delta))))@u.T
    Z = norm.ppf(np.clip(qmc.Sobol(2*len(pr), scramble=True, seed=seed).random(ns),
                         1e-9, 1-1e-9))
    n = nel//2
    screen = ctx['screen']
    Xc, Xs, D0 = ctx.get('Xc'), ctx.get('Xs'), ctx['D0']
    try:
        import fastxc
        xc_fun = fastxc.xc_energy_density
    except ImportError:
        xc_fun = None

    def one_sample(s):
        z = Z[s]
        Qa = rot_current(z[:len(pr)], k, pr, S, 1.0)[:, :n]
        Qb = rot_current(z[len(pr):], k, pr, S, 1.0)[:, :n]
        Da, Db = Qa@Qa.T, Qb@Qb.T
        D = (Da, Db)
        Dt = Da + Db
        J = .5*np.einsum('pqrs,pq,rs', gJ, Dt, Dt)
        hh = np.sum(h1*Dt)
        r = np.array([rc + np.tensordot(d[iu], PP, 1) for d in D])
        if xc_fun is not None:
            try:
                ex = xc_fun(xc, r)
            except ValueError:
                ex = ni.eval_xc_eff(xc, r, deriv=0, xctype='GGA')[0]*(r[0, 0]+r[1, 0])
        else:
            ex = ni.eval_xc_eff(xc, r, deriv=0, xctype='GGA')[0]*(r[0, 0]+r[1, 0])
        e = hh + J - .5*sum(np.einsum('prqs,pq,rs', gK, d, d) for d in D) \
            + float((ex*wt).sum())
        if screen:
            c = ((Da + Db)/2 - D0)[iu]
            ss = ((Da - Db)/2)[iu]
            e += -2*(c@Xc@c + ss@Xs@ss)
        ps_ = hh + J - .5*sum(np.einsum('prqs,pq,rs', gJ, d, d) for d in D)
        return Da, Db, e, ps_

    if int(workers) > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=int(workers)) as ex:
            vals = list(ex.map(one_sample, range(ns)))
    else:
        vals = [one_sample(s) for s in range(ns)]
    Ds = [(Da, Db) for Da, Db, e, ps_ in vals]
    b = np.array([e for Da, Db, e, ps_ in vals], dtype=float)
    p = np.array([ps_ for Da, Db, e, ps_ in vals], dtype=float)
    A, iu2, il, npq = spinfree_design(k, Ds)
    w = np.ones(ns) if eps is None else np.exp(-(b - b.min())/eps)
    sw = np.sqrt(w)
    nrm = np.sqrt(w.sum())
    Aw = A*sw[:, None]/nrm
    bw = (b - p)*sw/nrm
    G = Aw.T@Aw
    Rm = np.diag(ridge*ridge_metric(k, metric))
    sol = np.linalg.solve(G + Rm + 1e-14*np.eye(len(G)), Aw.T@bw)
    rms = np.sqrt((w*(A@sol - b + p)**2).sum()/w.sum())
    dh, dg = unpack(sol, k, iu2, il, npq)
    h = h1 + dh
    g = gJ + dg
    if symmetrize and sym is not None:
        h, g = symmetrize_operator(h, g, sym)
    sp = fci_states(ctx['ecore'] + sol[0], h, g, k, nel, nstates, detail=detail)
    out = dict(rms=float(rms*HA), sol=sol, h=h, g=g, spectrum=sp, nel=nel, k=k,
               e_const=float(ctx['ecore'] + sol[0]), act=list(ctx['act']),
               seed=seed, ns=ns, sigma=sigma, delta=delta, ridge=ridge,
               ridge_metric=metric)
    if return_Ds:
        out['Ds'] = Ds
        out['b'] = b
    return out


def symmetrize_operator(h, g, sym):
    """Average (h, g) over a list of orthogonal active-orbital group matrices."""
    if sym is None or len(sym) <= 1:
        return h, g
    G = len(sym)
    hs = np.zeros_like(h)
    gs = np.zeros_like(g)
    for U in sym:
        hs += U.T@h@U
        gs += np.einsum('ap,bq,cr,ds,abcd->pqrs', U, U, U, U, g, optimize=True)
    return hs/G, gs/G


def _root_clusters(energies, delta):
    """Return contiguous root clusters [(start, end, gap_to_previous), ...]."""
    e = np.asarray(energies, float)
    out = []
    start = 0
    for i in range(1, len(e)):
        if e[i] - e[i-1] > delta:
            out.append(dict(start=start, end=i, min=float(e[start]),
                            max=float(e[i-1]), gap=float(e[i] - e[i-1])))
            start = i
    if len(e):
        out.append(dict(start=start, end=len(e), min=float(e[start]),
                        max=float(e[-1]), gap=None))
    return out


def _closed_prefix(energies, nominal, delta):
    """Number of roots to include when complete clusters intersecting nominal close."""
    clusters = _root_clusters(energies, delta)
    used = 0
    for c in clusters:
        if c['start'] < nominal:
            used = max(used, c['end'])
    if len(energies) and used == len(energies) and any(c['start'] < nominal for c in clusters):
        # The boundary cluster touches the end of the requested list; caller must
        # request more roots to prove closure.
        return used, True, clusters
    return used, False, clusters


def _orthonormal_cluster(vectors, tol=1e-8):
    """Orthonormal basis of the span of TDA transition vectors in one cluster.

    The projector sum over a complete degenerate root subspace is invariant to
    the arbitrary eigenvector basis returned by the iterative eigensolver; using
    an SVD basis removes that basis dependence and exposes rank deficiency.
    """
    if not vectors:
        return [], []
    shape = np.asarray(vectors[0]).shape
    M = np.array([np.asarray(x, float).reshape(-1) for x in vectors])
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    if len(s) == 0 or s[0] <= 0.0:
        return [], []
    keep = int((s > tol * s[0]).sum())
    basis = [Vt[r].reshape(shape) for r in range(keep)]
    return basis, s.tolist()


def _select_weight_clusters(weights_desc, tau, delta_w):
    """Threshold a descending weight spectrum with complete tie clusters.

    Returns (n_include, clusters).  A whole cluster is included when its largest
    eigenvalue is strictly above ``tau`` and excluded when its largest value is
    at or below ``tau``; ties within ``delta_w`` are never split.
    """
    w = np.asarray(weights_desc, float)
    clusters = []
    i = 0
    n_inc = 0
    while i < len(w):
        j = i + 1
        while j < len(w) and (w[i] - w[j]) <= delta_w:
            j += 1
        maxw = float(w[i])
        minw = float(w[j-1])
        include = bool(maxw > tau)
        clusters.append(dict(start=i, end=j, max=maxw, min=minw,
                             spread=float(maxw - minw), include=include))
        if include:
            n_inc = j
        i = j
    return n_inc, clusters


def _ks_det_energies(ks, mol, hcore, P_list):
    """Electronic Kohn-Sham energies of closed-shell determinants P_sigma.

    Batches the Coulomb and range-separated exchange contractions over all
    determinant densities in one VHF pass and evaluates the semilocal XC energy
    on the grid per determinant.  Equivalent to ks.energy_elec(ks, [P, P],
    ks.get_veff(mol, [P, P])) for every P, without recomputing the four-centre
    integrals for each determinant.
    """
    ni = ks._numint
    dms = np.array([np.array([P, P]) for P in P_list])
    dm_tot = dms[:, 0] + dms[:, 1]
    J = np.asarray(ks.get_j(mol, dm_tot, hermi=1))
    omega, alpha, hyb = ni.rsh_and_hybrid_coeff(ks.xc)
    K = None
    if omega == 0:
        if hyb != 0:
            K = ks.get_k(mol, dms, hermi=1, omega=0) * hyb
    else:
        if alpha == 0:
            if hyb != 0:
                K = ks.get_k(mol, dms, hermi=1, omega=-omega) * hyb
        elif hyb == 0:
            K = ks.get_k(mol, dms, hermi=1, omega=omega) * alpha
        else:
            K = (ks.get_k(mol, dms, hermi=1, omega=0) * hyb +
                 ks.get_k(mol, dms, hermi=1, omega=omega) * (alpha - hyb))
    e1 = np.einsum('nij,ji->n', dm_tot, hcore).real
    ecoul = 0.5 * np.einsum('nij,nji->n', dm_tot, J).real
    exc = np.array([ni.nr_uks(mol, ks.grids, ks.xc, dms[n])[1]
                    for n in range(len(P_list))])
    if K is not None:
        K = np.asarray(K)
        exc = exc - 0.5 * (
            np.einsum('nij,nji->n', dms[:, 0], K[:, 0]).real +
            np.einsum('nij,nji->n', dms[:, 1], K[:, 1]).real)
    return e1 + ecoul + exc


def rule_u(m, no, win=5.0, nlow=2, thr=0.12, nst=6, ddeg=0.02,
           delta_w=1e-3, pool_thr=0.02, max_o=6, max_v=7,
           kmax=None, kmax_action='accept', max_root_request=80,
           sym_closure=False, tau_sym=1e-6, symmetry=None):
    """Rule U active orbital selection with complete degeneracy closure.

    Weight matrix = NTO average of the lowest ``nlow`` triplet and singlet TDA
    roots (complete degenerate clusters) plus the projector on every orbital used
    by a Kohn-Sham double excitation i^2 -> a^2 within ``win`` eV of the lowest
    one (complete energy clusters at the window boundary).  The double scan uses
    a pool of NTOs with weight above ``pool_thr`` (complete weight-tie clusters).
    ``ddeg`` is the declared root-cluster tolerance delta_E (eV); ``delta_w`` is
    the weight-eigenvalue tie tolerance.  TDA roots are requested with lookahead
    and the request is enlarged until the boundary cluster of the nominal
    ``nst`` window is proved complete.  ``kmax`` is a soft active-dimension cap:
    the default accepts a larger closed space and records it; ``kmax_action=
    'refuse'`` raises the named refusal ACTIVE_SPACE_EXCEEDS_KMAX_AFTER_DEGENERACY_CLOSURE.

    If ``sym_closure`` is true, the selected active occupied and virtual
    subspaces are closed under the point-group orbit (using ``symmetry`` ops or
    the geometry's detected group) before semicanonicalisation.
    Returns (C, moe, act, nel, k, info); the columns of C are ordered
    [inactive occupied, active occupied, active virtual, inactive virtual],
    each block semicanonical in the Fock matrix of the reference."""
    from pyscf import scf as _scf
    mol = m.mol
    C0 = m.mo_coeff
    nv = C0.shape[1] - no
    Wo = np.zeros((no, no))
    Wv = np.zeros((nv, nv))
    Po = np.zeros((no, no))
    Pv = np.zeros((nv, nv))
    tda_info = []
    for sg in (False, True):
        requested = min(max_root_request, max(nst + 4, nlow + 2, 8))
        while True:
            td = m.TDA()
            td.singlet = sg
            td.nstates = int(requested)
            td.positive_eig_threshold = -10.0
            td.max_cycle = 300
            td.kernel()
            conv = [bool(c) for c in np.atleast_1d(td.converged)]
            if len(conv) < requested or not all(conv[:requested]):
                raise RuntimeError(f'TDA roots not converged (singlet={sg}): {conv}')
            e_td = np.array(td.e)*HA
            xy = list(td.xy)
            order = np.argsort(e_td)
            e_td = e_td[order]
            xy = [xy[i] for i in order]
            kpool, touch, clusters = _closed_prefix(e_td, nst, ddeg)
            last, touch_low, _ = _closed_prefix(e_td, nlow, ddeg)
            if not touch and not touch_low:
                break
            if requested >= max_root_request:
                raise RuntimeError(
                    'RULE_U_ROOT_LIST_DID_NOT_CLOSE_BOUNDARY_CLUSTER: '
                    f'singlet={sg} requested={requested} nst={nst}')
            requested = min(max_root_request, requested + max(4, requested // 2))
        # Average projectors over complete orthonormal root subspaces.
        # Pool (nst roots closed) and low-root set (nlow roots closed).
        pool_vecs = []
        low_vecs = []
        pool_clusters = []
        for c in clusters:
            if c['start'] >= max(kpool, last):
                continue
            roots = [xy[q][0] for q in range(c['start'], c['end'])]
            basis, svals = _orthonormal_cluster(roots)
            if c['start'] < kpool:
                pool_vecs.extend(basis)
                pool_clusters.append(dict(roots=c['start'], end=c['end'],
                                          rank=len(basis), svals=svals[:8]))
            if c['start'] < last:
                low_vecs.extend(basis)
        n_pool = max(1, len(pool_vecs))
        n_low = max(1, len(low_vecs))
        for x in pool_vecs:
            Po += x@x.T/(2.0*n_pool)
            Pv += x.T@x/(2.0*n_pool)
        for x in low_vecs:
            Wo += x@x.T/(2.0*n_low)
            Wv += x.T@x/(2.0*n_low)
        tda_info.append(dict(
            singlet=sg, converged=conv, energies_eV=e_td.tolist(),
            requested=int(requested), number_used=int(last), pool_roots=int(kpool),
            pool_basis=int(n_pool), low_basis=int(n_low),
            clusters=clusters, pool_clusters=pool_clusters,
            delta_E=float(ddeg)))
    a, u = np.linalg.eigh(-Po)
    b, v = np.linalg.eigh(-Pv)
    pool_w_o = -a.copy()
    pool_w_v = -b.copy()
    Oc = C0[:, :no]@u
    Vc = C0[:, no:]@v
    ks = dft.UKS(mol)
    ks.xc = m.xc
    ks.grids = m.grids
    P0 = C0[:, :no]@C0[:, :no].T
    hcore = m.get_hcore()
    # Pool selection with weight-tie closure.
    n_po, po_clusters = _select_weight_clusters(-a, pool_thr, delta_w)
    n_pv, pv_clusters = _select_weight_clusters(-b, pool_thr, delta_w)
    pool_o = list(range(n_po))
    pool_v = list(range(n_pv))
    # Keep the scan affordable while never splitting a tie cluster at the cap.
    if len(pool_o) > max_o:
        cap = max_o
        while cap < len(pool_o) and abs((-a[cap-1]) - (-a[cap])) <= delta_w:
            cap += 1
        pool_o = pool_o[:cap]
    if len(pool_v) > max_v:
        cap = max_v
        while cap < len(pool_v) and abs((-b[cap-1]) - (-b[cap])) <= delta_w:
            cap += 1
        pool_v = pool_v[:cap]
    doubles = []
    P_list = []
    ic_list = []
    for i in pool_o:
        for c in pool_v:
            P_list.append(P0 - np.outer(Oc[:, i], Oc[:, i]) + np.outer(Vc[:, c], Vc[:, c]))
            ic_list.append((i, c))
    det_e = _ks_det_energies(ks, mol, hcore, P_list)
    for e, (i, c) in zip(det_e, ic_list):
        doubles.append((float(e * HA), i, c))
    doubles.sort(key=lambda x: x[0])
    sel = []
    dclusters = []
    if doubles:
        e_min = doubles[0][0]
        start = 0
        for j in range(1, len(doubles) + 1):
            if j == len(doubles) or doubles[j][0] - doubles[j-1][0] > ddeg:
                cluster = doubles[start:j]
                intersects = cluster[0][0] < e_min + win
                dclusters.append(dict(start=start, end=j, min=cluster[0][0],
                                      max=cluster[-1][0], intersects=intersects))
                if intersects:
                    sel.extend(cluster)
                start = j
    for i in {x[1] for x in sel}:
        Wo += np.outer(u[:, i], u[:, i])
    for c in {x[2] for x in sel}:
        Wv += np.outer(v[:, c], v[:, c])
    a, u = np.linalg.eigh(-Wo)
    b, v = np.linalg.eigh(-Wv)
    w_o = -a
    w_v = -b
    no_a, occ_wclusters = _select_weight_clusters(w_o, thr, delta_w)
    nv_a, vir_wclusters = _select_weight_clusters(w_v, thr, delta_w)
    if no_a < 1 or nv_a < 1:
        raise RuntimeError(f'rule U gave an empty block: no_a={no_a} nv_a={nv_a}')
    Uocc = u[:, :no_a]       # in canonical occupied MO basis
    Uvir = v[:, :nv_a]       # in canonical virtual MO basis
    symmetry_info = None
    if sym_closure:
        import symmetry as SYM
        atoms_ang = [(s, tuple(np.asarray(c, float)*SYM.BOHR)) for s, c in mol._atom]
        if symmetry is None:
            kind, ops, center, frame = SYM.detect_ops(atoms_ang)
        else:
            kind, ops, center = symmetry['kind'], symmetry['ops'], symmetry.get('center')
        Cfull = C0
        res = SYM.close_active_subspaces(
            mol, Cfull, no, Uocc, Uvir, ops, center, tau_sym=tau_sym,
            max_dim=None)
        Uocc = res['Uocc']
        Uvir = res['Uvir']
        no_a, nv_a = Uocc.shape[1], Uvir.shape[1]
        symmetry_info = res['diagnostics']
        symmetry_info['kind'] = kind
        symmetry_info['nops'] = len(ops)
    F = np.diag(m.mo_energy)

    def semi(U, f):
        e, q = np.linalg.eigh(U.T@f@U)
        return e, U@q
    # Complements within occupied and virtual canonical spaces.
    def complement(U):
        n = U.shape[0]
        r = U.shape[1]
        if r >= n:
            return np.zeros((n, 0))
        q, _ = np.linalg.qr(U, mode='complete')
        return q[:, r:]
    I = semi(complement(Uocc), F[:no, :no])
    A = semi(Uocc, F[:no, :no])
    B = semi(Uvir, F[no:, no:])
    J = semi(complement(Uvir), F[no:, no:])
    C = np.hstack([C0[:, :no]@I[1], C0[:, :no]@A[1], C0[:, no:]@B[1], C0[:, no:]@J[1]])
    moe = np.concatenate([I[0], A[0], B[0], J[0]])
    act = list(range(no-no_a, no+nv_a))
    k = no_a + nv_a
    kmax_exceeded = bool(kmax is not None and k > int(kmax))
    if kmax_exceeded and str(kmax_action).lower() == 'refuse':
        raise RuntimeError('ACTIVE_SPACE_EXCEEDS_KMAX_AFTER_DEGENERACY_CLOSURE')
    info = dict(rule='U/2', no_a=no_a, nv_a=nv_a, nel=2*no_a, k=k,
                occ_weights=[float(x) for x in w_o[:no_a+4]],
                virt_weights=[float(x) for x in w_v[:nv_a+4]],
                occ_weight_clusters=occ_wclusters,
                virt_weight_clusters=vir_wclusters,
                pool_weights_occ=[float(x) for x in pool_w_o[:max(no_a, 8)]],
                pool_weights_virt=[float(x) for x in pool_w_v[:max(nv_a, 8)]],
                occ_pool_clusters=po_clusters, virt_pool_clusters=pv_clusters,
                pool_o=pool_o, pool_v=pool_v,
                tda=tda_info,
                tda_converged=all(all(t['converged'][:t['requested']]) for t in tda_info),
                doubles=[dict(name=f'{i}->{c}', energy_eV=e) for e, i, c in doubles[:12]],
                doubles_clusters=dclusters,
                doubles_selected=[dict(name=f'{i}->{c}', energy_eV=e) for e, i, c in sel],
                occ_energies=[float(x) for x in A[0]],
                virt_energies=[float(x) for x in B[0]],
                symmetry_closure=symmetry_info,
                delta_E=float(ddeg), delta_w=float(delta_w),
                tau_sym=float(tau_sym), thr=float(thr), pool_thr=float(pool_thr),
                kmax=None if kmax is None else int(kmax),
                kmax_exceeded=kmax_exceeded,
                homo_energy=float(m.mo_energy[no-1]), moe=moe.tolist())
    return C, moe, act, 2*no_a, k, info


def auto_space(m, nst, no, **kw):
    """Compatibility wrapper: rule U (the old nst=2 NTO rule is replaced)."""
    C, e, act, nel, k, info = rule_u(m, no, **kw)
    return C, e, act, nel, k


def current_covariance(mol, ni, coords, weights, Ca, k):
    """Current-overlap matrix M over pairs of active orbitals and its square root S."""
    ao = ni.eval_ao(mol, coords, deriv=1)
    phi = np.array([a @ Ca for a in ao])
    pr = list(itertools.combinations(range(k), 2))
    J = np.array([[phi[0][:, p]*phi[c][:, q] - phi[0][:, q]*phi[c][:, p]
                   for c in (1, 2, 3)] for p, q in pr])
    M = np.einsum('acg,bcg,g->ab', J, J, weights)
    x, u = np.linalg.eigh(M)
    S = (u*np.sqrt(np.maximum(x, 0)))@u.T
    return pr, S, M


def rot_current(z, k, pr, S, scale=SC):
    kap = np.zeros((k, k))
    v = scale*(S@z[:len(pr)])
    for (p, q), x in zip(pr, v):
        kap[p, q] = x
        kap[q, p] = -x
    return expm(kap)


def _patterns(k, n, seed=3):
    c = list(itertools.combinations(range(k), n))
    rng = np.random.default_rng(seed)
    rng.shuffle(c)
    return c


def symmetrize_reference_fock(m, symmetry):
    """Project the canonical RKS Fock matrix onto the point-group invariant
    subspace and re-diagonalise.

    A numerical DFT grid can leave a small non-invariant part in the Fock
    matrix (e.g. 2e-5 for D6h benzene, where the atomic quadrature orientation
    is not invariant under the 60-degree rotation).  The density and orbitals
    are then slightly symmetry-broken, which makes the separate active
    occupied/virtual symmetry-closure test fail on occ-vir mixing even when the
    active space itself is closed.  Averaging the MO Fock matrix over the exact
    AO group representation restores symmetry-pure canonical orbitals without
    changing the electronic structure.  Returns diagnostics for the record.
    """
    if not symmetry or symmetry.get('ops') is None:
        return None
    import symmetry as SYM
    mol = m.mol
    A_list, aores = SYM.ao_representations(mol, symmetry['ops'], symmetry['center'])
    S = mol.intor('int1e_ovlp')
    C = m.mo_coeff
    Dmos = [C.T @ S @ A.T @ C for A in A_list]
    F = np.diag(m.mo_energy)
    Fsym = np.zeros_like(F)
    for D in Dmos:
        Fsym += D.T @ F @ D
    Fsym /= len(Dmos)
    ev, V = np.linalg.eigh(Fsym)
    m.mo_coeff = C @ V
    m.mo_energy = ev
    offdiag = float(np.abs(Fsym - np.diag(np.diag(Fsym))).max())
    return dict(aores=float(aores), fock_offdiag=offdiag,
                energy_shift=float(np.abs(ev - np.sort(F.diagonal())).max()))


def prepare(at, basis, xc, nel, k, level=1, screen=True, mode='current', scale=SC,
            active=None, space=None, full=False, active_idx=None, screen_store=False,
            screen_method='dense', screen_auxbasis=None, screen_max_memory=1200,
            screen_batch_size=4, screen_tol=1e-10, screen_precond='gap',
            screen_check=True, screen_df=False):
    """Build the active-space data.  ``nel='auto'`` selects rule U orbitals (``space``
    overrides the rule U keywords); ``active`` supplies an explicit ordered MO basis
    dict(C, moe, act, nel, k) in replacement of the automatic choice; ``full`` takes
    the first k reference orbitals as the active space (nel = k electrons);
    ``active_idx`` selects explicit canonical RKS orbitals (occupied active ones
    first, then virtual active ones) with nel and k as given."""
    mol = gto.M(atom=at, basis=basis, verbose=0)
    mol.max_memory = 200
    m = dft.RKS(mol)
    m.xc = xc
    m.grids.level = level
    m.conv_tol = 1e-10
    m.conv_tol_grad = 1e-8
    m.kernel()
    if not m.converged:
        raise RuntimeError('REFERENCE_SCF_NOT_CONVERGED')
    ref_sym = None
    if space and space.get('sym_closure') and space.get('symmetry') is not None:
        ref_sym = symmetrize_reference_fock(m, space['symmetry'])
    ni = m._numint
    C = m.mo_coeff.copy()
    no = mol.nelectron//2
    moe = m.mo_energy.copy()
    space_info = None
    if full:
        act = list(range(k))
        nel = k
    elif active_idx is not None:
        act = list(map(int, active_idx))
        k = len(act)
    elif active is not None:
        if active.get('mol') is None:
            active['mol'] = mol
        C, moe = active['C'], active['moe']
        act, nel, k = active['act'], active['nel'], active['k']
        space_info = active.get('info')
    elif nel == 'auto':
        C, moe, act, nel, k, space_info = rule_u(m, no, **(space or {}))
    else:
        act = None
    lab = mol.ao_labels(fmt=None)
    pi = np.array([l[3] in ('x', 'xy', 'xz') for l in lab])
    wpi = (C[pi]**2).sum(0)/(C**2).sum(0)
    idx = [i for i in range(len(wpi)) if wpi[i] > .99]
    if act is None:
        act = [i for i in idx if i < no][-nel//2:] + [i for i in idx if i >= no][:k-nel//2]
    occ = [i for i in range(no) if i not in act]
    # PySCF may drop a linearly dependent canonical orbital, so the MO matrix
    # can have fewer columns than mol.nao; index both sectors by C columns.
    nmo = C.shape[1]
    vir = [i for i in range(no, nmo) if i not in act]
    Ca = C[:, act]
    Co, Cv = C[:, occ], C[:, vir]
    D0 = np.diag([1.]*(nel//2) + [0.]*(k-nel//2))
    dc = 2*C[:, occ]@C[:, occ].T
    om, al, hyb = ni.rsh_and_hybrid_coeff(xc)
    h = m.get_hcore()
    vj, vk_full = scf.hf.get_jk(mol, dc)
    vk = hyb*vk_full
    if abs(om) > 1e-10:
        vk = vk + (al-hyb)*scf.hf.get_jk(mol, dc, omega=om)[1]
    ecore = mol.energy_nuc() + np.einsum('ij,ij', dc, h + .5*vj - .25*vk)
    h1 = Ca.T@(h + vj - .5*vk)@Ca
    blk = lambda c1, c2, c3, c4: ao2mo.kernel(mol, [c1, c2, c3, c4], compact=False).reshape(
        c1.shape[1], c2.shape[1], c3.shape[1], c4.shape[1])
    gJ = ao2mo.restore(1, ao2mo.kernel(mol, Ca), k)
    if abs(om) > 1e-10:
        with mol.with_range_coulomb(om):
            gLR = ao2mo.restore(1, ao2mo.kernel(mol, Ca), k)
        gK = hyb*gJ + (al-hyb)*gLR
    else:
        gK = hyb*gJ
    coords, wt = m.grids.coords, m.grids.weights
    ao = ni.eval_ao(mol, coords, deriv=1)
    phi = np.array([a@Ca for a in ao])
    iu = np.triu_indices(k)
    PP = []
    for p, q in zip(*iu):
        f = 1 if p == q else 2
        PP.append(f*np.array([phi[0][:, p]*phi[0][:, q]]
                             + [phi[j][:, p]*phi[0][:, q] + phi[0][:, p]*phi[j][:, q] for j in (1, 2, 3)]))
    PP = np.array(PP)
    rc = .5*ni.eval_rho(mol, ao, dc, xctype='GGA')
    ctx = dict(mol=mol, m=m, ni=ni, xc=xc, C=C, no=no, moe=moe, act=act, occ=occ, vir=vir,
               Ca=Ca, k=k, nel=nel, D0=D0, ecore=ecore, h1=h1, gJ=gJ, gK=gK,
               coords=coords, wt=wt, ao=ao, phi=phi, PP=PP, rc=rc, iu=iu,
               e_tot=float(m.e_tot), converged=bool(m.converged),
               screen=screen, mode=mode, scale=scale, space=space_info,
               reference_symmetrization=ref_sym,
               level=level, basis=basis)
    if screen and len(occ)*len(vir) == 0:
        ctx['screen'] = False
        screen = False
    if screen and screen_method == 'dense':
        nov = len(occ)*len(vir)
        eo, ev = moe[occ], moe[vir]
        Jov = blk(Co, Cv, Co, Cv).reshape(nov, nov)
        if abs(om) > 1e-10:
            with mol.with_range_coulomb(om):
                Kab_lr = blk(Co, Co, Cv, Cv)
                Kb_lr = blk(Co, Cv, Co, Cv)
                Kt_lr = blk(Co, Ca, Cv, Ca)
            Kab = (hyb*blk(Co, Co, Cv, Cv) + (al-hyb)*Kab_lr).transpose(0, 2, 1, 3).reshape(nov, nov)
            Kb = (hyb*blk(Co, Cv, Co, Cv) + (al-hyb)*Kb_lr).transpose(0, 3, 2, 1).reshape(nov, nov)
            Kt = hyb*blk(Co, Ca, Cv, Ca) + (al-hyb)*Kt_lr
        elif hyb == 0:
            Kab = np.zeros((nov, nov))
            Kb = np.zeros((nov, nov))
            Kt = np.zeros((len(occ), k, len(vir), k))
        else:
            Kab = (hyb*blk(Co, Co, Cv, Cv)).transpose(0, 2, 1, 3).reshape(nov, nov)
            Kb = (hyb*blk(Co, Cv, Co, Cv)).transpose(0, 3, 2, 1).reshape(nov, nov)
            Kt = hyb*blk(Co, Ca, Cv, Ca)
        Jblk = blk(Co, Cv, Ca, Ca)
        Jp = np.array([Jblk[:, :, p, q].ravel()*(1 if p == q else 2)
                       for p, q in zip(*iu)]).T
        Kp = np.array([(Kt[:, p, :, q] + (Kt[:, q, :, p] if p != q else 0)).ravel()
                       for p, q in zip(*iu)]).T
        dg = np.diag((ev[None]-eo[:, None]).ravel())
        rdm = m.make_rdm1()
        r0 = .5*ni.eval_rho(mol, ao, rdm, xctype='GGA')
        pq = PP.transpose(1, 2, 0)
        ff00 = np.zeros((nov, nov))
        ff01 = np.zeros((nov, nov))
        us_xc = np.zeros((nov, pq.shape[2]))
        uo_xc = np.zeros((nov, pq.shape[2]))
        ngrid = len(wt)
        chunk = 1024
        for g0 in range(0, ngrid, chunk):
            sl = slice(g0, min(g0+chunk, ngrid))
            ao_c = ao[:, sl]
            fx_c = ni.eval_xc_eff(xc, np.array([r0[:, sl], r0[:, sl]]), deriv=2, xctype='GGA')[2]*wt[sl]
            po_c = [a@Co for a in ao_c]
            pv_c = [a@Cv for a in ao_c]
            ov_c = np.array([np.einsum('gi,ga->gia', po_c[0], pv_c[0])]
                            + [np.einsum('gi,ga->gia', po_c[j], pv_c[0]) + np.einsum('gi,ga->gia', po_c[0], pv_c[j])
                               for j in (1, 2, 3)]).reshape(4, len(wt[sl]), nov)
            pq_c = pq[:, sl]
            for (s1, s2), acc in (((0, 0), ff00), ((0, 1), ff01)):
                X = np.einsum('xyg,ygj->xgj', fx_c[s1, :, s2], ov_c, optimize=True)
                acc += np.einsum('xgi,xgj->ij', ov_c, X, optimize=True)
            X = np.einsum('xyg,ygp->xgp', fx_c[0, :, 0], pq_c, optimize=True)
            us_xc += np.einsum('xgi,xgp->ip', ov_c, X, optimize=True)
            X = np.einsum('xyg,ygp->xgp', fx_c[0, :, 1], pq_c, optimize=True)
            uo_xc += np.einsum('xgi,xgp->ip', ov_c, X, optimize=True)
        same = dg + 2*Jov + 2*ff00 - Kab - Kb
        opp = 2*Jov + 2*ff01
        us = Jp + us_xc - Kp
        uo = Jp + uo_xc
        Mc, Ms = same + opp, same - opp
        uc, um = us + uo, us - uo
        Xc = uc.T@np.linalg.solve(Mc, uc)
        Xs = um.T@np.linalg.solve(Ms, um)
        ctx.update(Xc=Xc, Xs=Xs)
        if screen_store:
            Fao = m.get_fock(dm=rdm)
            Foo = Co.T@Fao@Co
            Fvv = Cv.T@Fao@Cv
            Cocc_all = C[:, :no]
            Cvir_all = C[:, no:]
            Fov_full = Cocc_all.T@Fao@Cvir_all
            Fov_inact = Co.T@Fao@Cv
            ctx['screen_dense'] = dict(
                Mc=Mc, Ms=Ms, uc=uc, um=um, dg=dg, Jov=Jov, Kab=Kab, Kb=Kb,
                ff00=ff00, ff01=ff01, us=us, uo=uo, us_xc=us_xc, uo_xc=uo_xc,
                Jp=Jp, Kp=Kp, Fao=Fao, Foo=Foo, Fvv=Fvv,
                Fov_full_norm=float(np.abs(Fov_full).max()),
                Fov_inact_norm=float(np.abs(Fov_inact).max()),
                Foo_offdiag=float(np.abs(Foo - np.diag(np.diag(Foo))).max()),
                Fvv_offdiag=float(np.abs(Fvv - np.diag(np.diag(Fvv))).max()),
                eo=eo, ev=ev)
    elif screen and screen_method == 'iter':
        import screen_iter as SI
        t_sc = __import__('time').time()
        ctx['screen'] = True
        rc = SI.make_response(ctx, use_df=screen_df, auxbasis=screen_auxbasis,
                              max_memory=screen_max_memory,
                              batch_size=screen_batch_size)
        p = rc['p']
        meta = dict(method='iter', use_df=bool(screen_df),
                    precond=screen_precond, tol=float(screen_tol),
                    max_memory=float(screen_max_memory),
                    batch_size=int(screen_batch_size),
                    nov=int(p['nov']),
                    Fov_full_norm=p['Fov_full_norm'],
                    Fov_inact_norm=p['Fov_inact_norm'],
                    Foo_offdiag=p['Foo_offdiag'], Fvv_offdiag=p['Fvv_offdiag'])
        if rc.get('df_meta') is not None:
            meta['df_meta'] = rc['df_meta']
        if screen_check:
            cc = SI.check_operator(rc, 'c', nsteps=min(12, p['nov']))
            cs = SI.check_operator(rc, 's', nsteps=min(12, p['nov']))
            meta['check_c'] = cc
            meta['check_s'] = cs
            if not cc['positive'] or not cs['positive']:
                raise RuntimeError('SCREENING_HESSIAN_NOT_POSITIVE_DEFINITE: '
                                   f"Mc min {cc['min_eig_ritz']:.3e}, "
                                   f"Ms min {cs['min_eig_ritz']:.3e}")
        pairs, uc, um = SI.pair_sources(rc, batch_size=screen_batch_size)
        sol = SI.solve_sources(rc, uc, um, tol=screen_tol,
                               precond=screen_precond, progress=False)
        ctx.update(Xc=sol['Xc'], Xs=sol['Xs'])
        meta.update(
            solve_seconds=float(sol['seconds']),
            total_seconds=float(__import__('time').time() - t_sc),
            max_iter_c=int(sol['max_iter_c']), max_iter_s=int(sol['max_iter_s']),
            max_res_c=float(sol['max_res_c']), max_res_s=float(sol['max_res_s']),
            all_converged_c=bool(sol['all_converged_c']),
            all_converged_s=bool(sol['all_converged_s']),
            source_norm_c=float(np.linalg.norm(uc)),
            source_norm_m=float(np.linalg.norm(um)))
        if not (sol['all_converged_c'] and sol['all_converged_s']):
            raise RuntimeError('SCREENING_PCG_NOT_CONVERGED: '
                               f"res c {sol['max_res_c']:.2e}, s {sol['max_res_s']:.2e}")
        ctx['screen_meta'] = meta
    if mode in ('current', 'orbit'):
        pr, S, M = current_covariance(mol, ni, coords, wt, Ca, k)
        ctx.update(pr=pr, S=S, M=M, rot=dict(M_eigs=np.linalg.eigvalsh(M).tolist(),
                                              kappa_std=(scale*np.sqrt(np.maximum(np.linalg.eigvalsh(M), 0))).tolist()))
    return ctx


def sample_context(ctx, nsamp, seed, mode=None):
    """Sample determinants; returns Ds and the determinant energies e."""
    mode = mode or ctx['mode']
    k, nel = ctx['k'], ctx['nel']
    iu, PP, rc, wt, ni, xc = ctx['iu'], ctx['PP'], ctx['rc'], ctx['wt'], ctx['ni'], ctx['xc']
    h1, gJ, gK = ctx['h1'], ctx['gJ'], ctx['gK']
    Ds = []
    e = []
    if mode == 'current':
        pr, S, scale = ctx['pr'], ctx['S'], ctx['scale']
        Z = norm.ppf(np.clip(qmc.Sobol(2*len(pr), scramble=True, seed=seed).random(nsamp),
                             1e-9, 1-1e-9))
        pat = {}
        cnt = {}
        for s in range(nsamp):
            sz = 0 if s % 2 else 2
            na = (nel+sz)//2
            nb = nel-na
            key = (na, nb)
            if key not in pat:
                pat[key] = [(a, b) for a in _patterns(k, na) for b in _patterns(k, nb)]
                cnt[key] = 0
            pa, pb = pat[key][cnt[key] % len(pat[key])]
            cnt[key] += 1
            Qa = rot_current(Z[s, :len(pr)], k, pr, S, scale)
            Qb = rot_current(Z[s, len(pr):], k, pr, S, scale)
            D = [Qa[:, list(pa)]@Qa[:, list(pa)].T, Qb[:, list(pb)]@Qb[:, list(pb)].T]
            Ds.append(D)
            Dt = D[0]+D[1]
            x = np.sum(h1*Dt) + .5*np.einsum('pqrs,pq,rs', gJ, Dt, Dt) \
                - .5*sum(np.einsum('prqs,pq,rs', gK, d, d) for d in D)
            r = np.array([rc + np.tensordot(d[iu], PP, 1) for d in D])
            x += float((ni.eval_xc_eff(xc, r, deriv=0, xctype='GGA')[0]*(r[0, 0]+r[1, 0])*wt).sum())
            e.append(x)
    else:
        rng = np.random.default_rng(seed)
        for s in range(nsamp):
            sz = 0 if s % 2 else 2
            na = (nel+sz)//2
            nb = nel-na
            D = []
            for mm in (na, nb):
                Q = np.linalg.qr(rng.standard_normal((k, k)))[0][:, :mm]
                D.append(Q@Q.T)
            Ds.append(D)
            Dt = D[0]+D[1]
            x = np.sum(h1*Dt) + .5*np.einsum('pqrs,pq,rs', gJ, Dt, Dt) \
                - .5*sum(np.einsum('prqs,pq,rs', gK, d, d) for d in D)
            r = np.array([rc + np.tensordot(d[iu], PP, 1) for d in D])
            x += float((ni.eval_xc_eff(xc, r, deriv=0, xctype='GGA')[0]*(r[0, 0]+r[1, 0])*wt).sum())
            e.append(x)
    return Ds, np.array(e)


def evaluate(ctx, nsamp, seed, eps=None, nstates=10, mode=None):
    Ds, e = sample_context(ctx, nsamp, seed, mode)
    k, nel, iu = ctx['k'], ctx['nel'], ctx['iu']
    es = np.zeros(nsamp)
    if ctx['screen']:
        Xc, Xs, D0 = ctx['Xc'], ctx['Xs'], ctx['D0']
        for i, (Da, Db) in enumerate(Ds):
            c = ((Da+Db)/2 - D0)[iu]
            s_ = ((Da-Db)/2)[iu]
            es[i] = -2*(c@Xc@c + s_@Xs@s_)
    A, iu2, il, npq2 = spinfree_design(k, Ds)
    b = e + es
    if eps is not None:
        w = np.exp(-(b - b.min())/eps)
    else:
        w = np.ones(len(b))
    sw = np.sqrt(w)
    sol = np.linalg.lstsq(A*sw[:, None], b*sw, rcond=1e-10)[0]
    r = np.sqrt((w*(A@sol - b)**2).sum()/w.sum())
    hh, g = unpack(sol, k, iu2, il, npq2)
    sp = spectrum(ctx['ecore'] + sol[0], hh, g, k, nel, nstates)
    return dict(r=float(r), spectrum=sp, sol=sol, e=b, w=w,
                neff=float(w.sum()**2/(w**2).sum()), nel=nel, k=k,
                act=list(ctx['act']), e_scf=ctx['e_tot'], rot=ctx.get('rot'),
                converged=ctx['converged'])


def run(at, basis, xc, nel, k, nsamp=1500, seed=1, level=1, screen=True,
        mode='current', eps=None, save=None, nstates=10, scale=SC):
    ctx = prepare(at, basis, xc, nel, k, level=level, screen=screen, mode=mode, scale=scale)
    res = evaluate(ctx, nsamp, seed, eps=eps, nstates=nstates, mode=mode)
    if save:
        np.savez(save, ecore=ctx['ecore'], k=ctx['k'], nel=ctx['nel'],
                 act=np.array(ctx['act']), sol=res['sol'], e=res['e'], w=res['w'])
    return ctx['e_tot'], res
