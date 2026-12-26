"""Point-group symmetry tools for the Stage 6 determinant fit.

Geometry detection (orthogonal operations about the centroid, linear molecules
through D5d, single atoms through the icosahedral rotation group I), the AO
representation of each operation by numerical fitting of the basis functions, the
matrices of the group in the active orbitals, symmetrisation of the fitted operator,
and irrep assignment of FCI states and active orbitals.

Conventions: an operation R acts on a column vector as x -> c + R (x - c); on a
function as (g f)(x) = f(g^-1 x).  With C' = A^T C the AO representation (see
ao_representations), the active-orbital matrix U = Ca^T S C' satisfies
phi_p(g^-1 x) = sum_a U[a,p] phi_a(x).  An invariant operator obeys
U^T h U = h and sum U_a..U_d g_abcd transformed on every index equals g.
"""
import itertools
import numpy as np

BOHR = 0.529177210903
TOL_GEOM = 5e-4      # angstrom
TOL_OP = 1e-4


# ---------------------------------------------------------------- geometry ops
def _rot_axis(axis, ang):
    axis = np.asarray(axis, float)
    axis = axis/np.linalg.norm(axis)
    x, y, z = axis
    c, s = np.cos(ang), np.sin(ang)
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3)*c + (1-c)*np.outer(axis, axis) + s*K


def _rotz(ang):
    return _rot_axis([0, 0, 1], ang)


def _c2(u):
    u = np.asarray(u, float)
    u = u/np.linalg.norm(u)
    return 2*np.outer(u, u) - np.eye(3)


def _icosahedral():
    phi = (1 + np.sqrt(5))/2
    v = np.array([0.0, 1.0, phi])
    w = np.array([0.0, 1.0 + 2*phi, phi])
    A = _rot_axis(v, 2*np.pi/5)
    B = _rot_axis(w, 2*np.pi/3)
    g = [np.eye(3)]
    change = True
    while change and len(g) < 100:
        change = False
        for G in list(g):
            for M in (A, B):
                H = G@M
                if not any(np.abs(H-J).max() < 1e-6 for J in g):
                    g.append(H)
                    change = True
    if len(g) != 60:
        raise RuntimeError(f'icosahedral group has {len(g)} elements')
    return g


def _linear_ops(atoms):
    X = np.array([a[1] for a in atoms], float)
    c = X.mean(0)
    R0 = X - c
    dist = np.linalg.norm(R0, axis=1)
    u = R0[int(np.argmax(dist))]
    u = u/np.linalg.norm(u)
    # right-handed basis with e3 = u
    cand = np.eye(3)
    e1 = cand[int(np.argmin(np.abs(cand@u)))]
    e1 = e1 - (e1@u)*u
    e1 = e1/np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    O = np.column_stack([e1, e2, u])
    D5 = [_rotz(2*np.pi*k/5) for k in range(5)] + \
         [_c2([np.cos(np.pi*j/5), np.sin(np.pi*j/5), 0]) for j in range(5)]
    D5d = D5 + [-R for R in D5]
    ops = [O@R@O.T for R in D5d]
    return ops, c, O


def detect_ops(atoms, tol=TOL_GEOM):
    """Return (kind, ops, center, frame) for a list of (symbol, (x,y,z)) in Angstrom.

    kind is one of 'atom' (SO3), 'linear' (D5d subgroup of Dooh), 'finite'."""
    syms = [a[0] for a in atoms]
    X = np.array([a[1] for a in atoms], float)
    nat = len(atoms)
    c = X.mean(0)
    if nat == 1:
        return 'atom', _icosahedral(), c, None
    R0 = X - c
    best = 0.0
    a = b = None
    for i in range(nat):
        for j in range(i+1, nat):
            cr = np.linalg.norm(np.cross(R0[i], R0[j]))
            if cr > best:
                best, a, b = cr, i, j
    if best < 1e-4*np.linalg.norm(R0[a])*np.linalg.norm(R0[b]) + 1e-6:
        ops, c, O = _linear_ops(atoms)
        return 'linear', ops, c, O
    Ra, Rb = R0[a], R0[b]
    la, lb = np.linalg.norm(Ra), np.linalg.norm(Rb)
    ops = []
    for ap in range(nat):
        if syms[ap] != syms[a] or abs(np.linalg.norm(R0[ap]) - la) > tol:
            continue
        for bp in range(nat):
            if syms[bp] != syms[b] or abs(np.linalg.norm(R0[bp]) - lb) > tol:
                continue
            if abs(R0[ap]@R0[bp] - Ra@Rb) > 10*tol*la*lb:
                continue
            u1 = Ra/la
            u2 = Rb - (Rb@u1)*u1
            nu2 = np.linalg.norm(u2)
            if nu2 < 1e-8:
                continue
            u2 /= nu2
            u3 = np.cross(u1, u2)
            v1 = R0[ap]/np.linalg.norm(R0[ap])
            v2 = R0[bp] - (R0[bp]@v1)*v1
            nv2 = np.linalg.norm(v2)
            if nv2 < 1e-8:
                continue
            v2 /= nv2
            v3 = np.cross(v1, v2)
            U = np.column_stack([u1, u2, u3])
            V = np.column_stack([v1, v2, v3])
            for sgn in (1, -1):
                Vs = V.copy()
                Vs[:, 2] *= sgn
                R = Vs@U.T
                Y = R0@R.T
                ok = True
                for k in range(nat):
                    d = np.linalg.norm(Y[k] - R0, axis=1)
                    if not any(syms[j] == syms[k] and d[j] < tol for j in range(nat)):
                        ok = False
                        break
                if ok and not any(np.abs(R - Rp).max() < 10*tol for Rp in ops):
                    ops.append(R)
    return 'finite', ops, c, None


# ------------------------------------------------------------ AO representation
def _exact_ao_matrices(mol, ops, center):
    """Exact AO matrices from the atom permutation and Wigner D matrices.

    Returns None when the basis layout is not a simple shell-by-shell pure
    spherical basis (e.g. cartesian AOs or multiple contractions per shell),
    in which case the caller falls back to the numerical fit.
    """
    if getattr(mol, 'cart', False):
        return None
    nbas = mol._bas.shape[0]
    if any(int(mol.bas_nctr(ib)) != 1 for ib in range(nbas)):
        return None
    from pyscf.symm.Dmatrix import Dmatrix
    from scipy.spatial.transform import Rotation
    import warnings
    at = mol.atom_coords()
    nao = mol.nao
    loc = mol.ao_loc_nr()
    shells = []
    for ia in range(mol.natm):
        ids = np.where(mol._bas[:, 0] == ia)[0]
        shells.append([(int(mol._bas[ib, 1]), int(loc[ib]), int(loc[ib + 1]))
                       for ib in ids])
    symbols = [mol.atom_symbol(ia) for ia in range(mol.natm)]
    maxl = int(mol._bas[:, 1].max())
    out = []
    for R in ops:
        det = float(np.linalg.det(R))
        Rp = R if det > 0 else -R
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            eul = Rotation.from_matrix(Rp).as_euler('zyz')
        # scipy lowercase zyz composes R = Rz(gamma) Ry(beta) Rz(alpha);
        # Dmatrix takes (alpha, beta, gamma) in its z-y-z convention.
        alpha, beta, gamma = float(eul[2]), float(eul[1]), float(eul[0])
        Ds = []
        for l in range(maxl + 1):
            Dl = Dmatrix(l, alpha, beta, gamma, reorder_p=True) if l > 0 else np.ones((1, 1))
            if det < 0:
                Dl = ((-1.0) ** l) * Dl
            Ds.append(Dl)
        A = np.zeros((nao, nao))
        for ib_a in range(mol.natm):
            pos = center + R @ (at[ib_a] - center)
            cand = [j for j in range(mol.natm) if symbols[j] == symbols[ib_a]
                    and np.linalg.norm(at[j] - pos) < 2e-3]
            if len(cand) != 1:
                return None
            ja = cand[0]
            sb, sa = shells[ib_a], shells[ja]
            if len(sb) != len(sa):
                return None
            for (lb, b0, b1), (la, a0, a1) in zip(sb, sa):
                if lb != la or (b1 - b0) != 2 * lb + 1 or (a1 - a0) != 2 * lb + 1:
                    return None
                A[a0:a1, b0:b1] = Ds[lb]
        out.append(A)
    return out


def ao_representations(mol, ops, center_ang, seed=7, n_per=None):
    """AO matrices A with chi_mu(g^-1 x) = sum_nu A[nu,mu] chi_nu(x)."""
    center = np.asarray(center_ang, float)/BOHR
    at = mol.atom_coords()
    nao = mol.nao
    rng = np.random.default_rng(seed)
    if n_per is None:
        n_per = 80
    pts = []
    for ia in range(len(at)):
        dirs = rng.standard_normal((n_per, 3))
        dirs /= np.linalg.norm(dirs, axis=1)[:, None]
        rad = np.abs(rng.standard_normal(n_per))*1.3 + 0.03
        pts.append(at[ia] + dirs*rad[:, None])
    pts = np.vstack(pts)
    F0 = mol.eval_gto('GTOval', pts)
    out = _exact_ao_matrices(mol, ops, center)
    if out is not None:
        resmax = 0.0
        for A, R in zip(out, ops):
            p2 = center + (pts - center)@R
            F1 = mol.eval_gto('GTOval', p2)
            resmax = max(resmax, float(np.abs(F0@A - F1).max()))
    else:
        out = []
        resmax = 0.0
        for R in ops:
            p2 = center + (pts - center)@R
            F1 = mol.eval_gto('GTOval', p2)
            A = np.linalg.lstsq(F0, F1, rcond=None)[0]
            r = np.abs(F0@A - F1).max()
            resmax = max(resmax, r)
            out.append(A)
    if resmax > 1e-6:
        raise RuntimeError(f'AO representation fit residual {resmax:.2e}')
    return out, resmax


def active_group_matrices(mol, Ca, ops, center_ang):
    """Matrices U_g of the group in the active orbitals Ca (nao x k) and the
    active-space closure residual."""
    S = mol.intor('int1e_ovlp')
    A_list, res = ao_representations(mol, ops, center_ang)
    Us = []
    closure = 0.0
    for A in A_list:
        Cp = A.T@Ca
        U = Ca.T@S@Cp
        diff = Cp - Ca@U
        closure = max(closure, float(np.sqrt(np.abs(np.einsum('mi,mn,ni->', diff, S, diff)))))
        Us.append(U)
    return Us, closure, res


def _spectral_leakage(Dmo, P):
    """||(I-P) Dmo P||_2 for a projector P in the canonical MO coefficient space."""
    return float(np.linalg.norm((np.eye(Dmo.shape[0]) - P) @ Dmo @ P, 2))


def _block_leakage(Dmo, idx):
    """Leakage of the coordinate subspace ``idx`` under Dmo (spectral norm)."""
    P = np.zeros_like(Dmo)
    if len(idx):
        P[np.ix_(idx, idx)] = 1.0
    return _spectral_leakage(Dmo, P)


def close_active_subspaces(mol, Cfull, no, Uocc, Uvir, ops, center_ang,
                           tau_sym=1e-6, max_dim=None, max_iter=None,
                           closure_weight_tol=None):
    """Close active occupied/virtual subspaces under the point-group orbit.

    ``Uocc`` (no x no_a) and ``Uvir`` (nv x nv_a) are orthonormal coefficient
    matrices in the canonical occupied and virtual subspaces of ``Cfull``.  The
    leakage ell_g = ||(I-P_A) D(g) P_A||_2 is evaluated separately for active
    occupied, active virtual and their direct sum.  If it exceeds ``tau_sym``
    the subspace is replaced by its symmetry closure.  The closure is built
    from the group-averaged projector ``Q = 1/|G| sum_g D(g) P_A D(g)^T``,
    whose eigenvectors are symmetry-pure; components whose projector weight
    exceeds ``closure_weight_tol`` (default ``tau_sym``) are kept.  This
    retains genuine symmetry partners of degenerate irreps (weight 1/d) while
    discarding numerical symmetry-breaking admixtures, whose weight scales as
    the square of their amplitude.  The closure is repeated until closed or
    until a named refusal is raised.  For a closed active space the compressed
    representation U_g = Ca^T S D_g^AO Ca is checked for unitarity and the
    group multiplication law; no polar cleanup is applied to hide a non-closed
    space.
    """
    if closure_weight_tol is None:
        closure_weight_tol = float(tau_sym)
    closure_weight_tol = float(closure_weight_tol)
    S = mol.intor('int1e_ovlp')
    A_list, ao_res = ao_representations(mol, ops, center_ang)
    nmo = Cfull.shape[1]
    Cocc = Cfull[:, :no]
    Cvir = Cfull[:, no:]
    # D_g in the canonical MO coefficient space and its occupied/virtual blocks.
    Dmos = [Cfull.T @ S @ A.T @ Cfull for A in A_list]
    Docc_list = []
    Dvir_list = []
    cross = 0.0
    for Dmo in Dmos:
        Docc_list.append(Dmo[:no, :no])
        Dvir_list.append(Dmo[no:, no:])
        # mixing between occupied and virtual sectors (for a converged
        # symmetric reference this is roundoff; record it separately)
        cross = max(cross, float(np.linalg.norm(Dmo[no:, :no], 2)),
                    float(np.linalg.norm(Dmo[:no, no:], 2)))

    def projectors(Uo, Uv):
        P = np.zeros((nmo, nmo))
        if Uo.shape[1]:
            P[:no, :no] = Uo @ Uo.T
        if Uv.shape[1]:
            P[no:, no:] = Uv @ Uv.T
        Po = np.zeros((nmo, nmo))
        if Uo.shape[1]:
            Po[:no, :no] = Uo @ Uo.T
        Pv = np.zeros((nmo, nmo))
        if Uv.shape[1]:
            Pv[no:, no:] = Uv @ Uv.T
        return Po, Pv, P

    def leakages(Uo, Uv):
        Po, Pv, P = projectors(Uo, Uv)
        lo = max(_spectral_leakage(D, Po) for D in Dmos)
        lv = max(_spectral_leakage(D, Pv) for D in Dmos)
        ls = max(_spectral_leakage(D, P) for D in Dmos)
        return dict(occ=float(lo), vir=float(lv), direct_sum=float(ls))

    Uocc = np.asarray(Uocc, float)
    Uvir = np.asarray(Uvir, float)
    # Orthonormalise the input columns defensively (canonical MO metric).
    if Uocc.shape[1]:
        Uocc, _ = np.linalg.qr(Uocc)
    if Uvir.shape[1]:
        Uvir, _ = np.linalg.qr(Uvir)
    no0, nv0 = Uocc.shape[1], Uvir.shape[1]
    before = leakages(Uocc, Uvir)
    diag = dict(
        leakage_before=before,
        leakage_occ_before=before['occ'],
        leakage_vir_before=before['vir'],
        leakage_direct_before=before['direct_sum'],
        occ_vir_mixing=cross,
        ao_fit_residual=float(ao_res),
        tau_sym=float(tau_sym),
    )
    it = 0
    max_iter = int(max_iter or max(4, len(ops)))
    projection_steps = []

    def project_orbit(U, Dlist, sector):
        if U.shape[1] == 0:
            return U, dict(sector=sector, rank_in=0, rank_out=0,
                           eigenvalues_kept=[], eigenvalue_max_dropped=None)
        P = U @ U.T
        Q = np.zeros_like(P)
        for D in Dlist:
            Q += D @ P @ D.T
        Q /= len(Dlist)
        Q = 0.5 * (Q + Q.T)
        w, V = np.linalg.eigh(Q)
        order = np.argsort(w)[::-1]
        w, V = w[order], V[:, order]
        n_in = int(U.shape[1])
        n_keep = int((w > closure_weight_tol).sum())
        if n_keep < n_in:
            n_keep = n_in
        dropped = w[n_keep:]
        return V[:, :n_keep], dict(
            sector=sector, rank_in=n_in, rank_out=int(n_keep),
            eigenvalues_kept=[float(x) for x in w[:n_keep]],
            next_eigenvalues=[float(x) for x in dropped[:4]],
            eigenvalue_max_dropped=(float(dropped[0]) if len(dropped) else None))

    while max(before['occ'], before['vir'], before['direct_sum']) > tau_sym:
        it += 1
        if it > max_iter:
            raise RuntimeError('ACTIVE_SPACE_NOT_CLOSED_UNDER_GROUP')
        n_occ_prev, n_vir_prev = Uocc.shape[1], Uvir.shape[1]
        Uocc, diag_occ = project_orbit(Uocc, Docc_list, 'occ')
        Uvir, diag_vir = project_orbit(Uvir, Dvir_list, 'vir')
        projection_steps.append(dict(iteration=it, occ=diag_occ, vir=diag_vir))
        if max_dim is not None and (Uocc.shape[1] + Uvir.shape[1]) > int(max_dim):
            raise RuntimeError('ACTIVE_SPACE_SYMMETRY_CLOSURE_EXCEEDS_MAX_DIM')
        before = leakages(Uocc, Uvir)
        if (max(before['occ'], before['vir'], before['direct_sum']) > tau_sym
                and Uocc.shape[1] == n_occ_prev
                and Uvir.shape[1] == n_vir_prev):
            raise RuntimeError('ACTIVE_SPACE_NOT_CLOSED_UNDER_GROUP')
    after = leakages(Uocc, Uvir)
    # Compressed group matrices in the final closed active space.
    Ca_coeff = np.zeros((nmo, Uocc.shape[1] + Uvir.shape[1]))
    if Uocc.shape[1]:
        Ca_coeff[:no, :Uocc.shape[1]] = Uocc
    if Uvir.shape[1]:
        Ca_coeff[no:, Uocc.shape[1]:] = Uvir
    Ca = Cfull @ Ca_coeff
    Us = []
    for A in A_list:
        Cp = A.T @ Ca
        Us.append(Ca.T @ S @ Cp)
    k = Ca.shape[1]
    unitarity = 0.0
    for U in Us:
        unitarity = max(unitarity, float(np.linalg.norm(U.T@U - np.eye(k), 2)))
    # group law: every product U_g U_h should equal one of the compressed U_k
    law = 0.0
    for Ug in Us:
        for Uh in Us:
            prod = Ug @ Uh
            law = max(law, min(float(np.linalg.norm(prod - Uk, 2)) for Uk in Us))
    diag.update(
        closure_method='group-averaged projector',
        closure_weight_tol=closure_weight_tol,
        projection_steps=projection_steps,
        iterations=int(it),
        added_occ=int(Uocc.shape[1] - no0),
        added_vir=int(Uvir.shape[1] - nv0),
        leakage_after=after,
        leakage_occ_after=after['occ'],
        leakage_vir_after=after['vir'],
        leakage_direct_after=after['direct_sum'],
        closed=bool(max(after['occ'], after['vir'], after['direct_sum']) <= tau_sym),
        n_occ=int(Uocc.shape[1]), n_vir=int(Uvir.shape[1]),
        unitarity_residual=unitarity,
        group_law_residual=law,
    )
    return dict(Uocc=Uocc, Uvir=Uvir, diagnostics=diag)


# ---------------------------------------------------------- group classification
def _match_mat(R, templates, tol=TOL_OP):
    for M, label in templates:
        if np.abs(R - M).max() < tol:
            return label
    return None


def analyze_group(atoms):
    """Detect the point group and build the character machinery.

    Returns dict with kind, ops, center, group, classes (list per op), irreps:
    ordered dict label -> (dim, array of characters per op), frame."""
    kind, ops, c, frame = detect_ops(atoms)
    X = np.array([a[1] for a in atoms], float)
    R0 = X - c
    if kind == 'atom':
        group = 'SO3'
        classes = []
        for R in ops:
            tr = np.trace(R)
            th = np.degrees(np.arccos(np.clip((tr - 1)/2, -1, 1)))
            if th < 1e-3:
                classes.append('E')
            elif abs(th - 72) < 1e-3 or abs(th - 288) < 1e-3:
                classes.append('C5')
            elif abs(th - 144) < 1e-3 or abs(th - 216) < 1e-3:
                classes.append('C52')
            elif abs(th - 120) < 1e-3 or abs(th - 240) < 1e-3:
                classes.append('C3')
            elif abs(th - 180) < 1e-3:
                classes.append('C2')
            else:
                raise RuntimeError(f'icosahedral op angle {th}')
        # The icosahedral rotation group carries exactly the SO(3) irreps
        # L = 0, 1, 2 (S, P, D); L >= 3 are reducible on the finite group and
        # must not be used as character rows.  P characters are irrational
        # (C5: phi, C52: -1/phi) and must not be rounded.
        letters = 'SPD'
        irreps = {}
        for L in range(3):
            ch = []
            for cl in classes:
                if cl == 'E':
                    ch.append(2*L + 1)
                else:
                    ang = {'C5': 2*np.pi/5, 'C52': 4*np.pi/5, 'C3': 2*np.pi/3,
                           'C2': np.pi}[cl]
                    val = np.sin((L + 0.5)*ang)/np.sin(0.5*ang)
                    ch.append(float(val))
            irreps[letters[L]] = (2*L + 1, np.array(ch))
        return dict(kind=kind, ops=ops, center=c, group=group, classes=np.array(classes),
                    irreps=irreps, frame=frame, R0=R0)
    if kind == 'linear':
        group = 'D5d'
        O = frame
        classes = []
        for R in ops:
            det = np.linalg.det(R)
            P = R if det > 0 else -R
            # class of P in D5
            tr = np.trace(P)
            if np.abs(P - np.eye(3)).max() < TOL_OP:
                cl = 'E'
            elif abs(tr - (1 + 2*np.cos(2*np.pi/5))) < 1e-4:
                cl = 'C5'
            elif abs(tr - (1 + 2*np.cos(4*np.pi/5))) < 1e-4:
                cl = 'C52'
            elif abs(tr + 1) < 1e-4:
                cl = 'C2p'
            else:
                raise RuntimeError('D5d op class')
            classes.append((cl, det > 0))
        pi2 = 2*np.pi/5
        charD5 = {
            'Sigma': (1, {'E': 1, 'C5': 1, 'C52': 1, 'C2p': 1}, 'S'),
            'Sigma-': (1, {'E': 1, 'C5': 1, 'C52': 1, 'C2p': -1}, 'S-'),
            'Pi': (2, {'E': 2, 'C5': 2*np.cos(pi2), 'C52': 2*np.cos(2*pi2), 'C2p': 0}, 'P'),
            'Delta': (2, {'E': 2, 'C5': 2*np.cos(2*pi2), 'C52': 2*np.cos(pi2), 'C2p': 0}, 'D'),
        }
        irreps = {}
        for name, (dim, tab, short) in charD5.items():
            for par, ps in (('g', 1), ('u', -1)):
                ch = []
                for cl, proper in classes:
                    v = tab[cl]
                    if not proper:
                        v = v*ps
                    ch.append(v)
                if name == 'Sigma':
                    lab = f'Sigma_{par}+'
                elif name == 'Sigma-':
                    lab = f'Sigma_{par}-'
                elif name == 'Pi':
                    lab = f'Pi_{par}'
                else:
                    lab = f'Delta_{par}'
                irreps[lab] = (dim, np.array(ch, float))
        return dict(kind=kind, ops=ops, center=c, group=group, classes=classes,
                    irreps=irreps, frame=frame, R0=R0)
    # finite groups
    dets = [np.linalg.det(R) for R in ops]
    n = len(ops)
    inv = np.abs(-np.eye(3)).max()  # placeholder
    has_i = any(np.abs(R + np.eye(3)).max() < TOL_OP for R in ops)
    proper = [R for R, d in zip(ops, dets) if d > 0]
    mirrors = [R for R, d in zip(ops, dets) if d < 0]

    def max_order():
        best = 1
        for R in proper:
            tr = np.trace(R)
            ang = np.arccos(np.clip((tr - 1)/2, -1, 1))
            if ang > 1e-3:
                best = max(best, int(round(2*np.pi/ang)))
        return best

    mord = max_order()
    if n == 2:
        group = 'Cs'
    elif n == 4 and has_i:
        group = 'C2h'
    elif n == 4:
        group = 'C2v'
    elif n == 8:
        group = 'D2h'
    elif n == 24 and mord == 6:
        group = 'D6h'
    elif n == 1:
        group = 'C1'
    else:
        raise RuntimeError(f'unrecognised finite group: order {n}, max order {mord}, inversion {has_i}')

    if group == 'Cs':
        M = [R for R in ops if np.abs(R - np.eye(3)).max() > TOL_OP][0]
        classes = ['E' if np.abs(R - np.eye(3)).max() < TOL_OP else 's' for R in ops]
        irreps = {"A'": (1, np.array([1.0 if cl == 'E' else 1.0 for cl in classes])),
                  "A''": (1, np.array([1.0 if cl == 'E' else -1.0 for cl in classes]))}
        return dict(kind=kind, ops=ops, center=c, group=group, classes=np.array(classes),
                    irreps=irreps, frame=None, R0=R0)

    if group == 'C2v':
        R2 = [R for R in proper if np.trace(R) < 0.5][0]
        axis = np.linalg.eigh(R2)[1][:, np.argmax(np.abs(np.linalg.eigh(R2)[0] - 1) < 1e-6)]
        axis = axis/np.linalg.norm(axis)
        # mirror containing most atoms = molecular plane
        counts = []
        for M in mirrors:
            w, v = np.linalg.eigh(M)
            nrm = v[:, np.argmin(np.abs(w + 1))]
            counts.append(int(np.sum(np.abs(R0@nrm) < 1e-2)))
        im = int(np.argmax(counts))
        smol = mirrors[im]
        sperp = mirrors[1 - im] if len(mirrors) == 2 else None
        if abs(np.abs(np.abs((smol + np.eye(3))/2) - 0).max()) < 0 and False:
            pass
        templates = [(np.eye(3), 'E'), (R2, 'C2'), (smol, 'smol'), (sperp, 'sperp')]
        classes = []
        for R in ops:
            lab = _match_mat(R, templates)
            if lab is None:
                # try sign of axis? matrices exact
                raise RuntimeError('C2v op unmatched')
            classes.append(lab)
        ch = {
            'A1': {'E': 1, 'C2': 1, 'smol': 1, 'sperp': 1},
            'A2': {'E': 1, 'C2': 1, 'smol': -1, 'sperp': -1},
            'B1': {'E': 1, 'C2': -1, 'smol': -1, 'sperp': 1},
            'B2': {'E': 1, 'C2': -1, 'smol': 1, 'sperp': -1},
        }
        irreps = {k: (1, np.array([v[cl] for cl in classes], float)) for k, v in ch.items()}
        return dict(kind=kind, ops=ops, center=c, group=group, classes=np.array(classes),
                    irreps=irreps, frame=None, R0=R0)

    if group == 'C2h':
        R2 = [R for R in proper if np.trace(R) < 0.5][0]
        invm = -np.eye(3)
        templates = [(np.eye(3), 'E'), (R2, 'C2'), (invm, 'i')]
        classes = []
        for R in ops:
            lab = _match_mat(R, templates)
            if lab is None:
                lab = 's'
            classes.append(lab)
        ch = {
            'Ag': {'E': 1, 'C2': 1, 'i': 1, 's': 1},
            'Bg': {'E': 1, 'C2': -1, 'i': 1, 's': -1},
            'Au': {'E': 1, 'C2': 1, 'i': -1, 's': -1},
            'Bu': {'E': 1, 'C2': -1, 'i': -1, 's': 1},
        }
        irreps = {k: (1, np.array([v[cl] for cl in classes], float)) for k, v in ch.items()}
        return dict(kind=kind, ops=ops, center=c, group=group, classes=np.array(classes),
                    irreps=irreps, frame=None, R0=R0)

    if group == 'D2h':
        c2s = [R for R in proper if np.trace(R) < 0.5]
        axes = []
        for R in c2s:
            w, v = np.linalg.eigh(R)
            axes.append(v[:, np.argmax(np.abs(w - 1) > 1.5)] if False else v[:, int(np.argmax(w))])
        axes = [u/np.linalg.norm(u) for u in axes]
        # molecular plane mirror
        counts = []
        mnormals = []
        for M in mirrors:
            w, v = np.linalg.eigh(M)
            nrm = v[:, int(np.argmin(w))]
            mnormals.append(nrm)
            counts.append(int(np.sum(np.abs(R0@nrm) < 1e-2)))
        im = int(np.argmax(counts))
        Z = mnormals[im]
        Z = Z/np.linalg.norm(Z)
        # in-plane axes: the two C2 axes perpendicular to Z
        inplane = []
        for u in axes:
            if abs(u@Z) < 1e-4:
                inplane.append(u)
        if len(inplane) != 2:
            raise RuntimeError('D2h frame')
        ext = [float(np.sum((R0@u)**2)) for u in inplane]
        Xax = inplane[int(np.argmax(ext))]
        Yax = np.cross(Z, Xax)
        Yax /= np.linalg.norm(Yax)
        Xax = Xax/np.linalg.norm(Xax)
        C2Z = 2*np.outer(Z, Z) - np.eye(3)
        C2Y = 2*np.outer(Yax, Yax) - np.eye(3)
        C2X = 2*np.outer(Xax, Xax) - np.eye(3)
        sXY = np.eye(3) - 2*np.outer(Z, Z)
        sXZ = np.eye(3) - 2*np.outer(Yax, Yax)
        sYZ = np.eye(3) - 2*np.outer(Xax, Xax)
        templates = [(np.eye(3), 'E'), (C2Z, 'C2Z'), (C2Y, 'C2Y'), (C2X, 'C2X'),
                     (-np.eye(3), 'i'), (sXY, 'sXY'), (sXZ, 'sXZ'), (sYZ, 'sYZ')]
        classes = []
        for R in ops:
            lab = _match_mat(R, templates)
            if lab is None:
                raise RuntimeError('D2h op unmatched')
            classes.append(lab)
        cols = ['E', 'C2Z', 'C2Y', 'C2X', 'i', 'sXY', 'sXZ', 'sYZ']
        # Convention of the benchmark reference tables for planar D2h
        # molecules: x is perpendicular to the molecular plane, y the short
        # and z the long in-plane axis.  Our D2h block above was built with
        # Z = plane normal, X = long and Y = short in-plane axis, so the
        # transposition X <-> Z exchanges the B1 and B3 labels (g and u)
        # while leaving B2 (and A, Au) unchanged.
        tab = {
            'Ag': [1, 1, 1, 1, 1, 1, 1, 1],
            'B3g': [1, 1, -1, -1, 1, 1, -1, -1],
            'B2g': [1, -1, 1, -1, 1, -1, 1, -1],
            'B1g': [1, -1, -1, 1, 1, -1, -1, 1],
            'Au': [1, 1, 1, 1, -1, -1, -1, -1],
            'B3u': [1, 1, -1, -1, -1, -1, 1, 1],
            'B2u': [1, -1, 1, -1, -1, 1, -1, 1],
            'B1u': [1, -1, -1, 1, -1, 1, 1, -1],
        }
        irreps = {k: (1, np.array([v[cols.index(cl)] for cl in classes], float))
                  for k, v in tab.items()}
        return dict(kind=kind, ops=ops, center=c, group=group, classes=np.array(classes),
                    irreps=irreps, frame=dict(X=Xax, Y=Yax, Z=Z), R0=R0)

    if group == 'D6h':
        C6 = [R for R in proper if abs(np.trace(R) - 2) < 1e-4]
        # C6 rotation by +-60: pick one
        R6 = C6[0]
        w, v = np.linalg.eig(R6)
        Z = np.real(v[:, int(np.argmin(np.abs(w - 1)))])
        Z /= np.linalg.norm(Z)
        # in-plane C2 axes
        c2in = []
        for R in proper:
            if abs(np.trace(R) + 1) < 1e-4:
                u = np.linalg.eigh(R)[1][:, int(np.argmax(np.linalg.eigh(R)[0]))]
                if abs(u@Z) < 1e-3:
                    c2in.append(u/np.linalg.norm(u))
        # choose X through most atoms
        counts = []
        for u in c2in:
            perp = R0 - np.outer(R0@u, u)
            counts.append(int(np.sum(np.linalg.norm(perp, axis=1) < 2e-2)))
        Xax = c2in[int(np.argmax(counts))]
        Xax = Xax/np.linalg.norm(Xax)
        Yax = np.cross(Z, Xax)
        Yax /= np.linalg.norm(Yax)
        O = np.column_stack([Xax, Yax, Z])
        # templates in the frame coordinates
        templates = []
        for k in range(6):
            ang = 2*np.pi*k/6
            R = np.eye(3) if k == 0 else _rotz(ang)
            if k == 0:
                cl = 'E'
            elif k in (1, 5):
                cl = 'C6'
            elif k in (2, 4):
                cl = 'C3'
            else:
                cl = 'C2z'
            templates.append((O@R@O.T, cl))
        for j in range(6):
            phi = np.pi*j/6
            R = _c2([np.cos(phi), np.sin(phi), 0])
            cl = "C2p" if j % 2 == 0 else "C2pp"
            templates.append((O@R@O.T, cl))
        classes = []
        for R in ops:
            det = np.linalg.det(R)
            P = R if det > 0 else -R
            lab = _match_mat(P, templates)
            if lab is None:
                raise RuntimeError('D6h op unmatched')
            classes.append((lab, det > 0))
        tab = {
            'A1': [1, 1, 1, 1, 1, 1],
            'A2': [1, 1, 1, 1, -1, -1],
            'B1': [1, -1, 1, -1, 1, -1],
            'B2': [1, -1, 1, -1, -1, 1],
            'E1': [2, 1, -1, -2, 0, 0],
            'E2': [2, -1, -1, 2, 0, 0],
        }
        col = {'E': 0, 'C6': 1, 'C3': 2, 'C2z': 3, 'C2p': 4, 'C2pp': 5}
        irreps = {}
        for name, row in tab.items():
            dim = 2 if name.startswith('E') else 1
            for par, ps in (('g', 1), ('u', -1)):
                ch = []
                for cl, proper in classes:
                    val = row[col[cl]]
                    if not proper:
                        val = val*ps
                    ch.append(val)
                irreps[name + par] = (dim, np.array(ch, float))
        return dict(kind=kind, ops=ops, center=c, group=group, classes=classes,
                    irreps=irreps, frame=dict(X=Xax, Y=Yax, Z=Z), R0=R0)

    raise RuntimeError(group)


# ---------------------------------------------------------- many-body characters
def _slater_matrices(U, strings, k):
    """Many-body representation of U (k x k) on the determinants of `strings`
    (array of occupation bit masks).  M[new, old] = det(U[new_occ, old_occ])."""
    occ = [[p for p in range(k) if (int(s) >> p) & 1] for s in strings]
    dim = len(strings)
    M = np.zeros((dim, dim))
    for b in range(dim):
        cols = occ[b]
        for a in range(dim):
            rows = occ[a]
            M[a, b] = np.linalg.det(U[np.ix_(rows, cols)])
    return M


def state_characters(state, Us, k, cache=None):
    """Characters <Psi|U_g|Psi> of one FCI state (needs detail=True spectrum rows)."""
    c = state['c']
    sta, stb = state['st']
    if cache is None:
        cache = {}
    if 'mb' not in cache:
        cache['mb'] = [(_slater_matrices(U, sta, k), _slater_matrices(U, stb, k))
                       for U in Us]
    out = []
    for (Ma, Mb) in cache['mb']:
        Cp = Ma@c@Mb.T
        out.append(float(np.sum(c*Cp)))
    return np.array(out)


def match_irrep(chars, group_info, tol=1e-3, deg=None):
    """Return the best irrep label, its dimension and score for a character vector.

    ``score`` is the mean projector weight per state:
    (dim / (|G| * deg)) sum_g chi_state(g) chi_irrep(g).  It equals one for a
    pure complete multiplet (deg == dim) and for a single pure component of a
    degenerate irrep (deg == 1).  Without ``deg`` a single state is assumed."""
    ops_ch = np.asarray(chars, float)
    n = len(ops_ch)
    deg_eff = max(1, int(deg)) if deg is not None else 1
    best = None
    for lab, (dim, ch) in group_info['irreps'].items():
        mult = float(np.dot(ops_ch, ch))/n
        weight = float(dim)*mult/deg_eff
        err = abs(1.0 - weight)
        key = (round(err, 12), 0 if int(dim) == deg_eff else 1)
        if best is None or key < best[0]:
            best = (key, lab, dim, err, weight)
    return best[1], best[2], best[3], best[4]


def assign_multiplets(spectrum, Us, k, group_info, mult_tol=1e-4):
    """Group FCI states (detail=True rows) into symmetry multiplets and label them.

    Returns a list of dicts: mult, irrep, dim, e (mean energy), e_list, states (indices),
    w2 (mean doubles weight), deg (number of computed states grouped)."""
    states = spectrum
    used = [False]*len(states)
    out = []
    order = sorted(range(len(states)), key=lambda i: states[i]['e'])
    # characters per state
    cache = {}
    chars = [state_characters(st, Us, k, cache) for st in states]
    for i in order:
        if used[i]:
            continue
        if i == 0 or True:
            pass
        group = [i]
        used[i] = True
        for j in order:
            if used[j] or states[j]['mult'] != states[i]['mult']:
                continue
            if abs(states[j]['e'] - states[i]['e']) < mult_tol:
                # near-degenerate state of the same multiplicity
                group.append(j)
                used[j] = True
        tot = np.sum([chars[j] for j in group], axis=0)
        lab, dim, err, score = match_irrep(tot, group_info, deg=len(group))
        if dim != len(group) and err > 1e-2:
            # try to split the near-degenerate group by irreps if mixing of different irreps
            pass
        out.append(dict(mult=int(states[i]['mult']), irrep=lab, dim=dim,
                        deg=len(group), e=float(np.mean([states[j]['e'] for j in group])),
                        e_list=[float(states[j]['e']) for j in group],
                        states=group,
                        w2=float(np.mean([states[j]['w'][2] for j in group])),
                        w1=float(np.mean([states[j]['w'][1] for j in group])),
                        w0=float(np.mean([states[j]['w'][0] for j in group])),
                        char_err=float(err)))
    out.sort(key=lambda x: x['e'])
    return out


def orbital_irreps(Us, k, group_info, energies):
    """Labels for the active orbitals: degenerate energy blocks are matched as a
    representation; returns a list of labels (one per orbital) and block info."""
    labels = [None]*k
    blocks = []
    used = [False]*k
    for p in range(k):
        if used[p]:
            continue
        blk = [q for q in range(k) if abs(energies[q] - energies[p]) < 1e-5]
        for q in blk:
            used[q] = True
        chars = np.array([float(sum(U[q, q] for q in blk)) for U in Us])
        lab, dim, err, score = match_irrep(chars, group_info, deg=len(blk))
        for q in blk:
            labels[q] = lab
        blocks.append(dict(orbitals=blk, irrep=lab, dim=dim, err=err))
    return labels, blocks
