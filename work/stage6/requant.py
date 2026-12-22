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


def spectrum(ec, h, g, k, nel, nroots=10):
    s = fci.direct_spin1.FCI()
    s.conv_tol = 1e-10
    H = fci.direct_spin1.pspace(h, g, k, (nel//2, nel-nel//2), np=100000)[1]
    e, U = np.linalg.eigh(H)
    out = []
    dim = fci.cistring.num_strings(k, nel//2)
    addr = fci.direct_spin1.pspace(h, g, k, (nel//2, nel-nel//2), np=100000)[0]
    for i in range(min(nroots, len(e))):
        c = np.zeros((dim, dim))
        aa, bb = addr if isinstance(addr, tuple) else divmod(addr, dim)
        c[aa, bb] = U[:, i]
        ss = fci.spin_op.spin_square0(c, k, (nel//2, nel-nel//2))[0]
        st = fci.cistring.make_strings(range(k), nel//2)
        ref = int(st[0])
        nx = np.array([bin(int(x) & ~ref).count('1') for x in st])
        R = nx[:, None] + nx[None, :]
        out.append(dict(e=ec+e[i], mult=int(round(np.sqrt(1+4*abs(ss)))),
                        w=[float((c[R == j]**2).sum()) for j in range(3)]))
    return out


def auto_space(m, nst, no, thr=0.12, kmax=5):
    """Active orbitals = state-averaged NTOs of the nst lowest triplet and nst lowest
    singlet TDA states with participation > thr; inactive blocks semicanonicalised."""
    Do = 0
    Dv = 0
    for sg in (False, True):
        td = m.TDA()
        td.singlet = sg
        td.nstates = nst
        td.kernel()
        for x, _ in td.xy:
            x = x/np.linalg.norm(x)
            Do = Do + x@x.T/2/nst
            Dv = Dv + x.T@x/2/nst
    C = m.mo_coeff.copy()
    F = np.diag(m.mo_energy)
    eo, Uo = np.linalg.eigh(-Do)
    ev, Uv = np.linalg.eigh(-Dv)
    no_a = max(1, int((-eo > thr).sum()))
    nv_a = max(1, int((-ev > thr).sum()))

    def semi(U, na, f):
        A, B = U[:, :na], U[:, na:]
        out = []
        for X in (A, B):
            e, u = np.linalg.eigh(X.T@f@X)
            out.append((e, X@u))
        return out
    a, i = semi(Uo, no_a, F[:no, :no])
    b, v = semi(Uv, nv_a, F[no:, no:])
    Co, Cv = C[:, :no], C[:, no:]
    C = np.hstack([Co@i[1], Co@a[1], Cv@b[1], Cv@v[1]])
    e = np.concatenate([i[0], a[0], b[0], v[0]])
    return C, e, list(range(no-no_a, no+nv_a)), 2*no_a, no_a+nv_a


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


def prepare(at, basis, xc, nel, k, level=1, screen=True, mode='current', scale=SC):
    mol = gto.M(atom=at, basis=basis, verbose=0)
    m = dft.RKS(mol)
    m.xc = xc
    m.grids.level = level
    m.conv_tol = 1e-10
    m.kernel()
    ni = m._numint
    C = m.mo_coeff.copy()
    no = mol.nelectron//2
    moe = m.mo_energy.copy()
    if nel == 'auto':
        C, moe, act, nel, k = auto_space(m, k, no)
    else:
        act = None
    lab = mol.ao_labels(fmt=None)
    pi = np.array([l[3] in ('x', 'xy', 'xz') for l in lab])
    wpi = (C[pi]**2).sum(0)/(C**2).sum(0)
    idx = [i for i in range(len(wpi)) if wpi[i] > .99]
    if act is None:
        act = [i for i in idx if i < no][-nel//2:] + [i for i in idx if i >= no][:k-nel//2]
    occ = [i for i in range(no) if i not in act]
    vir = [i for i in range(no, mol.nao) if i not in act]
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
               screen=screen, mode=mode, scale=scale)
    if screen:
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
    if mode == 'current':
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
    r = np.sqrt(((A@sol - b)**2).mean())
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
