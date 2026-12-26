"""Class-H probability W from a bare CASCI wavefunction.

The bare CASCI Hamiltonian is the ordinary frozen-core physical Hamiltonian in
the chosen rule-U active space (no DFA fitted correction, no static screening):

    h_eff_pq = <p|h_core|q> + sum_{I in core} [2(pq|II) - (pI|Iq)]
    g_pqrs   = active (pq|rs)

The canonical RKS reference defines the occupied subspace O (dimension no),
B = occupied orbitals strictly below the degenerate HOMO shell H (energies
within delta_H of the HOMO energy), and for a non-degenerate HOMO
W = <Psi|P_B|Psi> with P_B = prod_{p in B} n_{p alpha} n_{p beta}.  For a
degenerate HOMO shell we maximise the fixed-u definition

    W = max_{u in H, |u|=1} <Psi| P_B P_{H intersect u^perp} |Psi>.

Because B and H intersect u^perp together span the (no-1)-dimensional subspace
u^perp of O, the projector is a code-1 (one allowed hole direction) occupation
projector.  Only CI determinants with at most one O hole per spin (equivalently
one electron in the active virtual orbitals, up to spin imbalance) can
contribute; the projected norm is evaluated exactly with Slater determinant
overlaps in the rotated canonical O basis.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar, minimize
from pyscf import scf

from requant import fci_states
import requant as RQ


def bare_casci_data(ctx, delta_H=1e-3):
    """Return the bare frozen-core CASCI Hamiltonian and canonical subspaces."""
    mol = ctx['mol']
    m = ctx['m']
    C = ctx['C']
    no = ctx['no']
    no_a = int(ctx['nel']) // 2
    k = ctx['k']
    act = list(ctx['act'])
    occ = list(ctx['occ'])
    Ca = C[:, act]
    Co = C[:, occ]
    # Full canonical reference orbitals and energies.
    C_ref = m.mo_coeff
    moe_ref = m.mo_energy.copy()
    S = mol.intor('int1e_ovlp')
    U_mo = C_ref.T @ S @ C
    # CAS orbital classification in the canonical occupied/virtual partition.
    active_occ_pos = [j for j, a in enumerate(act) if a < no]
    active_vir_pos = [j for j, a in enumerate(act) if a >= no]
    if active_occ_pos and active_vir_pos:
        ordered_ok = max(active_occ_pos) < min(active_vir_pos)
    else:
        ordered_ok = True
    occ_leak = 0.0
    vir_leak = 0.0
    for j in range(k):
        w_occ = float(np.sum(np.abs(U_mo[:no, act[j]])**2))
        w_vir = float(np.sum(np.abs(U_mo[no:, act[j]])**2))
        if j in active_occ_pos:
            vir_leak = max(vir_leak, w_vir)
        else:
            occ_leak = max(occ_leak, w_occ)
    core_leak = 0.0
    for j in occ:
        core_leak = max(core_leak, float(np.sum(np.abs(U_mo[no:, j])**2)))
    # Core density and the physical frozen-core Hamiltonian.
    dc = 2.0 * Co @ Co.T
    hcore = m.get_hcore()
    vj, vk_full = scf.hf.get_jk(mol, dc)
    h1 = Ca.T @ (hcore + vj - 0.5 * vk_full) @ Ca
    g = ctx['gJ'].copy()
    ecore = float(mol.energy_nuc() + np.einsum('ij,ij', dc, hcore + 0.5*vj - 0.25*vk_full))
    # Canonical HOMO shell within delta_H and B strictly below it.
    e_occ = moe_ref[:no]
    e_homo = float(np.max(e_occ))
    H_idx = [int(i) for i in range(no) if abs(float(e_occ[i]) - e_homo) <= delta_H]
    B_idx = [int(i) for i in range(no) if i not in H_idx]
    # gap diagnostics
    below = [float(e_occ[i]) for i in range(no) if i not in H_idx]
    gap_below = float(e_homo - max(below)) if below else None
    gap_above = float(moe_ref[no] - e_homo) if no < len(moe_ref) else None
    return dict(
        C_ref=C_ref, moe_ref=moe_ref, U_mo=U_mo, no=no, k=k, nel=int(ctx['nel']),
        h1=h1, g=g, ecore=ecore, act=act, occ=occ, Ca=Ca, Co=Co,
        active_occ_pos=active_occ_pos, active_vir_pos=active_vir_pos,
        ordered_ok=bool(ordered_ok), occ_leak=float(occ_leak),
        vir_leak=float(vir_leak), core_leak=float(core_leak),
        H_idx=H_idx, B_idx=B_idx, d_H=len(H_idx), d_B=len(B_idx),
        e_homo=e_homo, e_H=[float(e_occ[i]) for i in H_idx],
        delta_H=float(delta_H), gap_below=gap_below, gap_above=gap_above,
    )


def _string_tables(bare, sta, stb):
    """Precompute occupation classification for CI strings of one spin."""
    no = bare['no']
    core = bare['occ']
    act = bare['act']
    occ_pos = bare['active_occ_pos']
    vir_pos = bare['active_vir_pos']
    d_c = len(core)
    tabs = []
    for strings in (sta, stb):
        rows = []
        for ia, s in enumerate(strings):
            s = int(s)
            occ_bits = [j for j in occ_pos if (s >> j) & 1]
            vir_bits = [j for j in vir_pos if (s >> j) & 1]
            N_O = d_c + len(occ_bits)
            h = no - N_O
            vmask = 0
            for r, j in enumerate(vir_pos):
                if (s >> j) & 1:
                    vmask |= (1 << r)
            # rows of the O-part determinant in creation order: core then active occ
            row_cols = list(core) + [act[j] for j in occ_bits]
            rows.append(dict(ia=ia, string=s, h=int(h), vmask=int(vmask),
                             row_cols=row_cols, N_O=int(N_O),
                             occ_bits=occ_bits, vir_bits=vir_bits))
        tabs.append(rows)
    return tabs


def _w_one_direction(bare, state, u_full, tabs=None, return_terms=False):
    """Evaluate W for one designated HOMO direction u_full (canonical O basis)."""
    no = bare['no']
    U_mo = bare['U_mo']
    O_coords = U_mo[:no, :]
    # Orthonormal basis Q with first column u_full.
    sv = np.linalg.svd(np.asarray(u_full, float)[:, None], full_matrices=True)[0]
    if sv[:, 0] @ u_full < 0:
        sv[:, 0] *= -1.0
    Q = sv
    OQ = Q.T @ O_coords
    c = state['c']
    sta, stb = state['st']
    if tabs is None:
        tabs = _string_tables(bare, sta, stb)
    # Precompute determinant amplitudes for contributing strings.
    amp_by_spin = []
    for tab in tabs:
        amps = {}
        for row in tab:
            h = row['h']
            if h not in (0, 1):
                continue
            if row['N_O'] != no - h:
                continue
            rows = np.asarray(row['row_cols'], int)
            if len(rows) == 0:
                if h == 0:
                    amp = 1.0
                else:
                    continue
            else:
                M = OQ[:, rows].T  # N_O x no
                if h == 0:
                    cols = np.arange(no)
                else:
                    cols = np.arange(1, no)
                if M.shape[0] != len(cols):
                    continue
                amp = float(np.linalg.det(M[:, cols]))
            amps[row['ia']] = (h, row['vmask'], amp)
        amp_by_spin.append(amps)
    acc = {}
    A = amp_by_spin[0]
    B = amp_by_spin[1]
    for ia, (ha, va, aa) in A.items():
        row_c = c[ia]
        for ib, (hb, vb, ab) in B.items():
            val = row_c[ib]
            if val == 0.0:
                continue
            key = (ha, va, hb, vb)
            acc[key] = acc.get(key, 0.0) + val * aa * ab
    w = float(sum(v * v for v in acc.values()))
    if return_terms:
        return w, acc, amp_by_spin
    return w


def _homo_directions(bare, u=None):
    """Return a canonical-O unit vector for u in the HOMO shell."""
    no = bare['no']
    H = bare['H_idx']
    if u is None:
        if len(H) != 1:
            raise ValueError('u is required for a degenerate HOMO shell')
        vec = np.zeros(no)
        vec[H[0]] = 1.0
        return vec
    u = np.asarray(u, float)
    vec = np.zeros(no)
    for r, idx in enumerate(H):
        vec[idx] = u[r]
    nrm = np.linalg.norm(vec)
    return vec / nrm if nrm > 0 else vec


def w_state(bare, state, nstarts=8, seed=1):
    """Compute W for one bare CASCI state, maximising over degenerate HOMO u.

    Returns a dict with W, d_H, optimizing u (in the canonical H shell basis),
    grid/best values and optimisation residual diagnostics.
    """
    d_H = bare['d_H']
    if d_H < 1:
        return dict(W=None, d_H=0, reason='no_occupied_HOMO_shell')
    if not bare['ordered_ok']:
        raise ValueError('active occupied/virtual columns are not ordered')
    sta, stb = state['st']
    tabs = _string_tables(bare, sta, stb)
    if d_H == 1:
        u = _homo_directions(bare)
        w = _w_one_direction(bare, state, u, tabs=tabs)
        return dict(W=float(w), d_H=1, u=[1.0], u_canonical=u.tolist(),
                    optimization='trivial', grid_max=float(w),
                    residual=0.0, ncalls=1)
    # d_H >= 2: deterministic global search over the projective sphere.
    def eval_u(u):
        return _w_one_direction(bare, state, _homo_directions(bare, u), tabs=tabs)
    if d_H == 2:
        npts = 360
        angles = np.linspace(0.0, np.pi, npts, endpoint=False)
        vals = np.array([eval_u([np.cos(a), np.sin(a)]) for a in angles])
        k = int(np.argmax(vals))
        a0 = float(angles[k])
        step = np.pi / npts
        res = minimize_scalar(lambda a: -eval_u([np.cos(a), np.sin(a)]),
                              bounds=(a0 - 2*step, a0 + 2*step),
                              method='bounded', options=dict(xatol=1e-10))
        abest = float(res.x)
        best = float(-res.fun)
        uopt = [float(np.cos(abest)), float(np.sin(abest))]
        gridmax = float(vals.max())
        residual = float(abs(res.jac) if hasattr(res, 'jac') and res.jac is not None else 0.0)
        return dict(W=best, d_H=int(d_H), u=uopt,
                    optimization='grid+minimize_scalar', grid_max=gridmax,
                    residual=residual, ncalls=npts + int(res.nfev))
    # d_H >= 3: deterministic Fibonacci grid then multiple local refinements.
    npts = 300
    pts = []
    golden = (1 + np.sqrt(5)) / 2
    for i in range(npts):
        z = 1.0 - 2.0 * (i + 0.5) / npts
        r = np.sqrt(max(0.0, 1.0 - z*z))
        phi = 2.0 * np.pi * i / golden
        pts.append([r*np.cos(phi), r*np.sin(phi), z])
    if d_H > 3:
        rng = np.random.default_rng(seed)
        for _ in range(npts):
            v = rng.standard_normal(d_H)
            pts.append(v / np.linalg.norm(v))
    pts = np.array([p if len(p) == d_H else np.r_[p, np.zeros(d_H-3)] for p in pts])
    vals = np.array([eval_u(p) for p in pts])
    order = np.argsort(-vals)
    best = -np.inf
    uopt = pts[order[0]].copy()
    residual = np.inf
    starts = []
    for idx in order[:min(nstarts, len(order))]:
        starts.append(pts[idx])
    # also add canonical basis directions and random starts
    rng = np.random.default_rng(seed + 17)
    for _ in range(min(nstarts, 4)):
        v = rng.standard_normal(d_H)
        starts.append(v / np.linalg.norm(v))
    for _ in range(d_H):
        e = np.zeros(d_H)
        e[_] = 1.0
        starts.append(e)
    for u0 in starts:
        def obj(x):
            x = np.asarray(x, float)
            n = np.linalg.norm(x)
            if n < 1e-14:
                return 1.0
            return -eval_u(x / n)
        res = minimize(obj, u0, method='BFGS',
                       options=dict(maxiter=300, gtol=1e-8))
        val = -float(res.fun)
        if val > best:
            best = val
            un = np.asarray(res.x, float)
            uopt = un / np.linalg.norm(un)
            residual = float(np.linalg.norm(res.jac))
    gridmax = float(vals.max())
    return dict(W=float(best), d_H=int(d_H), u=[float(x) for x in uopt],
                optimization='fibonacci+BFGS', grid_max=gridmax,
                residual=float(residual), ncalls=npts + len(starts)*50)


def bare_spectrum(ctx, nstates=40, detail=True, delta_H=1e-3):
    """Diagonalise the bare CASCI Hamiltonian and compute W for every root."""
    bare = bare_casci_data(ctx, delta_H=delta_H)
    sp = fci_states(bare['ecore'], bare['h1'], bare['g'], ctx['k'],
                    int(ctx['nel']), nstates, detail=detail)
    for st in sp:
        st['W_info'] = w_state(bare, st)
        st['W'] = st['W_info']['W']
    return bare, sp
