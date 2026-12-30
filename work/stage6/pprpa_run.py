"""Full pp-RPA on the N-2 closed-shell reference (full occupied/virtual space).

Uses PySCF's RppRPADavidson (channel='pp', nocc_act=None, nvir_act=None) for
production and RppRPADirect as the dense validation oracle on the same N-2
reference.  Both solvers use the same prebuilt density-fitting object/auxiliary
basis and the same HOMO-LUMO midpoint chemical potential.

Excitations are omega_n - omega_0, where omega_0 is the lowest singlet pp
eigenvalue (the pp-RPA excitation zero of the benchmark protocol), shared by
both spin channels.  Multiplicity, spatial irrep (from summed pp pair
amplitudes over a complete degenerate group), the raw double character
sum_{a,b>0}|Y_ab|^2 and its normalized fraction are recorded.  Raw d is a
character diagnostic, not a probability in [0,1].
"""
import argparse
import json
import os
import time

import numpy as np
from pyscf import dft, gto
from pyscf.pprpa.rpprpa_direct import RppRPADirect
from pyscf.pprpa.rpprpa_davidson import RppRPADavidson

import main_orbitals as MO
import symmetry as SYM
import task4 as T4

HA = 27.2114
IRREP_WEIGHT_MIN = 0.9  # minimum mean projector weight for a pure irrep label


def pp_pair_maps(norb, mult):
    if mult == 's':
        return np.tril_indices(norb, 0)
    return np.tril_indices(norb, -1)


def vec_to_pairmat(y, rows, cols, norb, mult):
    P = np.zeros((norb, norb))
    if mult == 's':
        for val, a, b in zip(y, rows, cols):
            if a == b:
                P[a, a] = val
            else:
                P[a, b] = P[b, a] = val / np.sqrt(2.0)
    else:
        for val, a, b in zip(y, rows, cols):
            P[a, b] = val / np.sqrt(2.0)
            P[b, a] = -val / np.sqrt(2.0)
    return P


def pairmat_to_vec(P, rows, cols, mult):
    y = np.empty(len(rows))
    if mult == 's':
        for k, (a, b) in enumerate(zip(rows, cols)):
            y[k] = P[a, a] if a == b else np.sqrt(2.0) * P[a, b]
    else:
        for k, (a, b) in enumerate(zip(rows, cols)):
            y[k] = np.sqrt(2.0) * P[a, b]
    return y


def pair_characters(y, rows, cols, norb, mult, U_list):
    y = y / np.linalg.norm(y)
    P = vec_to_pairmat(y, rows, cols, norb, mult)
    ch = []
    for U in U_list:
        Pp = U @ P @ U.T
        yp = pairmat_to_vec(Pp, rows, cols, mult)
        ch.append(float(np.dot(y, yp)))
    return np.array(ch)


def orbital_rep(mol, C, A_list):
    S = mol.intor('int1e_ovlp')
    return [C.T @ S @ (A.T @ C) for A in A_list]


def reference_symmetry(Uo_list, Uv_list, tol=1e-2):
    """Diagnose whether the occupied/virtual subspaces are closed under the group.

    A symmetry-pure closed-shell determinant gives unitary representation
    matrices on both subspaces; symmetry breaking (for example a closed-shell
    RKS solution of an open-shell N-2 dication) shows up as a large unitarity
    defect.  The defect is recorded so irrep weights can be interpreted with
    the reference symmetry state in view.
    """
    def defect(Ulist):
        worst = 0.0
        for U in Ulist:
            k = U.shape[0]
            if k == 0:
                continue
            worst = max(worst, float(np.linalg.norm(U.T @ U - np.eye(k), 2)))
        return worst
    occ = defect(Uo_list)
    vir = defect(Uv_list)
    return dict(occ_unitarity=occ, vir_unitarity=vir,
                max_unitarity=max(occ, vir), threshold=float(tol),
                reference_broken=bool(max(occ, vir) > tol))


def irrep_projections(chars, info):
    """Return multiplicity m_lambda = <chi_state, chi_lambda>/|G| and dimension."""
    out = {}
    for lab, (dim, ch) in info['irreps'].items():
        score = float(np.dot(chars, ch)) / len(chars)
        out[lab] = dict(dim=int(dim), multiplicity=float(score))
    return out


def analyze_states(exci_pp, xy_pp, nocc, nvir, mult, e0, info, Uo_list, Uv_list,
                   ntop=40, deg_tol_eV=1e-3, classes=None, home=None):
    """Analyze pp-addition roots.

    ``exci_pp`` contains pp roots only (no hole-hole prefix); ``xy_pp`` rows are
    the corresponding full eigenvectors [X_hh, Y_pp].
    """
    oo_dim = nocc * (nocc + 1) // 2 if mult == 's' else nocc * (nocc - 1) // 2
    rows, cols = pp_pair_maps(nvir, mult)
    maskd = (rows > 0) & (cols > 0)
    deg_tol = deg_tol_eV / HA
    roots = []
    for w in range(len(exci_pp)):
        vec = np.asarray(xy_pp[w], dtype=float)
        x = vec[:oo_dim]
        y = vec[oo_dim:]
        yn2 = float(np.sum(y * y))
        xn2 = float(np.sum(x * x))
        metric = yn2 - xn2
        if metric <= 0.0:
            continue
        d_raw = float(np.sum(y[maskd] ** 2))
        d_frac = float(d_raw / max(yn2, 1e-300))
        roots.append(dict(e=float(exci_pp[w]), w=w, x=x, y=y,
                          yn2=yn2, xn2=xn2, metric=metric,
                          d_raw=d_raw, d_frac=d_frac))
    roots.sort(key=lambda r: r['e'])
    # Deterministic top selection with complete degenerate edge cluster.
    sel = []
    lim = None
    for r in roots:
        if lim is None or r['e'] <= lim + deg_tol:
            sel.append(r)
            if len(sel) >= ntop:
                lim = r['e']
        else:
            break
    mults = []
    used = [False] * len(sel)
    for i, r in enumerate(sel):
        if used[i]:
            continue
        grp = [i]
        used[i] = True
        for j in range(i + 1, len(sel)):
            if not used[j] and abs(sel[j]['e'] - r['e']) <= deg_tol:
                grp.append(j)
                used[j] = True
        chars = None
        leads = []
        for j in grp:
            rj = sel[j]
            ynorm = rj['y'] / np.linalg.norm(rj['y'])
            ch = pair_characters(ynorm, rows, cols, nvir, mult, Uv_list)
            chars = ch if chars is None else chars + ch
            k = int(np.argmax(np.abs(rj['y'])))
            leads.append((int(rows[k]), int(cols[k]),
                          float(rj['y'][k] / max(1e-300, np.linalg.norm(rj['y'])))))
        # Choose the irrep with the largest mean projector weight per state
        # w_lambda = dim_lambda * <chi_state, chi_lambda> / (|G| * deg).
        # For a pure multiplet (complete or a single component) w = 1; a mixed
        # state is labelled 'mixed' rather than assigned an arbitrary irrep.
        proj = irrep_projections(chars, info)
        deg = max(1, len(grp))
        best = None
        for lab, (dm, ch) in info['irreps'].items():
            sc = float(np.dot(chars, ch)) / len(chars)
            w = float(dm) * sc / deg
            er = abs(1.0 - w)
            key = (round(er, 12), 0 if int(dm) == deg else 1)
            if best is None or key < best[0]:
                best = (key, lab, int(dm), er, w, sc)
        _, best_lab, dim, err, weight, score = best
        pure = bool(weight >= IRREP_WEIGHT_MIN)
        lab = best_lab if pure else 'mixed'
        irrep_weights = {
            k: dict(dim=v['dim'], multiplicity=v['multiplicity'],
                    weight=float(v['dim'] * v['multiplicity'] / deg))
            for k, v in proj.items()}
        e_mean = float(np.mean([sel[j]['e'] for j in grp]))
        mults.append(dict(
            mult=(1 if mult == 's' else 3), irrep=lab, dim=int(dim),
            deg=len(grp), char_err=float(err), irrep_score=float(weight),
            irrep_weight=float(weight), irrep_best=best_lab,
            irrep_pure=bool(pure), irrep_weight_min=float(IRREP_WEIGHT_MIN),
            irrep_scores=irrep_weights,
            e=float(e_mean), omega_eV=float(e_mean * HA),
            e_abs_eV=float((e_mean - e0) * HA),
            d=float(np.mean([sel[j]['d_raw'] for j in grp])),
            d_raw=float(np.mean([sel[j]['d_raw'] for j in grp])),
            d_frac=float(np.mean([sel[j]['d_frac'] for j in grp])),
            pp_norm_raw=float(np.mean([sel[j]['yn2'] for j in grp])),
            hh_norm=float(np.mean([sel[j]['xn2'] for j in grp])),
            metric=float(np.mean([sel[j]['metric'] for j in grp])),
            lead=leads[0],
            types=None if classes is None else MO.mean_types(
                [MO.pair_types(vec_to_pairmat(sel[j]['y'], rows, cols, nvir, mult),
                               classes, home) for j in grp]),
            roots=[int(sel[j]['w']) for j in grp],
        ))
        # record any mismatch between group size and irrep dimension
        mults[-1]['dim_matches_group'] = bool(int(dim) == len(grp))
    mults.sort(key=lambda m: m['e'])
    return mults


def aux_metadata(m, auxbasis_override=None):
    mol = m.mol
    wdf = getattr(m, 'with_df', None)
    d = dict(override=auxbasis_override)
    if wdf is not None:
        try:
            d['naux'] = int(wdf.get_naoaux())
        except Exception:
            pass
        bas = getattr(wdf, 'auxbasis', None)
        if isinstance(bas, dict):
            names = {}
            for el in sorted({a[0] for a in mol._atom}):
                b = bas.get(el)
                if isinstance(b, str):
                    names[el] = b
                elif b is None:
                    names[el] = None
                else:
                    names[el] = 'custom'
            d['auxbasis_names'] = names
        else:
            try:
                b = str(bas)
            except Exception:
                b = None
            d['auxbasis_name'] = b
    return d


def build_reference(name, xc, basis='6-31+g*', charge=2, auxbasis=None,
                    max_memory=2000, conv_tol=1e-10):
    mol = gto.M(atom=T4.geometry(name), basis=basis, charge=charge, verbose=0)
    mol.max_memory = max_memory
    m = dft.RKS(mol)
    if auxbasis is not None:
        m = m.density_fit(auxbasis=auxbasis)
    else:
        m = m.density_fit()
    m.xc = xc
    m.conv_tol = conv_tol
    m.conv_tol_grad = 1e-6
    m.max_cycle = 150
    m.init_guess = 'atom'
    m.kernel()
    if not m.converged:
        # Stabilised retry for difficult closed-shell N-2 references.
        m.level_shift = 0.3
        m.diis_space = 12
        m.max_cycle = 300
        m.kernel()
    if not m.converged:
        try:
            m2 = m.newton()
            m2.conv_tol = conv_tol
            m2.conv_tol_grad = 1e-6
            m2.max_cycle = 100
            m2.kernel()
            if m2.converged:
                m = m2
        except Exception:
            pass
    return mol, m


def make_solver(m, solver='davidson', nroot=40, max_vec=400, max_iter=150,
                residue=1e-8, hh_state=5, pp_state=None, auxbasis=None):
    if solver == 'davidson':
        pr = RppRPADavidson(
            m, nocc_act=None, nvir_act=None, channel='pp', nroot=int(nroot),
            max_vec=int(max_vec), max_iter=int(max_iter),
            residue_thresh=float(residue), auxbasis=auxbasis)
    elif solver == 'direct':
        pr = RppRPADirect(
            m, nocc_act=None, nvir_act=None, hh_state=int(hh_state),
            pp_state=int(pp_state or nroot), nelec='n-2', auxbasis=auxbasis)
    else:
        raise ValueError(solver)
    pr.verbose = 0
    return pr


def solve_spin(pr, solver, mu, no, nvir):
    pr.kernel(mu)
    oo_dim = no * (no + 1) // 2 if mu == 's' else no * (no - 1) // 2
    if solver == 'direct':
        exci_full = np.asarray(pr.exci_s if mu == 's' else pr.exci_t, float)
        xy_full = np.asarray(pr.xy_s if mu == 's' else pr.xy_t, float)
        exci_pp = exci_full[oo_dim:]
        xy_pp = xy_full[oo_dim:]
    else:
        exci_pp = np.asarray(pr.exci_s if mu == 's' else pr.exci_t, float)
        xy_pp = np.asarray(pr.xy_s if mu == 's' else pr.xy_t, float)
    return exci_pp, xy_pp


def run_molecule(name, xc, basis='6-31+g*', ntop=40, solver='davidson',
                 nroot=40, max_vec=400, max_iter=150, residue=1e-8,
                 hh_state=5, pp_state=None, auxbasis=None, charge=2,
                 max_memory=2000, save_roots=None, nocc_act=None, nvir_act=None):
    t0 = time.time()
    geom = T4.geometry(name)
    info = SYM.analyze_group(geom)
    mol, m = build_reference(name, xc, basis=basis, charge=charge,
                             auxbasis=auxbasis, max_memory=max_memory)
    if not m.converged:
        raise RuntimeError(f'N-2 reference SCF did not converge for {name} {xc}')
    # PySCF drops linearly dependent orbitals, so count the orbitals, not the AOs.
    no, nmo = mol.nelectron // 2, m.mo_coeff.shape[1]
    nvir = nmo - no
    rec = dict(molecule=name, functional=xc, basis=basis, charge=int(charge),
               converged=bool(m.converged), e_n2=float(m.e_tot),
               nocc=no, nvir=nvir, nao=mol.nao, symmetry=info['group'],
               solver=solver, nroot=int(nroot), max_vec=int(max_vec),
               max_iter=int(max_iter), residue_thresh=float(residue),
               aux=aux_metadata(m, auxbasis),
               seconds_prep=round(time.time() - t0, 1))
    pr = make_solver(m, solver=solver, nroot=nroot, max_vec=max_vec,
                     max_iter=max_iter, residue=residue, hh_state=hh_state,
                     pp_state=pp_state, auxbasis=auxbasis)
    A_list, aores = SYM.ao_representations(mol, info['ops'], info['center'])
    Co = m.mo_coeff[:, :no]
    Cv = m.mo_coeff[:, no:]
    Uo_list = orbital_rep(mol, Co, A_list)
    Uv_list = orbital_rep(mol, Cv, A_list)
    rec['reference_symmetry'] = reference_symmetry(Uo_list, Uv_list)
    # The electron pair of the ground state sits in the lowest empty level of the
    # (N-2)-electron molecule; everything above it is empty in the N-electron one.
    ev = np.asarray(m.mo_energy[no:])
    home = [a for a in range(nvir) if ev[a] - ev[0] < 1e-5]
    labels, _ = SYM.orbital_irreps(Uv_list, nvir, info, ev)
    try:
        classes = MO.orbital_classes(info, geom, Uv_list, labels,
                                     [a in home for a in range(nvir)],
                                     MO.valence_weights(mol, Cv))
        rec['classes'] = classes
    except ValueError as ex:
        classes = None
        rec['classes_error'] = str(ex)
    if rec['reference_symmetry']['reference_broken']:
        print(f"  WARNING {name} {xc}: N-2 reference breaks {info['group']} "
              f"(occ defect {rec['reference_symmetry']['occ_unitarity']:.3g}, "
              f"vir defect {rec['reference_symmetry']['vir_unitarity']:.3g}); "
              "irrep weights are pair-amplitude projections only", flush=True)
    raw = {}
    for mu in ('s', 't'):
        t = time.time()
        exci_pp, xy_pp = solve_spin(pr, solver, mu, no, nvir)
        raw[mu] = (exci_pp, xy_pp)
        rec.setdefault('raw', {})[mu] = round(time.time() - t, 1)
        rec.setdefault('solver_roots', {})[mu] = int(len(exci_pp))
    e0_s = float(np.min(raw['s'][0])) if len(raw['s'][0]) else None
    e0_t = float(np.min(raw['t'][0])) if len(raw['t'][0]) else None
    # Benchmark convention: the excitation zero is the lowest singlet pp
    # eigenvalue, shared by both spin channels.  The triplet lowest root is
    # recorded separately and is never mixed into the zero.
    e0 = e0_s if e0_s is not None else e0_t
    if e0 is None:
        raise RuntimeError(f'no pp-addition roots for {name} {xc}')
    rec['e0_common_eV'] = float(e0 * HA)
    rec['e0_zero'] = 'lowest_singlet_pp'
    rec['e0_s_eV'] = None if e0_s is None else float(e0_s * HA)
    rec['e0_t_eV'] = None if e0_t is None else float(e0_t * HA)
    out = {}
    for mu in ('s', 't'):
        t = time.time()
        exci_pp, xy_pp = raw[mu]
        mults = analyze_states(exci_pp, xy_pp, no, nvir, mu, e0, info,
                               Uo_list, Uv_list, ntop=ntop,
                               classes=classes, home=home)
        out[mu] = dict(seconds=round(time.time() - t, 1),
                       n_roots=int(len(exci_pp)),
                       lowest_pp_eV=float(np.min(exci_pp) * HA) if len(exci_pp) else None,
                       multiplets=mults)
        print(f'  ppRPA {name} {xc} {mu} ({solver}) roots {len(exci_pp)} '
              f'groups {len(mults)} {out[mu]["seconds"]}s', flush=True)
        for mlt in mults[:12]:
            print(f"    {mlt['mult']}{mlt['irrep']} deg {mlt['deg']}/{mlt['dim']} "
                  f"w {mlt['irrep_weight']:.3f} omega {mlt['omega_eV']:.3f} "
                  f"exc {mlt['e_abs_eV']:.3f} d_raw {mlt['d_raw']:.3f} "
                  f"d_frac {mlt['d_frac']:.2f}", flush=True)
        if save_roots:
            fn = save_roots + f'_{solver}_{mu}.npz'
            np.savez_compressed(fn, exci=exci_pp, xy=xy_pp)
    rec['s'] = out['s']
    rec['t'] = out['t']
    rec['seconds'] = round(time.time() - t0, 1)
    rec['aores'] = float(aores)
    rec['aux_after'] = aux_metadata(m, auxbasis)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mols', required=True)
    ap.add_argument('--xc', default='b3lyp')
    ap.add_argument('--basis', default='6-31+g*')
    ap.add_argument('--outdir', default='results/pprpa')
    ap.add_argument('--solver', choices=['direct', 'davidson'], default='davidson')
    ap.add_argument('--nroot', type=int, default=40)
    ap.add_argument('--max-vec', type=int, default=400)
    ap.add_argument('--max-iter', type=int, default=150)
    ap.add_argument('--residue', type=float, default=1e-8)
    ap.add_argument('--hh-state', type=int, default=5)
    ap.add_argument('--pp-state', type=int, default=None)
    ap.add_argument('--auxbasis', default=None)
    ap.add_argument('--charge', type=int, default=2)
    ap.add_argument('--ntop', type=int, default=40)
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    outdir = os.path.join(args.outdir, args.xc)
    os.makedirs(outdir, exist_ok=True)
    for name in args.mols.split(','):
        path = os.path.join(outdir, name + '.json')
        if os.path.exists(path) and not args.force:
            print('skip', path, flush=True)
            continue
        print('==', name, args.xc, args.solver, flush=True)
        try:
            rec = run_molecule(
                name, args.xc, basis=args.basis, ntop=args.ntop,
                solver=args.solver, nroot=args.nroot, max_vec=args.max_vec,
                max_iter=args.max_iter, residue=args.residue,
                hh_state=args.hh_state, pp_state=args.pp_state,
                auxbasis=args.auxbasis, charge=args.charge)
        except Exception as ex:
            import traceback
            traceback.print_exc()
            rec = dict(molecule=name, functional=args.xc, solver=args.solver,
                       error=f'{type(ex).__name__}: {ex}', failed=True)
        tmp = path + '.tmp'
        json.dump(rec, open(tmp, 'w'), indent=1, default=float)
        os.replace(tmp, path)
        print('==', name, 'done', rec.get('seconds'), flush=True)


if __name__ == '__main__':
    main()
