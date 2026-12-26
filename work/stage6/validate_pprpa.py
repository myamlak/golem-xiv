"""Validate RppRPADavidson against RppRPADirect and check DF auxiliary basis error.

Both solvers receive the same converged N-2 RKS reference object and therefore
the same MOs, orbital energies, chemical potential and density-fitting object.
All returned pp roots up to ``nroot`` (both spin channels) are compared: energy
(<= 1e-3 eV), irrep assignment, multiplicity, raw/normalized d and subspace
overlaps for near-degenerate clusters.  Raw eigenvectors are saved.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

import pprpa_run as PR
import symmetry as SYM
import task4 as T4

HA = PR.HA


def _sort_roots(exci, xy):
    exci = np.asarray(exci, float)
    xy = np.asarray(xy, float)
    idx = np.argsort(exci)
    return exci[idx], xy[idx]


def solve_both(m, info, solver, nroot, max_vec, max_iter, residue,
               hh_state=5, pp_state=None, auxbasis=None):
    pr = PR.make_solver(m, solver=solver, nroot=nroot, max_vec=max_vec,
                        max_iter=max_iter, residue=residue, hh_state=hh_state,
                        pp_state=pp_state, auxbasis=auxbasis)
    no = m.mol.nelectron // 2
    nmo = m.mo_coeff.shape[1]
    nvir = nmo - no
    out = {}
    for mu in ('s', 't'):
        exci, xy = PR.solve_spin(pr, solver, mu, no, nvir)
        exci, xy = _sort_roots(exci, xy)
        out[mu] = dict(exci=exci[:nroot], xy=xy[:nroot])
    return out


def compare_solvers(ref, dav, no, nvir, info, e0, deg_tol=5e-4):
    """Compare one spin channel's direct and Davidson roots."""
    ed = np.asarray(ref['exci'], float)
    ea = np.asarray(dav['exci'], float)
    n = min(len(ed), len(ea))
    diff = np.abs(ed[:n] - ea[:n]) * HA
    res = dict(n_compared=int(n),
               n_direct=int(len(ed)), n_davidson=int(len(ea)),
               max_energy_diff_eV=float(diff.max()) if n else None,
               mean_energy_diff_eV=float(diff.mean()) if n else None,
               per_root_diff_eV=diff.tolist(),
               energy_pass=bool(n > 0 and diff.max() <= 1e-3))
    # Pair-matrix overlaps: Y compact part; normalize each row.
    oo_dim = no * (no + 1) // 2 if False else None
    yd = np.asarray(ref['xy'], float)
    ya = np.asarray(dav['xy'], float)
    # infer oo_dim from vector length and spin channel passed via caller? use nocc
    # The caller stores it in dict.
    oo = ref.get('oo_dim')
    if oo is None:
        oo = dav.get('oo_dim')
    Yd = yd[:, oo:]
    Ya = ya[:, oo:]
    nd = np.linalg.norm(Yd, axis=1)
    na = np.linalg.norm(Ya, axis=1)
    Ydn = Yd / np.maximum(nd[:, None], 1e-300)
    Yan = Ya / np.maximum(na[:, None], 1e-300)
    ov = np.abs(Ydn @ Yan.T)
    ri, ci = linear_sum_assignment(-ov[:n, :n])
    root_ov = [float(ov[i, j]) for i, j in zip(ri, ci)]
    res['root_abs_overlap'] = root_ov
    res['min_root_overlap'] = float(min(root_ov)) if root_ov else None
    # near-degenerate clusters: subspace principal overlaps
    clusters = []
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(ed[j] - ed[i]) <= deg_tol:
            j += 1
        if j - i > 1:
            Ud, sd, _ = np.linalg.svd(Ydn[i:j], full_matrices=False)
            Ua, sa, _ = np.linalg.svd(Yan[i:j], full_matrices=False)
            sv = np.linalg.svd(Ud.conj().T @ Ua, compute_uv=False)
            clusters.append(dict(start=i, end=j, n=int(j-i),
                                 min_singular=float(sv.min()) if len(sv) else 0.0,
                                 singular=[float(x) for x in sv]))
        i = j
    res['degenerate_clusters'] = clusters
    res['min_cluster_singular'] = (float(min(c['min_singular'] for c in clusters))
                                   if clusters else None)
    # Analysis (irrep, mult, d) for both solvers with the common e0.
    Uo_list = ref.get('Uo_list')
    Uv_list = ref.get('Uv_list')
    if Uo_list is not None and Uv_list is not None:
        md = PR.analyze_states(ed, yd, no, nvir, ref['mult_char'], e0, info,
                               Uo_list, Uv_list, ntop=n)
        ma = PR.analyze_states(ea, ya, no, nvir, ref['mult_char'], e0, info,
                               Uo_list, Uv_list, ntop=n)
        res['multiplets_direct'] = [{k: v for k, v in x.items()
                                     if k in ('mult', 'irrep', 'deg', 'omega_eV',
                                              'e_abs_eV', 'd_raw', 'd_frac',
                                              'char_err', 'roots')}
                                    for x in md[:min(12, len(md))]]
        res['multiplets_davidson'] = [{k: v for k, v in x.items()
                                       if k in ('mult', 'irrep', 'deg', 'omega_eV',
                                                'e_abs_eV', 'd_raw', 'd_frac',
                                                'char_err', 'roots')}
                                      for x in ma[:min(12, len(ma))]]
        # match multiplets by (mult, irrep, order) and compare d_raw/e
        byd = {}
        for x in md:
            byd.setdefault((x['mult'], x['irrep']), []).append(x)
        bya = {}
        for x in ma:
            bya.setdefault((x['mult'], x['irrep']), []).append(x)
        mism = []
        for key in sorted(set(byd) | set(bya)):
            xd = sorted(byd.get(key, []), key=lambda x: x['omega_eV'])
            xa = sorted(bya.get(key, []), key=lambda x: x['omega_eV'])
            for z, (u, v) in enumerate(zip(xd, xa)):
                mism.append(dict(mult=key[0], irrep=key[1], index=z,
                                 omega_diff_eV=float(abs(u['omega_eV'] - v['omega_eV'])),
                                 d_raw_diff=float(abs(u['d_raw'] - v['d_raw'])),
                                 d_frac_diff=float(abs(u['d_frac'] - v['d_frac']))))
        res['multiplet_mismatches'] = mism
        res['max_multiplet_d_raw_diff'] = (float(max(x['d_raw_diff'] for x in mism))
                                           if mism else None)
    return res


def system_validation(name, xc='b3lyp', basis='6-31+g*', nroot=30,
                      max_vec=500, max_iter=200, residue=1e-8,
                      save_prefix=None, outdir='results/pprpa_validation'):
    t0 = time.time()
    geom = T4.geometry(name)
    info = SYM.analyze_group(geom)
    mol, m = PR.build_reference(name, xc, basis=basis, charge=2)
    if not m.converged:
        raise RuntimeError(f'SCF not converged for {name}')
    no = mol.nelectron // 2
    nmo = mol.nao
    nvir = nmo - no
    A_list, aores = SYM.ao_representations(mol, info['ops'], info['center'])
    Uo_list = PR.orbital_rep(mol, m.mo_coeff[:, :no], A_list)
    Uv_list = PR.orbital_rep(mol, m.mo_coeff[:, no:], A_list)
    # run direct and Davidson on the same reference object
    t = time.time()
    direct = solve_both(m, info, 'direct', nroot, max_vec, max_iter, residue,
                        pp_state=nroot)
    t_direct = time.time() - t
    t = time.time()
    dav = solve_both(m, info, 'davidson', nroot, max_vec, max_iter, residue)
    t_dav = time.time() - t
    # common e0 per solver: lowest singlet pp root (benchmark convention)
    e0d = (float(np.min(direct['s']['exci'])) if len(direct['s']['exci'])
           else float(np.min(direct['t']['exci'])))
    e0a = (float(np.min(dav['s']['exci'])) if len(dav['s']['exci'])
           else float(np.min(dav['t']['exci'])))
    rec = dict(molecule=name, functional=xc, basis=basis, nocc=int(no),
               nvir=int(nvir), nao=int(nmo), solver_roots=int(nroot),
               seconds_direct=round(t_direct, 1), seconds_davidson=round(t_dav, 1),
               e0_common_direct_eV=float(e0d*HA),
               e0_common_davidson_eV=float(e0a*HA),
               e0_diff_eV=float(abs(e0d-e0a)*HA),
               aux=PR.aux_metadata(m), aores=float(aores), channels={})
    for mu in ('s', 't'):
        oo_dim = no*(no+1)//2 if mu == 's' else no*(no-1)//2
        r0 = dict(direct[mu]); a0 = dict(dav[mu])
        r0['oo_dim'] = oo_dim; a0['oo_dim'] = oo_dim
        r0['mult_char'] = mu; a0['mult_char'] = mu
        r0['Uo_list'] = Uo_list; r0['Uv_list'] = Uv_list
        a0['Uo_list'] = Uo_list; a0['Uv_list'] = Uv_list
        rec['channels'][mu] = compare_solvers(r0, a0, no, nvir, info,
                                              min(e0d, e0a))
    rec['max_energy_diff_eV'] = max(
        x['max_energy_diff_eV'] for x in rec['channels'].values()
        if x['max_energy_diff_eV'] is not None)
    rec['pass_energy'] = bool(all(x['energy_pass'] for x in rec['channels'].values()))
    rec['seconds'] = round(time.time() - t0, 1)
    if save_prefix:
        os.makedirs(os.path.dirname(save_prefix), exist_ok=True)
        for mu in ('s', 't'):
            np.savez_compressed(
                f'{save_prefix}_{mu}.npz',
                direct_exci=direct[mu]['exci'], direct_xy=direct[mu]['xy'],
                davidson_exci=dav[mu]['exci'], davidson_xy=dav[mu]['xy'])
    return rec


def aux_convergence(name, xc='b3lyp', basis='6-31+g*', nroot=20,
                    auxbasis_ref='def2-universal-jkfit', max_vec=300,
                    max_iter=150, residue=1e-8):
    """Davidson pp-RPA with default vs tighter auxiliary basis on same geometry."""
    out = {}
    for tag, aux in (('default', None), ('ref', auxbasis_ref)):
        mol, m = PR.build_reference(name, xc, basis=basis, charge=2,
                                    auxbasis=aux)
        if not m.converged:
            raise RuntimeError(f'SCF not converged for {name} {tag}')
        info = SYM.analyze_group(T4.geometry(name))
        no = mol.nelectron // 2
        nvir = mol.nao - no
        dav = solve_both(m, info, 'davidson', nroot, max_vec, max_iter, residue)
        e0 = min(float(np.min(dav[mu]['exci'])) for mu in ('s', 't')
                 if len(dav[mu]['exci']))
        out[tag] = dict(aux=PR.aux_metadata(m, aux),
                        e0_common_eV=float(e0*HA),
                        omega_eV={mu: [float((e - e0)*HA) for e in dav[mu]['exci']]
                                  for mu in ('s', 't')},
                        exci_eV={mu: [float(e*HA) for e in dav[mu]['exci']]
                                 for mu in ('s', 't')})
    diffs = {}
    for mu in ('s', 't'):
        a = np.array(out['default']['omega_eV'][mu])
        b = np.array(out['ref']['omega_eV'][mu])
        n = min(len(a), len(b))
        diffs[mu] = dict(n=int(n),
                         max_diff_eV=float(np.max(np.abs(a[:n]-b[:n]))) if n else None,
                         per_root_eV=np.abs(a[:n]-b[:n]).tolist())
    out['differences'] = diffs
    out['max_diff_eV'] = max(d['max_diff_eV'] for d in diffs.values()
                             if d['max_diff_eV'] is not None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--systems', default='Beryllium,Formaldehyde,Glyoxal')
    ap.add_argument('--df-systems', default='Beryllium,Formaldehyde')
    ap.add_argument('--xc', default='b3lyp')
    ap.add_argument('--basis', default='6-31+g*')
    ap.add_argument('--nroot', type=int, default=30)
    ap.add_argument('--max-vec', type=int, default=500)
    ap.add_argument('--max-iter', type=int, default=200)
    ap.add_argument('--residue', type=float, default=1e-8)
    ap.add_argument('--auxbasis-ref', default='def2-universal-jkfit')
    ap.add_argument('--outdir', default='results/pprpa_validation')
    ap.add_argument('--skip-direct', action='store_true')
    ap.add_argument('--skip-df', action='store_true')
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    res = {}
    if not args.skip_direct:
        for name in args.systems.split(','):
            print('== direct vs Davidson', name, flush=True)
            try:
                rec = system_validation(
                    name, xc=args.xc, basis=args.basis, nroot=args.nroot,
                    max_vec=args.max_vec, max_iter=args.max_iter,
                    residue=args.residue,
                    save_prefix=os.path.join(args.outdir, f'{name}_{args.xc}_raw'))
            except Exception as ex:
                import traceback
                traceback.print_exc()
                rec = dict(molecule=name, error=f'{type(ex).__name__}: {ex}',
                           failed=True)
            res.setdefault('direct_vs_davidson', {})[name] = rec
            print('  result:', {k: rec.get(k) for k in ('max_energy_diff_eV',
                                                       'pass_energy', 'seconds')},
                  flush=True)
    if not args.skip_df:
        for name in args.df_systems.split(','):
            print('== DF convergence', name, flush=True)
            try:
                rec = aux_convergence(name, xc=args.xc, basis=args.basis,
                                      nroot=min(args.nroot, 20),
                                      auxbasis_ref=args.auxbasis_ref)
            except Exception as ex:
                import traceback
                traceback.print_exc()
                rec = dict(molecule=name, error=f'{type(ex).__name__}: {ex}',
                           failed=True)
            res.setdefault('df_convergence', {})[name] = rec
            print('  DF max diff eV:', rec.get('max_diff_eV'), flush=True)
    fn = os.path.join(args.outdir, f'validation_{args.xc}.json')
    if os.path.exists(fn):
        try:
            prev = json.load(open(fn))
            for section in ('direct_vs_davidson', 'df_convergence'):
                if section in prev and section in res:
                    prev[section].update(res[section])
                elif section in prev:
                    res[section] = prev[section]
                elif section in res:
                    prev[section] = res[section]
            res = prev
        except Exception:
            pass
    json.dump(res, open(fn, 'w'), indent=1, default=float)
    print('wrote', fn, flush=True)


if __name__ == '__main__':
    main()
