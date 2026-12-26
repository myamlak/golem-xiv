"""Hypothesis 3 isolated-fragment fallback.

Each fragment operator is fitted only from determinant samples of that fragment
in isolation (its own electron number, own Sobol stream).  The two isolated
operators are then assembled with the exact interfragment Coulomb integrals,
interfragment nuclear attraction and nuclear repulsion.  No pair-sampled data
enters either fit.  For each cross-combination (A_i, B_j) the matched
size-consistency residual is

    dE0(i,j) = E_AB(i,j) - E_A(i) - E_B(j),

with the algebraically identical E_AB - 2 E_bar reported alongside.  The
same-fit duplication is retained only as an assembly identity control.

Baseline design: four independent isolated fits (A1, A2, B1, B2), N = 16384
per fit, four cross combinations, five separations.  The delta/lambda grid
uses the same fixed Sobol seeds and N; delta is the orbit covariance shift and
lambda the explicit ridge penalty of requant.orbit_fit (not rcond).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time

import numpy as np
from pyscf import ao2mo, fci, gto, scf

import cumulant
import requant as RQ

HA = RQ.HA
R = 1.6
SEPS = [3.5, 6.0, 10.0, 20.0, 50.0]
GRID_DELTA = [3e-4, 3e-3]
GRID_RIDGE = [3e-4, 3e-3]


def atoms(L):
    a = [('H', (0.0, 0.0, 0.0)), ('H', (0.0, 0.0, R))]
    if L:
        a += [('H', (L, 0.0, 0.0)), ('H', (L, 0.0, R))]
    return a


def embed(vec, block, nao, nfrag=2):
    out = np.zeros(nao * nfrag)
    if block == 0:
        out[:nao] = vec
    else:
        out[nao:] = vec
    return out


def monomer_fit(ctxm, N, seed, sigma=3.0, delta=1e-3, ridge=1e-3,
                nstates=4):
    t = time.time()
    r = RQ.orbit_fit(ctxm, N, seed, sigma=sigma, delta=delta, ridge=ridge,
                     nstates=nstates, detail=True)
    return dict(seed=int(seed), N=int(N), sigma=sigma, delta=delta, ridge=ridge,
                h=r['h'], g=r['g'], e_const=float(r['e_const']),
                rms=float(r['rms']),
                energies=[float(x['e']) for x in r['spectrum']],
                spectrum_detail=r['spectrum'],
                seconds=round(time.time() - t, 1))


def fragment_coeffs(fit):
    """Return coefficient variation diagnostics for one fitted H2 operator."""
    return dict(seed=fit['seed'], e0=float(fit['energies'][0]),
                exc=[float((e - fit['energies'][0]) * HA)
                     for e in fit['energies'][1:]],
                rms=fit['rms'],
                h=fit['h'].tolist(), g=fit['g'].tolist())


def local_dimer(ctxm, L):
    """Embed the isolated H2 active orbitals into the dimer AO basis."""
    mol_m = ctxm['mol']
    nao_m = mol_m.nao
    Ca_m = ctxm['Ca']
    at2 = atoms(L)
    molD = gto.M(atom=at2, basis='6-31g', verbose=0)
    molD.max_memory = 200
    SD = molD.intor('int1e_ovlp')
    embA = np.column_stack([embed(Ca_m[:, p], 0, nao_m, 2) for p in range(2)])
    embB = np.column_stack([embed(Ca_m[:, p], 1, nao_m, 2) for p in range(2)])
    # order [A0, B0, A1, B1] so fragment blocks are [0,2] and [1,3]
    emb = np.column_stack([embA[:, 0], embB[:, 0], embA[:, 1], embB[:, 1]])
    ov = emb.T @ SD @ emb
    w, V = np.linalg.eigh(ov)
    ovmh = (V * (1.0 / np.sqrt(np.maximum(w, 1e-30)))) @ V.T
    Ca_loc = emb @ ovmh
    OA = embA.T @ SD @ Ca_loc[:, [0, 2]]
    OB = embB.T @ SD @ Ca_loc[:, [1, 3]]
    atoms_A, atoms_B = [0, 1], [2, 3]
    e_nuc_mol = molD.energy_nuc()
    e_nuc_A = cumulant.nuc_repulsion(molD, atoms_A)
    e_nuc_B = cumulant.nuc_repulsion(molD, atoms_B)
    e_nuc_cross = e_nuc_mol - e_nuc_A - e_nuc_B
    hn_A = cumulant.nuclear_attraction(molD, Ca_loc[:, [0, 2]], atoms_B)
    hn_B = cumulant.nuclear_attraction(molD, Ca_loc[:, [1, 3]], atoms_A)
    g_exact = ao2mo.restore(1, ao2mo.kernel(molD, Ca_loc), 4)
    return dict(L=float(L), molD=molD, Ca_loc=Ca_loc, OA=OA, OB=OB,
                ixA=[0, 2], ixB=[1, 3], atoms_A=atoms_A, atoms_B=atoms_B,
                e_nuc_cross=float(e_nuc_cross), hn_A=hn_A, hn_B=hn_B,
                g_exact=g_exact, embA=embA, embB=embB,
                overlap_AB=float(np.abs(Ca_loc[:, [0, 2]].T @ SD @
                                        Ca_loc[:, [1, 3]]).max()),
                embed_orthogonality=float(np.max(np.abs(ov - np.eye(4)))))


def assemble_pair(fitA, fitB, loc):
    """Assemble the 4-orbital pair Hamiltonian from two isolated fits."""
    ixA, ixB = loc['ixA'], loc['ixB']
    OA, OB = loc['OA'], loc['OB']
    hA = OA.T @ fitA['h'] @ OA
    hB = OB.T @ fitB['h'] @ OB
    gA = np.einsum('pa,qb,rc,sd,pqrs->abcd', OA, OA, OA, OA, fitA['g'], optimize=True)
    gB = np.einsum('pa,qb,rc,sd,pqrs->abcd', OB, OB, OB, OB, fitB['g'], optimize=True)
    h = np.zeros((4, 4))
    g = loc['g_exact'].copy()
    h[np.ix_(ixA, ixA)] = hA + loc['hn_A']
    h[np.ix_(ixB, ixB)] = hB + loc['hn_B']
    g[np.ix_(ixA, ixA, ixA, ixA)] = gA
    g[np.ix_(ixB, ixB, ixB, ixB)] = gB
    c = fitA['e_const'] + fitB['e_const'] + loc['e_nuc_cross']
    sp = RQ.fci_states(c, h, g, 4, 4, nroots=10, detail=False)
    return dict(c=float(c), h=h, g=g, spectrum=sp,
                energies=[float(s['e']) for s in sp],
                mult=[int(s['mult']) for s in sp])


def ground_dm(fit):
    """Spin-traced active-space 1-RDM of the isolated fitted ground state."""
    st = fit['spectrum_detail'][0]
    dm = fci.direct_spin1.make_rdm1(np.asarray(st['c'], float), 2, (1, 1))
    return np.asarray(dm, float)


def _nuclear_ao(mol, atoms):
    coords = mol.atom_coords()
    Z = mol.atom_charges()
    V = np.zeros((mol.nao, mol.nao))
    for i in atoms:
        with mol.with_rinv_origin(coords[i]):
            V += -Z[i] * mol.intor('int1e_rinv')
    return V


def electrostatic_v_elst(loc, dmA, dmB):
    """Product-density fragment electrostatic interaction V_AB^elst (au)."""
    molD = loc['molD']
    PA = loc['embA'] @ np.asarray(dmA, float) @ loc['embA'].T
    PB = loc['embB'] @ np.asarray(dmB, float) @ loc['embB'].T
    VB = _nuclear_ao(molD, loc['atoms_B'])
    VA = _nuclear_ao(molD, loc['atoms_A'])
    enuc_a = float(np.einsum('mn,mn->', PA, VB))
    enuc_b = float(np.einsum('mn,mn->', PB, VA))
    eri = molD.intor('int2e')
    ee = float(np.einsum('mn,ls,mnls->', PA, PB, eri, optimize=True))
    return dict(e_nuc_cross=float(loc['e_nuc_cross']),
                e_nuc_A_on_density_B=enuc_b,
                e_nuc_B_on_density_A=enuc_a,
                e_ee_cross=ee,
                V_elst=float(loc['e_nuc_cross'] + enuc_a + enuc_b + ee))


def matched_row(fitA, fitB, assemb, loc, label):
    """Matched subtraction observables for a cross-combination."""
    eA0 = float(fitA['energies'][0])
    eB0 = float(fitB['energies'][0])
    e_pair = assemb['energies']
    e0 = float(e_pair[0])
    dE0 = (e0 - eA0 - eB0)
    ebar = 0.5 * (eA0 + eB0)
    dE0_2bar = e0 - 2.0 * ebar
    gapA = float(fitA['energies'][1] - eA0) if len(fitA['energies']) > 1 else None
    gapB = float(fitB['energies'][1] - eB0) if len(fitB['energies']) > 1 else None
    pair_gap = float(e_pair[1] - e_pair[0]) if len(e_pair) > 1 else None
    mon_gap = None if gapA is None or gapB is None else 0.5 * (gapA + gapB)
    dExc = None if pair_gap is None or mon_gap is None else pair_gap - mon_gap
    # first two excited roots near the monomer local manifold
    exc_list = [(float(e - e0), int(m)) for e, m in
                zip(e_pair[1:6], assemb['mult'][1:6])]
    elec = electrostatic_v_elst(loc, ground_dm(fitA), ground_dm(fitB))
    return dict(label=label, seeds=[fitA['seed'], fitB['seed']],
                E_AB0=float(e0), E_A0=eA0, E_B0=eB0,
                dE0=float(dE0 * HA), dE0_2Ebar=float(dE0_2bar * HA),
                pair_gap_eV=None if pair_gap is None else float(pair_gap * HA),
                monomer_gap_A_eV=None if gapA is None else float(gapA * HA),
                monomer_gap_B_eV=None if gapB is None else float(gapB * HA),
                matched_monomer_gap_eV=None if mon_gap is None else float(mon_gap * HA),
                dExc=None if dExc is None else float(dExc * HA),
                first_excited_eV=[dict(exc=float(x[0] * HA), mult=x[1])
                                  for x in exc_list],
                e_const=assemb['c'], V_elst=elec,
                dE0_minus_V_elst=float((dE0 - elec['V_elst']) * HA),
                V_elst_eV=float(elec['V_elst'] * HA))


def build_h3_rows(fitsA, fitsB, ctxm, xc, Ls=SEPS):
    rows = []
    for L in Ls:
        loc = local_dimer(ctxm, L)
        combos = []
        for i, fitA in enumerate(fitsA):
            for j, fitB in enumerate(fitsB):
                asm = assemble_pair(fitA, fitB, loc)
                combos.append(matched_row(fitA, fitB, asm, loc,
                                          f'A{i+1}_B{j+1}'))
        # same-fit assembly control (identity check, not scientific gate)
        same = assemble_pair(fitsA[0], fitsA[0], loc)
        same_row = matched_row(fitsA[0], fitsA[0], same, loc, 'A1_copied')
        rows.append(dict(L=float(L), overlap_AB=loc['overlap_AB'],
                         embed_orthogonality=loc['embed_orthogonality'],
                         cross_electron_nuclear=dict(
                             e_nuc_cross=float(loc['e_nuc_cross'])),
                         combinations=combos, same_fit_control=same_row))
    return rows


def _summary_cell(rows, del_, lam):
    """Aggregate gate statistics across combinations and L."""
    out = []
    for r in rows:
        ds = [c['dE0'] for c in r['combinations']]
        dx = [c['dExc'] for c in r['combinations'] if c['dExc'] is not None]
        out.append(dict(
            L=r['L'], n_comb=len(ds),
            dE0_mean=float(np.mean(ds)), dE0_min=float(np.min(ds)),
            dE0_max=float(np.max(ds)), dE0_range=float(np.max(ds)-np.min(ds)),
            dE0_seeds=[c['dE0'] for c in r['combinations']],
            dExc_mean=float(np.mean(dx)) if dx else None,
            dExc_min=float(np.min(dx)) if dx else None,
            dExc_max=float(np.max(dx)) if dx else None,
            dExc_range=float(np.max(dx)-np.min(dx)) if dx else None,
            dExc_seeds=[c['dExc'] for c in r['combinations']],
            same_fit_dE0=r['same_fit_control']['dE0'],
            same_fit_dExc=r['same_fit_control']['dExc'],
            V_elst_eV=r['combinations'][0]['V_elst_eV'],
            dE0_minus_V_elst_mean=float(np.mean([c['dE0_minus_V_elst'] for c in r['combinations']])),
        ))
    return dict(delta=del_, ridge=lam, rows=out)


def run_cell(ctxm, xc, N, seedsA, seedsB, delta, ridge, Ls=SEPS):
    fitsA = [monomer_fit(ctxm, N, s, delta=delta, ridge=ridge) for s in seedsA]
    fitsB = [monomer_fit(ctxm, N, s, delta=delta, ridge=ridge) for s in seedsB]
    rows = build_h3_rows(fitsA, fitsB, ctxm, xc, Ls=Ls)
    return dict(xc=xc, N=int(N), delta=float(delta), ridge=float(ridge),
                seedsA=list(seedsA), seedsB=list(seedsB),
                fitsA=[fragment_coeffs(f) for f in fitsA],
                fitsB=[fragment_coeffs(f) for f in fitsB],
                rows=rows,
                summary=_summary_cell(rows, delta, ridge))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--xc', default='pbe')
    ap.add_argument('--N', type=int, default=16384)
    ap.add_argument('--Ls', default=','.join(map(str, SEPS)))
    ap.add_argument('--outdir', default='results/frag_gate')
    ap.add_argument('--delta', type=float, default=1e-3)
    ap.add_argument('--ridge', type=float, default=1e-3)
    ap.add_argument('--seedsA', default='101,102')
    ap.add_argument('--seedsB', default='103,104')
    ap.add_argument('--grid', action='store_true',
                    help='also run the predeclared delta/lambda 2x2 grid')
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    Ls = [float(x) for x in args.Ls.split(',')]
    seedsA = tuple(map(int, args.seedsA.split(',')))
    seedsB = tuple(map(int, args.seedsB.split(',')))
    ctxm = RQ.prepare(atoms(0), '6-31g', args.xc, 'auto', 2, level=1,
                      screen=True, mode='orbit', full=True)
    base_path = os.path.join(args.outdir,
                             f'h3_isolated_{args.xc}_N{args.N}_d{args.delta:g}_r{args.ridge:g}.json')
    if os.path.exists(base_path) and not args.force:
        base = json.load(open(base_path))
    else:
        base = run_cell(ctxm, args.xc, args.N, seedsA, seedsB, args.delta,
                        args.ridge, Ls=Ls)
        tmp = base_path + '.tmp'
        json.dump(base, open(tmp, 'w'), indent=1)
        os.replace(tmp, base_path)
        print('baseline H3', args.xc, 'done', flush=True)
        for s in base['summary']['rows']:
            print(f"  L={s['L']:g} dE0 {s['dE0_seeds']} dExc {s['dExc_seeds']} "
                  f"samefit {s['same_fit_dE0']:.2e}", flush=True)
    if args.grid:
        cells = []
        for d in GRID_DELTA:
            for r in GRID_RIDGE:
                cp = os.path.join(args.outdir,
                                  f'h3_isolated_grid_{args.xc}_N{args.N}_d{d:g}_r{r:g}.json')
                if os.path.exists(cp) and not args.force:
                    cells.append(json.load(open(cp)))
                else:
                    c = run_cell(ctxm, args.xc, args.N, seedsA, seedsB, d, r,
                                 Ls=Ls)
                    tmp = cp + '.tmp'
                    json.dump(c, open(tmp, 'w'), indent=1)
                    os.replace(tmp, cp)
                    cells.append(c)
        json.dump(dict(baseline=base['summary'], grid=[c['summary'] for c in cells]),
                  open(os.path.join(args.outdir,
                                    f'h3_grid_summary_{args.xc}_N{args.N}.json'), 'w'),
                  indent=1)


if __name__ == '__main__':
    main()
