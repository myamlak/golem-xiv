"""Evaluate the Stage 1 base functional on a molecule or atom.

Base (following r3_g2.py): Hartree-Fock energy with exact long-range exchange
(erf(mu r)/r) plus short-range PBE exchange and a short-range correlation
candidate.  For closed-shell RHF molecules the density-fitted exchange
correction is used as in r3_g2.py; atoms use UHF without density fitting.
"""
import numpy as np
from pyscf import gto, scf, dft
from hole_variance import hole_variance_grid
from pair_interp import PairTable
import srxc
from candidates import N_one, N_local_density

pt = PairTable()


def _sr_int(n, sg, z, mu):
    """Short-range PBE exchange density (returns energy density per particle*? see srxc)."""
    ex_per = srxc.srx_pbe(n, sg, mu)
    return n * ex_per, ex_per


def system_energy(atom, charge=0, spin=0, basis='def2-tzvp', mu=0.4,
                  grid_level=2, atom_grid=None, rmax=None, spin_resolved=True,
                  want_candidate=True, cand_list=None, n_bins=400,
                  use_df=True, force_uhf=False):
    """Compute HF, long-range-exchange base, srPBE exchange and candidate correlation.

    Returns dict with total energies and binned data for candidate 1 N(x).
    """
    mol = gto.M(atom=atom, charge=charge, spin=spin, basis=basis, verbose=0)
    closed = (spin == 0) and (not force_uhf)
    if closed:
        mf = scf.RHF(mol)
        if use_df:
            mf = mf.density_fit()
        mf.kernel()
        if not mf.converged:
            mf = mf.newton(); mf.kernel()
        D = mf.make_rdm1(); C = mf.mo_coeff[:, mf.mo_occ > 0]
        if use_df:
            Ks = mf.with_df.get_jk(D, with_j=False, omega=None)[1] \
                 - mf.with_df.get_jk(D, with_j=False, omega=mu)[1]
        else:
            Ks = mf.get_k(mol, D) - mf.get_k(mol, D, omega=mu)
        base_lr = float(mf.e_tot + 0.25 * np.einsum('ij,ij', Ks, D))
        e_hf = float(mf.e_tot)
    else:
        mf = scf.UHF(mol).newton(); mf.kernel()
        D = np.array(mf.make_rdm1())
        K = mf.get_k(mol, D) - mf.get_k(mol, D, omega=mu)
        base_lr = float(mf.e_tot + 0.5 * np.einsum('sij,sij', K, D))
        e_hf = float(mf.e_tot)
    g = dft.gen_grid.Grids(mol)
    if atom_grid is not None:
        g.atom_grid = atom_grid
    else:
        g.level = grid_level
    g.build()
    r, w = g.coords, g.weights
    nao = mol.nao
    if closed:
        Cocc = C
        hv = hole_variance_grid(mol, Cocc, r, w, chunk=4000)
        sbar = hv['s_bar_scalar']
        n = hv['n']
        # gradient of n
        ao4 = mol.eval_gto('GTOval_sph_deriv1', r)
        o = ao4[0] @ Cocc
        ninst = 2.0 * (o * o).sum(1)
        sg = sum((4.0 * (o * (ao4[c] @ Cocc)).sum(1)) ** 2 for c in (1, 2, 3))
        # fix tiny mismatch
        n = ninst
        spin_factor = np.ones_like(n)
        sbar_use = sbar
        z = np.zeros_like(n)
        na = 0.5 * n; nb = 0.5 * n
        sga = 0.25 * sg; sgb = 0.25 * sg
    else:
        # spin-resolved hole variance
        da = D[0]; db = D[1]
        na = (da.diagonal() * 0)  # placeholder
        # evaluate on grid via AO
        ao0 = mol.eval_gto('GTOval_sph', r)
        Ca = mf.mo_coeff[0][:, mf.mo_occ[0] > 0]
        Cb = mf.mo_coeff[1][:, mf.mo_occ[1] > 0]
        phia = ao0 @ Ca if Ca.shape[1] else np.zeros((len(r), 0))
        phib = ao0 @ Cb if Cb.shape[1] else np.zeros((len(r), 0))
        na = (phia * phia).sum(1) if phia.shape[1] else np.zeros(len(r))
        nb = (phib * phib).sum(1) if phib.shape[1] else np.zeros(len(r))
        n = np.maximum(na + nb, 1e-14)
        hv_a = hole_variance_grid(mol, Ca, r, w, chunk=4000) if Ca.shape[1] else None
        hv_b = hole_variance_grid(mol, Cb, r, w, chunk=4000) if Cb.shape[1] else None
        sa = hv_a['s_bar_scalar'] if hv_a is not None else np.zeros(len(r))
        sb = hv_b['s_bar_scalar'] if hv_b is not None else np.zeros(len(r))
        sbar_use = (na * sa + nb * sb) / n
        spin_factor = 4.0 * na * nb / (n * n)
        z = np.clip((na - nb) / n, -1 + 1e-12, 1 - 1e-12)
        # gradient total
        ao4 = mol.eval_gto('GTOval_sph_deriv1', r)
        grads = []
        for Cc, occtot in ((Ca, mf.mo_occ[0]), (Cb, mf.mo_occ[1])):
            if Cc.shape[1] == 0:
                grads.append([np.zeros(len(r))] * 3); continue
            oo = ao4[0] @ Cc
            grads.append([2.0 * (oo * (ao4[c] @ Cc)).sum(1) for c in (1, 2, 3)])
        sg = sum((grads[0][c] + grads[1][c]) ** 2 for c in range(3))
        sga = sum(grads[0][c] ** 2 for c in range(3))
        sgb = sum(grads[1][c] ** 2 for c in range(3))
        n = np.maximum(na + nb, 1e-14)
    # whole-density variance (centred)
    wn = w * n
    tot = wn.sum()
    com = np.einsum('g,ga->a', wn, r) / tot
    V = float(np.sum(wn * ((r - com) ** 2).sum(1)) / (3.0 * tot))
    # short-range PBE exchange (each spin with its own gradient) and GWS correlation
    ex_a = na * srxc.srx_pbe(np.maximum(2.0 * na, 1e-13), 4.0 * sga, mu)
    ex_b = nb * srxc.srx_pbe(np.maximum(2.0 * nb, 1e-13), 4.0 * sgb, mu)
    E_xsr = float(np.sum(w * (ex_a + ex_b)))
    _, ec_gws = srxc.sr_pbe_xc(n, sg, z, mu)
    E_gws = float(np.sum(w * ec_gws))
    # correlation candidates
    ep = pt(sbar_use, mu)
    base_integrand = 0.5 * n * ep * spin_factor   # times N gives correlation density
    Ec = {}
    if want_candidate:
        cands = cand_list or {}
        Nv = N_one(n, sbar_use, V)
        Ec['N1'] = float(np.sum(w * base_integrand * Nv))
        Nv2 = N_local_density(n, sbar_use, V)
        Ec['cand2'] = float(np.sum(w * base_integrand * Nv2))
        # candidate 1: bin weight by x=sbar/V
        x = sbar_use / V
        wgt = w * base_integrand
        edges = np.linspace(0.0, 3.0, n_bins + 1)
        hist = np.zeros(n_bins)
        idx = np.clip(np.digitize(x, edges) - 1, 0, n_bins - 1)
        np.add.at(hist, idx, wgt)
        Ec['x_hist'] = hist.tolist()
        Ec['x_edges'] = edges.tolist()
        Ec['x_range'] = [float(x[base_integrand != 0].min()) if (base_integrand != 0).any() else 0.0,
                         float(x[base_integrand != 0].max()) if (base_integrand != 0).any() else 0.0]
    return dict(E_HF=e_hf, base_lr=base_lr, E_xsr=E_xsr, E_gws=E_gws, E_corr=Ec,
                V=V, sbar_stats=[float(np.sum(w * n * sbar_use) / tot),
                                 float(sbar_use.max()), float(sbar_use.min())],
                spin=spin, nao=nao, ngrid=len(r))
