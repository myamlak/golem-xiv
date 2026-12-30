"""Reserve functional: short-range PBE (GWS05 correlation + srPBE exchange) with
the one-electron-free (1 - tau_W/tau) same-spin correction of r3_srgga.ec1."""
import numpy as np
from pyscf import gto, scf, dft
import srxc


def grid_data(sym_or_atom, charge=0, basis='def2-tzvp', atom_grid=(50, 194), spin=0):
    mol = gto.M(atom=sym_or_atom, charge=charge, basis=basis, spin=spin, verbose=0)
    mf = scf.RHF(mol) if spin == 0 else scf.UHF(mol)
    mf.kernel()
    g = dft.gen_grid.Grids(mol)
    g.atom_grid = atom_grid
    g.build()
    r, w = g.coords, g.weights
    if spin == 0:
        C = mf.mo_coeff[:, mf.mo_occ > 0]
        ao4 = mol.eval_gto('GTOval_sph_deriv1', r)
        o = ao4[0] @ C
        n = 2.0 * (o * o).sum(1)
        sg = sum((4.0 * (o * (ao4[c] @ C)).sum(1)) ** 2 for c in (1, 2, 3))
        tau = sum(((ao4[c] @ C) ** 2).sum(1) for c in (1, 2, 3))
    else:
        d = np.array(mf.make_rdm1())
        ao4 = mol.eval_gto('GTOval_sph_deriv1', r)
        def dens(P):
            n = (ao4[0] @ P * ao4[0]).sum(1)
            gvec = [2.0 * ((ao4[k] @ P) * ao4[0]).sum(1) for k in (1, 2, 3)]
            return n, gvec
        na, ga = dens(d[0]); nb, gb = dens(d[1])
        n = np.maximum(na + nb, 1e-13)
        sg = sum((ga[k] + gb[k]) ** 2 for k in range(3))
        tau = np.zeros_like(n)
        for s_, C_ in zip((0, 1), (mf.mo_coeff[0], mf.mo_coeff[1])):
            occ = mf.mo_occ[s_] > 0
            if occ.any():
                Cs = C_[:, occ]
                tau += sum(((ao4[k] @ Cs) ** 2).sum(1) for k in (1, 2, 3))
        z = np.clip((na - nb) / n, -1 + 1e-12, 1 - 1e-12)
    if spin == 0:
        z = np.zeros_like(n)
    return dict(mol=mol, mf=mf, r=r, w=w, n=n, sg=sg, tau=tau, z=z)


def ec_one_electron_free(d, mu):
    n, sg, tau, z = d['n'], d['sg'], d['tau'], d['z']
    # full (or short-range) PBE correlation via GWS05 functional and spin channel split
    # cspin(total) from sr_pbe_xc; ca,cb evaluated as fully polarised spin densities
    a = 0.5 * (1 + z); b = 0.5 * (1 - z)
    ex, ec = srxc.sr_pbe_xc(n, sg, z, mu)
    # ca = cspin(n*a, a^2 sg, z=1-eps), cb = cspin(n*b, b^2 sg, z=-(1-eps))
    e1 = 1.0 - 1e-9
    _, ca = srxc.sr_pbe_xc(np.maximum(n * a, 1e-13), (a * a) * sg, e1 * np.ones_like(n), mu)
    _, cb = srxc.sr_pbe_xc(np.maximum(n * b, 1e-13), (b * b) * sg, -e1 * np.ones_like(n), mu)
    opposite = ec - ca - cb
    tauW = sg / (8.0 * np.maximum(n, 1e-13))
    DD = np.clip(1.0 - tauW / np.maximum(tau, 1e-14), 0.0, 1.0)
    return ex, opposite + DD * (ca + cb), DD
