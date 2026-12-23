"""Pair-gas short-range correlation functional (checkpoint 1, section 2 definition).

Implemented from the equations of the answer, independently of the reference
script.  For each spin channel sigma with occupied spatial orbitals phi_i:

    Gamma_s(r,r') = sum_i phi_i(r) phi_i(r')
    n_s(r)        = sum_i phi_i(r)^2
    h_s(r,r')     = Gamma_s(r,r')^2 / n_s(r)          (int h_s dr' = 1)
    v_s(r)        = int h_s(r,r') / |r-r'| dr'
    j_s(r)        = int h_s(r,r') v_s(r') dr'
                  = (1/n_s(r)) sum_ij phi_i(r) phi_j(r) M_ij,
        M_ij      = int phi_i(r) v_s(r) phi_j(r) dr

    p_s = 1 - tau_W,s / tau_s,  tau_W,s = |grad n_s|^2/(8 n_s),
    tau_s = 1/2 sum_i |grad phi_i|^2,   g_s = p_s^k

    r_s,sigma = (CX / j_sigma) (1 + zeta_sigma)^(1/3),  CX = 0.9163305866,
    zeta_sigma = (n_sigma - n_sigma') / n

    E_c,short(mu) = sum_sigma int n_sigma [
        (1 - g_sigma) (n_sigma' / n) e_pair(j_sigma; mu)
        + g_sigma eps_gas(r_s,sigma, zeta_sigma; mu) ] dr

    eps_gas(r_s,zeta;mu) = eps_c^PW92(r_s,zeta) - eps_c^LR(r_s,zeta;mu)

e_pair(j,mu) is the task-1 pair table re-parameterised by the Coulomb size
J = 2 (E_HF,full - 6 w^2 s) (virial theorem), interpolated linearly in ln J.
eps_c^LR is LibXC LDA_C_PMGB06 (long-range gas, omega = mu).
"""
import math
import numpy as np
from pyscf import gto, scf, dft
from pyscf.dft import libxc

CX = 0.9163305866
KS = (1.5, 2.0, 3.0)
DEFAULT_MUS = (0.0, 0.4)


def coulomb_size_from_row(w, s, E_hf_full):
    """J = 2 (E_HF,full - 6 w^2 s)."""
    return 2.0 * (E_hf_full - 6.0 * w * w * s)


class PairTableJ:
    """e_pair(J, mu) from work/stage1/pair_table.csv, linear in ln J."""
    def __init__(self, path='pair_table.csv'):
        d = np.loadtxt(path, delimiter=',', skiprows=1)
        self.mus = sorted(set(float(x) for x in d[:, 0]))
        self._data = {}
        for mu in self.mus:
            q = d[np.isclose(d[:, 0], mu)]
            w, s, E = q[:, 1], q[:, 2], q[:, 4]
            ep = q[:, 10]
            J = coulomb_size_from_row(w, s, E)
            o = np.argsort(J)
            self._data[mu] = (np.log(J[o]), ep[o])

    def __call__(self, mu, J):
        x, y = self._data[mu]
        J = np.asarray(J, float)
        return np.interp(np.log(np.maximum(J, 1e-30)), x, y)


def gas_epsilon(rs, zeta, mu):
    """Correlation energy per particle of the (short-range) uniform gas.

    Full PW92 minus the long-range PMGB06 gas for mu > 0.
    """
    rs_a = np.atleast_1d(np.asarray(rs, float))
    z_a = np.atleast_1d(np.asarray(zeta, float))
    shape = np.broadcast(rs_a, z_a).shape
    rs_b = np.broadcast_to(rs_a, shape).ravel()
    z_b = np.broadcast_to(z_a, shape).ravel()
    n = 3.0 / (4.0 * np.pi * rs_b ** 3)
    na = n * (1.0 + z_b) / 2.0
    nb = n * (1.0 - z_b) / 2.0
    rho = np.stack([na, nb], axis=0)
    full = np.asarray(libxc.eval_xc('LDA_C_PW_MOD', rho, spin=1, deriv=0)[0]).ravel()
    if mu == 0:
        out = full
    else:
        lr = np.asarray(libxc.eval_xc('LDA_C_PMGB06', rho, spin=1, deriv=0,
                                      omega=mu)[0]).ravel()
        out = full - lr
    return out.reshape(shape) if shape else float(out[0])


def grid_basis(mol, r, deriv=True):
    """AO values and gradients on grid points: ao[0], ao[1..3]."""
    if deriv:
        return mol.eval_gto('GTOval_sph_deriv1', r)
    return mol.eval_gto('GTOval_sph', r)[None, :, :]


def channel_from_orbitals(mol, C, r, w, ao, batch=300, j_floor=1e-4):
    """Spin-channel hole size j_s(r), p_s(r), and exchange energy.

    C: (nao, nocc) occupied spatial orbitals of one spin.
    r: (ng, 3) grid, w: (ng,) weights, ao: values+gradients (4, ng, nao),
    as returned by grid_basis.
    Returns dict(n, j, p, t, ex).
    """
    C = np.asarray(C, float)
    ng = len(r)
    if C.shape[1] == 0:
        return dict(n=np.zeros(ng), j=np.ones(ng), p=np.zeros(ng), t=np.zeros(ng),
                    ex=0.0)
    ao0 = ao[0]
    phi = ao0 @ C                          # (ng, nocc)
    grad = np.einsum('xgp,pi->xgi', ao[1:4], C)  # (3, ng, nocc)
    n = np.einsum('gi,gi->g', phi, phi)    # one-spin density
    inv_n = np.where(n > 1e-12, 1.0 / np.maximum(n, 1e-300), 0.0)
    # v_s(r) = (1/n_s(r)) int Gamma(r,r')^2 / |r-r'| dr'
    v = np.zeros(ng)
    for a in range(0, ng, batch):
        b = min(ng, a + batch)
        sl = slice(a, b)
        # Gamma(r_g, r') in the AO basis: sum_i phi_i(r_g) C_{q i}
        D = phi[sl] @ C.T                 # (nb, nao)
        # V[g,p,q] = int chi_p(r') chi_q(r') / |r' - r_g| dr'
        V = mol.intor('int1e_grids', grids=r[sl], hermi=1)
        v[sl] = np.einsum('gp,gpq,gq->g', D, V, D, optimize=True) * inv_n[sl]
    M = np.einsum('gi,g,gj->ij', phi, w * v, phi, optimize=True)
    j = np.einsum('gi,ij,gj->g', phi, M, phi, optimize=True) * inv_n
    j = np.maximum(j, j_floor)
    # kinetic energy density and iso-orbital indicator
    tau = 0.5 * np.einsum('xgi,xgi->g', grad, grad)
    grad_n = 2.0 * np.einsum('xgi,gi->xg', grad, phi)
    tau_w = np.einsum('xg,xg->g', grad_n, grad_n) / (8.0 * np.maximum(n, 1e-300))
    t = np.clip(tau_w / np.maximum(tau, 1e-30), 0.0, 1.0)
    p = 1.0 - t
    ex = -0.5 * float(np.sum(w * n * v))
    return dict(n=n, j=j, p=p, t=t, ex=ex)


def energies_from_channels(ch_up, ch_dn, w, mu_list=DEFAULT_MUS, ks=KS, PT=None):
    """Evaluate pair, gas and k-weighted energies for two spin channels."""
    if PT is None:
        PT = PairTableJ()
    n = ch_up['n'] + ch_dn['n']
    out = dict(N=float(np.sum(w * n)),
               Ex=float(ch_up['ex'] + ch_dn['ex']))
    chans = (ch_up, ch_dn)
    for mu in mu_list:
        pair_dens = []
        gas_dens = []
        for s in (0, 1):
            ns = chans[s]['n']; nso = chans[1 - s]['n']
            zeta = np.clip((ns - nso) / np.maximum(n, 1e-300), -0.999999, 0.999999)
            ep = PT(mu, chans[s]['j'])
            pair_dens.append(w * ns * (nso / np.maximum(n, 1e-300)) * ep)
            rs = CX / chans[s]['j'] * np.maximum(1.0 + zeta, 1e-9) ** (1.0 / 3.0)
            rs = np.clip(rs, 1e-3, 200.0)
            gas_dens.append(w * ns * gas_epsilon(rs, zeta, mu))
        pair_tot = float(sum(x.sum() for x in pair_dens))
        gas_tot = float(sum(x.sum() for x in gas_dens))
        out['pair%s' % float(mu)] = pair_tot
        out['gas%s' % float(mu)] = gas_tot
        for k in ks:
            tot = 0.0
            for s in (0, 1):
                g = chans[s]['p'] ** k
                tot += float((pair_dens[s] * (1.0 - g) + gas_dens[s] * g).sum())
            out['k%s_%s' % (float(k), float(mu))] = tot
    return out


def evaluate_mol(mol, C_up, C_dn, r, w=None, ao=None, mu_list=DEFAULT_MUS,
                 ks=KS, batch=300, PT=None, prune=1e-7, return_channels=False):
    """Evaluate the pair-gas functional on a molecule/atom from occupied orbitals."""
    if w is None:
        g = dft.gen_grid.Grids(mol)
        g.build()
        r, w = g.coords, g.weights
    if ao is None:
        ao = grid_basis(mol, r, deriv=True)
    # prune tiny-density points (as in the reference comparison); keep threshold explicit
    if prune is not None:
        rho = ((ao[0] @ C_up) ** 2).sum(1) if C_up.shape[1] else np.zeros(len(r))
        rho = rho + (((ao[0] @ C_dn) ** 2).sum(1) if C_dn.shape[1] else 0.0)
        keep = rho > prune
        r, w = r[keep], w[keep]
        ao = ao[:, keep]
    ch_up = channel_from_orbitals(mol, C_up, r, w, ao, batch=batch)
    if C_dn is C_up or (C_dn.shape == C_up.shape and C_dn is C_up):
        ch_dn = ch_up
    elif C_dn.shape[1] == 0:
        ch_dn = channel_from_orbitals(mol, C_dn, r, w, ao, batch=batch)
    elif C_up.shape == C_dn.shape and np.array_equal(C_up, C_dn):
        ch_dn = ch_up
    else:
        ch_dn = channel_from_orbitals(mol, C_dn, r, w, ao, batch=batch)
    out = energies_from_channels(ch_up, ch_dn, w, mu_list=mu_list, ks=ks, PT=PT)
    if return_channels:
        out['_channels'] = (ch_up, ch_dn)
        out['_grid'] = (r, w)
    return out


def system(atom, spin=0, charge=0, basis='def2-tzvp', df=False, uhf=False,
           level=2, atom_grid=None, conv_tol=1e-9, mu_list=DEFAULT_MUS,
           ks=KS, batch=300, PT=None, return_channels=False):
    """Hartree-Fock orbitals plus pair-gas energies for an atom/molecule string."""
    mol = gto.M(atom=atom, spin=spin, charge=charge, basis=basis, verbose=0)
    use_uhf = bool(spin or uhf)
    m = scf.UHF(mol) if use_uhf else scf.RHF(mol)
    if df:
        m = m.density_fit()
    m.conv_tol = conv_tol
    m.kernel()
    if not m.converged:
        m = m.newton(); m.kernel()
    g = dft.gen_grid.Grids(mol)
    if atom_grid is not None:
        g.atom_grid = atom_grid
    else:
        g.level = level
    g.build()
    if isinstance(m, scf.uhf.UHF):
        Ca = m.mo_coeff[0][:, m.mo_occ[0] > 0]
        Cb = m.mo_coeff[1][:, m.mo_occ[1] > 0]
    else:
        Ca = Cb = m.mo_coeff[:, m.mo_occ > 0]
    out = evaluate_mol(mol, Ca, Cb, g.coords, g.weights, mu_list=mu_list, ks=ks,
                       batch=batch, PT=PT, return_channels=return_channels)
    out['E_HF'] = float(m.e_tot)
    out['conv'] = bool(m.converged)
    return out
