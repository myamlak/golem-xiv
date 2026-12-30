"""Memory-lean evaluation of the pair-gas functional on a large grid.

Identical mathematics to pairgas.evaluate_mol / system, but the grid is
processed in chunks so the AO value/gradient array and the potential integrals
never occupy the whole grid.  Restricted closed-shell systems only (the G2/97
set is closed shell).  The chunked evaluation is checked against pairgas on a
small molecule before use.
"""
import numpy as np
from pyscf import gto, scf, dft
from pairgas import PairTableJ, gas_epsilon, CX, KS, DEFAULT_MUS, grid_basis


def _chunks(r, w, size):
    for a in range(0, len(r), size):
        b = min(len(r), a + size)
        yield a, b, r[a:b], w[a:b]


def evaluate_closed_stream(mol, C, r, w, mu_list=DEFAULT_MUS, ks=KS, PT=None,
                           prune=1e-7, chunk=4096, vmem=8_000_000):
    if PT is None:
        PT = PairTableJ()
    nao = mol.nao
    nc = C.shape[1]
    # memory cap on (nvbatch, nao, nao) potential tensor
    vb = max(1, min(256, int(vmem / max(1, nao * nao))))
    M = np.zeros((nc, nc))
    ex_one = 0.0
    Ntot = 0.0
    pair_tot = {mu: 0.0 for mu in mu_list}
    gas_tot = {mu: 0.0 for mu in mu_list}
    k_tot = {(k, mu): 0.0 for k in ks for mu in mu_list}
    # pass 1: build v(r) and accumulate M and exchange energy
    for a, b, rc, wc in _chunks(r, w, chunk):
        ao = mol.eval_gto('GTOval_sph_deriv1', rc)
        phi = ao[0] @ C
        n = np.einsum('gi,gi->g', phi, phi)
        keep = n > 0.5 * prune      # total density is 2 n for closed shell
        if not np.any(keep):
            continue
        rk = rc[keep]; wk = wc[keep]; phik = phi[keep]; nk = n[keep]
        D = phik @ C.T
        nkeep = len(rk)
        v = np.empty(nkeep)
        for s in range(0, nkeep, vb):
            e = min(nkeep, s + vb)
            V = mol.intor('int1e_grids', grids=rk[s:e], hermi=1)
            v[s:e] = np.einsum('gp,gpq,gq->g', D[s:e], V, D[s:e], optimize=True) / nk[s:e]
        ex_one += -0.5 * float(np.sum(wk * nk * v))
        M += np.einsum('gi,g,gj->ij', phik, wk * v, phik, optimize=True)
    # pass 2: evaluate j, p and accumulate energy terms
    for a, b, rc, wc in _chunks(r, w, chunk):
        ao = mol.eval_gto('GTOval_sph_deriv1', rc)
        phi = ao[0] @ C
        grad = np.einsum('xgp,pi->xgi', ao[1:4], C)
        n = np.einsum('gi,gi->g', phi, phi)
        keep = n > 0.5 * prune
        if not np.any(keep):
            continue
        wk = wc[keep]; phik = phi[keep]; nk = n[keep]; gk = grad[:, keep, :]
        j = np.einsum('gi,ij,gj->g', phik, M, phik, optimize=True) / nk
        j = np.maximum(j, 1e-4)
        tau = 0.5 * np.einsum('xgi,xgi->g', gk, gk)
        grad_n = 2.0 * np.einsum('xgi,gi->xg', gk, phik)
        tau_w = np.einsum('xg,xg->g', grad_n, grad_n) / (8.0 * np.maximum(nk, 1e-300))
        t = np.clip(tau_w / np.maximum(tau, 1e-30), 0.0, 1.0)
        p = 1.0 - t
        Ntot += float(np.sum(wk * 2.0 * nk))
        rs = np.clip(CX / j, 1e-3, 200.0)
        for mu in mu_list:
            ep = PT(mu, j)
            eg = gas_epsilon(rs, 0.0, mu)
            pair_dens = wk * nk * ep
            gas_dens = wk * (2.0 * nk) * eg
            pair_tot[mu] += float(pair_dens.sum())
            gas_tot[mu] += float(gas_dens.sum())
            for k in ks:
                g = p ** k
                k_tot[(k, mu)] += float((pair_dens * (1.0 - g) + gas_dens * g).sum())
    out = dict(N=Ntot, Ex=2.0 * ex_one)
    for mu in mu_list:
        out['pair%s' % float(mu)] = pair_tot[mu]
        out['gas%s' % float(mu)] = gas_tot[mu]
        for k in ks:
            out['k%s_%s' % (float(k), float(mu))] = k_tot[(k, mu)]
    return out


def system_closed_stream(atom, basis='def2-tzvp', df=False, level=4,
                         conv_tol=1e-9, mu_list=DEFAULT_MUS, ks=KS,
                         PT=None, chunk=4096, vmem=8_000_000, prune=1e-7):
    mol = gto.M(atom=atom, basis=basis, verbose=0)
    m = scf.RHF(mol)
    if df:
        m = m.density_fit()
    m.conv_tol = conv_tol
    m.kernel()
    if not m.converged:
        m = m.newton(); m.kernel()
    g = dft.gen_grid.Grids(mol)
    g.level = level
    g.build()
    C = m.mo_coeff[:, m.mo_occ > 0]
    out = evaluate_closed_stream(mol, C, g.coords, g.weights, mu_list=mu_list,
                                 ks=ks, PT=PT, prune=prune, chunk=chunk, vmem=vmem)
    out['E_HF'] = float(m.e_tot)
    out['conv'] = bool(m.converged)
    return out
