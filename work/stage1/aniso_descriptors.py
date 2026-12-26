#!/usr/bin/env python3
"""One-orbital hole-covariance and kinetic-tensor descriptor diagnostics.

For one occupied spatial orbital the conditional exchange hole is the orbital
density itself, so the conditional-hole covariance C(r) is the density covariance
(independent of r).  This script evaluates C, its normalized invariants A2 and A3,
the kinetic-energy-density tensor invariants, and the one-orbital identities
p = 1 - tau_W/tau = 0 and constant j, from the independent finite-difference HF
orbital in `aniso_pde.py`.
"""
import json, math
import numpy as np
from scipy.special import eval_legendre

import aniso_pde as ap


def _legendre_dmu(l, mu):
    if l == 0:
        return np.zeros_like(mu)
    # derivative of P_l at interior Gauss-Legendre nodes
    return l * (mu * eval_legendre(l, mu) - eval_legendre(l - 1, mu)) / (mu * mu - 1.0)


def _radial_derivative(f, h):
    """Fourth-order finite difference on the uniform interior radial grid."""
    out = np.empty_like(f)
    out[2:-2] = (-f[4:] + 8.0 * f[3:-1] - 8.0 * f[1:-3] + f[:-4]) / (12.0 * h)
    out[0] = (-11.0 * f[0] + 18.0 * f[1] - 9.0 * f[2] + 2.0 * f[3]) / (6.0 * h)
    out[1] = (-2.0 * f[0] - 3.0 * f[1] + 6.0 * f[2] - f[3]) / (6.0 * h)
    out[-1] = (11.0 * f[-1] - 18.0 * f[-2] + 9.0 * f[-3] - 2.0 * f[-4]) / (6.0 * h)
    out[-2] = (2.0 * f[-1] + 3.0 * f[-2] - 6.0 * f[-3] + f[-4]) / (6.0 * h)
    return out


def _angular_derivative(f, mu, wmu):
    """Spectral Legendre derivative of the angular grid data along mu."""
    n = len(mu)
    ks = np.arange(n)
    P = np.array([eval_legendre(k, mu) for k in ks])
    coef = (P * (((2.0 * ks + 1.0) / 2.0)[:, None] * wmu[None, :])) @ f.T
    dP = np.array([_legendre_dmu(k, mu) for k in ks])
    return coef.T @ dP


def descriptors_from_hf(res, lmax):
    ls, mu, wmu, Y, C = ap.angular_basis(lmax)
    assert list(ls) == list(res['ls'])
    N = len(res['r']); nl = len(ls); r = res['r']; h = res['h']
    Cmat = res['c'].reshape(N, nl)
    u = Cmat / math.sqrt(h)                # physical u_l(r_i) values
    # radial quadrature weights; the wavefunction vanishes at the Dirichlet
    # endpoints r=0 and r=L, so every interior node carries the full weight h
    wr = np.full(N, h)
    phi = (u @ Y) / r[:, None]
    rho = phi * phi
    dV = 2.0 * math.pi * wr[:, None] * (r[:, None] ** 2) * wmu[None, :]
    norm = float(np.sum(dV * rho))
    # covariance tensor of the orbital density (C_xx = C_yy by axisymmetry)
    sin2 = 1.0 - mu * mu
    C_perp = float(np.sum(dV * rho * (r[:, None] ** 2 * sin2[None, :] / 2.0)))
    C_z = float(np.sum(dV * rho * (r[:, None] * mu[None, :]) ** 2))
    traceC = 2.0 * C_perp + C_z
    c_perp = C_perp / traceC; c_z = C_z / traceC
    A2 = 1.5 * (2.0 * (c_perp - 1.0 / 3.0) ** 2 + (c_z - 1.0 / 3.0) ** 2)
    A3 = 27.0 * c_perp * c_perp * c_z
    # gradient of the orbital: radial/angular derivatives in spherical coordinates
    du = _radial_derivative(Cmat, h) / math.sqrt(h)
    phi_r = (du @ Y) / r[:, None] - phi / r[:, None]
    dY = np.array([math.sqrt((2 * l + 1) / (4.0 * math.pi)) * _legendre_dmu(l, mu)
                   for l in ls])
    dphi_dmu = (u @ dY) / r[:, None]
    sinth = np.sqrt(sin2)
    costh = mu
    inv_r_dtheta = -(sinth[None, :] / r[:, None]) * dphi_dmu
    dphi_drho = sinth[None, :] * phi_r + costh[None, :] * inv_r_dtheta
    dphi_dz = costh[None, :] * phi_r - sinth[None, :] * inv_r_dtheta
    g_rho2 = dphi_drho ** 2; g_z2 = dphi_dz ** 2
    tau_perp_point = 0.5 * g_rho2            # tau_{rho rho} at a point
    tau_z_point = 0.5 * g_z2
    tau_xx = float(np.sum(dV * 0.5 * tau_perp_point))  # azimuth average of cos^2 is 1/2
    tau_yy = tau_xx
    tau_zz = float(np.sum(dV * tau_z_point))
    traceT = 2.0 * tau_xx + tau_zz
    t_perp = tau_xx / traceT; t_z = tau_zz / traceT
    A2_tau = 1.5 * (2.0 * (t_perp - 1.0 / 3.0) ** 2 + (t_z - 1.0 / 3.0) ** 2)
    A3_tau = 27.0 * t_perp * t_perp * t_z
    # iso-orbital indicator p = 1 - tau_W/tau for the one-orbital density.
    # Analytically tau_W = |grad phi|^2/2 = tau; check it independently from
    # finite-difference derivatives of the density n = phi^2.
    tau = 0.5 * (g_rho2 + g_z2)
    dn_dr = _radial_derivative(rho, h)
    dn_dmu = _angular_derivative(rho, mu, wmu)
    dn_dtheta_over_r = -(sinth[None, :] / r[:, None]) * dn_dmu
    dn_drho = sinth[None, :] * dn_dr + costh[None, :] * dn_dtheta_over_r
    dn_dz = costh[None, :] * dn_dr - sinth[None, :] * dn_dtheta_over_r
    mask = rho > 1e-6 * np.max(rho)
    mask[:2] = False
    mask[-2:] = False
    tau_w_fd = (dn_drho ** 2 + dn_dz ** 2)[mask] / (8.0 * rho[mask])
    p_fd = 1.0 - tau_w_fd / tau[mask]
    weights_rho = rho[mask]
    weights_dv = dV[mask]
    p_rho_mean = (float(np.sum(weights_rho * np.abs(p_fd)) / np.sum(weights_rho))
                  if p_fd.size else 0.0)
    p_vol_mean = (float(np.sum(weights_dv * np.abs(p_fd)) / np.sum(weights_dv))
                  if p_fd.size else 0.0)
    return dict(norm=norm, C_perp=C_perp, C_z=C_z,
                c_perp=c_perp, c_z=c_z, A2=float(A2), A3=float(A3),
                tau_xx=tau_xx, tau_zz=tau_zz,
                t_perp=t_perp, t_z=t_z,
                A2_tau=float(A2_tau), A3_tau=float(A3_tau),
                kinetic_trace=float(traceT),
                max_abs_p_fd=float(np.max(np.abs(p_fd))) if p_fd.size else 0.0,
                rho_weighted_node_mean_abs_p_fd=p_rho_mean,
                volume_weighted_mean_abs_p_fd=p_vol_mean,
                p_fd_mask_rho_over_max=1e-6,
                p_fd_mask_radial_excluded=2,
                J_self=float(res['J']))


def run_case(wp, wz, lmax=16, N=1200, fac=1.4):
    hf = ap.hf_energy(wp, wz, lmax=lmax, N=N, fac=fac)
    desc = descriptors_from_hf(hf, lmax)
    desc.update(wp=wp, wz=wz, q=wz / wp, E_HF=hf['E_HF'])
    return desc


if __name__ == '__main__':
    rows = []
    for wp, wz, lmax, N in [(1.0, 1.0, 4, 2400), (1.0, 0.2, 20, 1200)]:
        d = run_case(wp, wz, lmax=lmax, N=N)
        rows.append(d)
        print(f"q={d['q']:.2f} A2={d['A2']:.8f} A3={d['A3']:.8f} "
              f"A2_tau={d['A2_tau']:.8f} A3_tau={d['A3_tau']:.8f} "
              f"p_max_fd={d['max_abs_p_fd']:.2e} "
              f"p_rho_mean_fd={d['rho_weighted_node_mean_abs_p_fd']:.2e} "
              f"p_vol_mean_fd={d['volume_weighted_mean_abs_p_fd']:.2e} "
              f"J={d['J_self']:.8f} norm={d['norm']:.12f}", flush=True)
    json.dump(rows, open('aniso_descriptors_results.json', 'w'), indent=1)
    print('written aniso_descriptors_results.json', flush=True)
