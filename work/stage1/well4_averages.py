import numpy as np, json, sys
from ho_integrals import HOBasis
from hf_well import integrals, rhf
from well4_grid import make_grid, basis_on_grid
from hole_variance import local_moment

Nmax = int(sys.argv[1]) if len(sys.argv) > 1 else 4
WIDTHS = np.geomspace(0.1, 10.0, 10)
b, eri1 = integrals(Nmax, 2, nr=160, mq=70)
grid = make_grid(nr=70, ntheta=12, nphi=24, rmax=20.0)
P = basis_on_grid(b, grid)  # dimensionless w=1 orbitals on grid
wts = grid['weights']; rr = grid['coords']
# precompute dipole/second matrices in basis from grid (used to form occupied moments)
out = []
for w in WIDTHS:
    eri = eri1 * np.sqrt(w)
    h1 = np.array([w * (2 * n + l + 1.5) for (n, l, m) in b.states])
    r = rhf(h1, eri, nocc=2, nstarts=12, seed=1)
    Cocc = r['C'][:, :2]
    Phi = P @ Cocc
    n = 2.0 * np.einsum('gi,gi->g', Phi, Phi)
    # moments of occupied orbitals in reduced coordinates
    Dip = np.zeros((3, 2, 2)); Sec = np.zeros((3, 3, 2, 2))
    for a in range(3):
        for i in range(2):
            for j in range(2):
                Dip[a, i, j] = (Phi[:, i] * wts * rr[:, a] * Phi[:, j]).sum()
                for bb in range(3):
                    Sec[a, bb, i, j] = (Phi[:, i] * wts * rr[:, a] * rr[:, bb] * Phi[:, j]).sum()
    loc = local_moment(rr, Phi, Dip, Sec)
    half = np.einsum('gi,gi->g', Phi, Phi)
    A = np.zeros((3, 3, 2, 2))
    for a in range(3):
        for bb in range(3):
            A[a, bb] = (Phi * (wts * loc[:, a, bb])[:, None]).T @ Phi
    safe = half > 1e-14
    inv = np.where(safe, 0.5 / np.maximum(half, 1e-300), 0.0)
    sbar = np.zeros((len(rr), 3, 3))
    for a in range(3):
        for bb in range(3):
            q = np.einsum('gi,ij,gj->g', Phi, 0.5 * (A[a, bb] + A[a, bb].T), Phi)
            sbar[:, a, bb] = q * inv
    ss = np.trace(sbar, axis1=1, axis2=2) / 3.0
    tot_n = (wts * n).sum()
    wmean_s = float((wts * n * ss).sum() / tot_n)
    V = float((wts * n * (rr ** 2).sum(1) / 3.0).sum() / tot_n)
    # density peak sbar
    ip = int(np.argmax(n))
    row = dict(w=float(w), E_RHF=float(r['E']), sbar_avg=wmean_s / w * 1.0,
               V=V / w, ratio=wmean_s / V, sbar_peak=float(ss[ip]) / w,
               E1_rhf=float(r['E']))
    out.append(row)
    print(f"w {w:6.3f}: RHF {r['E']:.6f} sbar_avg {wmean_s/w:.5f} V {V/w:.5f} ratio {wmean_s/V:.4f}", flush=True)
json.dump(out, open(f'well4_averages_N{Nmax}.json', 'w'), indent=1)
