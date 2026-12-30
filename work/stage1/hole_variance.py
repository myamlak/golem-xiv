"""Stage 1 task 3: averaged second moment of the closed-shell exchange hole.

Equations of PHASE2-programs.md section 7.2 / C++ cpp/correlation/hole_moment:
with occupied spatial orbitals phi_i (doubly occupied closed shell),
Gamma(r,r') = sum_i phi_i(r) phi_i(r'), n(r) = 2 sum_i phi_i(r)^2,
h(r,r') = 2 Gamma(r,r')^2 / n(r), and
    s_ab(r) = (n(r)/2)^-1 [ sum_ij phi_i phi_j <i|r_a r_b|j>
                            - r_a sum_ij phi_i phi_j <i|r_b|j>
                            - r_b sum_ij phi_i phi_j <i|r_a|j>
                            + r_a r_b (n(r)/2) ],
    sBar_ab(r) = (1/2) int h(r,r') s_ab(r') dr'.
The averaged moment is a quadratic form in the occupied orbitals, so two
passes over the grid suffice: pass 1 accumulates the matrix
    A_ab = sum_g w_g s_ab(r_g) phi(r_g) phi(r_g)^T,
pass 2 evaluates sBar_ab(r) = 1/2 [phi(r)^T A_ab phi(r)] / (sum_i phi_i(r)^2).
For a single doubly occupied orbital sBar_ab is that orbital's covariance
matrix at every point.
"""
import numpy as np
from pyscf import dft


def orbital_moments(mol, Cocc):
    """Dipole and second-moment matrices over the occupied orbitals.

    Cocc: (nao, nocc) orthonormal occupied spatial orbitals.
    Returns dipole (3, nocc, nocc), second (3, 3, nocc, nocc).
    """
    nao = mol.nao
    C = np.asarray(Cocc, float)
    r1 = mol.intor('int1e_r')              # (3, nao, nao)
    r2 = mol.intor('int1e_rr')             # (9, nao, nao)
    # PySCF orders int1e_rr components as xx, xy, xz, yx, yy, yz, zx, zy, zz
    # symmetrise to be explicit
    dipole = np.einsum('aij,iI,jJ->aIJ', r1, C, C)
    second = np.zeros((3, 3, C.shape[1], C.shape[1]))
    for a in range(3):
        for b in range(3):
            M = r2[3 * a + b]
            second[a, b] = C.T @ M @ C
    # make symmetric (numerical noise)
    dipole = 0.5 * (dipole + dipole.transpose(0, 2, 1))
    second = 0.5 * (second + second.transpose(0, 1, 3, 2))
    return dipole, second


def local_moment(r, phi, dipole, second):
    """s_ab(r) at grid points.

    r: (ng, 3); phi: (ng, nocc); dipole (3,no,no); second (3,3,no,no).
    Returns (ng, 3, 3).
    """
    ng, no = phi.shape
    half = np.einsum('gi,gi->g', phi, phi)
    first = np.einsum('gi,aij,gj->ga', phi, dipole, phi)
    sec = np.einsum('gi,abij,gj->gab', phi, second, phi)
    out = np.empty((ng, 3, 3))
    safe = half > 1e-14
    inv = np.where(safe, 1.0 / np.maximum(half, 1e-300), 0.0)
    for a in range(3):
        for b in range(3):
            val = sec[:, a, b] - r[:, a] * first[:, b] - r[:, b] * first[:, a] \
                  + r[:, a] * r[:, b] * half
            out[:, a, b] = val * inv
    out[~safe] = 0.0
    return out


def build_grid(mol, level=4):
    g = dft.gen_grid.Grids(mol)
    g.level = level
    g.build()
    return g.coords, g.weights


def hole_variance_grid(mol, Cocc, coords=None, weights=None, level=4, chunk=4000):
    """Two-pass averaged hole moment sBar_ab(r) on a molecular grid.

    Returns dict(coords, weights, phi, n, s_bar (ng,3,3), s_bar_scalar=tr/3,
                 local_s (ng,3,3) stored only if requested via return_local).
    """
    Cocc = np.asarray(Cocc, float)
    dipole, second = orbital_moments(mol, Cocc)
    if coords is None:
        coords, weights = build_grid(mol, level)
    ng = len(coords)
    # evaluate occupied orbitals in chunks
    phi = np.empty((ng, Cocc.shape[1]))
    for s in range(0, ng, chunk):
        e = min(ng, s + chunk)
        ao = mol.eval_gto('GTOval_sph', coords[s:e])
        phi[s:e] = ao @ Cocc
    half = np.einsum('gi,gi->g', phi, phi)
    n = 2.0 * half
    # pass 1: accumulate A_ab = sum_g w_g s_ab(r_g) phi_g phi_g^T
    A = np.zeros((3, 3, Cocc.shape[1], Cocc.shape[1]))
    for s in range(0, ng, chunk):
        e = min(ng, s + chunk)
        sl = slice(s, e)
        loc = local_moment(coords[sl], phi[sl], dipole, second)
        w = weights[sl]
        for a in range(3):
            for b in range(3):
                wf = w * loc[:, a, b]
                A[a, b] += (phi[sl] * wf[:, None]).T @ phi[sl]
    # pass 2: quadratic form at every point
    sbar = np.zeros((ng, 3, 3))
    safe = half > 1e-14
    inv = np.where(safe, 0.5 / np.maximum(half, 1e-300), 0.0)
    for a in range(3):
        for b in range(3):
            q = np.einsum('gi,ij,gj->g', phi, 0.5 * (A[a, b] + A[a, b].T), phi)
            sbar[:, a, b] = q * inv
    # symmetrise
    sbar = 0.5 * (sbar + sbar.transpose(0, 2, 1))
    return dict(coords=coords, weights=weights, phi=phi, n=n, s_bar=sbar,
                s_bar_scalar=np.trace(sbar, axis1=1, axis2=2) / 3.0)

# ---------------------------------------------------------------- tests
def _gaussian_test():
    """One Gaussian orbital exp(-a|r-c|^2) on a cubic grid: sBar is its covariance everywhere."""
    a = 0.8
    c = np.array([0.3, -0.2, 0.5])
    var = 1.0 / (4.0 * a)
    # moments of the normalised orbital phi^2 (density exponent 2a, variance 1/(4a))
    dipole = np.array([[c[axis]] for axis in range(3)])[:, :, None]  # (3,1,1)
    # use placeholder shape and fill proper (i|r_a|j) for i=j=0: c_a
    dipole = np.array([[[c[axis]]] for axis in range(3)])
    second = np.zeros((3, 3, 1, 1))
    for i in range(3):
        for j in range(3):
            second[i, j, 0, 0] = c[i] * c[j] + (var if i == j else 0.0)
    # uniform cubic grid centred at c
    hgrid = 0.35
    idx = np.arange(-14, 15)
    X, Y, Z = np.meshgrid(idx, idx, idx, indexing='ij')
    r = c + hgrid * np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    norm = (2.0 * a / np.pi) ** 0.75
    phi = (norm * np.exp(-a * ((r - c) ** 2).sum(1)))[:, None]
    weight = hgrid ** 3
    # pass 1
    loc = local_moment(r, phi, dipole, second)
    # reference local: var*I + (r-c)(r-c)^T
    d = r - c
    expect_loc = var * np.eye(3)[None] + np.einsum('ga,gb->gab', d, d)
    err_loc = np.abs(loc[phi[:, 0] > 1e-6] - expect_loc[phi[:, 0] > 1e-6]).max()
    A = np.zeros((3, 3, 1, 1))
    for i in range(3):
        for j in range(3):
            A[i, j] = (phi[:, 0] * weight * loc[:, i, j] * phi[:, 0]).sum()
    half = phi[:, 0] ** 2
    sbar = np.zeros((len(r), 3, 3))
    for i in range(3):
        for j in range(3):
            sbar[:, i, j] = 0.5 * phi[:, 0] ** 2 * A[i, j, 0, 0] / half
    probe = np.array([[1.0, 0.4, -0.6]])
    # at every grid point (where phi > 1e-8) sbar = var I
    mask = phi[:, 0] > 1e-6
    err_avg = np.abs(sbar[mask] - var * np.eye(3)[None]).max()
    # probe point evaluate via formula using accumulated A
    phip = (norm * np.exp(-a * ((probe - c) ** 2).sum(1)))[:, None]
    sbar_probe = 0.5 * phip[:, 0] ** 2 * A[:, :, 0, 0] / (phip[:, 0] ** 2)
    err_probe = np.abs(sbar_probe - var * np.eye(3)).max()
    return err_loc, err_avg, err_probe


def _brute_force_test(mol, Cocc, level=2, npts=5):
    """Compare the two-pass result with the explicit double integral of section 7.2 at a few points."""
    dipole, second = orbital_moments(mol, Cocc)
    r, w = build_grid(mol, level)
    ao = mol.eval_gto('GTOval_sph', r)
    phi = ao @ Cocc
    half = np.einsum('gi,gi->g', phi, phi)
    n = 2 * half
    loc = local_moment(r, phi, dipole, second)
    # choose points with substantial density
    order = np.argsort(-n)
    picks = order[:npts]
    A = np.zeros((3, 3, Cocc.shape[1], Cocc.shape[1]))
    for a in range(3):
        for b in range(3):
            A[a, b] = (phi * (w * loc[:, a, b])[:, None]).T @ phi
    out = []
    for ip in picks:
        # h(r_p, r_g) = 2 (sum_i phi_i(r_p) phi_i(r_g))^2 / n(r_p)
        gamma = phi @ phi[ip]
        h = 2.0 * gamma ** 2 / n[ip]
        sbar_brute = 0.5 * np.einsum('g,g,gab->ab', w, h, loc)
        sbar_two = np.zeros((3, 3))
        for a in range(3):
            for b in range(3):
                sbar_two[a, b] = 0.5 * phi[ip] @ A[a, b] @ phi[ip] / half[ip]
        out.append(abs(sbar_brute - sbar_two).max())
    return max(out)


if __name__ == '__main__':
    from pyscf import gto, scf
    el, ea, ep = _gaussian_test()
    print(f'Gaussian one-orbital test: local err {el:.2e}, averaged err {ea:.2e}, probe err {ep:.2e}')
    # H atom: one occupied orbital; sBar must be the density covariance tensor everywhere
    mol = gto.M(atom='H 0 0 0', basis='cc-pvdz', spin=1, verbose=0)
    mf = scf.RHF(mol); mf.kernel()
    C = mf.mo_coeff[:, :1]
    r, w = build_grid(mol, 3)
    ao = mol.eval_gto('GTOval_sph', r); phi = ao @ C
    n = 2 * phi[:, 0] ** 2
    res = hole_variance_grid(mol, C, r, w)
    # analytic covariance of |phi|^2 from the moment matrices
    dip, sec = orbital_moments(mol, C)
    cov = sec[:, :, 0, 0] - np.outer(dip[:, 0, 0], dip[:, 0, 0])
    mask = n > 1e-6
    err = np.abs(res['s_bar'][mask] - cov[None]).max()
    print(f'H atom one orbital: sBar - covariance max err {err:.2e} (covariance diag {np.diag(cov)})')
    # brute force double-integral check for water minimal basis
    mol = gto.M(atom='O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692', basis='sto-3g', verbose=0)
    mf = scf.RHF(mol); mf.kernel()
    C = mf.mo_coeff[:, mf.mo_occ > 0]
    err = _brute_force_test(mol, C, level=2, npts=5)
    print(f'water minimal basis: two-pass vs explicit double integral max err {err:.2e}')
    # rotation invariance of occupied orbitals
    rng = np.random.default_rng(1)
    Q, _ = np.linalg.qr(rng.normal(size=(C.shape[1], C.shape[1])))
    res1 = hole_variance_grid(mol, C, level=2)
    res2 = hole_variance_grid(mol, C @ Q, level=2)
    print(f'occupied rotation invariance max err {np.abs(res1["s_bar"] - res2["s_bar"]).max():.2e}')
