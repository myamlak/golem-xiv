import numpy as np, time, json
from pyscf import gto, scf, dft
from hole_variance import orbital_moments, local_moment, build_grid
from pair_interp import PairTable

pt = PairTable()

def atom_data(sym, basis='def2-tzvp', atom_grid=(50,194), level=None):
    mol = gto.M(atom=sym, basis=basis, verbose=0)
    mf = scf.RHF(mol); mf.kernel()
    C = mf.mo_coeff[:, mf.mo_occ > 0]
    g = dft.gen_grid.Grids(mol)
    if level is not None:
        g.level = level
    else:
        g.atom_grid = atom_grid
    g.build()
    r, w = g.coords, g.weights
    ao = mol.eval_gto('GTOval_sph', r)
    phi = ao @ C
    n = 2.0 * np.einsum('gi,gi->g', phi, phi)
    from hole_variance import hole_variance_grid
    hv = hole_variance_grid(mol, C, r, w)
    sbar = hv['s_bar']
    sscalar = hv['s_bar_scalar']
    # whole density variance (per electron, per direction)
    V = np.sum(w * n * (r ** 2).sum(1) / 3.0) / np.sum(w * n)
    return dict(mol=mol, mf=mf, C=C, r=r, w=w, phi=phi, n=n, sbar=sbar,
                sscalar=sscalar, V=V)

if __name__ == '__main__':
    exact = dict(He=42.0, Be=94.3, Ne=390.5, Mg=438.3, Ar=722.2)
    out = {}
    for sym in ('He', 'Be', 'Ne', 'Mg', 'Ar'):
        t = time.time()
        d = atom_data(sym)
        n, w, s = d['n'], d['w'], d['sscalar']
        # N=1 model, mu=0 and mu=0.4
        for mu in (0.0, 0.4):
            pass
        e1 = np.sum(w * (n / 2.0) * pt(s, 0.0))
        # note e_pair negative; energy should be negative
        # density-weighted mean sbar, min/max
        wmean_s = np.sum(w * n * s) / np.sum(w * n)
        out[sym] = dict(E_model_N1=-1000 * (-e1), exact=exact[sym],
                        ratio=exact[sym] / (-1000 * e1), V=d['V'], wmean_s=wmean_s,
                        s_min=float(s[n > 1e-6].min()), s_max=float(s[n > 1e-6].max()),
                        t=time.time() - t)
        print(sym, out[sym], flush=True)
    json.dump(out, open('atoms_probe.json', 'w'), indent=1)
