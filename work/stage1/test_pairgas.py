"""Unit tests for the independent pair-gas implementation (round one unit tests)."""
import numpy as np
from scipy.integrate import simpson
from pyscf import gto, scf, dft
from pairgas import (CX, PairTableJ, gas_epsilon, system, evaluate_mol,
                     channel_from_orbitals, grid_basis, energies_from_channels)

PT = PairTableJ()


def test_one_orbital_constant_j():
    """One orbital: j(r) is constant everywhere and equals its self-repulsion J."""
    mol = gto.M(atom='H 0 0 0', basis='cc-pvdz', spin=1, verbose=0)
    mf = scf.UHF(mol); mf.conv_tol = 1e-12; mf.kernel()
    C = mf.mo_coeff[0][:, mf.mo_occ[0] > 0]
    g = dft.gen_grid.Grids(mol); g.level = 3; g.build()
    r, w = g.coords, g.weights
    ao = grid_basis(mol, r)
    ch = channel_from_orbitals(mol, C, r, w, ao)
    # self-repulsion J = int int n(r) n(r') / |r-r'| dr dr' with n=|phi|^2
    D = C @ C.T
    Jmat, _ = scf.hf.get_jk(mol, D)
    J_self = float(np.sum(D * Jmat))
    mask = ch['n'] > 1e-8
    spread = float(ch['j'][mask].max() - ch['j'][mask].min())
    # compare at density-weighted points
    j_mean = float(np.sum(w * ch['n'] * ch['j']) / np.sum(w * ch['n']))
    assert spread < 1e-8 * J_self, (spread, J_self)
    assert abs(j_mean - J_self) < 1e-6 * J_self, (j_mean, J_self)
    return dict(J_self=J_self, j_mean=j_mean, spread=spread)


def test_gas_limit_of_j():
    """UEG exchange hole gives j = CX/r_s with CX = 0.9163305866."""
    r_s = 1.0
    kF = (9.0 * np.pi / 4.0) ** (1.0 / 3.0) / r_s
    n_sigma = kF ** 3 / (6.0 * np.pi ** 2)

    def Gamma(R):
        x = kF * R
        small = R < 1e-5
        num = np.where(small, x ** 3 / 3.0, np.sin(x) - x * np.cos(x))
        return num / (2.0 * np.pi ** 2 * R ** 3)

    R = np.linspace(1e-6, 120.0, 600001)
    h = Gamma(R) ** 2 / n_sigma
    # j = int h(R) * (int h(R')/|R-R'| dR') ; in a uniform gas the bracket is constant
    j = 4.0 * np.pi * simpson(R * h, x=R)
    # analytic coefficient from exchange energy: 2 * 0.458165...
    cx_check = 2.0 * 0.75 * (9.0 / (4.0 * np.pi ** 2)) ** (1.0 / 3.0)  # = 0.916331
    assert abs(CX - cx_check) < 1e-6, (CX, cx_check)
    assert abs(j * r_s - CX) < 1e-3, (j * r_s, CX)
    # gas correlation limits: finite and negative
    e_full = float(np.ravel(gas_epsilon(1.0, 0.0, 0.0))[0])
    e_sr = float(np.ravel(gas_epsilon(1.0, 0.0, 0.4))[0])
    assert abs(e_full - (-0.0597737)) < 1e-4
    assert e_sr > e_full and e_sr < 0
    return dict(j_rs=float(j * r_s), CX=CX, eps_sr=e_sr)


def test_zero_one_electron():
    """H and H2+ have zero pair-gas correlation at mu=0 and 0.4."""
    out = {}
    for lab, atom, charge in (('H', 'H 0 0 0', 0), ('H2+', 'H 0 0 0;H 0 0 3.0', 1)):
        r = system(atom, spin=1, charge=charge, basis='def2-tzvp', level=3, PT=PT)
        # The total correlation (k-weighted) is zero; the unweighted gas density
        # is nonzero but carries g = p^k = 0 for a one-orbital system.
        vals = [abs(r[k]) for k in ('k1.5_0.0', 'k2.0_0.0', 'k3.0_0.0',
                                    'k1.5_0.4', 'k2.0_0.4', 'k3.0_0.4', 'pair0.0', 'pair0.4')]
        assert max(vals) < 1e-10, (lab, vals)
        out[lab] = max(vals)
    return out


def test_spin_resolved():
    """Spin-resolved formula: spin permutation invariance and manual contraction."""
    mol = gto.M(atom='N 0 0 0', spin=3, basis='def2-tzvp', verbose=0)
    mf = scf.UHF(mol); mf.conv_tol = 1e-10; mf.kernel()
    Ca = mf.mo_coeff[0][:, mf.mo_occ[0] > 0]
    Cb = mf.mo_coeff[1][:, mf.mo_occ[1] > 0]
    res = system('N 0 0 0', spin=3, basis='def2-tzvp', level=3, PT=PT,
                 return_channels=True)
    ch_up, ch_dn = res['_channels']
    # manual formula from the returned channels on the pruned grid
    # recompute the same grid pruning
    g = dft.gen_grid.Grids(mol); g.level = 3; g.build()
    ao = grid_basis(mol, g.coords)
    rho = ((ao[0] @ Ca) ** 2).sum(1) + ((ao[0] @ Cb) ** 2).sum(1)
    w = g.weights[rho > 1e-7]
    n = ch_up['n'] + ch_dn['n']
    for mu in (0.0, 0.4):
        manual = 0.0
        for (ns, js, ps), (no, js_o, ps_o) in (((ch_up['n'], ch_up['j'], ch_up['p']),
                                                 (ch_dn['n'], ch_dn['j'], ch_dn['p'])),
                                                ((ch_dn['n'], ch_dn['j'], ch_dn['p']),
                                                 (ch_up['n'], ch_up['j'], ch_up['p']))):
            z = np.clip((ns - no) / n, -0.999999, 0.999999)
            ep = PT(mu, js)
            rs = np.clip(CX / js * (1 + z) ** (1.0 / 3.0), 1e-3, 200.0)
            pd = w * ns * (no / n) * ep
            gd = w * ns * gas_epsilon(rs, z, mu)
            gk = ps ** 2
            manual += float((pd * (1 - gk) + gd * gk).sum())
        assert abs(manual - res['k2.0_%s' % float(mu)]) < 1e-10, (mu, manual, res['k2.0_%s' % float(mu)])
    # spin swap: exchange orbitals -> same energy
    res_sw = evaluate_mol(mol, Cb, Ca, g.coords, g.weights, mu_list=[0.0, 0.4], PT=PT)
    for key in ('k2.0_0.0', 'k2.0_0.4', 'pair0.4', 'gas0.4'):
        assert abs(res_sw[key] - res[key]) < 1e-10, (key, res_sw[key], res[key])
    # closed-shell limit: He, up/down equal, reduces to pair factor n/2
    rh = system('He', spin=0, basis='def2-tzvp', level=3, PT=PT, return_channels=True)
    a, b = rh['_channels']
    assert a['n'] is b['n'] or np.allclose(a['n'], b['n'])
    return dict(N_alpha=float(np.sum(w * ch_up['n'])), N_beta=float(np.sum(w * ch_dn['n'])))


def test_L10():
    """Size consistency at 50 A with tight SCF thresholds (gate 1e-8 Eh)."""
    sep = 50.0  # Angstrom
    atom_str = f'Be 0 0 0; Ne 0 0 {sep}'
    kw = dict(basis='def2-tzvp', level=3, conv_tol=1e-11, PT=PT)
    be = system('Be', spin=0, **kw)
    ne = system('Ne', spin=0, **kw)
    dim = system(atom_str, spin=0, **kw)
    diffs = {}
    for key in ('pair0.0', 'gas0.0', 'k2.0_0.0', 'pair0.4', 'gas0.4', 'k2.0_0.4'):
        d = dim[key] - be[key] - ne[key]
        diffs[key] = float(d)
    worst = max(abs(v) for v in diffs.values())
    assert worst < 1e-8, (worst, diffs)
    return diffs


def test_L12():
    """Orbital rotation and molecular rotation invariance."""
    atom = 'O 0 0 .1173; H 0 .7572 -.4692; H 0 -.7572 -.4692'
    kw = dict(basis='def2-tzvp', level=3, conv_tol=1e-11, PT=PT)
    base = system(atom, spin=0, **kw)
    mol = gto.M(atom=atom, basis='def2-tzvp', verbose=0)
    mf = scf.RHF(mol); mf.conv_tol = 1e-11; mf.kernel()
    C = mf.mo_coeff[:, mf.mo_occ > 0]
    rng = np.random.default_rng(1)
    Q, _ = np.linalg.qr(rng.normal(size=(C.shape[1], C.shape[1])))
    C2 = C @ Q
    g = dft.gen_grid.Grids(mol); g.level = 3; g.build()
    rot = evaluate_mol(mol, C2, C2, g.coords, g.weights, mu_list=[0.0, 0.4], PT=PT)
    orb_diff = max(abs(rot[k] - base[k]) for k in ('k2.0_0.0', 'k2.0_0.4'))
    # rigid rotation of the molecule (random orthogonal matrix)
    A = rng.normal(size=(3, 3)); Rm, _ = np.linalg.qr(A)
    if np.linalg.det(Rm) < 0: Rm[:, 0] *= -1
    coords = np.array([[0, 0, 0.1173], [0, 0.7572, -0.4692], [0, -0.7572, -0.4692]])
    rc = coords @ Rm.T
    atom2 = f'O {rc[0,0]:.12f} {rc[0,1]:.12f} {rc[0,2]:.12f}; ' \
            f'H {rc[1,0]:.12f} {rc[1,1]:.12f} {rc[1,2]:.12f}; ' \
            f'H {rc[2,0]:.12f} {rc[2,1]:.12f} {rc[2,2]:.12f}'
    turned = system(atom2, spin=0, **kw)
    turn_diff = max(abs(turned[k] - base[k]) for k in ('k2.0_0.0', 'k2.0_0.4'))
    assert orb_diff < 1e-10, orb_diff
    assert turn_diff < 1e-6, turn_diff
    return dict(orbital_rotation=float(orb_diff), molecular_rotation=float(turn_diff))


def test_L11():
    """Uniform gas exactness for every zeta and mu: p=1 gives r_sigma=r_s."""
    out = {}
    for rs in (0.3, 0.5, 1.0, 2.0, 5.0, 10.0):
        n = 3.0 / (4.0 * np.pi * rs ** 3)
        for zeta in (0.0, 0.3, -0.6, 0.95):
            na = n * (1.0 + zeta) / 2.0
            nb = n * (1.0 - zeta) / 2.0
            ja = CX * (1.0 + zeta) ** (1.0 / 3.0) / rs
            jb = CX * (1.0 - zeta) ** (1.0 / 3.0) / rs
            # r_sigma reconstructed from j and zeta_sigma must equal r_s
            za = (na - nb) / n
            zb = (nb - na) / n
            rsa = CX / ja * (1.0 + za) ** (1.0 / 3.0)
            rsb = CX / jb * (1.0 + zb) ** (1.0 / 3.0)
            assert abs(rsa - rs) < 1e-12 and abs(rsb - rs) < 1e-12
            one = np.array([1.0])
            ch_a = dict(n=np.array([na]), j=np.array([ja]), p=one, t=np.zeros(1), ex=0.0)
            ch_b = dict(n=np.array([nb]), j=np.array([jb]), p=one, t=np.zeros(1), ex=0.0)
            r = energies_from_channels(ch_a, ch_b, one, mu_list=[0.0, 0.4], PT=PT)
            for mu in (0.0, 0.4):
                eg = float(np.ravel(gas_epsilon(rs, zeta, mu))[0])
                got = r['k2.0_%s' % float(mu)] / (na + nb)
                assert abs(got - eg) < 1e-12, (rs, zeta, mu, got, eg)
                out[f'rs{rs}_z{zeta}_mu{mu}'] = got - eg
    return dict(max_error=max(abs(v) for v in out.values()), points=len(out))


if __name__ == '__main__':
    import json
    out = {}
    for name, fn in (('one_orbital_constant_j', test_one_orbital_constant_j),
                     ('gas_limit_of_j', test_gas_limit_of_j),
                     ('zero_one_electron', test_zero_one_electron),
                     ('spin_resolved', test_spin_resolved),
                     ('L10', test_L10),
                     ('L11', test_L11),
                     ('L12', test_L12)):
        try:
            r = fn()
            print('PASS', name, r, flush=True)
            out[name] = {'pass': True, 'result': r}
        except Exception as e:
            print('FAIL', name, repr(e), flush=True)
            out[name] = {'pass': False, 'error': repr(e)}
    json.dump(out, open('test_pairgas_results.json', 'w'), indent=1, default=float)
