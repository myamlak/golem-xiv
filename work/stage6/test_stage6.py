"""Fast tests of the Stage 6 fit: python -m pytest work/stage6/test_stage6.py"""
import os
import sys

import numpy as np
import pytest
from scipy.linalg import expm

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)
import fastxc  # noqa: E402
import requant as RQ  # noqa: E402


def _determinants(k, n, count, seed):
    rng = np.random.default_rng(seed)

    def one():
        q = np.linalg.qr(rng.normal(size=(k, k)))[0][:, :n]
        return q @ q.T
    return [(one(), one()) for _ in range(count)]


def _fit(k, dets, b, metric, ridge=1e-3):
    a, iu, il, npq = RQ.spinfree_design(k, dets)
    a = a/np.sqrt(len(b))
    s = np.linalg.solve(a.T @ a + ridge*np.diag(RQ.ridge_metric(k, metric)),
                        a.T @ (b/np.sqrt(len(b))))
    return RQ.unpack(s, k, iu, il, npq)


@pytest.mark.parametrize('metric, invariant', [('orbital', True), ('parameter', False)])
def test_ridge_under_orbital_rotation(metric, invariant):
    k = 4
    dets = _determinants(k, 2, 300, 1)
    rng = np.random.default_rng(2)
    b = 0.01*rng.normal(size=len(dets))
    x = rng.normal(size=(k, k))
    u = expm(x - x.T)
    h, g = _fit(k, dets, b, metric)
    ht, gt = _fit(k, [(u.T @ p @ u, u.T @ q @ u) for p, q in dets], b, metric)
    back = u @ ht @ u.T
    gback = np.einsum('ap,bq,cr,ds,pqrs->abcd', u, u, u, u, gt, optimize=True)
    error = max(np.abs(back - h).max(), np.abs(gback - g).max())
    # The second case is the negative control: the parameter metric does move.
    assert (error < 1e-11) == invariant
    if not invariant:
        assert error > 1e-5


@pytest.mark.parametrize('nel, mults', [(4, {1, 3, 5}), (3, {2, 4})])
def test_full_ci_strings_and_spin(nel, mults):
    k = 3
    rng = np.random.default_rng(4)
    h = rng.normal(size=(k, k))
    h = h + h.T
    g = np.zeros((k,)*4)
    for p in range(k):
        g[p, p, p, p] = 1.0
    states = RQ.fci_states(0.0, h, g, k, nel, nroots=9)
    assert {s['mult'] for s in states} <= mults
    free = sorted(np.linalg.eigvalsh(h))
    states0 = RQ.fci_states(0.0, h, 0*g, k, nel, nroots=1)
    assert states0[0]['e'] == pytest.approx(
        sum(free[:nel//2]) + sum(free[:nel - nel//2]), abs=1e-10)


def test_large_space_is_refused():
    with pytest.raises(ValueError, match='determinants'):
        RQ.fci_states(0.0, np.zeros((12, 12)), np.zeros((12,)*4), 12, 12)


@pytest.mark.parametrize('xc', ['lc_blyp', 'pbe', 'pbe0'])
def test_energy_density_against_libxc(xc):
    from pyscf.dft import numint
    rng = np.random.default_rng(3)
    n = 10**rng.uniform(-5, 2, size=(2, 4000))
    d = rng.normal(size=(2, 3, 4000))
    d *= (10**rng.uniform(-2, 0.5, size=(2, 4000))*n**(4/3)
          / np.linalg.norm(d, axis=1))[:, None]
    rho = np.concatenate([n[:, None], d], axis=1)
    ours = fastxc.xc_energy_density(xc, rho)
    ref = numint.NumInt().eval_xc_eff(xc, rho, deriv=0, xctype='GGA')[0]*n.sum(0)
    assert np.abs(ours - ref).max() < 1e-8*np.abs(ref).max()
    assert np.median(np.abs(ours/ref - 1)) < 1e-14


def test_failed_molecule_stays_in_the_denominator(tmp_path):
    import json
    import bench_report as BR
    (tmp_path/'lc_blyp').mkdir()
    (tmp_path/'lc_blyp'/'Benzene.json').write_text(json.dumps(
        dict(molecule='Benzene', functional='lc_blyp', failed=True, error='x')))
    rows = BR.load_results(str(tmp_path))
    assert [r['result']['status'] for r in rows] == ['failed', 'failed']
    m = BR.metrics(rows, 'lc_blyp', sets=['test'])
    assert (m['n'], m['matched'], m['coverage']) == (2, 0, 0.0)
