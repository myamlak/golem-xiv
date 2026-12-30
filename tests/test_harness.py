"""Tests of the law harness against exact results that it does not compute itself."""
import json

import numpy as np
import pytest

import check_laws

laws = check_laws.load_harness()


@pytest.mark.parametrize('u', [0.01, 0.5, 4.0, 40.0])
def test_symmetric_bond_is_exact(u):
    """Two sites with hopping -1 and repulsion U: E = U/2 - sqrt(U^2/4 + 4)."""
    h = np.array([[0.0, -1.0], [-1.0, 0.0]])
    g = np.zeros((2,) * 4)
    g[0, 0, 0, 0] = g[1, 1, 1, 1] = u
    model = laws.Model(h, g, np.arange(2), 2, {})
    assert model.prepare()
    exact = 0.5 * u - np.sqrt(0.25 * u * u + 4.0)
    assert laws.exact_energy(model) == pytest.approx(exact, abs=1e-9)
    assert model.e_hf == pytest.approx(-2.0 + 0.5 * u, abs=1e-9)
    correlation = laws.CANDIDATES['flow_spin'](model)
    # The two-site function is a quadrature; its error is far below the 0.1 % gate.
    assert correlation == pytest.approx(exact - model.e_hf, rel=2e-6, abs=1e-9)


def test_full_ci_is_a_lower_bound_and_independent_of_the_basis():
    rng = np.random.default_rng(5)
    model = laws.LAWS['L3-chain'][1](rng)
    assert model.prepare()
    energy = laws.exact_energy(model)
    assert energy <= model.e_hf + 1e-10
    q = np.linalg.qr(rng.normal(size=model.h.shape))[0]
    turned = laws.Model(q.T @ model.h @ q,
                        np.einsum('pqrs,pi,qj,rk,sl->ijkl', model.g, q, q, q, q, optimize=True),
                        model.site, model.nel, {})
    assert laws.exact_energy(turned) == pytest.approx(energy, abs=1e-8)


@pytest.mark.parametrize('name', ['H2', 'LiH', 'HF', 'BH'])
def test_cached_full_ci_energies(name):
    """The cache has no key for basis or package versions, so it is recomputed here."""
    path = check_laws.ROOT / 'program' / 'harness' / 'molecules-fci.json'
    known = json.loads(path.read_text())
    model = laws.minimal_basis_model(name, 1.3)
    assert model.prepare()
    assert laws.exact_energy_large(model) == pytest.approx(known[f'{name} x1.3'], abs=1e-7)


def test_cache_is_complete():
    """A missing entry would make the harness compute it and write into program/."""
    path = check_laws.ROOT / 'program' / 'harness' / 'molecules-fci.json'
    known = json.loads(path.read_text())
    wanted = {f'{n} x{s}' for n in laws.MOLECULES for s in (1.0, 1.3, 1.7)}
    assert wanted <= set(known)


def test_comparison_sees_a_moved_value_and_a_changed_verdict():
    row = dict(error_percent=1.0, bias_percent=0.0, worst_percent=2.0, models=4, skipped=0)
    old = {'L': dict(row, **{'pass': True})}
    assert check_laws.differences({'L': dict(row, **{'pass': True})}, old, 1e-6) == []
    assert check_laws.differences({'L': dict(row, error_percent=1.1, **{'pass': True})}, old, 1e-6)
    assert check_laws.differences({'L': dict(row, **{'pass': False})}, old, 1e-6)
    assert check_laws.differences({'L': dict(row, error_percent=float('nan'),
                                            **{'pass': True})}, old, 1e-6)
    assert check_laws.differences({}, old, 1e-6) == ['L: not run']
