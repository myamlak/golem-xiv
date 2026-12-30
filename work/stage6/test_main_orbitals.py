"""Tests of the matching by main orbitals: python -m pytest test_main_orbitals.py"""
import inspect

import numpy as np
import pytest
from pyscf import fci

import bench as B
import main_orbitals as MO
import symmetry as SYM
import task4 as T4

TABLE, _ = MO.load_table()


def strings(k, n):
    return fci.cistring.make_strings(range(k), n)


def test_table_covers_every_state_once():
    assert set(TABLE) == {int(s['id']) for s in B.STATES}
    for s in B.STATES:
        row = TABLE[int(s['id'])]
        assert (row['molecule'], row['state'], row['class']) == \
            (s['molecule'], s['state'], s['cls'])


def test_types_agree_with_the_parity_of_the_states():
    groups = {}
    for s in B.STATES:
        name = s['molecule']
        atoms = T4.geometry(name)
        if name not in groups:
            groups[name] = SYM.analyze_group(atoms)
        info = groups[name]
        irrep = B.reference_irrep(name, s['irrep'])
        kind = TABLE[int(s['id'])]['type']
        if kind is None:
            continue
        assert MO.possible(kind, info['kind'], MO.state_is_odd(info, atoms, irrep)), \
            (name, s['state'], kind)


def test_targets_of_one_symmetry_differ():
    seen = set()
    for s in B.STATES:
        row = TABLE[int(s['id'])]
        key = (s['molecule'], s['mult'], s['irrep'], row['type'], row['order'])
        assert key not in seen, key
        seen.add(key)


def test_types_of_single_determinants():
    k, n = 4, 2
    st = strings(k, n)
    classes = ['n', 'pi', 'pi*', 's*']
    where = {int(x): i for i, x in enumerate(st)}

    def one(a, b):
        c = np.zeros((len(st), len(st)))
        c[where[a], where[b]] = 1.0
        return MO.ci_types(c, st, st, k, classes)

    assert one(0b0011, 0b0011) == {MO.REFERENCE: 1.0}
    assert one(0b0101, 0b0011) == {'pi>pi*': 1.0}
    assert one(0b0110, 0b0110) == {'n,n>pi*,pi*': 1.0}
    assert one(0b0110, 0b1001) == {'n,pi>pi*,s*': 1.0}


def test_types_do_not_change_when_a_shell_is_rotated():
    k, n = 5, 2
    st = strings(k, n)
    classes = ['n', 'pi', 'pi*', 'pi*', 's*']
    rng = np.random.default_rng(3)
    c = rng.normal(size=(len(st), len(st)))
    U = np.eye(k)
    U[2:4, 2:4] = [[np.cos(0.7), -np.sin(0.7)], [np.sin(0.7), np.cos(0.7)]]
    M = SYM._slater_matrices(U, st, k)
    a = MO.ci_types(c, st, st, k, classes)
    b = MO.ci_types(M @ c @ M.T, st, st, k, classes)
    assert set(a) == set(b)
    for t in a:
        assert a[t] == pytest.approx(b[t], abs=1e-12)
    assert sum(a.values()) == pytest.approx(1.0, abs=1e-12)


def test_pair_types():
    P = np.zeros((4, 4))
    P[0, 0], P[0, 2], P[2, 0], P[2, 3] = 0.5, 0.5, 0.5, 0.5
    t = MO.pair_types(P, ['n', 'n', 'pi*', 's*'], [0, 1])
    assert t == pytest.approx({MO.REFERENCE: 0.25, 'n>pi*': 0.5, 'n,n>pi*,s*': 0.25})


def state(exc, **types):
    names = dict(single='pi>pi*', double='pi,pi>pi*,pi*', lone='n,n>pi*,pi*')
    return dict(mult=1, irrep='A1', exc=exc,
                types={names[k]: v for k, v in types.items()})


ROW = {1: dict(type='pi>pi*', order=1), 2: dict(type='pi,pi>pi*,pi*', order=1)}
TARGETS = [dict(id=1, mult=1, irrep='A1'), dict(id=2, mult=1, irrep='A1')]


def test_match_uses_the_orbitals_and_not_the_place_in_energy():
    d, s = state(4.0, double=0.8, single=0.2), state(6.0, double=0.3, single=0.7)
    got = MO.match(TARGETS, [s, d], ROW)
    assert got[1][0] is s and got[2][0] is d
    assert got[1][1]['share'] == pytest.approx(0.7) and not got[1][1]['mixed']


def test_match_refuses_instead_of_taking_the_nearest():
    got = MO.match(TARGETS, [state(5.0, lone=0.9, single=0.1)], ROW)
    assert got[1][0] is None and got[1][1]['reason'] == 'no_state_with_these_orbitals'
    got = MO.match(TARGETS, [], ROW)
    assert got[2][1]['reason'] == 'no_state_of_this_symmetry'
    got = MO.match(TARGETS, [state(5.0, single=1.0)], {})
    assert got[1][1]['reason'] == 'type_not_known'


def test_a_small_lead_is_reported():
    got = MO.match(TARGETS[:1], [state(5.0, single=0.52, double=0.48)], ROW)
    assert got[1][0] is not None and got[1][1]['mixed']


def test_two_targets_cannot_take_one_state():
    row = {1: ROW[1], 2: ROW[1]}
    with pytest.raises(ValueError, match='same state'):
        MO.match(TARGETS, [state(5.0, single=1.0)], row)


def test_the_reference_energy_is_not_read():
    text = inspect.getsource(MO)
    assert 'tbe' not in text.lower()

    class Row(dict):
        def __getitem__(self, key):
            assert key in ('id', 'mult', 'irrep'), key
            return dict.__getitem__(self, key)

    MO.match([Row(t, tbe=1.0) for t in TARGETS], [state(5.0, single=1.0)], ROW)
