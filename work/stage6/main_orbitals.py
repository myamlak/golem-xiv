"""Match calculated states to reference states by their main orbitals.

The excitation energy of the reference is never an input of this module.

Every active orbital gets one class, from the calculation alone:

    planar molecules    pi / n      occupied, odd / even under the plane of the atoms
                                    heavier than hydrogen
                        pi* / s*    empty valence, odd / even
    linear molecules    the same names from the irreps Pi and Sigma
    atoms               s, p, d     the shell, occupied or empty
    ryd                 empty, less than half inside the minimal valence basis

"n" holds every occupied in-plane orbital, lone pairs and sigma bonds: symmetry
cannot separate the two.  A determinant then has a type such as "n,n>pi*,pi*":
the classes of the orbitals that electrons left and entered, relative to the
reference determinant.  The types share out the weight of a state, so the weight
of a type is a probability, and it does not change when orbitals of one class
(for example a degenerate pair) are rotated among each other.

refdata/main_orbitals.json states the type of each reference state as the source
of the reference data gives it.  A calculated state belongs to a target if it has
the multiplicity and irrep of the target and its main type is the type of the
target.  Several calculated states can qualify; the target is then the one with
the stated place in the energy order (the lowest, unless the table says
otherwise).  A target without such a state is "not_represented".
"""
import hashlib
import json
import os

import numpy as np

TABLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'refdata',
                     'main_orbitals.json')
RULE = 'main-orbitals/1'
MIN_WEIGHT = 0.5       # smallest share of the main type in the excited part
CLEAR_MARGIN = 0.1     # a smaller lead over the second type is reported as mixed
VALENCE_MIN = 0.5      # smallest valence share of an empty orbital that is not ryd
REFERENCE = 'reference'


def load_table(path=TABLE):
    """Return ({target id: entry}, sha256 of the file)."""
    with open(path, 'rb') as fh:
        raw = fh.read()
    data = json.loads(raw)
    if data.get('rule') != RULE:
        raise ValueError(f"{path}: rule {data.get('rule')!r}, this program has {RULE!r}")
    out = {}
    for row in data['targets']:
        tid = int(row['id'])
        if tid in out:
            raise ValueError(f'{path}: target {tid} appears twice')
        if row.get('type') is not None:
            row = dict(row, type=canonical_type(row['type']))
        out[tid] = row
    return out, hashlib.sha256(raw.replace(b'\r\n', b'\n')).hexdigest()


def canonical_type(text):
    left, sep, right = text.partition('>')
    a = sorted(x.strip() for x in left.split(',') if x.strip())
    b = sorted(x.strip() for x in right.split(',') if x.strip())
    if not sep or not a or len(a) != len(b):
        raise ValueError(f'type {text!r}: expected as many orbitals before ">" as after it')
    return ','.join(a) + '>' + ','.join(b)


def valence_weights(mol, C):
    """Share of each orbital inside the span of the minimal (STO-3G) basis."""
    from pyscf import gto
    small = gto.M(atom=mol._atom, unit='Bohr', basis='sto-3g', charge=mol.charge,
                  spin=mol.spin, verbose=0)
    S12 = gto.intor_cross('int1e_ovlp', small, mol)
    X = S12 @ C
    return np.einsum('mi,mi->i', X, np.linalg.solve(small.intor('int1e_ovlp'), X))


def plane_operation(ops, atoms, center, tol=1e-6):
    """Index of the reflection that leaves every atom in place, or None.

    Hydrogen atoms may leave the plane (a methyl group), if there are at least two
    other atoms: the pi system belongs to these."""
    heavy = [a for a in atoms if a[0] not in ('H', 1)]
    chosen = heavy if len(heavy) > 1 else atoms
    X = np.array([a[1] for a in chosen], float) - np.asarray(center, float)
    found = [g for g, R in enumerate(ops)
             if np.linalg.det(R) < 0 and abs(np.trace(R) - 1) < 1e-6
             and np.abs(X @ np.asarray(R).T - X).max() < tol]
    return found[0] if len(found) == 1 else None


def orbital_classes(info, atoms, Us, labels, occupied, valence):
    """Class of every orbital.

    Us: matrices of the group operations in these orbitals; labels: their irreps;
    occupied: True for the occupied ones; valence: result of valence_weights."""
    k = len(labels)
    kind = info['kind']
    plane = None
    if kind not in ('atom', 'linear'):
        plane = plane_operation(info['ops'], atoms, info['center'])
        if plane is None:
            raise ValueError('main orbitals need one symmetry plane that holds all heavy atoms, '
                             'a linear molecule or an atom')
    out = []
    for p in range(k):
        occ = bool(occupied[p])
        if kind == 'atom':
            out.append(str(labels[p]).lower())
            continue
        if not occ and valence[p] < VALENCE_MIN:
            out.append('ryd')
            continue
        if kind == 'linear':
            out_of_axis = str(labels[p]).startswith('Pi')
        else:
            parity = float(Us[plane][p, p])
            if abs(abs(parity) - 1) > 0.05:
                raise ValueError(f'orbital {p} mixes both sides of the plane ({parity:.3f})')
            out_of_axis = parity < 0
        out.append(('pi' if out_of_axis else 'n') if occ else
                   ('pi*' if out_of_axis else 's*'))
    return out


def _changes(strings, ref, k, classes):
    """For every string the sorted classes that electrons left and entered."""
    out = []
    for s in strings:
        s = int(s)
        out.append((tuple(classes[p] for p in range(k) if (ref & ~s) >> p & 1),
                    tuple(classes[p] for p in range(k) if (s & ~ref) >> p & 1)))
    return out


def ci_types(c, strings_a, strings_b, k, classes):
    """{type: probability} of one CI vector.  Strings are occupation bit masks and
    the first string is the reference, as everywhere in requant.py."""
    ca = _changes(strings_a, int(strings_a[0]), k, classes)
    cb = _changes(strings_b, int(strings_b[0]), k, classes)
    P = np.asarray(c)**2
    P = P / P.sum()
    out = {}
    for i, (la, ea) in enumerate(ca):
        for j, (lb, eb) in enumerate(cb):
            w = float(P[i, j])
            if w == 0.0:
                continue
            left, entered = la + lb, ea + eb
            name = REFERENCE if not left else \
                ','.join(sorted(left)) + '>' + ','.join(sorted(entered))
            out[name] = out.get(name, 0.0) + w
    return out


def pair_types(P, classes, home):
    """{type: probability} of a pair amplitude P[a, b] over the empty orbitals of
    the (N-2)-electron molecule.  home: the orbitals of the pair in the ground
    state (the highest occupied level of the N-electron molecule)."""
    home = list(home)
    hc = classes[home[0]]
    W = np.asarray(P)**2
    W = W / W.sum()
    out = {}
    for a in range(W.shape[0]):
        for b in range(W.shape[1]):
            w = float(W[a, b])
            if w == 0.0:
                continue
            entered = sorted(classes[x] for x in (a, b) if x not in home)
            name = REFERENCE if not entered else \
                ','.join([hc]*len(entered)) + '>' + ','.join(entered)
            out[name] = out.get(name, 0.0) + w
    return out


def mean_types(parts):
    out = {}
    for d in parts:
        for t, w in d.items():
            out[t] = out.get(t, 0.0) + w/len(parts)
    return {t: w for t, w in sorted(out.items(), key=lambda x: -x[1]) if w > 1e-9}


def leading(types):
    """(main type, its share of the excited part, lead over the second type)."""
    ex = sorted(((w, t) for t, w in types.items() if t != REFERENCE), reverse=True)
    total = sum(w for w, _ in ex)
    if total < 1e-6:
        return None, 0.0, 0.0
    first = ex[0][0]/total
    second = ex[1][0]/total if len(ex) > 1 else 0.0
    return ex[0][1], first, first - second


def match(targets, candidates, table):
    """Match the targets of one molecule.

    targets: rows with id, mult, irrep (already in the program's labels);
    candidates: calculated states with mult, irrep, exc, types, without the ground
    state.  Returns {id: (candidate or None, note)}.  `exc` is used only for the
    order of the calculated states among themselves."""
    out = {}
    taken = {}
    for r in sorted(targets, key=lambda x: int(x['id'])):
        tid = int(r['id'])
        row = table.get(tid)
        note = dict(rule=RULE)
        if row is None or row.get('type') is None:
            out[tid] = (None, dict(note, reason='type_not_known'))
            continue
        note.update(type=row['type'], order=int(row.get('order', 1)))
        same = sorted((c for c in candidates
                       if (c['mult'], c['irrep']) == (r['mult'], r['irrep'])),
                      key=lambda c: float(c['exc']))
        fits = []
        for c in same:
            name, share, lead = leading(c['types'])
            if name == row['type'] and share >= MIN_WEIGHT:
                fits.append((c, share, lead))
        note['qualified'] = len(fits)
        if not same:
            out[tid] = (None, dict(note, reason='no_state_of_this_symmetry'))
        elif len(fits) < note['order']:
            out[tid] = (None, dict(note, reason='no_state_with_these_orbitals'))
        else:
            c, share, lead = fits[note['order'] - 1]
            if id(c) in taken:
                raise ValueError(f'targets {taken[id(c)]} and {tid} ask for the same state: '
                                 'give them different types or a different order')
            taken[id(c)] = tid
            out[tid] = (c, dict(note, share=share, mixed=bool(lead < CLEAR_MARGIN)))
    return out


def possible(type_name, kind, odd):
    """True unless the type contradicts the parity of the state under the plane.
    odd: True/False for a state odd/even under the plane, None when unknown."""
    if kind == 'atom' or odd is None or 'ryd' in type_name:
        return True
    n = sum(x in ('pi', 'pi*') for x in type_name.replace('>', ',').split(','))
    return (n % 2 == 1) == bool(odd)


def state_is_odd(info, atoms, irrep):
    """Parity of a state irrep under the plane, None for atoms and linear molecules."""
    if info['kind'] in ('atom', 'linear'):
        return None
    g = plane_operation(info['ops'], atoms, info['center'])
    if g is None or irrep not in info['irreps']:
        return None
    dim, ch = info['irreps'][irrep]
    return bool(ch[g] < -0.5*dim)
