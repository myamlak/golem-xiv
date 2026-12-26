"""Stage 2 model-set extension: larger lattices and inter-site density repulsion.

The reference ``laws.lattice`` generator supports one or two orbitals per
site.  This module keeps that generator untouched and adds a deterministic
extension with:
  * up to six sites and up to three orbitals per site;
  * hopping between nearest-neighbour sites and the optional longer-range
    hopping probability ``extra`` used by the reference generator;
  * a nearest-neighbour density-density repulsion ``V_nn`` between every pair
    of orbitals on connected distinct sites.

For one or two orbitals per site with ``V_nn=0`` the random draws and matrices
are identical to the reference generator for the same RNG state.  The
extended generator has its own immutable stream id so existing L1-L5 streams
are unchanged.  No law gate or decision is defined here; the extension is
reported for review before use in decisions.
"""
import numpy as np

from laws_stage2 import Model, fragments_from_edges

# New stream identifier, separate from LAW_IDS (0..6) in laws_stage2.
EXTENSION_STREAM_IDS = {'L-extended': 7}
DEFAULT_V_RANGE = (0.5, 3.0)


def lattice_extended(rng, sites=6, orbitals=3, extra=0.0, level=0.0,
                     spread=0.4, nel=None, J=(0.0, 0.0), U=None,
                     V_nn=None, V_range=DEFAULT_V_RANGE):
    """Generate a lattice model with multiple sites/orbitals and neighbour V.

    Parameters follow ``laws_stage2.lattice``.  ``orbitals`` may be 1, 2 or 3.
    For 2 orbitals the hopping block and draw order reproduce the reference
    generator exactly.  For 3 orbitals the same pattern is continued with
    diagonal hoppings ``(1.0, 0.6, 0.4) * hop`` and adjacent-orbital cross
    hoppings ``0.2 * hop * random_sign``.

    ``V_nn`` is the density-density repulsion between orbitals on connected
    distinct sites (``g[p,p,q,q] = g[q,q,p,p] += V_nn``; no inter-site
    exchange term is added).  If ``V_nn is None`` one value is drawn uniformly
    from ``V_range``; ``V_nn=0`` adds no interaction and consumes no random
    number, preserving the reference stream.
    """
    if sites < 2:
        raise ValueError('sites must be at least 2')
    if orbitals not in (1, 2, 3):
        raise ValueError('orbitals must be 1, 2 or 3')
    n = sites * orbitals
    site = np.repeat(np.arange(sites), orbitals)
    h = np.zeros((n, n))
    g = np.zeros((n,) * 4)
    edges = []
    hop = lambda: -rng.uniform(0.4, 1.6)

    for a in range(sites):
        for b in range(a):
            if a - b == 1 or rng.random() < extra:
                edges.append((a, b))
                if orbitals == 1:
                    h[a, b] = hop()
                elif orbitals == 2:
                    # exact reference draw order for two orbitals per site
                    h[2 * a, 2 * b] = hop()
                    h[2 * a + 1, 2 * b + 1] = 0.6 * hop()
                    h[2 * a, 2 * b + 1] = 0.2 * hop() * rng.choice([-1, 1])
                else:
                    g0, g1, g2 = 3 * a, 3 * a + 1, 3 * a + 2
                    k0, k1, k2 = 3 * b, 3 * b + 1, 3 * b + 2
                    h[g0, k0] = hop()
                    h[g1, k1] = 0.6 * hop()
                    h[g2, k2] = 0.4 * hop()
                    h[g0, k1] = 0.2 * hop() * rng.choice([-1, 1])
                    h[g1, k2] = 0.2 * hop() * rng.choice([-1, 1])

    d = rng.uniform(0.0, level)
    h = h + h.T + np.diag(rng.uniform(-d, d, sites)[site])
    u = (rng.uniform(0.5, 10.0) if U is None else U) * rng.uniform(
        1.0 - spread, 1.0 + spread, sites)
    j = rng.uniform(*J)
    for p in range(n):
        g[p, p, p, p] = u[site[p]]
        for q in range(n):
            if p != q and site[p] == site[q]:
                g[p, p, q, q] = (1.0 - 2.0 * j) * u[site[p]]
                g[p, q, p, q] = g[p, q, q, p] = j * u[site[p]]

    if V_nn is None:
        V_nn = float(rng.uniform(*V_range))
    V_nn = float(V_nn)
    if V_nn < 0.0:
        raise ValueError('V_nn must be non-negative')
    if V_nn != 0.0:
        for a, b in edges:
            pa = np.where(site == a)[0]
            pb = np.where(site == b)[0]
            for p in pa:
                for q in pb:
                    g[p, p, q, q] += V_nn
                    g[q, q, p, p] += V_nn

    info = dict(sites=int(sites), orbitals=int(orbitals), nel=int(n if nel is None else nel),
                U=float(np.mean(u)), J=float(j), level=float(d),
                V_nn=float(V_nn), edges=tuple(edges))
    return Model(h, g, site, int(n if nel is None else nel), info,
                 fragment_of_site=fragments_from_edges(sites, edges),
                 bond_edges=tuple(edges))
