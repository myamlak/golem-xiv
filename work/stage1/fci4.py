"""Four-electron full CI in the 3D harmonic well, l <= 2 oscillator basis.

Determinant basis: M_S = 0 (two alpha, two beta), total M_L = 0, even parity.
Spatial orbitals are complex oscillator states |n,l,m> with N = 2n+l <= Nmax and
l <= 2 (HOBasisC).  The Hamiltonian is H(w) = w h1 + sqrt(w) V in reduced units
(h1 diagonal: E_N = N + 3/2; V the two-electron Coulomb integrals at w = 1).

Slater-Condon matrix elements use the second-quantised operator
    H2 = 1/2 sum_{pqrs} <pq|rs>_phys a_p^dag a_q^dag a_s a_r
with <pq|rs>_phys = (p r | q s)_chem and explicit fermionic creation/annihilation
signs on sorted spin-orbital occupation lists.  One-body off-diagonal elements
vanish (h1 diagonal); all two-body terms, including the single-excitation
spectator terms, are included.  H1 and H2 are built once per Nmax and the
width enters only through H(w) = w h1 + sqrt(w) V.
"""
import math
from array import array
import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import eigsh

from ho_complex import HOBasisC


# ---------------------------------------------------------------- fermion algebra
def _annihilate(occ, orb):
    try:
        idx = occ.index(orb)
    except ValueError:
        return 0, None
    sign = -1 if (idx % 2) else 1
    return sign, occ[:idx] + occ[idx + 1:]


def _create(occ, orb):
    if orb in occ:
        return 0, None
    idx = 0
    while idx < len(occ) and occ[idx] < orb:
        idx += 1
    sign = -1 if (idx % 2) else 1
    return sign, occ[:idx] + (orb,) + occ[idx:]


def _apply_two_body(occ, p, q, s, r):
    """a_p^dag a_q^dag a_s a_r |occ>; returns (sign, new_tuple) or (0, None)."""
    sign, st = _annihilate(occ, r)
    if sign == 0:
        return 0, None
    s2, st = _annihilate(st, s)
    if s2 == 0:
        return 0, None
    sign *= s2
    s2, st = _create(st, q)
    if s2 == 0:
        return 0, None
    sign *= s2
    s2, st = _create(st, p)
    if s2 == 0:
        return 0, None
    return sign * s2, st


def _apply_one_body(occ, p, q):
    sign, st = _annihilate(occ, q)
    if sign == 0:
        return 0, None
    s2, st = _create(st, p)
    if s2 == 0:
        return 0, None
    return sign * s2, st


class FCI4:
    def __init__(self, Nmax, lmax=2, eri_kwargs=None, sector='ML0_even'):
        self.basis = HOBasisC(Nmax, lmax)
        self.norb = self.basis.norb
        self.states = self.basis.states
        kw = dict(nr=160, mq=70)
        if eri_kwargs:
            kw.update(eri_kwargs)
        self.eri = self.basis.eri(**kw)
        self.sector = sector
        self._build_space()
        self._precompute()

    def _orb_key(self, p):
        return (int(self.basis.mvals[p]), int(self.basis.lvals[p]) % 2)

    def _build_space(self):
        norb = self.norb
        m = self.basis.mvals
        par = self.basis.lvals % 2
        pairs = [(i, j) for i in range(norb) for j in range(i + 1, norb)]
        by_key = {}
        for (i, j) in pairs:
            key = (int(m[i] + m[j]), int(par[i] ^ par[j]))
            by_key.setdefault(key, []).append((i, j))
        dets = []
        if self.sector == 'ML0_even':
            for (i, j) in pairs:
                k = (int(m[i] + m[j]), int(par[i] ^ par[j]))
                for (a, b) in by_key.get((-k[0], k[1]), []):
                    dets.append(((i, j), (a, b)))
        else:
            raise ValueError('unknown sector')
        self.dets = dets
        self.index = {d: n for n, d in enumerate(dets)}
        self.dim = len(dets)
        self.spin_occ = [(A[0], A[1], norb + B[0], norb + B[1]) for (A, B) in dets]
        self._so_spatial = [p % norb for p in range(2 * norb)]
        self._so_spin = [0 if p < norb else 1 for p in range(2 * norb)]
        self._so_m = [int(m[p % norb]) for p in range(2 * norb)]
        self._so_par = [int(par[p % norb]) for p in range(2 * norb)]

    def _precompute(self):
        """Candidate replacement lists preserving M_L, parity and spin."""
        norb = self.norb
        m = self.basis.mvals
        par = self.basis.lvals % 2
        # single replacement candidates for a spin orbital
        self.single_cand = []
        for s in range(2 * norb):
            sp = self._so_spin[s]
            key = self._orb_key(s % norb)
            cands = []
            for rp in range(norb):
                if self._orb_key(rp) != key:
                    continue
                r = rp + sp * norb
                if r != s:
                    cands.append(r)
            self.single_cand.append(cands)
        # pair candidates by spin pair and (m_sum, parity) keys
        self.pair_cand = {}
        for sa in (0, 1):
            for sb in (0, 1):
                d = {}
                for pa in range(norb):
                    for pb in range(norb):
                        if sa == sb and pa == pb:
                            continue
                        # for same spin require ordered spin-orbital pa<pb handled by ordering below
                        oa = pa + sa * norb
                        ob = pb + sb * norb
                        if oa == ob:
                            continue
                        key = (self._so_m[oa] + self._so_m[ob],
                               self._so_par[oa] ^ self._so_par[ob])
                        d.setdefault(key, []).append((oa, ob))
                self.pair_cand[(sa, sb)] = d

    def _phys_integral(self, p, q, r, s):
        if self._so_spin[p] != self._so_spin[r] or self._so_spin[q] != self._so_spin[s]:
            return 0.0
        return self.eri[p % self.norb, r % self.norb, q % self.norb, s % self.norb]

    def build_matrices(self):
        norb = self.norb
        dim = self.dim
        eri = self.eri
        h1diag = np.zeros(dim)
        rows = array('i'); cols = array('i'); vre = array('d'); vim = array('d')
        def put(j, n, amp):
            rows.append(j); cols.append(n); vre.append(float(np.real(amp))); vim.append(float(np.imag(amp)))
        for n, occ in enumerate(self.spin_occ):
            sp_occ = set(occ)
            h1diag[n] = sum(self.basis.E1[p % norb] for p in occ)
            # diagonal two-body
            diag = 0.0
            for s_orb in occ:
                ps = s_orb % norb; ss = self._so_spin[s_orb]
                for t_orb in occ:
                    pt = t_orb % norb; st = self._so_spin[t_orb]
                    diag += 0.5 * (eri[ps, ps, pt, pt]
                                   - (eri[ps, pt, pt, ps] if ss == st else 0.0))
            put(n, n, diag)
            occ_list = list(occ)
            # single spin-orbital excitations (two-body spectator terms)
            for s_orb in occ_list:
                for r_orb in self.single_cand[s_orb]:
                    if r_orb in sp_occ:
                        continue
                    sign, new = _apply_one_body(tuple(occ), r_orb, s_orb)
                    if sign == 0:
                        continue
                    al = [x for x in new if x < norb]
                    be = [x - norb for x in new if x >= norb]
                    j = self.index.get(((al[0], al[1]), (be[0], be[1])))
                    if j is None:
                        continue
                    pa = r_orb % norb; ps = s_orb % norb
                    sa_spin = self._so_spin[s_orb]
                    amp = 0.0
                    for t_orb in occ_list:
                        if t_orb == s_orb:
                            continue
                        pt = t_orb % norb; st_spin = self._so_spin[t_orb]
                        amp += eri[pa, ps, pt, pt]
                        if sa_spin == st_spin:
                            amp += -eri[pa, pt, pt, ps]
                    if amp != 0.0:
                        put(j, n, sign * amp)
            # double spin-orbital excitations
            for ia in range(4):
                for ib in range(ia + 1, 4):
                    s = occ_list[ia]; t = occ_list[ib]
                    for (ra, sa) in ((s, t), (t, s)):
                        spin_r = self._so_spin[ra]; spin_s = self._so_spin[sa]
                        key = (self._so_m[ra] + self._so_m[sa],
                               self._so_par[ra] ^ self._so_par[sa])
                        for (p, q) in self.pair_cand[(spin_r, spin_s)].get(key, ()):
                            if p in sp_occ or q in sp_occ:
                                continue
                            sign, new = _apply_two_body(tuple(occ), p, q, sa, ra)
                            if sign == 0:
                                continue
                            al = [x for x in new if x < norb]
                            be = [x - norb for x in new if x >= norb]
                            j = self.index.get(((al[0], al[1]), (be[0], be[1])))
                            if j is None:
                                continue
                            amp = 0.5 * self._phys_integral(p, q, ra, sa) * sign
                            if amp != 0:
                                put(j, n, amp)
        data = np.frombuffer(vre, dtype=np.float64) + 1j * np.frombuffer(vim, dtype=np.float64)
        H2 = csr_matrix((data, (np.frombuffer(rows, dtype=np.int32), np.frombuffer(cols, dtype=np.int32))), shape=(dim, dim))
        H2 = 0.5 * (H2 + H2.getH())
        return h1diag, H2

    def hamiltonian(self, w=1.0):
        if not hasattr(self, '_matrices'):
            self._matrices = self.build_matrices()
        h1diag, H2 = self._matrices
        return diags(w * h1diag) + math.sqrt(w) * H2

    def diagonalize(self, w=1.0, k=6, v0=None, which='SA'):
        H = self.hamiltonian(w)
        k = min(k, self.dim - 1)
        vals, vecs = eigsh(H, k=k, which=which, tol=1e-10, maxiter=5000, v0=v0)
        o = np.argsort(vals)
        return vals[o], vecs[:, o]

    # ------------------------------------------------ symmetry operators
    def apply_S_plus(self, vec):
        out = {}
        norb = self.norb
        for n in range(self.dim):
            c = vec[n]
            if c == 0:
                continue
            occ = self.spin_occ[n]
            for s_orb in occ:
                if s_orb < norb:
                    continue
                i = s_orb - norb
                sign, new = _apply_one_body(occ, i, s_orb)
                if sign:
                    out[new] = out.get(new, 0.0) + sign * c
        return out

    def apply_L_plus(self, vec):
        out = {}
        norb = self.norb
        states = self.states
        idxmap = {s: i for i, s in enumerate(states)}
        ops = []
        for i, (n, l, m) in enumerate(states):
            if m < l:
                j = idxmap.get((n, l, m + 1))
                if j is not None:
                    ops.append((i, j, math.sqrt(l * (l + 1) - m * (m + 1))))
        for n in range(self.dim):
            c = vec[n]
            if c == 0:
                continue
            occ = self.spin_occ[n]
            for (i, j, coeff) in ops:
                for spin in (0, 1):
                    src = i + spin * norb; dst = j + spin * norb
                    if src in occ:
                        sign, new = _apply_one_body(occ, dst, src)
                        if sign:
                            out[new] = out.get(new, 0.0) + sign * coeff * c
        return out

    def spin_square(self, vec):
        sp = self.apply_S_plus(vec)
        return float(sum(abs(v) ** 2 for v in sp.values()))

    def L_square(self, vec, ML=0):
        # L^2 = L_z^2 - L_z + L_+ L_- ; evaluate in M_L = ML sector:
        # L_- maps ML -> ML-1; norm of L_- psi = <L^2> - ML(ML-1)?
        # Use L_+ psi norm: <L^2> = <L_z^2> + <L_z> + <L_- L_+> = <L_+ psi|L_+ psi> when ML=0.
        lp = self.apply_L_plus(vec)
        return float(sum(abs(v) ** 2 for v in lp.values()))
