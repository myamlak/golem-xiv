"""Stage 1 task 2: four electrons in a 3D harmonic well.

Basis: oscillator states |n,l,m>, l <= 2, principal shell N = 2n+l <= Nmax
("shells" N = 0..Nmax; six shells is Nmax = 5, 22 spatial orbitals).
Determinant space: M_S = 0, M_L = 0, even parity.  For each of 10 widths w the
FCI gives the lowest states; states are identified by <S^2> and <L^2>:
  3P: S^2 = 2, L^2 = 2      (true ground state)
  1D: S^2 = 0, L^2 = 6      (lowest spin singlet)
  1S: S^2 = 0, L^2 = 0      (lowest L = 0 singlet)

Hartree-Fock references at the same basis and width:
  closed-shell RHF  : lowest restricted determinant (symmetry-broken 1s^2 p_dir^2)
  s-only RHF        : restricted to l = 0 orbitals (spherical 1s^2 2s^2-like)
  determinant 1s2 2s2: unrelaxed oscillator basis determinant
  determinant 1s2 p_dir2: unrelaxed oscillator basis determinant
  UHF triplet       : N_alpha = 3, N_beta = 1 lowest unrestricted determinant
The width enters as H(w) = w h1 + sqrt(w) V on the reduced-unit integrals.
"""
import csv, json, sys, time
import numpy as np
from scipy.sparse import save_npz

from fci4 import FCI4
from hf_well import integrals, rhf, uhf, det_energy_closed

WIDTHS = np.geomspace(0.1, 10.0, 10)
OUT = 'task2_table.json'


def classify(f, vals, vecs):
    """Return dict of key energies from the lowest eigenvectors."""
    out = {}
    for k in range(len(vals)):
        s2 = f.spin_square(vecs[:, k])
        l2 = f.L_square(vecs[:, k])
        e = float(vals[k])
        label = None
        if abs(s2 - 2.0) < 0.2 and abs(l2 - 2.0) < 0.3:
            label = '3P'
        elif s2 < 0.2 and abs(l2 - 6.0) < 0.4:
            label = '1D'
        elif s2 < 0.2 and l2 < 0.3:
            label = '1S'
        out.setdefault('all', []).append(dict(E=e, S2=s2, L2=l2, label=label))
        if label and label not in out:
            out[label] = e
    return out


def hf_references(Nmax, w, real_cache):
    import ho_integrals
    b, eri1 = real_cache[Nmax]
    eri = eri1 * np.sqrt(w)
    h1 = np.array([w * (2 * n + l + 1.5) for (n, l, m) in b.states])
    # closed-shell RHF (lowest, symmetry broken)
    r = rhf(h1, eri, nocc=2, nstarts=16, seed=1)
    # s-only RHF
    ls = [i for i, s in enumerate(b.states) if s[1] == 0]
    eri_s = eri[np.ix_(ls, ls, ls, ls)]
    rs = rhf(h1[ls], eri_s, nocc=2, nstarts=10, seed=2)
    # unrelaxed determinants
    i1s = b.states.index((0, 0, 0))
    i2s = b.states.index((1, 0, 0))
    # first p orbital (any real p; pick (0,1,0) or first with l=1)
    ip = next(i for i, s in enumerate(b.states) if s[1] == 1)
    def det_energy(idx):
        C = np.zeros((b.norb, len(idx)))
        for j, i in enumerate(idx):
            C[i, j] = 1.0
        return det_energy_closed(h1, eri, C)
    e_1s2s = det_energy([i1s, i2s])
    e_1sp = det_energy([i1s, ip])
    u = uhf(h1, eri, na=3, nb=1, nstarts=16, seed=3)
    # UHF spin square = 2 + 1 - sum_ij |<a_i|b_j>|^2 for S_z=1, Nb=1
    ov = u['Ca'][:, :3].T @ u['Cb'][:, :1]
    ssq = 2.0 + 1.0 - float(np.sum(np.abs(ov) ** 2))
    return dict(E_RHF=float(r['E']), E_RHF_s=float(rs['E']) if rs else None,
                E_det_1s2s2=float(e_1s2s), E_det_1s2p2=float(e_1sp),
                E_UHF_triplet=float(u['E']), UHF_S2=ssq)


def main(Nmax_list):
    import socket
    try:
        data = json.load(open(OUT))
    except Exception:
        data = dict(widths=[float(x) for x in WIDTHS], shells={})
    real_cache = {}
    for Nmax in Nmax_list:
        key = str(Nmax)
        # integrals for HF (real basis) once
        b, eri = integrals(Nmax, 2, nr=160, mq=70)
        real_cache[Nmax] = (b, eri)
        t0 = time.time()
        f = FCI4(Nmax, eri_kwargs=dict(nr=160, mq=70))
        h1d, H2 = f.build_matrices()
        save_npz(f'fci4_N{Nmax}_H2.npz', H2)
        np.save(f'fci4_N{Nmax}_h1.npy', h1d)
        print(f'Nmax {Nmax}: norb {f.norb} dim {f.dim} nnz {H2.nnz} built {time.time()-t0:.1f}s', flush=True)
        rows = []
        for iw, w in enumerate(WIDTHS):
            t1 = time.time()
            vals, vecs = f.diagonalize(float(w), k=4)
            cl = classify(f, vals, vecs)
            refs = hf_references(Nmax, float(w), real_cache)
            row = dict(Nmax=Nmax, w=float(w), E_3P=cl.get('3P'), E_1D=cl.get('1D'),
                       E_1S=cl.get('1S'), states=cl['all'], **refs)
            rows.append(row)
            print(f'  w {w:6.3f}: 3P {cl.get("3P"):.6f} 1D {cl.get("1D"):.6f} 1S {cl.get("1S"):.6f} '
                  f'RHF {refs["E_RHF"]:.6f} t {time.time()-t1:.1f}s', flush=True)
        nmax_out = f'task2_N{Nmax}.json'
        json.dump(dict(Nmax=Nmax, widths=[float(x) for x in WIDTHS], rows=rows,
                       host=__import__('socket').gethostname(), threads=1,
                       seconds=time.time()-t0), open(nmax_out, 'w'), indent=1)
        print(f'Nmax {Nmax} done total {time.time()-t0:.1f}s -> {nmax_out}', flush=True)


if __name__ == '__main__':
    nmax = [int(x) for x in sys.argv[1].split(',')] if len(sys.argv) > 1 else [2, 3, 4, 5]
    main(nmax)
