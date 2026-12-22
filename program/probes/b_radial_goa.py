"""Probe B2: one soft collective coordinate (spin-polarisation amplitude q = Mulliken spin on atom A) of the KS
energy landscape, quantised in the Gaussian-overlap (collective-Hamiltonian) approximation:
   H_coll = -1/2 d/dq (1/M(q)) d/dq + V(q),  V(q) = constrained-UKS energy, M(q) = Inglis cranking mass.
q -> -q is a spin flip, so the even ground level is the singlet and the first odd level is the M_S=0 triplet;
their splitting is the singlet-triplet gap.  Only diagonal KS energies and orbitals are used (no transition
densities). Correction actually added to DFT: Delta = E_0(coll) - V(q*) - 1/2 omega_harm(q*), i.e. only the
anharmonic / tunnelling part of the soft-mode zero-point energy (the harmonic part is assumed already inside
the functional's correlation).  Compared with FCI (same basis)."""
import sys, json, numpy as np
from pyscf import gto, dft, scf, fci, lib

class CUKS(dft.uks.UKS):
    lam = 0.0; W = None
    def get_fock(self, h1e=None, s1e=None, vhf=None, dm=None, cycle=-1, diis=None, diis_start_cycle=None,
                 level_shift_factor=None, damp_factor=None, fock_last=None):
        f = dft.uks.UKS.get_fock(self, h1e, s1e, vhf, dm, cycle, diis, diis_start_cycle, level_shift_factor,
                                 damp_factor, fock_last)
        return np.array([f[0] - self.lam * self.W, f[1] + self.lam * self.W])

def setup(R, basis, xc):
    mol = gto.M(atom=f'H 0 0 0; H 0 0 {R}', basis=basis, verbose=0)
    S = mol.intor('int1e_ovlp'); nA = mol.aoslice_by_atom()[0][3]
    PA = np.zeros_like(S); PA[:nA, :nA] = 1
    sel = np.zeros(mol.nao); sel[:nA] = 1
    W = 0.5 * (S * sel[:, None] + S * sel[None, :])
    mf = CUKS(mol); mf.xc = xc; mf.grids.level = 3; mf.conv_tol = 1e-11; mf.max_cycle = 300; mf.W = W
    return mol, mf, W

def q_of(mf, W):
    da, db = mf.make_rdm1(); return float(np.einsum('ij,ji->', da - db, W))

def scan(R, basis, xc, nlam=41, lmax=0.6):
    mol, mf, W = setup(R, basis, xc)
    # start from a slightly polarised guess so the scan follows the broken-symmetry branch when it exists
    mfr = dft.RKS(mol); mfr.xc = xc; mfr.kernel(); d = mfr.make_rdm1() / 2
    pts = []
    for lam in np.linspace(-lmax, lmax, nlam):
        mf.lam = lam
        mf.kernel(dm0=np.array([d, d]) if not pts else pts[-1][3])
        pts.append((q_of(mf, W), mf.e_tot, (mf.mo_coeff, mf.mo_energy, mf.mo_occ), mf.make_rdm1()))
    pts.sort(key=lambda p: p[0])
    # keep a monotone, de-duplicated set of points
    qs, es, orb = [], [], []
    for q, e, o, _ in pts:
        if not qs or q - qs[-1] > 1e-4:
            qs.append(q); es.append(e); orb.append(o)
    return mol, np.array(qs), np.array(es), orb

def inglis_mass(mol, qs, orb):
    S = mol.intor('int1e_ovlp'); M = []
    for k in range(len(qs)):
        k0, k1 = max(k - 1, 0), min(k + 1, len(qs) - 1)
        m = 0.0
        for s in range(2):
            C, e, occ = orb[k][0][s], orb[k][1][s], orb[k][2][s]
            o = occ > 0
            # d/dq of occupied orbitals projected on virtuals, sign-aligned
            C0, C1 = orb[k0][0][s][:, o], orb[k1][0][s][:, o]
            sgn0 = np.sign(np.einsum('pi,pq,qi->i', C0, S, C[:, o])); sgn1 = np.sign(np.einsum('pi,pq,qi->i', C1, S, C[:, o]))
            dC = (C1 * sgn1 - C0 * sgn0) / (qs[k1] - qs[k0])
            X = C[:, ~o].T @ S @ dC
            De = e[~o][:, None] - e[o][None, :]
            m += 2 * np.sum(X**2 / De)
        M.append(m)
    return np.array(M)

def solve_coll(qs, V, M, nlev=2, ngrid=801):
    # symmetric extension q -> -q (spin flip)
    Q = np.concatenate([-qs[::-1], qs[1:]]) if qs[0] < 1e-6 else np.concatenate([-qs[::-1], qs])
    VV = np.concatenate([V[::-1], V[1:]]) if qs[0] < 1e-6 else np.concatenate([V[::-1], V])
    MM = np.concatenate([M[::-1], M[1:]]) if qs[0] < 1e-6 else np.concatenate([M[::-1], M])
    x = np.linspace(Q[0], Q[-1], ngrid); h = x[1] - x[0]
    v = np.interp(x, Q, VV); minv = 1.0 / np.maximum(np.interp(x, Q, MM), 1e-8)
    mid = 0.5 * (minv[1:] + minv[:-1])
    main = np.zeros(ngrid); main[1:-1] = (mid[:-1] + mid[1:]) / (2 * h * h)
    main[0] = mid[0] / (2 * h * h) * 2; main[-1] = mid[-1] / (2 * h * h) * 2
    off = -mid / (2 * h * h)
    H = np.diag(main + v) + np.diag(off, 1) + np.diag(off, -1)
    w, U = np.linalg.eigh(H)
    par = [np.sign(np.dot(U[:, i], U[::-1, i])) for i in range(4)]
    return w[:4], par, x, v

if __name__ == '__main__':
    xc = sys.argv[1] if len(sys.argv) > 1 else 'pbe'; basis = 'cc-pvdz'
    out = []
    for R in [0.74, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0]:
        mol, qs, es, orb = scan(R, basis, xc)
        keep = qs >= -1e-6
        qs, es, orb = qs[keep], es[keep], [o for o, k in zip(orb, keep) if k]
        M = inglis_mass(mol, qs, orb)
        lev, par, x, v = solve_coll(qs, es, M)
        istar = int(np.argmin(es)); 
        # harmonic frequency at the minimum from a quadratic fit
        sl = slice(max(istar - 3, 0), min(istar + 4, len(qs)))
        if istar < 2:
            Qs = np.concatenate([-qs[1:6][::-1], qs[:6]]); Es = np.concatenate([es[1:6][::-1], es[:6]])
            k2 = np.polyfit(Qs, Es, 4)[2] * 2
        else:
            k2 = np.polyfit(qs[sl], es[sl], 2)[0] * 2
        om = np.sqrt(max(k2, 1e-12) / M[istar])
        hf = scf.RHF(mol).run(); cis = fci.FCI(hf); cis.nroots = 6; ee, cv = cis.kernel()
        ss = [fci.spin_op.spin_square0(c, mol.nao, mol.nelectron)[0] for c in cv]
        eS = min(e for e, s in zip(ee, ss) if s < 0.5); eT = min(e for e, s in zip(ee, ss) if 1.5 < s < 2.5)
        even = [l for l, p in zip(lev, par) if p > 0]; odd = [l for l, p in zip(lev, par) if p < 0]
        rec = {'R': R, 'q*': float(qs[istar]), 'V(0)': float(es[0]), 'V(q*)': float(es[istar]), 'M(q*)': float(M[istar]),
               'omega_h': float(om), 'E0_coll': float(even[0]), 'E1_odd': float(odd[0]) if odd else None,
               'E_corrected': float(even[0] - 0.5 * om), 'gap_coll_eV': float((odd[0] - even[0]) * 27.2114) if odd else None,
               'E_FCI_S': float(eS), 'E_FCI_T': float(eT), 'gap_FCI_eV': float((eT - eS) * 27.2114), 'npts': len(qs)}
        out.append(rec); print(json.dumps(rec), flush=True)
    json.dump(out, open(f'b_radial_goa_{xc}.json', 'w'), indent=1)
