"""Probe B: spin-symmetry restoration of broken-symmetry KS as a quantum rotor (GOA collective Hamiltonian).
For a collinear BS-UKS determinant (S_z = 0), global spin rotations are a Goldstone manifold. The GOA collective
Hamiltonian is a linear rotor H = E_intr + S^2/(2I) with Thouless-Valatin inertia
   I = 2 j^T (A_sf + B_sf)^-1 j ,  j = matrix elements of S_x in the two spin-flip channels,
A_sf, B_sf = spin-flip RPA matrices with HF-exchange fraction c_x and the noncollinear (Wang-Ziegler) xc kernel
f_sf(r) = (v_xc^a - v_xc^b)/(n_a - n_b). Only diagonal (KS) energies and the KS Hessian are used: no transition
densities, so the non-Hamiltonian-functional pathology of projected DFT does not arise.
   E_S = E_BS - <S^2>_BS/(2I),   E_T = E_BS + (2 - <S^2>_BS)/(2I),   gap = 1/I.
Compared with FCI (same basis), RKS, BS-UKS, UKS triplet and Yamaguchi projection.
"""
import sys, json, numpy as np
from pyscf import gto, scf, dft, fci, ao2mo
from pyscf.dft import numint

def bs_uks(mol, xc, dm_guess=None):
    mf = dft.UKS(mol); mf.xc = xc; mf.grids.level = 3; mf.conv_tol = 1e-10; mf.max_cycle = 200
    if dm_guess is None:
        # broken-symmetry guess: fragment spin densities via mixing HOMO/LUMO
        mfr = dft.RKS(mol); mfr.xc = xc; mfr.grids.level = 3; mfr.kernel()
        C = mfr.mo_coeff; nocc = mol.nelectron // 2
        h, l = C[:, nocc-1], C[:, nocc]
        ca = C.copy(); cb = C.copy()
        ca[:, nocc-1] = (h + l) / np.sqrt(2); cb[:, nocc-1] = (h - l) / np.sqrt(2)
        da = ca[:, :nocc] @ ca[:, :nocc].T; db = cb[:, :nocc] @ cb[:, :nocc].T
        dm_guess = np.array([da, db])
    mf.kernel(dm0=dm_guess)
    mo1 = mf.stability()[0]
    if not np.allclose(mo1[0], mf.mo_coeff[0]):
        mf.kernel(dm0=mf.make_rdm1(mo1, mf.mo_occ))
    return mf

def s2(mf):
    return mf.spin_square()[0]

def tv_inertia(mf, xc):
    mol = mf.mol
    ca, cb = mf.mo_coeff; oa, ob = mf.mo_occ > 0
    ea, eb = mf.mo_energy
    ni = mf._numint
    omega, alpha, hyb = ni.rsh_and_hybrid_coeff(xc, spin=mol.spin)
    cx = hyb
    S = mol.intor('int1e_ovlp')
    # channels: (i alpha -> a beta) and (j beta -> b alpha)
    Coa, Cvb = ca[:, oa], cb[:, ~ob]
    Cob, Cva = cb[:, ob], ca[:, ~oa]
    n1 = Coa.shape[1] * Cvb.shape[1]; n2 = Cob.shape[1] * Cva.shape[1]
    # S_x = 1/2 (a+_b a_a + a+_a a_b): <a b| S_x | i a> = 1/2 <phi_a^b|phi_i^a>
    j1 = 0.5 * (Cvb.T @ S @ Coa).T.ravel()
    j2 = 0.5 * (Cva.T @ S @ Cob).T.ravel()
    j = np.concatenate([j1, j2])
    D1 = (eb[~ob][None, :] - ea[oa][:, None]).ravel()
    D2 = (ea[~oa][None, :] - eb[ob][:, None]).ravel()
    # noncollinear xc kernel on grid (Wang-Ziegler): f = (v_a - v_b)/(n_a - n_b)
    grids = mf.grids
    dm = mf.make_rdm1()
    ao = ni.eval_ao(mol, grids.coords, deriv=1 if ni._xc_type(xc) != 'LDA' else 0)
    xctype = ni._xc_type(xc)
    rho_a = ni.eval_rho(mol, ao, dm[0], xctype=xctype); rho_b = ni.eval_rho(mol, ao, dm[1], xctype=xctype)
    exc, vxc = ni.eval_xc_eff(xc, np.array([rho_a, rho_b]), deriv=1, xctype=xctype)[:2]
    if xctype == 'LDA':
        va, vb = vxc[0][0], vxc[1][0]; na, nb = rho_a, rho_b; ao0 = ao
    else:
        va, vb = vxc[0][0], vxc[1][0]; na, nb = rho_a[0], rho_b[0]; ao0 = ao[0]
    m = na - nb
    f = np.where(np.abs(m) > 1e-10, (va - vb) / np.where(np.abs(m) > 1e-10, m, 1), 0.0) * (1 - cx) if False else \
        np.where(np.abs(m) > 1e-10, (va - vb) / np.where(np.abs(m) > 1e-10, m, 1), 0.0)
    w = grids.weights * f
    def pairs(Co, Cv):
        po = ao0 @ Co; pv = ao0 @ Cv
        return (po[:, :, None] * pv[:, None, :]).reshape(len(w), -1)
    P1 = pairs(Coa, Cvb); P2 = pairs(Cob, Cva)
    P = np.hstack([P1, P2])
    Kxc = P.T @ (w[:, None] * P)        # (ia|f_sf|jb) in both channels
    # A_sf: diag + kernel within channel; B_sf couples channel1 with channel2 (spin-flip RPA)
    # HF exchange part: A1_{ia,jb} -= cx (ij|ab) ; B_{ia,jb'} -= cx (ib|ja)
    eri = mol.intor('int2e')
    def mo4(c1, c2, c3, c4):
        return np.einsum('pqrs,pi,qj,rk,sl->ijkl', eri, c1, c2, c3, c4, optimize=True)
    A = np.zeros((n1 + n2, n1 + n2)); B = np.zeros_like(A)
    A[:n1, :n1] = np.diag(D1) + Kxc[:n1, :n1]
    A[n1:, n1:] = np.diag(D2) + Kxc[n1:, n1:]
    B[:n1, n1:] = Kxc[:n1, n1:]; B[n1:, :n1] = Kxc[n1:, :n1]
    if cx != 0:
        no1, nv1 = Coa.shape[1], Cvb.shape[1]; no2, nv2 = Cob.shape[1], Cva.shape[1]
        A[:n1, :n1] -= cx * mo4(Coa, Coa, Cvb, Cvb).transpose(0, 2, 1, 3).reshape(n1, n1)
        A[n1:, n1:] -= cx * mo4(Cob, Cob, Cva, Cva).transpose(0, 2, 1, 3).reshape(n2, n2)
        Bx = mo4(Coa, Cva, Cob, Cvb)   # (i a'|j b') with i alpha occ, b' beta virt ... (i b|j a) pattern
        B[:n1, n1:] -= cx * Bx.transpose(0, 3, 2, 1).reshape(n1, n2)
        B[n1:, :n1] = B[:n1, n1:].T
    M = A + B
    ev = np.linalg.eigvalsh(M)
    gold = float(np.linalg.norm((A - B) @ j) / np.linalg.norm(j))
    I = 2 * j @ np.linalg.solve(M, j)
    return I, [gold] + ev[:2].tolist()

def run(name, atom_fn, Rs, basis, xc):
    out = []
    for R in Rs:
        mol = gto.M(atom=atom_fn(R), basis=basis, verbose=0)
        mfr = dft.RKS(mol); mfr.xc = xc; mfr.grids.level = 3; mfr.kernel()
        mfu = bs_uks(mol, xc)
        molt = gto.M(atom=atom_fn(R), basis=basis, spin=2, verbose=0)
        mft = dft.UKS(molt); mft.xc = xc; mft.grids.level = 3; mft.kernel()
        hf = scf.RHF(mol).run()
        if mol.nao <= 40 and mol.nelectron <= 6:
            cis = fci.FCI(hf); cis.nroots = 6; ee, cv = cis.kernel()
            ss = [fci.spin_op.spin_square0(c, mol.nao, mol.nelectron)[0] for c in cv]
            eS = min(e for e, s in zip(ee, ss) if s < 0.5); eT = min(e for e, s in zip(ee, ss) if 1.5 < s < 2.5)
        else:
            eS = eT = float('nan')
        sq = s2(mfu)
        rec = {'R': R, 'E_RKS': mfr.e_tot, 'E_BS': mfu.e_tot, 'S2_BS': sq, 'E_T_UKS': mft.e_tot,
               'E_FCI_S': eS, 'E_FCI_T': eT}
        if sq > 1e-3:
            I, ev = tv_inertia(mfu, xc)
            rec.update({'I_TV': I, 'goldstone_resid_then_lowest_A+B': list(ev),
                        'E_S_rotor': mfu.e_tot - sq / (2 * I), 'E_T_rotor': mfu.e_tot + (2 - sq) / (2 * I),
                        'E_S_Yamaguchi': mfu.e_tot + sq * (mfu.e_tot - mft.e_tot) / (2.0 - sq)})
        else:
            rec.update({'E_S_rotor': mfu.e_tot, 'E_S_Yamaguchi': mfu.e_tot})
        out.append(rec); print(name, json.dumps(rec), flush=True)
    return out

if __name__ == '__main__':
    xc = sys.argv[1] if len(sys.argv) > 1 else 'pbe'
    basis = sys.argv[2] if len(sys.argv) > 2 else 'cc-pvdz'
    Rs = [0.74, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 5.0]
    res = {'H2': run('H2', lambda R: f'H 0 0 0; H 0 0 {R}', Rs, basis, xc)}
    json.dump(res, open(f'b_spin_rotor_{xc}_{basis}.json', 'w'), indent=1)
