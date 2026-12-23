"""Long-range (erf(mu r)/r) second-order correlation energy at mu = 0.4.

Same definition as program/probes/r3_budget.py: RHF orbitals, def2-TZVP,
def2-universal-jkfit auxiliary basis, frozen core (0 for Z<3, 1 for Z<11,
5 otherwise), returns (os, ss) in kcal/mol for atomisation (positive numbers).
"""
import numpy as np
from pyscf import gto, scf, df

MU = 0.4


def aux_l3(mol, mu=MU):
    aux = df.make_auxmol(mol, 'def2-universal-jkfit')
    with mol.with_range_coulomb(mu), aux.with_range_coulomb(mu):
        I = df.incore.aux_e2(mol, aux, 'int3c2e', aosym='s1')
        M2 = aux.intor('int2c2e')
    x, U = np.linalg.eigh(M2)
    q = x > 1e-8 * x[-1]
    I = (I.reshape(-1, len(x)) @ (U[:, q] / np.sqrt(x[q]))).reshape(mol.nao, mol.nao, -1)
    return I


def nc(z):
    return 0 if z < 3 else 1 if z < 11 else 5


def mp2(mol, mf, I, spin=False):
    C = mf.mo_coeff if spin else np.array([mf.mo_coeff] * 2)
    e = mf.mo_energy if spin else np.array([mf.mo_energy] * 2)
    n = mol.nelec
    k = sum(nc(z) for z in mol.atom_charges())
    B = []
    D = []
    for s in (0, 1):
        O = C[s][:, k:n[s]]
        V = C[s][:, n[s]:]
        B.append(np.einsum('mnP,mi,na->iaP', I, O, V, optimize=True))
        D.append(e[s][n[s]:][None] - e[s][k:n[s]][:, None])
    os_ = 0.0
    ss = 0.0
    for s, t in ((0, 1), (0, 0), (1, 1)):
        if s == 1 and not spin:
            break
        for i in range(B[s].shape[0]):
            if 0 in B[s].shape or 0 in B[t].shape:
                continue
            g = np.einsum('aP,jbP->ajb', B[s][i], B[t], optimize=True)
            d = D[s][i][:, None, None] + D[t][None]
            if s != t:
                os_ -= (g * g / d).sum()
            else:
                x = np.einsum('aP,jbP->ajb', B[s][i], B[t], optimize=True).transpose(2, 1, 0)
                ss -= 0.5 * (g * (g - x) / d).sum()
    return float(os_), float(ss if spin else 2 * ss)


def molecule_lr_mp2(atom, basis='def2-tzvp', mu=MU):
    mol = gto.M(atom=atom, basis=basis, verbose=0)
    mf = scf.RHF(mol).density_fit(); mf.kernel()
    if not mf.converged:
        mf = mf.newton(); mf.kernel()
    I = aux_l3(mol, mu)
    os_, ss = mp2(mol, mf, I, spin=False)
    K = 627.5095
    return dict(os=-os_ * K, ss=-ss * K, raw_os=os_, raw_ss=ss, E_HF=float(mf.e_tot))
