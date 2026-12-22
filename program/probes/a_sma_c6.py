"""Probe A: virtual-free operator-space (Feynman single-mode / Galerkin) KS response.
Compares, for one KS (PBE) calculation, the exact uncoupled KS dynamic polarizability alpha(iu)
with Galerkin projections onto operator spaces:
  L0u : Unsold, operator space = {x,y,z} only (exact S(0), S(-1) sum rules)
  L0  : all local multiplicative operators f(r) expanded in an auxiliary basis (shared f for all orbitals)
  L1  : L0 + 'backflow' first-order differential operators f(r) d/dx_j
The ov-space trial vectors are matrix elements (f)_ia; S = G^T G and Dw = G^T D G are the operator-space
metric and double commutator (both computable without virtual orbitals: S = <f Q f'>, Dw = 1/2<[f,[H,f']]>).
alpha_W(iu) = 4 d^T G S^-1/2 L (L^2+u^2)^-1 S^-1/2 G^T d, L = S^-1/2 Dw S^-1/2.
C6 by Casimir-Polder with Gauss-Legendre on u = w0 (1+t)/(1-t).
"""
import sys, json, numpy as np
from pyscf import gto, dft, df
from pyscf.gto import mole

def run(atom, basis, auxbasis, spin=0, xc='pbe'):
    mol = gto.M(atom=atom, basis=basis, spin=spin, verbose=0)
    mf = dft.RKS(mol); mf.xc = xc; mf.grids.level = 4; mf.conv_tol = 1e-10; mf.kernel()
    mo, e, occ = mf.mo_coeff, mf.mo_energy, mf.mo_occ
    o = occ > 0; v = ~o
    Co, Cv = mo[:, o], mo[:, v]
    D = (e[v][None, :] - e[o][:, None]).ravel()          # (nocc*nvir)
    dip = mol.intor('int1e_r')                            # (3,nao,nao)
    d = np.array([(Co.T @ dip[k] @ Cv).ravel() for k in range(3)]).T  # (ov,3)
    # auxiliary functions f_P(r): three-centre overlap (mu nu | P)
    auxmol = df.addons.make_auxmol(mol, auxbasis)
    int3 = df.incore.aux_e2(mol, auxmol, 'int3c1e')       # (nao,nao,naux) overlap-type
    naux = int3.shape[2]
    G0 = np.einsum('mi,mnP,na->iaP', Co, int3, Cv, optimize=True).reshape(-1, naux)
    # backflow: f_P(r) d/dx_j ; <mu| f_P d_j |nu> = -<d_j mu| f_P |nu> - <mu|(d_j f_P)|nu>; use antisymmetrised
    # first-order operator A = 1/2 (f d_j - d_j^dagger f) = f d_j + 1/2 (d_j f); matrix el. via ip1 integrals
    ip = df.incore.aux_e2(mol, auxmol, 'int3c1e_ip1')     # (3,nao,nao,naux): <d mu | P | nu>
    # <mu| f d_j |nu> = <d_j nu| f |mu>^T  -> ip[j].transpose(1,0,2)
    G1 = [np.einsum('mi,mnP,na->iaP', Co, ip[j].transpose(1, 0, 2), Cv, optimize=True).reshape(-1, naux) for j in range(3)]
    return mol, mf, D, d, G0, np.hstack(G1)

def alpha_exact(D, d, u):
    return 4 * np.einsum('pk,p,pk->', d, D / (D**2 + u**2), d) / 3.0

def galerkin(G, D, d, us, thresh=1e-9):
    S = G.T @ G
    w, U = np.linalg.eigh(S)
    keep = w > thresh * w.max()
    X = U[:, keep] / np.sqrt(w[keep])     # S^-1/2 on retained space
    B = G @ X                              # orthonormal trial vectors in ov space
    L = B.T @ (D[:, None] * B)
    lw, lU = np.linalg.eigh(L)
    beta = lU.T @ (B.T @ d)                # (nmodes,3)
    out = []
    for u in us:
        out.append(4 * np.sum(beta**2 * (lw / (lw**2 + u**2))[:, None]) / 3.0)
    return np.array(out), int(keep.sum())

def c6(a1, a2, us, ws):
    return 3 / np.pi * np.sum(ws * a1 * a2)

def quad(n=24, w0=0.5):
    t, wt = np.polynomial.legendre.leggauss(n)
    u = w0 * (1 + t) / (1 - t); w = wt * 2 * w0 / (1 - t)**2
    return u, w

if __name__ == '__main__':
    systems = {
        'He': ('He 0 0 0', 0), 'Ne': ('Ne 0 0 0', 0), 'Ar': ('Ar 0 0 0', 0),
        'H2': ('H 0 0 0; H 0 0 0.7414', 0), 'N2': ('N 0 0 0; N 0 0 1.0977', 0),
        'H2O': ('O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692', 0),
        'CH4': ('C 0 0 0; H 0.6276 0.6276 0.6276; H -0.6276 -0.6276 0.6276; H -0.6276 0.6276 -0.6276; H 0.6276 -0.6276 -0.6276', 0),
        'C2H4': ('C 0 0 0.6695; C 0 0 -0.6695; H 0 0.9289 1.2321; H 0 -0.9289 1.2321; H 0 0.9289 -1.2321; H 0 -0.9289 -1.2321', 0),
    }
    basis = sys.argv[1] if len(sys.argv) > 1 else 'aug-cc-pvtz'
    aux = sys.argv[2] if len(sys.argv) > 2 else 'aug-cc-pvtz-ri'
    us, ws = quad()
    res = {}
    only = sys.argv[3].split(',') if len(sys.argv) > 3 else list(systems)
    for name, (geom, spin) in systems.items():
        if name not in only: continue
        mol, mf, D, d, G0, G1 = run(geom, basis, aux, spin)
        ex = np.array([alpha_exact(D, d, u) for u in us])
        un, _ = galerkin(d, D, d, us)
        l0, n0 = galerkin(G0, D, d, us)
        l1, n1 = galerkin(np.hstack([G0, G1]), D, d, us)
        r = {'nocc': int((mf.mo_occ > 0).sum()), 'ov': len(D),
             'alpha0': {'exact': alpha_exact(D, d, 0.0), 'unsold': galerkin(d, D, d, [0.0])[0][0],
                        'L0': galerkin(G0, D, d, [0.0])[0][0], 'L1': galerkin(np.hstack([G0, G1]), D, d, [0.0])[0][0]},
             'C6': {k: c6(a, a, us, ws) for k, a in [('exact', ex), ('unsold', un), ('L0', l0), ('L1', l1)]},
             'rank': {'L0': n0, 'L1': n1}}
        res[name] = r
        print(name, json.dumps(r), flush=True)
    json.dump(res, open(f'a_sma_c6_{basis}.json', 'w'), indent=1)
