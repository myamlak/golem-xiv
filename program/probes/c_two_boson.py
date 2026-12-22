"""Probe C (HF limit of the anharmonic collective-mode theory): are doubly excited states captured by a
small space of PRODUCTS of single-excitation modes?
Subspace = {reference} + {K_s singlet CIS modes} + {direct and crossed products of pairs of the K_s singlet modes}
         + {direct and crossed products of pairs of the K_t triplet CIS modes}  (S(x)S and T(x)T -> singlet).
H and metric are evaluated exactly in the CISD space (pyscf RCISD sigma), so the K -> all limit is CISD.
For 2-electron-active problems (H2, Be with frozen 1s) CISD = FCI, so the reference is exact.
Output: excitation energies of the lowest roots and their doubles weight, vs full CISD, as K grows."""
import sys, json, numpy as np
from pyscf import gto, scf, ci, tdscf
from pyscf.ci import cisd

def modes(mf, n, singlet, nfc):
    td = tdscf.TDA(mf); td.singlet = singlet; td.nstates = n; td.conv_tol = 1e-9; td.kernel()
    X = [x[0][nfc:, :] for x in td.xy]
    return [x / np.linalg.norm(x) for x in X], td.e

def build_vectors(Xs, Xt, nocc, nvir, nmo):
    vecs = [cisd.amplitudes_to_cisdvec(1.0, np.zeros((nocc, nvir)), np.zeros((nocc, nocc, nvir, nvir)))]
    for x in Xs:
        vecs.append(cisd.amplitudes_to_cisdvec(0.0, x, np.zeros((nocc, nocc, nvir, nvir))))
    def prods(X):
        out = []
        for m in range(len(X)):
            for n in range(m, len(X)):
                a, b = X[m], X[n]
                direct = np.einsum('ia,jb->ijab', a, b); direct = direct + direct.transpose(1, 0, 3, 2)
                cross = np.einsum('ib,ja->ijab', a, b); cross = cross + cross.transpose(1, 0, 3, 2)
                for c2 in (direct, cross):
                    out.append(cisd.amplitudes_to_cisdvec(0.0, np.zeros((nocc, nvir)), c2))
        return out
    return vecs + prods(Xs) + prods(Xt)

def subspace(myci, eris, vecs, nmo, nocc, nroots):
    V = np.array(vecs)
    HV = np.array([myci.contract(v, eris) for v in V])
    S = np.array([[cisd.dot(a, b, nmo, nocc) for b in V] for a in V])
    H = np.array([[cisd.dot(a, hb, nmo, nocc) for hb in HV] for a in V])
    H = 0.5 * (H + H.T)
    w, U = np.linalg.eigh(S); keep = w > 1e-8 * w.max()
    T = U[:, keep] / np.sqrt(w[keep])
    e, c = np.linalg.eigh(T.T @ H @ T)
    C = T @ c   # coefficients in V
    res = []
    for k in range(min(nroots, len(e))):
        v = C[:, k] @ V
        c0, c1, c2 = cisd.cisdvec_to_amplitudes(v, nmo, nocc)
        nrm = cisd.dot(v, v, nmo, nocc)
        v1 = cisd.amplitudes_to_cisdvec(0.0, c1, 0 * c2); v2 = cisd.amplitudes_to_cisdvec(0.0, 0 * c1, c2)
        res.append((e[k], cisd.dot(v2, v2, nmo, nocc) / nrm, c0**2 / nrm))
    return res, int(keep.sum())

def full_cisd(myci, eris, nroots):
    myci.nroots = nroots; e, cv = myci.kernel(eris=eris)
    out = []
    for k, v in enumerate(cv):
        c0, c1, c2 = myci.cisdvec_to_amplitudes(v)
        nmo, nocc = myci.nmo, myci.nocc
        v2 = cisd.amplitudes_to_cisdvec(0.0, 0 * c1, c2); nrm = cisd.dot(v, v, nmo, nocc)
        out.append((e[k], cisd.dot(v2, v2, nmo, nocc) / nrm, c0**2 / nrm))
    return out

def study(name, atom, basis, nfc, Ks, nroots=8, sym=False):
    mol = gto.M(atom=atom, basis=basis, verbose=0, symmetry=sym)
    mf = scf.RHF(mol).run(conv_tol=1e-11)
    myci = ci.CISD(mf); myci.frozen = nfc; myci.conv_tol = 1e-9; myci.max_space = 30
    eris = myci.ao2mo(); nmo, nocc = myci.nmo, myci.nocc; nvir = nmo - nocc
    full = full_cisd(myci, eris, nroots)
    e0 = full[0][0]
    rec = {'system': name, 'basis': basis, 'nocc_act': nocc, 'nvir': nvir,
           'dim_doubles_spatial': nocc * nocc * nvir * nvir,
           'full': [((e - e0) * 27.2114, wd) for e, wd, _ in full]}
    Kmax = max(Ks)
    Xs, _ = modes(mf, Kmax, True, nfc); Xt, _ = modes(mf, Kmax, False, nfc)
    rec['K'] = {}
    for K in Ks:
        vecs = build_vectors(Xs[:K], Xt[:K], nocc, nvir, nmo)
        r, rank = subspace(myci, eris, vecs, nmo, nocc, nroots)
        rec['K'][int(K)] = {'rank': rank, 'roots': [((e - r[0][0]) * 27.2114, wd) for e, wd, _ in r]}
        print(name, K, rank, ['%.3f(%.2f)' % ((e - r[0][0]) * 27.2114, wd) for e, wd, _ in r], flush=True)
    print(name, 'full', ['%.3f(%.2f)' % x for x in rec['full']], flush=True)
    return rec

if __name__ == '__main__':
    out = []
    out.append(study('Be', 'Be 0 0 0', 'aug-cc-pvdz', 1, [2, 4, 8, 12, 16], nroots=10))
    out.append(study('H2_R2.5', 'H 0 0 0; H 0 0 2.5', 'cc-pvdz', 0, [2, 4, 8], nroots=6))
    if len(sys.argv) > 1:
        bd = ('C 0.0000 0.6110 1.8550; C 0.0000 -0.0910 0.7060; C 0.0000 0.0910 -0.7060; C 0.0000 -0.6110 -1.8550;'
              'H 0.0000 1.7000 1.8270; H 0.0000 -0.1060 2.6960; H 0.0000 -1.1800 0.7300; H 0.0000 1.1800 -0.7300;'
              'H 0.0000 0.1060 -2.6960; H 0.0000 -1.7000 -1.8270')
        out.append(study('butadiene', bd, '6-31g', 4, [2, 4, 6, 8], nroots=6))
    json.dump(out, open('c_two_boson.json', 'w'), indent=1, default=float)
