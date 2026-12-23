"""CCSD(T) and selected-CI FCI for a four-electron cigar in the oscillator basis."""
import sys, time, json
import numpy as np
from pyscf import ao2mo, fci
from osc_well import make_eri, moments_real_gen, one_body
from rhf_fast import rhf_fast


def run(wp, wz, Nmax=5, lmax=4, cutoffs=(1e-3, 1e-4), eri=None, basis=None,
        nr=120, mq=50, nt=28, nphi=48):
    t0 = time.time()
    w0 = (wp * wp * wz) ** (1.0 / 3.0)
    if basis is None:
        basis = make_eri(Nmax, lmax, nr=nr, mq=mq, nt=nt, nphi=nphi)[0] if eri is None else None
    if eri is None:
        eri = basis.eri(nr=nr, mq=mq, nt=nt, nphi=nphi)
    eri_w = eri * np.sqrt(w0)
    R2, Z2 = moments_real_gen(basis)
    h1 = one_body(basis, R2, Z2, wp, wz, w0)
    r = rhf_fast(h1, eri_w, nocc=2, nstarts=1, tol=1e-11)
    Cocc = r['C']
    P = r['P']
    J = np.einsum('pqrs,rs->pq', eri_w, P, optimize=True)
    K = np.einsum('prqs,rs->pq', eri_w, P, optimize=True)
    F = h1 + J - 0.5 * K
    eps, Cfull = np.linalg.eigh(0.5 * (F + F.T))
    h1_mo = Cfull.T @ h1 @ Cfull
    eri_mo = ao2mo.full(eri_w, Cfull)
    # make sure eri_mo is in the layout selected_ci expects (packed pair matrix)
    import pyscf.ao2mo as a2
    # CCSD(T)
    from osc_well import run_osc_well
    # use direct CCSD via fake mf on already transformed integrals
    import types
    from pyscf import cc
    mol = types.SimpleNamespace(verbose=0, stdout=None, incore_anyway=True,
                                nelectron=4, max_memory=2000, symmetry=False,
                                groupname='C1', nao=basis.norb)
    class FakeMF: pass
    mf = FakeMF(); mf.mol = mol; mf.mo_coeff = np.eye(basis.norb)
    mf.mo_occ = np.zeros(basis.norb); mf.mo_occ[:2] = 2.0
    mf.max_memory = 2000; mf.chkfile = None; mf.converged = True
    mf.e_tot = r['E']; mf._eri = eri_mo
    mf.istype = lambda *a: False
    mf.remove_soscf = lambda: mf; mf.to_rhf = lambda: mf
    mf.stdout = None; mf.verbose = 0
    mf.make_rdm1 = lambda mo_coeff=None, mo_occ=None: np.diag(mo_occ)
    mf.get_veff = lambda mol=None, dm=None: np.zeros((basis.norb, basis.norb))
    mf.get_fock = lambda vhf=None, dm=None: np.diag(eps)
    mycc = cc.CCSD(mf)
    eris = mycc.ao2mo(np.eye(basis.norb))
    e_cc, _, _ = mycc.ccsd(eris=eris)
    e_t = mycc.ccsd_t(eris=eris)
    res = dict(wp=wp, wz=wz, Nmax=Nmax, lmax=lmax, nao=basis.norb,
               E_HF=float(r['E']), Ec_CCSD_mHa=float(-1e3 * e_cc),
               Ec_T_mHa=float(-1e3 * e_t),
               Ec_CCSDT_mHa=float(-1e3 * (e_cc + e_t)),
               t_hf_cc=time.time() - t0)
    print('CCSD(T)', res, flush=True)
    out = []
    for cut in cutoffs:
        t1 = time.time()
        e, ci = fci.selected_ci.kernel(h1_mo, eri_mo, basis.norb, (2, 2),
                                       verbose=0, conv_tol=1e-8,
                                       select_cutoff=cut, ci_coeff_cutoff=cut)
        ec = -1e3 * (e - r['E'])
        out.append(dict(cut=cut, Ec_mHa=float(ec), t=time.time() - t1))
        print('SCI', cut, 'Ec mHa', ec, 't', time.time() - t1, flush=True)
    res['sci'] = out
    res['t_total'] = time.time() - t0
    return res


if __name__ == '__main__':
    wp = float(sys.argv[1]); wz = float(sys.argv[2])
    Nmax = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    lmax = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    out = sys.argv[5] if len(sys.argv) > 5 else 'osc_fci_cigar.json'
    res = run(wp, wz, Nmax=Nmax, lmax=lmax)
    try:
        old = json.load(open(out))
    except Exception:
        old = {}
    old[f'{wp}_{wz}_N{Nmax}_l{lmax}'] = res
    json.dump(old, open(out, 'w'), indent=1)
