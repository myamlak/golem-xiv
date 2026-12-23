"""Harmonic-well RHF and CCSD(T) in the real spherical oscillator basis."""
import math, types, time
import numpy as np
from pyscf import ao2mo, cc
from ho_general import HOBasisGen, real_harmonics
from wells_aniso import grid3d, rhf_general


def moments_real_gen(b):
    R, CT, PH, W = grid3d()
    Y = real_harmonics(b.lmax, CT, PH)
    phi = np.empty((len(R), b.norb))
    cache = {}
    for p, (n, l, m) in enumerate(b.states):
        if (n, l) not in cache:
            cache[(n, l)] = b.radial(R, n, l)
        phi[:, p] = cache[(n, l)] * Y[(l, m)]
    R2 = (phi * (W * R * R)[:, None]).T @ phi
    Z2 = (phi * (W * R * R * CT * CT)[:, None]).T @ phi
    return R2, Z2


def make_eri(Nmax, lmax, **kw):
    b = HOBasisGen(Nmax, lmax)
    return b, b.eri(**kw)


def one_body(b, R2, Z2, wp, wz, w0):
    E = np.diag(b.E1 * w0)
    cR = 0.5 * (wp ** 2 / w0 - w0)
    cZ = 0.5 * (wz ** 2 - wp ** 2) / w0
    return E + cR * R2 + cZ * Z2


def run_osc_well(ne, wp, wz, Nmax=5, lmax=4, eri=None, basis=None, w0=None,
                 nstarts=3, conv_tol=1e-11, ccsd=True):
    t0 = time.time()
    if w0 is None:
        w0 = (wp * wp * wz) ** (1.0 / 3.0)
    if basis is None:
        basis = HOBasisGen(Nmax, lmax)
    b = basis
    if eri is None:
        eri = b.eri()
    eri_w = eri * np.sqrt(w0)
    R2, Z2 = moments_real_gen(b)
    h1 = one_body(b, R2, Z2, wp, wz, w0)
    nocc = ne // 2
    from rhf_fast import rhf_fast
    r = rhf_fast(h1, eri_w, nocc=nocc, nstarts=1, seed=1, tol=conv_tol)
    C = r['C']; P = r['P']
    # Fock matrix for diagnostics / mo energies
    J = np.einsum('pqrs,rs->pq', eri_w, P, optimize=True)
    K = np.einsum('prqs,rs->pq', eri_w, P, optimize=True)
    F = h1 + J - 0.5 * K
    eps, Cfull = np.linalg.eigh(0.5 * (F + F.T))
    res = dict(ne=ne, wp=wp, wz=wz, Nmax=Nmax, lmax=lmax, w0=w0,
               nao=b.norb, E_HF=r['E'], C=C, Cfull=Cfull, h1=h1, eri=eri_w,
               mo_energy=eps, t_hf=time.time() - t0)
    if not ccsd:
        return res
    t1 = time.time()
    eri_mo = ao2mo.full(eri_w, Cfull)
    Fmo = np.diag(eps)
    mo_coeff = np.eye(b.norb)
    mo_occ = np.zeros(b.norb); mo_occ[:nocc] = 2.0
    mol = types.SimpleNamespace(verbose=0, stdout=None, incore_anyway=True,
                                nelectron=ne, max_memory=2000, symmetry=False,
                                groupname='C1', nao=b.norb)
    class FakeMF:
        pass
    mf = FakeMF()
    mf.mol = mol; mf.mo_coeff = mo_coeff; mf.mo_occ = mo_occ
    mf.max_memory = 2000; mf.chkfile = None; mf.converged = True
    mf.e_tot = r['E']; mf._eri = eri_mo
    mf.istype = lambda *a: False
    mf.remove_soscf = lambda: mf
    mf.to_rhf = lambda: mf
    mf.stdout = None; mf.verbose = 0
    mf.make_rdm1 = lambda mo_coeff=None, mo_occ=None: np.diag(mo_occ)
    mf.get_veff = lambda mol=None, dm=None: np.zeros_like(Fmo)
    mf.get_fock = lambda vhf=None, dm=None: Fmo
    mycc = cc.CCSD(mf)
    eris = mycc.ao2mo(mo_coeff)
    e_corr, t1amp, t2amp = mycc.ccsd(eris=eris)
    et = mycc.ccsd_t(eris=eris) if ne > 2 else 0.0
    res.update(e_ccsd=float(e_corr), e_t=float(et),
               e_corr_total=float(e_corr + et), t_cc=time.time() - t1,
               t_total=time.time() - t0)
    return res
