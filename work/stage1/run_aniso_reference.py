#!/usr/bin/env python3
"""Independent 2D m=0 reference for anisotropic two-electron wells.

Runs:
  * q=1 isotropic control against the existing exact pair solver;
  * q=0.2 lmax and radial-grid convergence of the relative-coordinate PDE;
  * independent RHF reference convergence for q=0.2 and comparison with the
    Gaussian-series HF energies and correlation extrapolation.
"""
import json, math, time
import numpy as np

import aniso_pde as ap
import pair_lib


def _reduced_basis(wp, wz, L):
    """Reduced even-tempered Gaussian shells trimmed to counts 7,6,5,4,3."""
    shells = [(-2, 6), (-2, 5), (-2, 4), (-1, 4), (-1, 3)]
    lo, hi = min(wp, wz) / 2.0, max(wp, wz) / 2.0
    extra = int(math.ceil(math.log(hi / lo) / math.log(1.9))) if hi > lo else 0
    trim = extra + 1
    nl = trim // 2
    nh = trim - nl
    bas = []
    for l, (a, b) in enumerate(shells[:L + 1]):
        ks = list(range(a, b + extra))
        ks = ks[nl:len(ks) - nh] if nh else ks[nl:]
        bas += [[l, [lo * 1.9 ** k, 1.0]] for k in ks]
    return bas


def main():
    out = {}
    # ---------------- isotropic q=1 control
    ref_iso = pair_lib.exact_pair(1.0)
    q1rows = []
    for N in (2000, 4000, 6000):
        Erel, _ = ap.relative_energy(1.0, 1.0, lmax=2, N=N, fac=1.4, tol=1e-10)
        Eiso = Erel + ap.cm_energy(1.0, 1.0)
        q1rows.append(dict(N=N, E_rel=Erel, E_total=Eiso,
                           pair_lib_exact=ref_iso, difference=Eiso - ref_iso))
        print(f"q=1 N={N:4d} PDE total {Eiso:.10f}, pair_lib {ref_iso:.10f}, "
              f"diff {Eiso-ref_iso:+.3e}", flush=True)
    out['q1_N'] = q1rows
    q1_4000 = [r for r in q1rows if r['N'] == 4000][0]
    q1_6000 = [r for r in q1rows if r['N'] == 6000][0]
    q1_extrap = (9.0 * q1_6000['E_total'] - 4.0 * q1_4000['E_total']) / 5.0
    out['q1'] = dict(E_rel=q1_4000['E_rel'], E_CM=ap.cm_energy(1.0, 1.0),
                     E_total=q1_4000['E_total'], pair_lib_exact=ref_iso,
                     difference=q1_4000['E_total'] - ref_iso)
    out['q1_extrap'] = dict(E_total=q1_extrap, pair_lib_exact=ref_iso,
                            difference=q1_extrap - ref_iso)
    print(f"q=1 Richardson extrap {q1_extrap:.10f}, diff {q1_extrap-ref_iso:+.3e}",
          flush=True)

    # ---------------- q=0.2 exact relative: angular convergence at N=2000
    lrows = []
    for lmax in (12, 16, 20, 28, 36):
        t = time.time()
        e, _ = ap.relative_energy(1.0, 0.2, lmax=lmax, N=2000, fac=1.4, tol=1e-10)
        lrows.append(dict(lmax=lmax, E_rel=e, seconds=round(time.time() - t, 2)))
        print(f"q=.2 lmax={lmax:2d} E_rel={e:.10f}", flush=True)
    out['q02_lmax'] = lrows
    # radial convergence at lmax=36
    nrows = []
    for N in (2000, 4000, 6000):
        t = time.time()
        e, _ = ap.relative_energy(1.0, 0.2, lmax=36, N=N, fac=1.4, tol=1e-10)
        nrows.append(dict(N=N, h=9.0 / math.sqrt(0.2) * 1.4 / (N + 1), E_rel=e,
                          seconds=round(time.time() - t, 2)))
        print(f"q=.2 N={N:5d} E_rel={e:.10f}", flush=True)
    out['q02_N'] = nrows
    e4000 = [r['E_rel'] for r in nrows if r['N'] == 4000][0]
    e6000 = [r['E_rel'] for r in nrows if r['N'] == 6000][0]
    # h^2 Richardson using N=4000 and N=6000 (N ratio 1.5)
    Erel_inf = (9.0 * e6000 - 4.0 * e4000) / 5.0
    out['q02_exact'] = dict(E_rel_extrap=Erel_inf, E_CM=ap.cm_energy(1.0, 0.2),
                            E_total=Erel_inf + ap.cm_energy(1.0, 0.2))
    print(f"q=.2 exact E_rel extrap {Erel_inf:.10f}, E_total {Erel_inf+1.1:.10f}", flush=True)

    # ---------------- q=0.2 RHF convergence at lmax=20 and angular check
    hfrows = []
    for N in (1200, 2400, 4800):
        t = time.time()
        hf = ap.hf_energy(1.0, 0.2, lmax=20, N=N, fac=1.4, maxiter=60)
        row = dict(lmax=20, N=N, E_HF=hf['E_HF'], h1=hf['h1'], J=hf['J'],
                   iterations=hf['iterations'], diff=hf['diff'],
                   seconds=round(time.time() - t, 2))
        hfrows.append(row)
        print(f"q=.2 HF lmax=20 N={N:4d} E_HF={hf['E_HF']:.10f} it={hf['iterations']}",
              flush=True)
    out['q02_HF_N'] = hfrows
    hf1200row, hf2400row, hf4800row = hfrows
    hf1200, hf2400, hf4800 = hf1200row['E_HF'], hf2400row['E_HF'], hf4800row['E_HF']
    Ehf_12 = (4.0 * hf2400 - hf1200) / 3.0
    Ehf_24 = (4.0 * hf4800 - hf2400) / 3.0
    out['q02_HF_extrap'] = dict(E_HF=Ehf_24, E_HF_12=Ehf_12, E_HF_24=Ehf_24,
                                spread_mHa=1e3 * abs(Ehf_24 - Ehf_12),
                                E_HF_1200=hf1200, E_HF_2400=hf2400,
                                E_HF_4800=hf4800)
    t = time.time()
    hf28 = ap.hf_energy(1.0, 0.2, lmax=28, N=1200, fac=1.4, maxiter=60)
    hf28row = dict(lmax=28, N=1200, E_HF=hf28['E_HF'], h1=hf28['h1'], J=hf28['J'],
                   iterations=hf28['iterations'], diff=hf28['diff'],
                   seconds=round(time.time() - t, 2))
    out['q02_HF_lmax'] = [dict(lmax=20, N=1200, E_HF=hf1200row['E_HF'],
                               h1=hf1200row['h1'], J=hf1200row['J'],
                               iterations=hf1200row['iterations'],
                               diff=hf1200row['diff'], seconds=hf1200row['seconds']),
                          hf28row]
    print(f"q=.2 HF lmax=28 N=1200 E_HF={hf28['E_HF']:.10f} it={hf28['iterations']}",
          flush=True)
    exact_total = out['q02_exact']['E_total']
    Ec = 1e3 * (Ehf_24 - exact_total)
    Ec12 = 1e3 * (Ehf_12 - exact_total)
    out['q02_correlation'] = dict(E_exact=exact_total, E_HF=Ehf_24,
                                  E_c_mHa=Ec, E_c_mHa_12=Ec12,
                                  spread_mHa=abs(Ec - Ec12))
    print(f"q=.2 E_HF extrap {Ehf_24:.10f} (12 pair {Ehf_12:.10f}, "
          f"spread {1e3*abs(Ehf_24-Ehf_12):.4f} mHa); correlation {Ec:.4f} mHa "
          f"(12 pair {Ec12:.4f})", flush=True)

    # scalar pair-gas baseline at the independent HF J_self
    from pairgas import PairTableJ
    PT = PairTableJ()
    J1200 = hf1200row['J']; J2400 = hf2400row['J']
    ep0 = -1e3 * float(PT(0.0, J1200))
    ep04 = -1e3 * float(PT(0.4, J1200))
    ep0_2400 = -1e3 * float(PT(0.0, J2400))
    out['q02_scalar_baseline'] = dict(
        J_self=J1200, J_self_N2400=J2400,
        e_pair_mu0_mHa=ep0, e_pair_mu04_mHa=ep04,
        e_pair_mu0_N2400_mHa=ep0_2400,
        fraction_of_exact_mu0=ep0 / Ec,
        deficit_mHa=Ec - ep0,
        deficit_fraction=(Ec - ep0) / Ec)
    print(f"q=.2 scalar baseline J_self={J1200:.8f}: mu0 {ep0:.4f} mHa, "
          f"mu0.4 {ep04:.4f} mHa; {100*ep0/Ec:.1f}% of exact, deficit "
          f"{Ec-ep0:.4f} mHa ({100*(Ec-ep0)/Ec:.1f}%)", flush=True)

    # ---------------- Gaussian-series HF check for the discrepancy note
    from pyscf import gto, scf
    import well_gaussian as wg
    grows = []
    for L in (2, 3, 4):
        mol, h = wg.build_mol(2, 1.0, 0.2, L)
        mf = scf.RHF(mol); mf.get_hcore = lambda *a, h=h: h
        mf.energy_nuc = lambda *a: 0.0; mf.conv_tol = 1e-11; mf.init_guess = '1e'
        mf.kernel()
        grows.append(dict(L=L, nao=int(mol.nao), E_HF=float(mf.e_tot)))
        print(f"Gaussian full L={L} nao={mol.nao} E_HF={mf.e_tot:.10f}", flush=True)
    out['gaussian_HF'] = grows
    rrows = []
    for L in (3, 4):
        mol = gto.M(atom='ghost-He 0 0 0', basis={'ghost-He': _reduced_basis(1.0, 0.2, L)},
                    verbose=0)
        mol.nelectron = 2
        R = mol.intor('int1e_rr').reshape(3, 3, mol.nao, mol.nao)
        h = mol.intor('int1e_kin') + 0.5 * (R[0, 0] + R[1, 1] + 0.04 * R[2, 2])
        mf = scf.RHF(mol); mf.get_hcore = lambda *a, h=h: h
        mf.energy_nuc = lambda *a: 0.0; mf.conv_tol = 1e-11; mf.init_guess = '1e'
        mf.kernel()
        rrows.append(dict(L=L, nao=int(mol.nao), E_HF=float(mf.e_tot)))
        print(f"Gaussian reduced L={L} nao={mol.nao} E_HF={mf.e_tot:.10f}", flush=True)
    out['gaussian_HF_reduced'] = rrows

    json.dump(out, open('aniso_reference_results.json', 'w'), indent=1, default=float)
    lines = []
    lines.append(f"q=1 PDE total {q1_4000['E_total']:.10f} vs pair_lib {ref_iso:.10f} diff {q1_4000['difference']:+.3e}")
    lines.append(f"q=1 Richardson extrap {q1_extrap:.10f} vs pair_lib {ref_iso:.10f} diff {q1_extrap-ref_iso:+.3e}")
    lines.append(f"q=.2 exact E_total {exact_total:.10f} (E_rel extrap {Erel_inf:.10f})")
    lines.append(f"q=.2 E_HF extrap {Ehf_24:.10f} (1200 {hf1200:.10f}, 2400 {hf2400:.10f}, 4800 {hf4800:.10f}; 12-pair {Ehf_12:.10f}; spread {1e3*abs(Ehf_24-Ehf_12):.4f} mHa)")
    lines.append(f"q=.2 correlation {Ec:.4f} mHa (12-pair {Ec12:.4f}); independent PDE supersedes empirical reduced-basis L3/L4 extrapolation 72.958 mHa")
    lines.append(f"q=.2 scalar baseline J_self={J1200:.8f}: mu0 {ep0:.4f} mHa, mu0.4 {ep04:.4f} mHa; {100*ep0/Ec:.1f}% of exact; deficit {Ec-ep0:.4f} mHa ({100*(Ec-ep0)/Ec:.1f}%)")
    for g in grows:
        lines.append(f"Gaussian full L={g['L']} nao={g['nao']} E_HF={g['E_HF']:.10f}")
    for g in rrows:
        lines.append(f"Gaussian reduced L={g['L']} nao={g['nao']} E_HF={g['E_HF']:.10f}")
    open('aniso_reference_results.log', 'w').write('\n'.join(lines) + '\n')
    print('written aniso_reference_results.json/.log', flush=True)


if __name__ == '__main__':
    main()
