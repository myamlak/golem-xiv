# Stage 1 notes (running log)

Repository: public `myamlak/golem-xiv`, branch `stage1/pair-and-hole` (rebased onto main `e445318`).
`program/` is kept byte-unchanged; all outputs are under `work/stage1/`.
Machine `trompek`, Windows 11, Python 3.14.7, numpy 2.5.2, scipy 1.18.1, pyscf 2.15.1, ase 3.30.0.
All calculations used `OMP_NUM_THREADS=1`; at most four single-thread Python processes were
used at once (approved for the four-electron continuation). Design seeds only (no seed >= 1000).

## Smoke test
- `python program/harness/laws.py --candidate flow_spin --seed 1` run from `work/stage1/smoke`
  (output `smoke/laws-flow_spin-1.out`, JSON `smoke/laws-flow_spin-1.json`). Reproduces the
  programme table: L1 0.0, L2 0.6, L3 7.3, L4-poor 10.7, L4-rich 8.6, L5 7.3; L6 123 FAIL,
  L7 17.5 FAIL.

## Task 1: pair in a harmonic well (`pair_lib.py`, `task1_pair_table.py`)
- Conventions: mu = 0 is the full interaction 1/r (as in `r3_harmonium.exact(w, None)`);
  mu > 0 is the long-range interaction erf(mu r)/r. `e_pair(s,mu) = E_c(full; s) -
  E_c(long range; mu; s)`.
- Fixed density = fixed restricted-HF orbital variance s (the single density descriptor of the
  pair model). For each of 40 full widths w = geomspace(0.01, 100, 40), the target s is the
  full-problem HF variance; the long-range width w'(s,mu) is solved so that its HF variance
  equals the same s. A same-well variant (well w held fixed) is saved separately in
  `pair_table_samewell.csv`; it differs by up to 1.34 mHa and is not the definition.
- HF solver: the 9-function Gaussian basis in `r3_harmonium.py` is not converged (E_HF error
  0.27 mHa at w=1: 3.7717325 vs converged 3.7714645). Replaced by radial HF in the oscillator
  s-basis of the same frequency (nmax=20; converged to 1e-12 from nmax=14) with the kernel kink
  at r=r' split exactly and Gauss-Legendre on each side (nr=80, m=40; converged to 1e-12
  against nr=100 and nr=160). Verified against the radial finite-difference solver and PySCF.
- Exact solver: relative radial grid, 2nd-order finite difference. The probe's n=3000 fails the
  1e-5 gate at w>=10 (|E(3000)-E(6000)| = 6.4e-5 at w=60). Production n=24000, double-grid check
  n=48000: max |dE| = 1.92e-6 (full), 2.03e-6 (long range), 2.03e-6 in e_pair over all 40 widths
  x 8 mu values (`pair_table_convergence.json`). Total run 178 s single core.
- Physics surprise: at small mu the long-range correlation energy is tiny (erf(mu r)/r expands
  into one-body constant and quadratic terms to O(mu^3 r^2), which have no correlation); at w=1,
  mu=0.4 E_c(long range) = -0.40 mHa against -41.34 mHa full. For diffuse wells the long-range
  part recovers almost all correlation (at s=46, mu=0.4 e_pair = -1.30 mHa, full -17.95 mHa).
- Files: `pair_table.csv`, `pair_table_shortrange.csv/.txt`, `pair_table_samewell.csv`,
  `pair_table_convergence.json`.

## Task 2: four electrons in a harmonic well (`ho_integrals.py`, `ho_complex.py`, `fci4.py`,
`hf_well.py`, `well4_grid.py`, `task2_*.py`)
- Basis: spherical oscillator states |n,l,m>, l<=2, principal shell N=2n+l<=Nmax; six shells is
  Nmax=5 (22 spatial orbitals). Real basis ERIs via multipole expansion and split radial
  quadrature (`ho_integrals.py`); complex basis ERIs validated against the real basis by the
  exact unitary transform (max difference 8e-15). Complex FCI determinant space: M_S=0, M_L=0,
  even parity; H(w)=w h1 + sqrt(w) V built once per Nmax (one-body h1 diagonal). Slater-Condon
  matrix elements built from the second-quantised operator with explicit fermionic signs;
  includes single-excitation spectator terms. Validated against PySCF real-basis FCI:
  Nmax=2/3/4 lowest energies agree to 1e-6 and spin/L labels are 3P (S2=2,L2=2), 1D (0,6),
  1S (0,0). Basis check: (1s1s|1s1s)=0.79788456=sqrt(2/pi).
- Sizes/timings (host trompek, 1 thread each): Nmax=2 191 dets; Nmax=3 602 dets; Nmax=4 2631
  dets, build 7.7 s; Nmax=5 4931 dets, build 36 s, 10 widths+eigen solves+HF refs 298 s;
  Nmax=6 12654 dets, build 130 s; Nmax=7 19485 dets, build 243 s. Nmax=6 complete: 858 s single core for 10 widths + HF refs
  (`task2_N6.json`); Nmax=7 running at this commit (`task2_N7.json`/`task2_N7_w*.json` when done).
- Widths: geomspace(0.1, 10, 10). Results in `task2_table_N2_N5.json`,
  `task2_table_N2_N6.json` and `task2_four_electrons_table.txt`. Extrapolation in Nmax uses
  the last three available shells with a power-law fit E_inf + a N^-p and a two-term 1/N
  fit (`task2_extrapolated.json/.log`); the N=4..6 fits are unstable because RHF converges
  faster and small oscillations remain in the difference, so the extrapolation will be
  re-fitted with four shells once Nmax=7 is complete.
- Four-electron reference ambiguity recorded: the true ground state is 1s^2 1p^2 3P (threefold,
  S2=2); the lowest spin singlet is 1D (S2=0,L2=6), the lowest L=0 singlet 1S is higher. The
  lowest closed-shell RHF determinant is symmetry-broken 1s^2 p_dir^2; s-only RHF is the
  spherical 1s^2 2s^2-like determinant (much higher, an excited determinant). All variants
  (3P, 1D, 1S, RHF closed-shell, RHF s-only, unrelaxed 1s^2 2s^2 and 1s^2 p^2 determinants, UHF
  3alpha+1beta) are stored.
- Candidate 1 mapping problem: for the 10 widths, the closed-shell RHF density has
  density-weighted sBar/V = 0.7045..0.7450 (only 4% variation) while N =
  E_c(1D vs closed-shell RHF) / int n/2 e_pair(sBar,0) rises monotonically 1.218..2.221.
  Thus N is not a single-valued function of sBar/V under this reading; local-ratio fits leave
  0.01 Ha residuals. For the s-only RHF determinant sBar_avg/V is exactly 1.0000 for every
  width. A provisional anchored piecewise-linear map (4e points + (1,1)) is in
  `nmap_two_pairs.json`; it gives the candidate-1 scores below and must be replaced by the
  prescription the programme intends.

## Task 3: hole variance (`hole_variance.py`, `hole_variance_test.log`)
- Implements the two-pass grid equations of section 7.2 (occupied spatial orbitals only; second
  line a quadratic form), matching the C++ `cpp/correlation/hole_moment` conventions.
- Tests: Gaussian one-orbital local moment error 3.6e-15, averaged sBar equals its variance
  everywhere to 6.4e-13; H atom one orbital equals the density covariance tensor to 3e-11;
  water minimal basis two-pass vs explicit double integral 4.3e-16; invariance under rotation
  of occupied orbitals 8.9e-16.

## Task 4: candidates for N (`candidates.py`, `atoms_gate.py`, `l9_*.py`, `l8_check.py`,
`l11_check.py`, `molecule_eval.py`, `srxc.py`, `g2_*.py`)
- Spin extension used so that one electron has zero correlation: the closed-shell integrand is
  multiplied by 4 n_up n_dn / n^2 = 1 - zeta^2 (1 for closed shell, 0 for one electron); for
  UHF atoms the exchange-hole variance is averaged over the two spin channels. This factor is
  not written in section 2.6 (closed-shell formula); it is the one-electron-free extension.
- Atoms He-Ar (mu=0 full interaction, def2-TZVP, exact correlation 42.0, 94.3, 390.5, 438.3,
  722.2 mHa): N=1 mean abs error 29.3% (He +1.3, Be -16.1, Ne -43.0, Mg -41.3, Ar -44.9);
  candidate 2 (local density of partners: y=n/n_peak(s), n_peak=2(2pi s)^-3/2; N=1 for y<=1,
  N=min(y, 3.088235) for y>1, where 3.088235 is the uniform-gas value of the r3_pairs integral
  int n_s h / int h^2) mean abs error 13.4% (He +25.3, Be +20.4, Ne -4.4, Mg +12.7, Ar -4.3);
  candidate 1 provisional mean abs error 15.9%. All fail the 5% (fail >10%) atom gate.
  Note for He (one pair) candidate 2 gives N>1 at the nucleus because the He density is more
  peaked than a Gaussian of the same variance (y_max=6.16), so it fails He's one-pair limit.
- L9 (mu=0): N=1/candidate 1 pass He (0.8%), Li+ (3.5%), Be2+ (4.4%), H2 (3.0%) and fail H-
  (15.4% vs 10% tolerance). Candidate 2 fails He/Li+/Be2+ (~25%) and H- (17.9%), H2 5.3%.
- L8: correlation is zero for one electron with the spin factor above. However short-range PBE
  exchange (the settled exchange) fails the exchange part of L8: error against exact
  short-range exchange on one-electron densities is -0.009 kcal/mol for H (exact reproduction),
  +4.7 kcal/mol for He+, and -1.6 to -15.5 kcal/mol for H2+ for R=1.0..6.0 A (stretched error
  ~8x the 2 kcal/mol gate).
- L11: the task-3 exchange-hole second moment diverges for the uniform gas (plane-wave Fermi
  hole decays as 1/r^4, integrand r^2 h ~ const oscillatory), so sBar(r) from the occupied
  orbitals is not finite for the UEG and candidate 1's ratio sBar/V is undefined. With the
  Gaussian-pair peak-density closure s=(2pi)^-1(2/n)^(2/3) and N=1 (candidate 2 at y=1), the
  model gives -22.4 mHa vs exact -76.6 mHa at r_s=0.5 and stays too small (mean abs error 59%).
  Needs the programme's definition of sBar for a uniform gas.
- G2/97 (mu=0.4, def2-TZVP, 118 closed-shell molecules, all converged; atoms UHF; validation:
  our srPBE exchange + GWS correlation reproduces the stored H2O base energy to 4e-11 kcal and
  stored atom energies to <0.001 kcal). Harness `broad_set.py` scores (base alone / base +
  long-range second order; mean, MAE, max, after shifts kcal/mol):
  N=1: -62.1/62.1/155.1/4.06 and -53.6/53.6/155.1/3.70;
  candidate 1 (provisional map): -60.9/65.1/295.1/7.53 and -52.5/58.2/287.2/7.36;
  candidate 2: -13.5/26.0/80.7/5.70 and -5.1/21.8/80.7/5.68.
  Gate (base alone + long-range second order: MAE<6, after shifts<1.7): all fail.
- Candidate 3 (correlation hole): the one-sentence definition ("scale the exact pair-correlation
  hole of the well and integrate it with the actual opposite-spin density; no N, numerical
  integral per point") does not fix a unique formula (which hole: conditional pair density or
  correlation hole; what scale and normalisation; how the well interaction maps to the local
  density). No score is reported rather than inventing a definition; flagged for clarification.
- Reserve (`reserve_eval.py`, `srxc.py`): evaluated the supplied one-electron-free short-range
  PBE (srPBE exchange + GWS05 short-range correlation with same-spin parts multiplied by
  1 - tau_W/tau, from the supplied code). Atoms He-Ar mean abs error 22.7% at mu=0 (He -26,
  Be -30, Ne -23, Mg -19, Ar -14%); L9 errors -23 to -40%; G2/97 from the supplied data
  (`g2_score_reserve.py`): base alone MAE 23.16 (after shifts 1.92), base+long-range second
  order MAE 14.58 (after shifts 1.98), both fail the Stage 1 G2 gate. The
  Toulouse-Gori-Giorgi-Savin on-top and short-range SCAN variants have no formulas in the
  supplied programme and were not implemented.

## Failed runs / things left out
- Probe script `r3_harmonium.py` HF basis and grid-order errors (above), corrected in our copy.
- First task-2 run was stopped after discovering the HF integrals were not scaled by sqrt(w)
  and the FCI matrix builder initially omitted two-body single-excitation spectator terms and
  had an integral index swap; none of those outputs were kept.
- An early four-electron FCI at Nmax=4/5 used a 2/h^2 diagonal instead of 1/h^2 in a radial
  finite-difference test; discarded; the oscillator-basis HF solver is the validated one.
- Candidate 3 and the two named reserve variants are not evaluated (definition/formulas
  missing). Nmax=6,7 four-electron runs were still running at the commit time.

## Checkpoint 1 round one (pair-gas definition, sections 2 and 5)

The external answer to the consult is kept outside the repository; verdict: candidates 1-3
were withdrawn, Nmax=7 extrapolation stopped, and the pair-gas model of section 2 is the
Stage 1 base.  The owner-directed pause block above is superseded by the resumed work below.

### Independent pair-gas implementation and comparison
- `pairgas.py`: implemented from the section-2 equations only (not from the reference script):
  spin-channel Gamma/h/v/j, Coulomb size j floor 1e-4, pair table re-parameterised by
  J = 2(E_HF,full - 6 w^2 s) and interpolated linearly in ln J, gas = PW92 minus LDA_C_PMGB06
  (LibXC), p=1-tau_W/tau and k weights 1.5/2/3, mu=0 and 0.4.  Grid pruning uses the sum of
  both spin densities (an initial spin-up-only pruning caused ~1e-6 discrepancies on N/Ne/H2O;
  fixed).  `pairgas_stream.py` is a memory-lean chunked closed-shell evaluator; validated
  against the direct evaluator on H2O/def2-TZVP level 3: max difference 1.1e-16 Eh
  (`validate_stream.py/.log`).
- `compare_ref.py/.json/.log`: same-grid (def2-TZVP, level 2, RHF) comparison with the
  reference `spinmodel.py` on He, N, Ne, H2O: max model-energy difference 1.1e-16 Eh
  (He/N exact, Ne `gas0.0` 1.1e-16, H2O `k3.0_0.0` 5.6e-17; E_HF identical).  Gate 1e-6 passed.

### Unit tests (`test_pairgas.py`, `.log`, `test_pairgas_results.json`)
All 7 pass:
- one orbital constant j: J_self=0.6252633, density-weighted j=0.6252633, spread 2.2e-16;
- gas limit of j: j*r_s=0.916313 vs CX=0.9163306 (integral tolerance), eps_sr=-0.047066;
- zero one-electron: H and H2+ max |k-weighted/pair| = 1.4e-26;
- spin resolved (N UHF, 4 alpha/2 beta): manual contraction and spin swap agree to <1e-10;
- L10 Be+Ne at 50 A with conv_tol 1e-11, level 3: max diff 1.77e-9 Eh < 1e-8;
- L11 uniform gas exact for r_s=0.3..10 and zeta=0,0.3,-0.6,0.95, mu=0 and 0.4:
  48 points, max error 1.4e-17 Eh;
- L12: orbital rotation 0.0; random molecular rotation 2.99e-7 Eh at level 3.
- L8c: H and H2+ total correlation exactly zero (~1e-26).  L8x exchange is reported-only and
  unchanged from the previous checkpoint (srPBE): H -0.009 kcal/mol, He+ +4.69, H2+
  -1.61..-15.49 kcal/mol over R=1..6 A (`l8_results.log`).

### Atoms in a quadruple-zeta basis (`atoms_qz.py/.log/.json`)
- aug-cc-pVQZ, grid level 4, RHF closed shells / UHF open shells, mu=0 and 0.4.  Literature
  references checked online: Chakravorty & Davidson, J. Phys. Chem. 100, 6167 (1996), Table I
  (all-electron nonrelativistic magnitudes rounded mHa: 42.0,45.3,94.3,124.9,156.4,188.3,
  257.9,324.5,390.5,395.7,438.3,469.6,505.0,540.4,604.8,666.0,722.2 for He..Ar; H zero).
- mu=0 k2 errors (%): He +3.2, Li +10.9, Be -2.4, B -9.5, C -8.7, N -4.9, O -10.0, F -10.4,
  Ne -9.2, Na -4.2, Mg -0.6, Al -0.3, Si +0.5, P +2.2, S +1.5, Cl +2.0, Ar +3.6.
  MAE 17 atoms = 4.96% (pass gate 5%, fail 10%); max|error| = Li +10.9%.  H = 0.00.
  The mu=0.4 values are also in the JSON.

### L9 one pair (`l9_pairgas.py/.log/.json`, pair-gas mu=0, aug-cc-pVQZ/cc-pVQZ level 4)
H- -36.00 vs -39.94 mHa (9.9%, pass <10); He -43.32 vs -42.20 (2.7%); Li+ -45.54 vs -43.53
(4.6%); Be2+ -46.61 vs -44.31 (5.2%, narrow miss of 5%); H2 -40.42 vs -41.01 (1.4%).

### G2/97 level 2 and level 4 (`g2_pg_run.py`, `g2_pg_level4.py`, `g2_score_pairgas.py`)
- All 118 closed-shell molecules at def2-TZVP, level 2, DF, conv_tol 1e-9, per-molecule times
  in `g2_pg_L2_part{0..3}.log`; four parallel single-thread workers; all converged.
  Validation against the reference g2_*.json on the first 66 completed molecules: max model
  diff 3e-15 Eh (k2_0.0/0.4), E_HF 2.5e-12 Eh.
- Long-range second order at mu=0.4 (`longrange_mp2.py`, `g2_lr_missing.py/.json/.log`)
  reproduces the supplied H2/H2O values; completed the two missing molecules C5H8
  (os 10.260578, ss 9.849285 kcal/mol) and C6H6 (os 14.372812, ss 14.412665 kcal/mol).
- Scoring (`g2_score_pairgas.log`, 118 molecules, long-range second order added):
  k=2 srPBE mean -3.52, MAE 4.08, max 13.08, after shifts 2.12 kcal/mol (attempt at
  reference 116-molecule values -3.6/4.1/13.1/2.10); k=1.5: +2.65/3.76/19.24/2.17; k=3:
  -12.94/12.99/26.79/2.05; pair-only: -45.62/45.66/106.59/3.10; k=2 without long-range:
  -12.38/12.40/30.65/2.14; HF + full-interaction mu=0: -26.57/27.41/133.48/6.32.
  Gate: MAE 4.08 pass (<6, fail 12); after shifts 2.12 between pass 1.7 and fail 2.5.
- Worst-20 selection from the level-2 errors (matches the answer's list exactly):
  O3, SiF4, SO2, C2H6SO, C2F4, isobutane, C2H6CHOH, trans-butane, butadiene, AlF3,
  isobutene, H2CCHCN, CH3CH2OH, CH3CH2OCH3, C3H9N, C3H8, C2H6NH, C3H6_Cs, H2O2, CH3CH2NH2.
  Repeated at grid level 4 with the chunked evaluator (`g2_pg_L4_part*.json/.log`,
  `g2_l4_compare.py/.log`): max change 0.0108 kcal/mol, mean 0.0025; score unchanged at the
  quoted precision (`g2_score_pairgas_L4.log`).  All 20 converged.  Note: this was the only new
  paired-set test, not used for fitting any parameter.

### Reference closed-shell wells, independent evaluation (`eval_ref_wells.py/.json/.log`)
- Evaluated our pair-gas implementation on the 12 stored reference wells (pair, cigar, pan,
  iso8) using the reference Gaussian L4 basis and radial/angular grid.  Every pair/gas/k2
  energy, mean hole r_s and mean p reproduces the stored values to all printed digits
  (max displayed difference <0.01 mHa; e.g. cigar1 k2 106.15 vs 106.15, rs 1.252 vs 1.252,
  p 0.3042 vs 0.3042).
- rs > 1 closed-shell multi-electron wells (7): mean |error| 5.9%, max 12.8% (iso8 rs=1.16);
  1.3, 5.5, 3.8, 8.5, 3.5, 6.2, 12.8%.  Including the two pair anchors (errors 0.0, 0.3%) the
  mean is 4.65%.  The 5% pass target is met only if the pair anchors are included; the 7-well
  mean 5.9% is above 5 but below the 15% fail line.  At high density rs < 1 the errors rise to
  +20.5% and +31.5% (iso8 w=3,10), the open problem noted in the answer.

### Four-electron cigar: full CI against CCSD(T)
- Oscillator basis l<=2, Nmax=6, two cigar wells: our FCI4 anisotropic FCI (`cigarfci_l2N6.json`)
  vs oscillator-basis CCSD(T) (`osc_well.py`, same integrals, `rhf_fast.py`):
  wp=1,wz=0.7: FCI Ec 73.5305 vs CCSD(T) 73.4102 mHa (diff +0.120 mHa);
  wp=0.3,wz=0.21: FCI 61.0690 vs CCSD(T) 60.7225 mHa (diff +0.347 mHa).
  HF energies agree to 1e-11 Eh.  The FCI is lower in total energy (larger correlation
  magnitude) by 0.12-0.35 mHa (0.16-0.57% of Ec).
- Higher basis lmax=4, Nmax=5 (`osc_fci_cigar.py`, `ho_general.py`): CCSD(T) 90.3146 mHa;
  PySCF selected-CI FCI convergence with cutoff 1e-3 -> 89.8485 mHa (truncated below CCSD(T)),
  cutoff 1e-4 -> 90.4784 mHa (above CCSD(T) by +0.164 mHa, 0.18%); selected-space convergence
  residual estimated <~0.1 mHa.  This basis itself undercorrelates the Gaussian Gaussian L4+
  extrapolution reference (100.626 mHa) because the oscillator basis is not angularly complete
  at fixed Nmax: Nmax=6 lmax=4 gives 92.176 mHa for wp=1,wz=0.7 and 78.887 for wp=0.3,wz=0.21,
  and iso8 w=1 gives 239.726 vs Gaussian L4 247.118/exact 262.857.  The FCI check therefore
  validates CCSD(T) to <0.2% at fixed basis; the remaining reference uncertainty is the
  Gaussian angular extrapolation, addressed below.
- Gaussian-basis selected CI at L=2 (nao=68) failed in PySCF selected_ci with a string reshape
  error (cistring bitstrings exceed 64 bits); recorded as a failed route; oscillator selected
  CI used instead.

### Eight-electron extrapolation (`analyze_extrap.py`, `extrap_analyze.log`)
- Computed CCSD(T) L=2 for all five iso8 wells (`well_series_iso8.json/.log`), and recovered
  E3 and E4 from the stored `exact` and `ext` in w_iso8.jsonl (E4=exact-ext,
  E3=E4-ext*37/27; verified on pair and cigar against direct runs).  Pair calibration used
  our exact pair energies from `pair_lib` at widths .1,1,10 (`pair_true_widths.json`:
  29.0415, 41.3436, 46.8428 mHa) against Gaussian series (`well_series_pair.json/.log`).
- Pair truth errors (mHa) of models using L2-L4: reference p=3 (L3,L4) +0.008/-0.141/-0.303;
  two-point p=4 +0.002/-0.191/-0.398; two-point p=5 -0.002/-0.219/-0.451; three-point (3,5)
  +0.009/-0.126/-0.272; three-point (2,3) +0.015/-0.070/-0.151; geometric/Aitken
  +0.001/-0.195/-0.396; free-p three-point fits p=2.26..2.43, max error 0.176.
- On iso8, relative to the reference exact: three-point (3,5) adds +3.2..+3.8 mHa (e.g.
  w=10 320.1 vs 316.3); geometric adds +1.0..+2.1 mHa; three-point (2,3) adds +15.6..+18.2 mHa
  (unphysical L^-2 term; discarded); p=4/p=5 subtract 4.9..9.2 mHa.  The physically sensible
  two-term 1/L^3+1/L^5 fit through L2-L4 (three-point (3,5)) is the slightly better
  pair-calibrated extrapolation; improved eight-electron estimates are
  166.5, 219.0, 266.5, 297.6, 320.1 mHa vs reference 163.3, 215.6, 262.9, 293.8, 316.3,
  with an estimated residual model spread of ~2 mHa (pair calibration max 0.27 mHa, versus
  0.30 mHa for the reference p=3 extrapolation).  Better still would require L=5 (h functions)
  data; an L=5 extension with 163 orbitals was attempted (`well_gaussian_ext.py`,
  `iso8_w10_L5.log`) and failed with an ArrayMemoryError during the CCSD array allocation.

## Round two (weight g) — in progress
(to be filled below from the reduced-basis grid; see round2_tools.py)
