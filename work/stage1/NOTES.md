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
