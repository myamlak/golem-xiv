# Stage 6 working notes

Running record of runs, failed runs, deviations and surprises.  Updated as work proceeds.

## Environment and branch

- Worktree `_dft-tddft-program-stage6`, branch `stage6/hypothesis-2`, based on `origin/main`
  (the shared worktree `_dft-tddft-program` is used by the Stage 1 peer; this worktree is
  separate).
- Python 3.14.7, numpy 2.5.2, scipy 1.18.1, pyscf 2.15.1; `OMP_NUM_THREADS=1` for every run.

## Program snapshot observations (no edits made to `program/`)

- `program/probes/r3_c_local.py` calls `lo.Boys(...).kernel(...)`.  For H2 (and the H2 pair)
  the canonical RHF orbitals are a stationary point of the Boys cost (the diagonal dipole
  moments vanish about the charge centre), so pyscf stops there and returns the canonical
  MOs unchanged.  The active orbitals of the probe are therefore the bonding/antibonding
  pairs on each fragment, ordered `(g_A, g_B, u_A, u_B)`: orbitals 0,2 on fragment A and
  1,3 on fragment B (Mulliken populations 1/0; verified in `c_local.py`).
- The current cage matrix `M` of the probe is block diagonal: only the pairs (0,2) and
  (1,3) have eigenvalue 0.0040878; all other 4 entries are ~1e-18.  So the local rotation
  `exp(kappa)` is block diagonal and leaves the fragment electron number sharp: 100% of the
  sampled pair determinants have integer `n_A`; their charge distribution is the exact
  combinatorial one: q=0 50.3%, |q|=1 44.4%, |q|=2 5.6%.
- The one-fragment occupation list `occ1` counts elements of `{0,1}` rather than the physical
  fragment subset `{0,2}`, but only the count of a fixed 2-subset enters and its joint
  distribution matches the fragment marginal; the single-fragment ensemble is the marginal of
  the pair ensemble (checked: identical marginal counts 1:8:18:8:1 out of 36).
- `qmc.Sobol` in scipy 1.18 has `scramble=True` by default.  Our instrumented sampler
  reproduces the probe script bit-for-bit in this environment (checked at N=64: identical
  ground energies, excitations and fit rms to machine precision) but the scrambled Sobol
  stream differs from the stream behind the stored probe logs, so individual numbers differ
  from the logs at the sampling-noise level (same qualitative picture).  The stored logs are
  treated as the earlier run; our reproduction is the run recorded here.

## Task 1: fragment probe and fit error by fragment charge

- Scripts: `c_local.py`, `task1.py`.  Outputs: `results/task1/` (`task1_summary.json`,
  `task1_charge_table.csv`, `task1_samples.npz`, `task1.log`), run log `task1_run.log`.
- Run: `python task1.py --ns 1024 --xcs lc_blyp,pbe --seeds 1,2 --modes haar,local`.
  All eight mode/seed/functional pairs completed; no failed runs.
- Summary (N=1024, 2 seeds):
  - lc_blyp haar:  E(AB)-2E(A) -0.506, -0.747 eV; excitation alone 2.898/2.899, pair 2.579/2.563
  - pbe haar:      E(AB)-2E(A) -2.006, -2.565 eV; excitation alone 2.780/2.780, pair 1.995/1.822
  - lc_blyp local: E(AB)-2E(A) +0.065, +0.131 eV; excitation alone 2.677/2.671, pair 2.123/2.151
  - pbe local:     E(AB)-2E(A) +0.086, +0.152 eV; excitation alone 2.525/2.511, pair 1.811/1.863
- Charge-resolved fit residual (local, seed-averaged RMS in eV, pair fit):
  q=0: 0.36 (lc_blyp), 0.55 (pbe); q=±1: 0.28-0.30 (lc_blyp), 0.41-0.44 (pbe);
  q=±2: <0.05 (few samples).  Neutral determinants contribute 62-69% of the total squared
  residual because they are half the sample and fit no better; the residual is not
  concentrated on charged fragments.  See `results/task1/task1_charge_table.csv`.
- Determinant energy offsets relative to the neutral mean (pair): q=±1 at +8.2/+8.6 eV,
  q=±2 at +38.1 eV (N=128 pilot; similar at 1024).

## Task 2: occupation weight exp(-(E-E_min)/eps)

- Pilot two-atom scan (`two_atom.py`, H2 6-31G, two active orbitals, CASCI(2,2) reference,
  ns=1024, seed 1, 5 bond lengths, both functionals) saved in
  `results/two_atom/two_atom_scan1.json`.  With this sampling, eps below 0.04 Ha leaves
  Neff ~ 10-30 and the fit degrades; eps 0.05-0.5 Ha changes the spectrum smoothly.
- Weighted fragment scan (`task2_scan.py`, N=1024, local currents, seeds 1,2, lc_blyp and
  pbe; `results/task2/task2_scan_local_1024.json`, `task2_scan.log`): for every eps in
  [0.01, 0.5] Ha the fragment gates are missed.  Best excitation difference is about
  -0.29 eV (lc_blyp, eps 0.1 seed 2) and -0.15 eV (pbe, eps 0.03 seed 1, but seed 2 gives
  -0.65 eV); ground-state error stays 0.08-0.16 eV for eps >= 0.03 Ha, and below 0.04 Ha
  Neff drops to 10-40 and the spectra become unstable.  A neutral-only fit (q_A = 0) at
  eps 0.1 gives the same pair-vs-alone excitation offset as the full weighted fit
  (-0.44 eV vs -0.44 eV lc_blyp seed 1), so charged fragments are not the cause.
  Mechanism: the joint 4-orbital fit uses cross-fragment features to absorb the
  non-two-body part of the DFA energy; its weighted residual is lower than that of the
  embedded single-fragment operator (0.275 vs 0.328 eV at eps 0.1, lc_blyp seed 1).
- Two-atom model calibration (`two_atom_calib.py`, neutral M_S = 0 manifold, USK energies,
  exact full-basis FCI reference, 5 bond lengths, both functionals; RHF and RKS orbitals):
  `results/two_atom/two_atom_calib16.json` and `two_atom_calib16_rks.json`,
  `two_atom_calib_rks.log`.  Quadrature 16x16 vs 24x24 identical to 0.001 eV
  (`two_atom_conv24.json`).  Aggregate error is smallest at eps = infinity (RHF: 1.041 eV;
  RKS: 0.852 eV at infinity vs 0.840 eV at eps 0.5 Ha, flat) and grows monotonically as
  eps decreases; excitation errors grow fastest.  Choice: eps = infinity (weight 1, no
  occupation weighting).  The weight machinery remains implemented (`eps` in
  `requant.evaluate` and `c_local.fit_solve`).
- Hypothesis 3 (`cumulant.py`, `task2_h3.py`): the current matrix M partitions the four
  active orbitals of the pair into [[0, 2], [1, 3]] (affinity threshold tol = 1e-4 of the
  largest pair current).  Each fragment operator is fitted to fragment DFA energies (the
  whole-molecule UKS energy of the fragment density minus other fragments' nuclear
  attraction and nuclear repulsion); fragments are coupled by cross-fragment nuclear
  attraction, exact two-body integrals (pq|rs) and the inter-fragment nuclear repulsion.
  Same-seed (by construction) additivity: E(AB)-2E(A) and excitation difference are
  1e-8 eV for lc_blyp and pbe, seeds 1,2, N=1024 (`results/task2/task2_h3_1024_1024.json`).
  Independent-sample fragment fits (projected pair determinants) at N=1024:
  lc_blyp seeds 1,2: dE -0.0415, +0.0090 eV, dexc +0.0056, -0.0212 eV;
  pbe seeds 1,2: dE -0.0554, +0.0022 eV, dexc +0.0023, -0.0204 eV.  The residual deviation
  is the sampling noise of the 1024-point Sobol sample (single-fragment fit ground energy
  varies by 0.024-0.041 eV between seeds), not a coupling error.
- `requant.py` extended: the full AO ERI tensor is no longer formed (orbital-block ao2mo
  kernels with compact=False and scf.hf.get_jk), and the XC kernel screening is
  accumulated over grid chunks, so molecules with more than 90 basis functions can be
  treated.  Verified against the previous path on CH2O (identical to 1e-6 hartree; also
  pbe and pbe0 identical to the supplied bc_requant2 screening).

## Task 3: sampling convergence

- Script `task3.py`, outputs `results/task3/convergence_lc_blyp.json`, report
  `task3_report.py` -> `results/task3/convergence_table.md`.
- Setups as in the supplied `c2_run.py`: butadiene 6-31G full pi space (4e,4o), CH2O and
  glyoxal def2-SVP with automatic space (nst=2); LC-BLYP; level 1; screening;
  current-weighted rotations; unweighted fit (eps = infinity of task 2); two independent
  scrambled-Sobol samples (seeds 1,2) at N = 1024, 4096, 16384.
- Active spaces: butadiene act [12,14,15,18], kappa_std [0.03,0.15,0.19,1.43,1.61,1.72];
  CH2O act [7,8,9] (2e,3o), kappa_std [2.82,4.94,13.29]; glyoxal act [13,14,15] (4e,3o),
  kappa_std [3.2,10.65,11.32].  Note three current directions in butadiene have small
  rotation variance; the occupation-pattern cycling still provides full rank.
- Running; results appended when complete.

## Task 4: double-excitation benchmark

- Reference set: Kossoski, Boggio-Pasqua, Loos, Jacquemin, JCTC 20, 5655 (2024), Table 1,
  47 states (28 genuine, 19 partial) across 26 molecules; TBE in 6-31+G* ("Pople"),
  aug-cc-pVDZ and aug-cc-pVTZ.  `refdata/benchmark.json` (values), `refdata/geometries.json`
  (SI coordinates, bohr; converted to angstrom in `task4.geometry`).  Raw SI downloads in
  `refdata/kossoski2024/` (ignored by git).
- pp-RPA comparison values: Yu, Li, Zhu, Yang, J. Chem. Phys. 162, 094101 (2025), Table I
  (arXiv:2411.16599), 26 states of the same set in aug-cc-pVTZ, ppRPA@B3LYP / @PBE /
  @CAM-B3LYP; `refdata/pprpa_yu2025.json`.  Computed MAEs against TBE/AVTZ from that table:
  B3LYP 0.393 eV (25 states), PBE 0.378 (17), CAM-B3LYP 0.508 (25).
- Protocol fixed before the broad run: basis 6-31+G*, LC-BLYP, automatic active space from
  `bc_requant2.auto_space` with nst = 2 (threshold 0.12, kmax 5), static screening,
  current-weighted rotations, unweighted fit (eps = infinity), seed 1, N = 4096 per
  molecule.  Molecules with <= 124 basis functions in 6-31+G* cover 39 of the 47 states
  (truncated: benzoquinone 6 states, naphthalene 1, octatetraene 1; 152-196 functions are
  beyond the dense inactive Hessian of the supplied screening in Python).
- Pilot observations (design seed, N=1024, LC-BLYP, 6-31+G*, nst=2; TBE/Pop):
  Be 7.86 vs 8.038 S(d=1.00); Nitroxyl 4.17 vs 4.511 S(d=0.99); Formaldehyde 11.07 vs
  10.859 S(d=1.00); Ethylene 13.28 vs 13.387 S(d=0.99); Nitrous acid 8.28 vs 8.170 S(d=0.97);
  Criegee 2.41 and 3.69 vs 2.474 and 3.807 (mixed, d=0.11/0.19); Nitrosomethane 4.74 vs
  4.861 S(d=0.99).  Failures of the automatic orbital choice: Carbon_dimer TDA nst=2 raises
  "Not enough eigenvalues" (TDA works with nst=4 but the active space [4,5,6,7] misses the
  pi_g pair, no double state near 1.3-2.5 eV); Carbon_trimer nst=2 active space (2e,3o)
  [8,9,10] misses the occupied orbitals of the published doubles (computed double singlets
  at 7.5-7.9 eV instead of 5.26/5.92).  Larger nst changes the active space (C3 nst=3 gives
  (6e,5o) [6..10]) but the protocol keeps the supplied nst=2 rule fixed.

## PAUSED (owner instruction via qcx, 2026-12-22 ~22:15)

All local jobs were stopped on the instruction to pause.  No stage6 python process is
running (the remaining python processes belong to the other lane).  State of the branch
`stage6/hypothesis-2`: two commits pushed (`fbe7983` task 1, `eb8db28` task 2); the
following work is uncommitted in the worktree:

- modified: `work/stage6/NOTES.md`, `work/stage6/refdata/geometries.json` (Beryllium key
  renamed to match the reference table), `work/stage6/task2_report.py` (includes N=4096 H3
  rows, typo fix);
- new scripts: `task3.py`, `task3_report.py`, `task4.py`, `task4_bench.py`,
  `task4_report.py`, `refdata/pprpa_yu2025.json` (Yu et al. 2025 pp-RPA table),
  logs `task3_run.log`, `task4_pilot1.log`, `task4_pilot2.log`, `task4_bench_A/B/D/E.log`,
  `task2_h3_4096.log`, `auto_nst_test.log`, and `results/task4/` (pilot records
  `task4_pilot.json`, `task4_pilot_pilot2.json`, plus a provisional
  `benchmark_table.md`/`benchmark_rows.json` from the 8 pilot molecules only; regenerate
  after the benchmark completes).

State of the tasks at the pause:

- Task 1: complete and committed (results in `results/task1/`).
- Task 2: complete and committed; H3 N=1024 results in `results/task2/`; the N=4096 H3 run
  (`task2_h3.py --ns 4096 --xcs lc_blyp,pbe --seeds 1 --modes local --out results/task2
  --tag _4096`) was started but produced no output before the pause.
- Task 3: `task3.py --xc lc_blyp --Ns 1024,4096,16384 --seeds 1,2 --out results/task3`
  ran to butadiene N=1024 (both seeds) and N=4096 (both seeds); the log is
  `task3_run.log`:
  butadiene N=1024 seed1: T3.28 T5.35 S6.38(d0.48) S6.82 T8.43 T9.17, rms 0.159 eV;
  seed2: T3.39 T5.42 S6.55(d0.49) S6.84 T8.60 T9.28, rms 0.152 eV;
  N=4096 seed1: T3.23 T5.32 S6.35(d0.48) S6.64 T8.42 T9.15, rms 0.163 eV;
  seed2: T3.28 T5.36 S6.42(d0.48) S6.70 T8.48 T9.19, rms 0.161 eV.
  Max seed-to-seed excitation difference at N=1024 is 0.17 eV, at N=4096 0.07 eV, so the
  0.03 eV gate at N=16384 is not yet decided.  The run was killed during butadiene
  N=16384 seed1; `results/task3/` is empty because the json is written only at the end.
  Resume command: `OMP_NUM_THREADS=1 python task3.py --xc lc_blyp --Ns 1024,4096,16384
  --seeds 1,2 --out results/task3` (about 80 min; or split per molecule with `--mols`).
- Task 4: task4.py pilot at N=1024 on 8 small molecules (results above and in
  `results/task4/task4_pilot*.json`); the benchmark workers with the fixed protocol
  (6-31+G*, LC-BLYP, nst=2 auto space, nsamp 4096, seed 1) were stopped before their first
  molecule completed (logs empty).  Their commands were:
  `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python task4_bench.py --mols
  Borole,Oxalyl_fluoride,Cyclopentadiene,Tetrazine,Pyrazine --nsamp 4096 --outfile
  results/task4/bench_large_A.json` (and B:
  Cyclopentadienone,Benzene,Cyclopentadienethione,Hexatriene; D:
  Beryllium,Nitroxyl,Formaldehyde,Ethylene,Carbon_dimer,Carbon_trimer,Nitrous_acid; E:
  Criegees_Intermediate,Nitrosomethane,Diazete,Glyoxal,Acrolein,Cyclobutadiene,Butadiene).
  After the runs: `python task4_report.py` writes `results/task4/benchmark_table.md`.
- Checkpoint 6 package not yet assembled (`work/checkpoint-6/`).

Next steps on resume: rerun task 3 to completion; run the four benchmark workers to
completion (then `task4_report.py`); optional H3 N=4096 fragment test; regenerate
`task2_table.md` and `task3_report.py` tables; assemble checkpoint 6 with
`program/harness/return_package.py`; commit, push branch, open PR and tell qcx.

## Handoff commit (2026-12-23, owner request via qcx)

All Stage 6 scripts, pilot records and reference data needed by the T1 consults are now
committed on this branch: `task3.py`, `task3_report.py`, `task4.py`, `task4_bench.py`,
`task4_report.py`, `refdata/pprpa_yu2025.json`, `task2_report.py` (H3 N=4096 rows, typo
fix), `refdata/geometries.json` (Beryllium key), logs `task3_run.log`,
`task4_pilot1.log`, `task4_pilot2.log`, `auto_nst_test.log`, and the pilot records
`results/task4/task4_pilot.json` and `task4_pilot_pilot2.json`.  Also committed:
`results/task4/benchmark_table.md` and `benchmark_rows.json`, which are provisional
outputs of `task4_report.py` on the 8-molecule pilot only (regenerate after the full
benchmark).  Scratch, not committed: the empty logs `task2_h3_4096.log`,
`task4_bench_A.log`, `task4_bench_B.log`, `task4_bench_D.log`, `task4_bench_E.log`
(jobs killed before their first output) and the empty directory `results/task3/`.
No new calculation was started for this commit.

## Matching by main orbitals (decision of the owner, 30 December 2026)

Before this entry a calculated state was matched to a reference state with the cost
`|E - E_ref| + 10 (w2 - w_ref)^2`, and `bench_report.py` exchanged two pairs of test states
(Borole 10/11, Cyclopentadienone 27/29) after the run.  The reported error was therefore part
of the quantity that had been minimised.  From now on `main_orbitals.py` (rule
`main-orbitals/1`) decides, and it never reads a reference energy:

- each active orbital gets a class from the calculation (pi, n, pi*, s*, ryd; s, p, d in atoms);
- the main type of a state is the type with the largest share of its excited part (at least
  one half), for example `n,n>pi*,pi*`;
- a state belongs to a target when multiplicity, irrep and main type agree; of several, the one
  with the place in the energy order that `refdata/main_orbitals.json` gives, normally the lowest;
- a target without such a state is `not_represented` and counts as that.

`refdata/main_orbitals.json` has the types of the 47 reference states, from the tables of the
reference paper (arXiv 2403.19597).  One is marked "to be confirmed": the paper prints the
partial 1Ag state of pyrazine as n>pi*, which parity forbids for Ag; the table has pi>pi*.

Every record has the block `matching` with the rule, the type, its share, the hash of the table
and `energy_rule_eV`, the energy the old rule would have chosen.  The summary reports the old
rule as `sensitivity_energy_rule`.

Design set with the new rule (LC-BLYP, 6-31+G*, N = 4096, two seeds): 13 states matched, mean
absolute error 0.163 eV, largest 0.364 eV (glyoxal); genuine doubles 0.152 eV (9 states).  The
three states of C2 are found with the right type and stay out of the mean, as before, because
the reference determinant is unstable.  The old rule selects the same state in all 16 cases, so
the rule changes nothing on the design set.

The 26 molecules have been seen under the old rule.  The final test needs new molecules, chosen
by the fixed criteria in the review (planar, linear or an atom; a published reference value with
its main orbitals; closed-shell ground state; none of the 26), written to
`refdata/states_final.csv` before any of them is calculated.
