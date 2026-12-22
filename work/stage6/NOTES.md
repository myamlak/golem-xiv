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
  treated.  Verified against the previous path on CH2O (identical to 1e-6 hartree).
