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
- Weighted fragment scan (`task2_scan.py`): running.
