# Stage 2 implementation status

Date: 2026-12-26
Branch: `stage2/models` (parent `82431c1`, plan `work/stage2/PLAN.md`)
`program/` is byte-unchanged. No Stage 2 molecular curve or production relaxation campaign has
been run yet; only the seed-1 relaxation sample and H2/STO-3G component smoke test below.

## Implemented

- `work/stage2/laws_stage2.py`: Stage 2 harness derived from the pinned reference harness.
  Added explicit fragment metadata, the immutable law-ID map (preserves the L1-L5 random streams),
  the L2b two-site/three-orbital/four-electron generator (60 models), Repair 2 clipping/shift
  policies (`delta = 2e-3`, fragment-wide active-transition shift in numerator and denominator,
  raw/shifted gap diagnostics), the `repair1_aufbau_scf` full-matrix Aufbau self-consistency
  diagnostic, per-model detail records and the Repair 2 control in the CLI.
- `work/stage2/gradient.py`: analytic orbital gradient for `E_HF + E_B` using the full transition
  gap matrix `D_g = I_o otimes F_vv - F_oo otimes I_v`, symmetric Frechet divided differences,
  pair-integral VJPs, bond-flow VJP on the fixed-rank branch, local-potential/site-exchange
  reverse (plain and shared), full-matrix gap shift (all-active case), Cayley flat gradient.
- `work/stage2/test_stage2_checks.py`: stream preservation against the reference harness,
  L2b ERI permutation symmetry and electron count for all 60 seed-1 models, Repair 2 structural
  assertions.
- `work/stage2/test_gradient.py`: scalar-derivative, pair-integral VJP, bond-flow VJP, Frechet,
  HF and full-gradient finite-difference tests.
- `work/stage2/run_stage2.py`: reproducible seed-1 law and Repair 1 runs.
- `work/stage2/relax_stage2.py`: analytic-gradient orbital relaxation with explicit `hf` and
  provisional restricted spatial/charge `broken_symmetry` starts, per-start records, gradient
  convergence tolerance and lower-converged selection.
- `work/stage2/curve_energy.py`: curve-assembly scaffolding only (no curves run): Stage 1 base
  component construction (`E_HF_full`, `delta_E_x_lr`, `E_x_sr_PBE`, `E_c_sr_pairgas`),
  long-range AO/pair matrix builders, `E_B^lr` assembly from K/J/gaps, valence bond-flow wrapper,
  frozen-protocol dataclass and curve columns. Molecular local-potential/gap and valence-basis
  conventions are not defaulted; they remain protocol inputs.
- `work/stage2/test_relax_curve.py`: smoke tests for relaxation records, base components on one
  H2/STO-3G point (not a curve), B assembly against the harness, and valence bond-flow shape.
- `work/stage2/run_l4_repairs.py`: seed-1 half-set L4-poor/L4-rich relaxed repair comparison
  (clip orbital relaxation, Repair 2 shift orbital relaxation, Repair 1 Aufbau diagnostic) with
  HF-reference denominator and exact FCI.
- `work/stage2/record_l5_pathology.py`: recorded L5-shell floor-boundary nonconverged
  observations (no tuning).
- `work/stage2/model_ext.py`, `test_model_ext.py`: Stage 2 model-set extension to six sites,
  three orbitals per site and nearest-neighbour density-density repulsion (`V_nn`), with a
  separate RNG stream id and an exact reference-equivalence path for one/two orbitals at
  `V_nn = 0`; no law gate or decision uses the extension yet.

## Results (all seed 1, design)

### Stream preservation and L2b structure

- L1-L5 generated `h`, `g`, `site`, `nel` and clip energies match the reference harness exactly
  on the first three models of every law (`test_stage2_checks_results.json`).
- All 60 L2b models have symmetric `h`, eightfold-symmetric `g`, `nel = 4`, `site = [0,0,1]`,
  and finite RHF/FCI/candidate energies.

### Extended lattice generator (`test_model_ext.log`)

- `lattice_extended` reproduces the reference `lattice` exactly for one and two orbitals per
  site when `V_nn = 0` (same RNG state: identical `h`, `g`, `site`, `nel`, bond edges).
- Three seed-1 six-site/three-orbital models pass shape, site, Hermitian `h`, eightfold ERI
  symmetry, connected six-site fragments, half-filled RHF preparation, and neighbour-repulsion
  pattern checks (nonzero only for connected site pairs, direct density-density term only).
- Switching `V_nn` from 0 to 1 on the same low-filling model changes only the intended
  inter-site direct entries and raises the `nel = 2` exact FCI energy from `-2.43155` to
  `-2.21515 Eh` (`+0.21640 Eh`).
- Only `nel = 2` low-filling FCI was run on the 18-orbital six-site/three-orbital grid;
  half-filled 18-electron FCI and `nel = 4` FCI are outside the practical dense/FCI backend
  here (the `nel = 4` route did not finish within a 120 s single-core timeout). No law gate or
  model-set decision has been based on the extension; it is reported for review first.

### L2b law (`stage2_l2b_seed1.log`)

All four candidate/exchange-average combinations and both gap policies fail the 5% gate:

| candidate | shared | clip error % | shift error % | bias % | median % |
|---|---:|---:|---:|---:|---:|
| flow_spin | 0 | 59.41 | 59.46 | +58.9 | 100.0 |
| flow_spin | 1 | 58.35 | 59.84 | +58.4 | 100.0 |
| flow_two_channel | 0 | 59.41 | 59.46 | +58.9 | 100.0 |
| flow_two_channel | 1 | 58.35 | 59.84 | +58.4 | 100.0 |

Structural finding: in 32 of the 60 seed-1 L2b models the lone-pair orbital is empty
(`P[lp_A,lp_A] < 1e-6`), the bond density `P[sigma_A,sigma_B]` is zero, `bond_flow` gives
`L = 0`, and `E_B = 0` (the median 100% error comes from these models). 13 models have at least
one negative raw local gap; 32 models have no structurally active transition (same 32 models),
20 have one active transition and 8 have two. The proposed random draw ranges therefore produce
many models without an occupied lone pair or a shared bond; this is a generator-design issue,
not tuned here. Owner decision required (L2b coupling/draw ranges).

### Repair 2 controls (`stage2_repair2_controls_seed1.log`, half model sets, 20 models each)

- L4-poor: clip 12.03% and shift 12.03% (no negative gaps).
- L4-rich: clip 7.64% and shift 7.56%; 2 negative-gap models, `kappa <= 0.229`.
- L5-shell: clip 3.34% / 6.10% (flow_spin shared 0 / 1), shift 7.22% / 10.98%; 3 negative-gap
  models, `kappa <= 7.39` (shared case). The frozen Repair 2 shift changes L5 materially and
  worsens its law error; it is reported as a diagnostic, not tuned.
- Raw gaps that are negative can belong to structurally inactive transitions (e.g. L2b models
  10 and 12: active transition shifted, negative inactive transition not part of the minimum).
  The cross-fragment transition rule remains an owner decision; current code records
  `cross_fragment_active` and does not shift those directions.

### Repair 1 diagnostic (`stage2_repair1_seed1.log`)

On three models of each of L2b, L4-poor, L4-rich and L5-shell, both candidates and both exchange
averages, both starts (`hf`, `h`) converged in every run; the self-consistent Aufbau solution
removes negative raw gaps (for example L5-shell model 1: raw min -0.489 becomes +0.941). This is
the `repair1_aufbau_scf` diagnostic of the density-derived local potential, not a variational
minimisation of `E_HF + E_B` and not a strict-positive-gap guarantee at degeneracy.

### Analytic gradient (`test_gradient_results.json`)

Route tests pass: scalar derivatives max abs diff 9.9e-10; pair VJP 1.2e-9; bond-flow VJP
2.3e-10; Frechet 6.5e-10; HF gradient 8.9e-10. Twelve full-gradient cases (L2-polar, L3, L4-rich,
L5-shell, L2b; both candidates; shared on/off; clip and all-active shift, including active shift
with `kappa > 0` and inactive shift with `kappa = 0`) match finite differences with max relative
error 1.77e-9 and energy difference at machine precision. The shift branch checks the canonical
active mask and fragment ids and cleanly raises for partial active masks or multi-fragment /
cross-fragment active shifts (`shift_guard` cases pass); it does not silently use a wrong global
shift. The test driver exits nonzero on any failed row, energy mismatch, guard failure or
exception above tolerance.

### Relaxation sample and curve-assembly smoke tests

- `stage2_relax_seed1.json`/`.log`: 24 clip relaxations over L2b, L4-poor and L4-rich (first two
  seed-1 models each, both candidates, shared 0/1), with explicit `hf` and provisional
  `broken_symmetry` starts and per-start records. Both starts converge for most; the
  broken-symmetry start is sometimes marked `duplicate_hf` (e.g. L2b model 1) and sometimes
  selects a lower local minimum (e.g. L4-poor models 0/1; L4-rich model 0; L2b shared model 0).
  L5-shell floor-boundary cases are recorded separately in
  `stage2_l5_pathology_seed1.json`/`.log`: both starts of models 0 and 1 are nonconverged, with a
  gap pinned at the `0.002` floor (model 0) or stopped at 20 iterations (model 1) and large
  reported gradient; this was not tuned.
- `test_relax_curve_results.json`: base components on one H2/STO-3G point reproduce PySCF HF
  energy (-1.1167061372361045), with `delta_E_x_lr = 0.3049516496`, `E_x_sr_PBE = -0.3078131821`,
  `E_c_sr_pairgas = -0.0397900719`, `E_base = -1.1593577417`; B assembly equals the harness
  trace for clip and shift; valence bond-flow shape/symmetry check passes. No molecular curve
  point or reference was run.

### L4-poor / L4-rich relaxed repair comparison (seed 1, half sets, 20 models per law)

`stage2_l4_repairs_seed1.json`/`.log` compares clip relaxation, Repair 2 shift relaxation and the
Repair 1 diagnostic, each with both candidates and both exchange averages. On L4-poor/L4-rich the
two candidates and the two exchange averages gave identical numbers; the table uses that shared
result. Scores are on the models with a selected converged result (`ok`); failed models are
listed and are not included in the percentage.

| law | method | ok | start conv | err % | bias % | worst % | median % | failed models |
|---|---|---:|---:|---:|---:|---:|---:|---|
| L4-poor | clip_relax | 17/20 | 34/40 | 15.19 | -5.52 | 73.87 | 11.53 | 4, 15, 18 |
| L4-poor | shift_relax | 17/20 | 34/40 | 15.19 | -5.52 | 73.87 | 11.53 | 4, 15, 18 |
| L4-poor | repair1 | 20/20 | 40/40 | 12.03 | -3.91 | 46.97 | 10.80 | none |
| L4-rich | clip_relax | 17/20 | 34/40 | 11.28 | -8.34 | 54.07 | 11.07 | 3, 7, 13 |
| L4-rich | shift_relax | 18/20 | 36/40 | 12.25 | -9.76 | 49.73 | 12.13 | 3, 7 |
| L4-rich | repair1 | 18/20 | 36/40 | 7.13 | +0.40 | 25.27 | 9.21 | 5, 14 |

The L4-poor relax failures stop with gaps at the floor (`~0.002` or negative for model 18) and
large gradient; L4-rich clip/shift failures likewise sit at the floor or a negative gap. The two
Repair 1 failures reach the 200-iteration cap without satisfying the density/commutator
residuals. No tuning was applied; convergence is below the 95% gate for all L4 methods in this
sample, and the differing `ok` subsets mean the percentages are not like-for-like across methods.

## Open owner decisions / current blockers

- L2b generator draw ranges/topology: 32/60 seed-1 models have no occupied lone pair and zero
  bond-flow weight; the L2b gate cannot be interpreted until this is resolved.
- Exchange-average choice (shared vs plain): the L4-poor/L4-rich half-set gives identical
  results for both choices; it does not decide between them. L5 relaxed comparison is blocked
  by the floor-boundary nonconvergence recorded above and L2b by the generator decision.
- Repair 1 semantics: implemented `repair1_aufbau_scf`; an independently optimised potential is
  not defined.
- Repair 2: accepted frozen `delta = 2e-3` shift is implemented; cross-fragment transition rule
  and active-transition mask policy remain open. The analytic shift gradient cleanly refuses
  partial active masks and multi-fragment/cross-fragment active shifts; full-active
  single-fragment, inactive `kappa = 0` and guard cases are tested.
- Broken-symmetry start (task 5): the provisional Option A restricted spatial/charge start is
  implemented and recorded; Option B (spin-broken UHF) still requires a spin-resolved extension.
- Molecular curve protocol (basis, core, active spaces, reference, distances, H2O paths), the
  molecular local-potential/gap convention and valence basis for B, and Stage 1 pair-gas baseline
  acceptance remain owner decisions; no curves have been run.
