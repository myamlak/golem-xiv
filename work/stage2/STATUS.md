# Stage 2 implementation status

Date: 2026-12-26
Branch: `stage2/models` (parent `82431c1`, plan `work/stage2/PLAN.md`)
`program/` is byte-unchanged. The molecular curve protocol is implemented and its mandatory
smoke tests pass; one production-basis H2/equilibrium point was run to validate the local
potential, B channels and recording path. The full 84-point primary curve and its three
controls have not yet been run, and no molecular accuracy or law-gate claim is made from the
partial records.

## Implemented

- `work/stage2/laws_stage2.py`: Stage 2 harness derived from the pinned reference harness.
  Added explicit fragment metadata, the immutable law-ID map (preserves the L1-L5 random streams),
  the replaced scale-separated, RHF-validated L2b generator (60 slot-indexed models) with named
  `L2BGenerationRefusal` after bounded deterministic retries, idempotent `Model.prepare()`,
  refusal-preserving and gate-blocking `test_law()` accounting, Repair 2 clipping/shift
  policies (`delta = 2e-3`, fragment-wide active-transition shift in numerator and denominator,
  raw/shifted gap diagnostics), the `repair1_aufbau_scf` full-matrix Aufbau self-consistency
  diagnostic, per-model detail records and the Repair 2 control in the CLI.
- `work/stage2/gradient.py`: analytic orbital gradient for `E_HF + E_B` using the full transition
  gap matrix `D_g = I_o otimes F_vv - F_oo otimes I_v`, symmetric Frechet divided differences,
  pair-integral VJPs, bond-flow VJP on the fixed-rank branch, local-potential/site-exchange
  reverse (plain and shared), full-matrix gap shift (all-active case), Cayley flat gradient.
- `work/stage2/test_stage2_checks.py`: stream preservation against the reference harness,
  60-model L2b structural assertions (`P[lp,lp] >= 0.90`, nonzero bond density and bond-flow
  norm), common-realisation check across candidate/exchange/policy settings, named-refusal path
  and gate-blocking tests, Repair 2 structural assertions.
- `work/stage2/test_gradient.py`: scalar-derivative, pair-integral VJP, bond-flow VJP, Frechet,
  HF and full-gradient finite-difference tests.
- `work/stage2/run_stage2.py`: reproducible seed-1 law and Repair 1 runs.
- `work/stage2/relax_stage2.py`: analytic-gradient orbital relaxation with explicit `hf` and
  provisional restricted spatial/charge `broken_symmetry` starts, per-start records, gradient
  convergence tolerance and lower-converged selection.
- `work/stage2/curve_energy.py`: Stage 1 base component construction (`E_HF_full`,
  `delta_E_x_lr`, `E_x_sr_PBE`, `E_c_sr_pairgas`), long-range AO/pair matrix builders,
  four-column B assembly (`E_B_spin_odd_lr`, `E_B_spin_even_lr`, `E_B_charge_lr`,
  `E_B_two_channel_lr = 0.75*spin_even + 0.25*charge`; missing components raise), valence
  bond-flow wrapper, frozen-protocol dataclass and curve columns.
- `work/stage2/curve_protocol.py`, `work/stage2/run_curves.py`: frozen 84-point molecular curve
  protocol (`aug-cc-pVTZ`, `mu=0.40`, pair-gas `k=2`, grid level 4, frozen-core active spaces,
  SC-NEVPT2 references and cached fragment asymptotes storing component energies, Pipek-Mezey
  active-space localisation with Mulliken centre assignment and ambiguity diagnostics,
  option-A restricted starts, finite-difference full `E_base + E_B` relaxation, ordered-pair
  cross-centre shifts, JSON/CSV failure retention).
- `work/stage2/test_curve_protocol.py`: the ten mandatory tests (protocol freeze, frozen-core
  identity, active range-separated ERIs, Stage 1 constants, four-column two-channel identity,
  cross-centre shifts, same determinant in base terms, both start records, finite-difference
  plateau, failure retention), plus a nonzero-B assertion on the H2/STO-3G start record.
- `work/stage2/test_relax_curve.py`: smoke tests for relaxation records, base components on one
  H2/STO-3G point (not a curve), four-column B assembly against the harness, cross-centre
  shifts, frozen-core smoke identity, and valence bond-flow shape.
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

- L1-bond, L2-polar, L3-chain, L4-poor, L4-rich and L5-shell generated `h`, `g`, `site`, `nel`
  and clip energies match the reference harness exactly on the first three models
  (`test_stage2_checks_results.json`); the L2b stream is the replacement generator below.
- All 60 new L2b models have symmetric `h`, eightfold-symmetric `g`, `nel = 4`, `site = [0,0,1]`,
  occupied lone pairs (`P[lp,lp] >= 0.999999`), nonzero bond density and bond-flow norm
  `1.4142136`, finite RHF/FCI/candidate energies, and accepted structural diagnostics.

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

### L2b generator repair (`l2b_seed1.json`, `l2b_seed1.log`)

The scale-separated `[sigma_A, lp_A, sigma_B]` generator (`l2b-active-v2`) was run with the
frozen 60-model seed-1 stream, both candidates, both exchange averages and both gap policies.
All 60 slots were accepted on attempt 0; zero refusals, zero skips and zero candidate failures;
the gate is not blocked. The old failed-generator record below is retained unchanged as history.

| candidate | shared | clip error % | shift error % | bias % | worst % | median % |
|---|---:|---:|---:|---:|---:|---:|
| flow_spin | 0 | 2.78 | 2.78 | +0.20 | 13.39 | 2.24 |
| flow_spin | 1 | 1.65 | 1.65 | +0.65 | 9.94 | 1.54 |
| flow_two_channel | 0 | 2.78 | 2.78 | +0.20 | 13.39 | 2.24 |
| flow_two_channel | 1 | 1.65 | 1.65 | +0.65 | 9.94 | 1.54 |

All eight runs pass the frozen 5.0% law gate, but this structural repair is reported on its
own terms and is not a substitute for a molecular claim.

### L2b law before generator repair (`stage2_l2b_seed1.log`, historical)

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
20 have one active transition and 8 have two. Those old draw ranges produced many models
without an occupied lone pair or a shared bond; this defect is addressed by the replacement
generator above, without changing `f`, `L`, exchange averaging, the gap rule or the 5% gate.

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
  `E_c_sr_pairgas = -0.0397900719`, `E_base = -1.1593577417`; four-column B assembly equals the
  harness trace for clip and shift, including the refusal to build two-channel from spin-odd;
  cross-centre shift and frozen-core smoke checks pass; valence bond-flow shape/symmetry check
  passes.

### Molecular curve protocol tests and production smoke point

- `test_curve_protocol.log` / `test_curve_protocol_results.json`: all ten mandatory tests pass.
  The frozen-core identity differences are `4.44e-16` (H2) and `-4.44e-15` Eh (LiH); active and
  AO range-separated ERI transforms agree to `<=1e-10`; the Stage 1 H2/STO-3G constants match;
  the two-channel component identity agrees to `1e-13` for clip and shift while the ordered
  spin-odd combination differs by `0.1174 Eh`; synthetic `(0,0)`, `(0,1)` and `(1,0)` channels
  shift independently; the same determinant base-term wrapper agrees with direct Stage 1 calls
  to `<=1e-10 Eh`; H2/STO-3G produces both start records and selects a converged minimum;
  the full-energy finite-difference plateau has relative change `1.13e-5`; and a monkeypatched
  point failure remains in both JSON and CSV with its geometry key and failure string.
- All seven asymptote paths were evaluated in production `aug-cc-pVTZ` basis: H2 `-0.99964235`,
  LiH `-7.93250329`, LiF `-107.03663796`, HF `-100.10377701`, N2 `-109.01363868`, H2O symmetric
  `-75.95957941`, H2O one-bond `-76.12836586 Eh`; each record carries separate fragment energies
  and CAS/NEVPT2 reference components.
- One production H2/equilibrium (`0.7414 Angstrom`) point was run as a recording smoke point,
  not a curve: `E_reference = -1.16620217`, `E_base = -1.17369631`,
  `E_B_spin_odd_lr = E_B_spin_even_lr = E_B_charge_lr = E_B_two_channel_lr = -0.00044473`
  (H2 one occupied/one virtual spatial orbital makes the channels equal in this geometry),
  `E_total_stage2 = -1.17414104 Eh`, two converged starts, active transition count 1,
  centre ambiguity false, and `kappa = 0.00988412` from raw gap `-0.00788412` to the `0.002`
  floor.
- Localisation implementation note: PySCF's default CIAH `PipekMezey` path stayed at the
  symmetric canonical stationary point for H2, which left both active orbitals tied at
  `0.5/0.5` and zeroed the bond-flow matrix and B. The protocol uses the same active-subspace
  Pipek-Mezey localisation with PySCF's BFGS maximiser; H2 then localises to distinct atoms
  (`site=[0,1]`, `L=diag(1,1)`) and produces active, finite B. This is a numerical-path fix,
  not a change to the protocol definitions or local potential.
- Full 84-point primary curve (`shared`, `shift`, `maxiter=150`) and the three separate
  controls (`plain/shift`, `shared/clip`, `plain/clip`) have not been run; no complete curve,
  asymptote consistency claim or reference-accuracy claim is made.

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

- Full molecular curves: the frozen protocol is implemented and smoke-tested, but the 84-point
  primary curve and its three controls remain to be run; no molecular claim is made until they
  are recorded.
- Channel ambiguity / centre continuation: the curve records carry the required ambiguity
  diagnostic, but a smooth-curve convention across channel-label switches remains a protocol
  question if ambiguities occur in the production run.
- Exchange-average choice (shared vs plain): the primary curve uses `shared=True` by protocol
  and `shared=False` is a required control; the L4-poor/L4-rich half-set gives identical results
  for both choices and does not decide between them. L5 relaxed comparison is blocked by the
  floor-boundary nonconvergence recorded above.
- Repair 1 semantics: implemented `repair1_aufbau_scf`; an independently optimised potential is
  not defined.
- Repair 2: accepted frozen `delta = 2e-3` shift is implemented; cross-fragment transition rule
  and active-transition mask policy remain open in the abstract model, while the molecular
  curve protocol uses the frozen ordered-pair shift. The analytic shift gradient cleanly refuses
  partial active masks and multi-fragment/cross-fragment active shifts; full-active
  single-fragment, inactive `kappa = 0` and guard cases are tested.
- Broken-symmetry start (task 5): the provisional Option A restricted spatial/charge start is
  implemented and recorded; Option B (spin-broken UHF) still requires a spin-resolved extension.
- Stage 1 pair-gas baseline acceptance and any final-seed production campaign remain owner
  decisions; no seed >=1000 has been used.
