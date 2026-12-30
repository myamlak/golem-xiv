# Stage 2 implementation plan and status

Date: 2026-12-25
Branch: `stage2/models` from the audited commit `6aad84808c1c144eb3eefe33024c776636e0a9b6`
(the Stage 1 branch remains at the same commit with the paused round-two work uncommitted).
Programme snapshot: `program/` is byte-unchanged. No Stage 2 calculation or code is included in
this plan commit.

Basis of the plan: the 25 December 2026 Stage 2 technical assessment. The Stage 2 specification
is `program/PHASE2-programs.md:340-373`; the current reference harness is
`program/harness/laws.py` and `program/harness/relax_molecules.py`. All implementation will live
under `work/stage2/` (a Stage 2 harness derived from the pinned reference, without editing
`program/`). Stage 1's anisotropy follow-up is parked separately and does not change this plan.

## 1. Accepted decisions and corrections

1. **Stage 1 baseline.** Use the selected pair–gas short-range base at `mu = 0.40` and `k = 2`
   implemented in `work/stage1/pairgas.py`, with the short-range PBE exchange assembly used in
   the checkpoint-1 scoring (`work/stage1/g2_score_pairgas.py`). Record explicitly that the
   element-shifted G2/97 metric (2.12 kcal/mol) lies between the stated pass 1.7 and fail 2.5
   thresholds, so the base is selected but the shifted gate is not a clean pass. Do not use the
   older `molecule_eval.py` GWS/candidate correlation as the selected base.

2. **Exact molecular Stage 2 energy.** For molecular curves, use

   ```
   E_base[C] = E_HF^full[C]
             + 1/4 Tr[(K^full - K_mu^lr) D]      (restricted convention, D = 2P)
             + E_x^{sr,PBE}[n_C; mu = 0.40]
             + E_c^{sr,pairgas}[C; mu = 0.40, k = 2]

   E_Stage2[C] = E_base[C] + E_B^lr[C; mu = 0.40]
   E_Stage2^min = min_C E_Stage2[C].
   ```

   Copy the exact factors and conventions from the tested Stage 1 code rather than rederiving
   them. `E_B^lr` is the full two-channel expression of programme §2.2 evaluated with long-range
   two-electron integrals `erf(mu r12)/r12` and the bond-flow-weighted orbitals. The same
   determinant `C`, basis and frozen-core convention must be used in every component. Do not add
   the Stage 1 long-range MP2 term to the Stage 2 total; it is a legacy baseline/control column
   only, because it is the weak-coupling limit of `B` and would double count. `A` remains excluded
   until Stage 4. The random-lattice `laws.py` tests keep the full model `g` with no `mu`; they
   are model-law tests, not the molecular definition.

3. **L2b model.** Implement a dedicated two-site, three-orbital, four-electron model with orbital
   order `[sigma_A, lp_A, sigma_B]`, sites `[0, 0, 1]`, one polar bond hopping
   `sigma_A <-> sigma_B`, and one extra occupied lone-pair orbital on atom A only. This is not
   `lattice(..., orbitals=2)`, which places two orbitals on both atoms. The proposed frozen
   generator, random draw order, parameter ranges, ERI helper and `Model.info` fields are in the
   technical assessment §2.2; use 60 models (the L2-polar count) and one common model realisation
   for all four candidate/exchange-average combinations. Report the law error with the existing
   denominator: mean missing HF correlation over models, `100 <|Delta E_err|> / <Delta E_miss^HF>`,
   keeping the same HF reference denominator for relaxed runs, and also report signed bias, worst
   error, median per-model relative error and raw per-model rows.

4. **Seed-stream preservation.** Before inserting L2b, replace the current RNG derivation
   `sorted(LAWS).index(name)` in the Stage 2 harness with an explicit immutable law-ID map that
   keeps `L1-bond:0`, `L2-polar:1`, `L3-chain:2`, `L4-poor:3`, `L4-rich:4`, `L5-shell:5` and gives
   L2b a new ID (6). This preserves all existing L1–L5 model streams and does not consume or
   change any final seed. Use seed 1 for the design pass; keep final seeds once-only.

5. **Repair 2 (provisional, subject to the owner decision below).** Define raw transition gaps
   `D_ia^raw = eps_a^loc - eps_i^loc` in each connected fragment from explicit fragment metadata
   (not from nonzero ERIs). Let `T_f` be the structurally active intrafragment transition
   directions of the candidate (nonzero `K` row/column for `flow_spin`; nonzero in `K` or
   `2J - K` for `flow_two_channel`), and define
   `d_min,f = min_{(i,a) in T_f} D_ia^raw`.
   The proposed common shift is

   ```
   delta = 2e-3            (the existing trace floor)
   kappa_f = max(0, delta - d_min,f)
   D_ia^shift = D_ia^raw + kappa_f   for (i,a) in T_f
   ```

   applied to the *whole* propagator `q^shift = sqrt(2 D_shift / (D_shift^2 + omega^2))` in both
   numerator and denominator, and to both `f_odd` and `f_both`, both spin and charge channels.
   Keep the original per-pair `max(raw_gap, 2e-3)` clipping as the failing control. Retain the
   `2e-3` floor only as a roundoff guard after shifting; assert it is a no-op on active shifted
   gaps. Record raw gaps, `kappa_f`, shifted gaps and active masks separately. For the full
   matrix representation, `D_g = I_o otimes F_vv - F_oo otimes I_v` and, for invariant fragment
   subspaces, `D_g^shift = D_g + sum_f kappa_f Pi_f`. Inactive transitions get `kappa_f = 0` and
   are logged; no new fitted tolerance is introduced to decide zero coupling.

6. **Repair 1 diagnostic (not yet a variational potential optimisation).** The proposed first
   diagnostic `repair1_aufbau_scf` uses the existing density-derived
   `W[P] = h + 2 J[P] - diag(x[P])` (with the chosen exchange-average rule). From a current
   density `P_k`: form `W_k`, diagonalise the full `W_k`, occupy its lowest `nel/2` eigenvectors,
   update `P_new`, and iterate with consistent damping/DIIS until convergence. At convergence
   recompute `W[P]` and verify the occupied projector is the lowest-eigenvalue projector; evaluate
   `E_HF[P] + E_B[P]` on the final determinant. This removes negative HOMO–LUMO gaps but does not
   guarantee a strictly positive gap at exact degeneracy and is **not** the same as minimising
   `E_HF + E_B` over orbitals or over a free potential. Keep it separate from Repair 2 in the
   first comparison. Do not implement a free symmetric potential; if an outer potential is later
   required, use the assessment's restricted site-scalar `V(v) = sum_A v_A Pi_A` with zero-sum
   gauge, evaluate the physical objective with the original `h`, and label it separately.

7. **Analytic orbital gradient.** Implement the gradient for the current `laws.py` objective
   `E(C) = E_HF(C) + E_B(C)` without adding JAX (`requirements.txt` has no JAX). Include all four
   current routes: (i) HF Fock, (ii) `P -> L(P)` through `T = P_AA - P_AA^2`, `Q`, the `1e-7`
   active-rank floor, `nu` and its fourth-root matrix function, (iii) `L O`, `L V -> K, J`, and
   (iv) `P -> W[P] -> F_oo, F_vv -> D_g -> q(omega) -> Tr f(...)`. The on-top/polarisation route
   in programme §7.3 belongs to the older TSR prototype and is not part of `flow_spin` or
   `flow_two_channel`; do not add it to the current B gradient. Use the full matrix transition
   gap `D_g = I_o otimes F_vv - F_oo otimes I_v` and symmetric Fréchet divided differences, not
   derivatives of separately diagonalised eigenvectors. Validate each route alone with five-point
   finite differences and a step-size sweep, including fixed-rank `L`, gap-floor, degeneracy and
   Repair-2 active/inactive/tied-minimum cases. Keep the numerical gradient as a regression
   oracle. The Cayley retraction has differential
   `dR = (I - X/2)^-1 dX (I - X/2)^-1`; check the final orbital gradient against finite
   differences before replacing the production relaxer.

8. **Starting points and reporting.** `laws.relax()` currently starts from HF orbitals and bare
   `h` eigenvectors, returns only one scalar, and is not a broken-symmetry start. Change the Stage
   2 harness to return a record for every explicit start with start name, convergence, HF/B/total
   energies, iterations, gradient norm, raw and shifted gaps, kappa by fragment, and termination
   reason. Select the lower **converged** energy only; preserve failed starts and duplicate
   solutions. For the abstract `Model` tests the objective remains `E_HF + E_B`; for molecular
   curves use the total `E_base + E_B`.

9. **Molecular curve protocol.** Freeze before looking at candidate curves: one fixed
   triple-zeta basis (the assessment recommends `aug-cc-pVTZ`, with `cc-pVTZ` as a lower-cost
   alternative), consistent frozen-core convention in every component and the reference, one
   named multireference protocol, one predeclared 12-point distance grid per curve, and two
   explicit H2O bond paths. The assessment's suggested valence active spaces and reference
   settings are recommendations for the owner to freeze, not programme constants. Use the same
   optimised determinant for pair–gas and B. The pair–gas base is a real-space functional; its
   analytic orbital gradient is not yet implemented, so a finite-difference gradient of the full
   `E_base + E_B` is a preliminary diagnostic only and must not be labelled the analytic Stage 2
   gradient. Save separate columns for `E_HF_full`, `delta_E_x_lr`, `E_x_sr_PBE`,
   `E_c_sr_pairgas`, `E_base`, the B spin/charge/two-channel components, `E_total_stage2`, and the
   reference, at HF and optimised orbitals.

10. **Preserve controls and report failures.** Keep the unmodified clipping implementation,
    `kappa = 0`, weight 1, second-order `f`, identity `L`, and both exchange-average options as
    controls. Do not change `L`, `f`, exchange average and gap repair simultaneously. Report every
    failed SCF, relaxation, reference or curve point; a missing result is a result.

## 2. Rejected or not adopted

- **No free symmetric potential for Repair 1.** An unconstrained `n x n` potential is only an
  alternative parameterisation of orbital rotations and does not define a distinct physical
  repair. Do not tune site potentials to increase the B energy.
- **No UHF/orbital spin-averaging substitute.** Feeding UHF natural orbitals into the restricted
  `Model` does not preserve a spin-broken determinant and is not adopted. A true UHF spin-broken
  start requires a spin-resolved B extension, which the programme places later; see the owner
  decision below.
- **No JAX runtime dependency and no old TSR energy model.** Use NumPy/SciPy; the old
  `program/proto_b/tsr.py` is a derivative-pattern reference only.
- **No added long-range MP2 in the Stage 2 total.** Keep it only as a labelled comparator.
- **No silent Stage 1 base substitution.** Do not revert to the old GWS/candidate base or mix it
  with pair–gas; freeze the selected pair–gas definition and report its shifted-gate caveat.
- **No mixed moving-basis `dU`/`dR` gradient formula without a consistency check.** The full
  spectral-matrix formulation is preferred for `L(P)` because it is gauge invariant and avoids
  double counting eigenvector and eigenvalue derivatives; the two forms must agree on fixed-rank
  tests if the moving-basis form is used at all.

## 3. Owner decisions required before the affected steps

1. **Repair 1 semantics.** Is the intended “optimise the potential instead of the orbitals” the
   recommended self-consistent full-matrix Aufbau diagnostic (`repair1_aufbau_scf`), or a
   genuinely independent potential optimisation (and if so, what potential space, constraint,
   gauge and variational energy)? The free symmetric potential is not a unique definition.
2. **Repair 2 shift.** The programme says “smallest shift that keeps all gaps positive”. There is
   no attained smallest shift for strict positivity; the plan adopts the existing propagator floor
   `delta = 2e-3` and `kappa_f = max(0, delta - d_min,f)`, which also shifts already-positive gaps
   below `delta`. Confirm this, or choose the literal nonnegative rule
   `kappa_f = max(0, -d_min,f)` and state how the remaining per-pair floor is applied.
3. **L2b interaction topology and distribution.** Confirm the proposed intersite lone-pair–bond
   direct/exchange coupling (`lp_A`–`sigma_B`, with `V_pb=(1-2j)U_pb`, `J_pb=j U_pb`) and the
   frozen random draw order/ranges from the assessment §2.2; alternatively specify a purely
   on-site lone-pair–bond coupling. Freeze before design scoring.
4. **Fragment and cross-fragment transitions.** The assessment recommends explicit fragment
   metadata and excluding structurally uncoupled transitions from the shift minimum. For a
   multi-fragment calculation, how should interfragment charge-transfer transitions `i in f,
   a in g` be assigned or excluded? Connected L2b/L4/L5 are unaffected; the general rule and its
   implementation need a decision.
5. **Task 5 “broken-symmetry” start.** Option A: restricted spatial/charge symmetry breaking
   (a deterministic site-parity/atom-order field in the initial guess, then HF on the original
   Hamiltonian), which fits the current restricted harness. Option B: true UHF spin symmetry
   breaking, which requires extending `Model` and `B` to spin-resolved densities and separate
   alpha/beta orbitals; the programme currently schedules spin-resolved channels later. Which is
   required for Stage 2?
6. **Curve protocol.** Freeze the specific basis, core convention, active spaces, reference
   method/flavour, 12 distances and H2O paths; the programme fixes only “MRCI or NEVPT2 in the
   same basis”. Confirm whether the assessment's `aug-cc-pVTZ` and active-space recommendations
   are accepted after a cost check.
7. **Stage 1 base readiness.** Confirm that the selected pair–gas base (`k=2`, `mu=0.40`) is the
   frozen Stage 2 baseline despite the element-shifted G2/97 metric lying between pass and fail,
   or require another Stage 1 decision before the molecular curves.

## 4. Implementation sequence and planned files

All work stays under `work/stage2/` on `stage2/models`; `program/` is unchanged.

1. **Plan and controls.** This file (`work/stage2/PLAN.md`); preserve the unmodified reference
   outputs as controls. No code yet.
2. **L2b.** Add the Stage 2 harness extension (planned `work/stage2/laws_stage2.py`, derived from
   the pinned `program/harness/laws.py` with explicit provenance), immutable law-ID map,
   `lattice_l2b`, `LAWS['L2b']`, integral/electron-count checks, 60-model seed 1 run, four
   candidate/exchange combinations, FCI singlet references and raw rows.
3. **Repair 2.** Add explicit fragment metadata (`fragment_of_site` / `bond_edges`), structural
   active masks, `shifted_gaps`, full-matrix `D_g` support and the no-op floor assertion; run
   L2b, L4-poor, L4-rich, L5 and stretched HF/LiF/N2 with the old clipping control intact.
4. **Repair 1 diagnostic.** Add `repair1_aufbau_scf` with damped/DIIS full-matrix Aufbau
   iteration, convergence diagnostics and residual reporting; keep it separate from Repair 2 and
   from orbital relaxation. Implement the restricted site-field variant only if the owner asks.
5. **Analytic gradient.** Add divided-difference/Fréchet helpers, `f_plus`/`f_minus` scalar
   derivatives, trace VJP, K/J orbital-leg VJPs, full-matrix `L(P)` derivative, local-potential
   and `D_g` derivative, HF/Cayley adjoint, and route-by-route finite-difference tests under
   `work/stage2/test_gradient.py` (planned name). Replace the numerical relaxer only after the
   checks pass.
6. **Starting points and records.** Update the Stage 2 relaxer for explicit deterministic starts
   (according to the owner decision), per-start records and lower-converged selection.
7. **Molecular curves.** Implement the exact `E_Stage2 = E_base + E_B^lr` assembly, long-range
   ERIs at `mu = 0.40`, no LR-MP2 addition, full-determinant optimisation (finite-difference
   preliminary until the pair-gas gradient exists), and the send-back columns and failure list
   under `work/stage2/`.

Acceptance checks: integral permutation symmetry and electron count for all L2b models; law
error against the HF-reference denominator; no active shifted gap below `delta`; old clipping
control still fails as documented; route-by-route gradient finite differences (target
`1e-8` relative, with step-size plateau) and explicit nonsmooth branch tests; both starts
reported; all failed runs recorded; `program/` byte-unchanged.
