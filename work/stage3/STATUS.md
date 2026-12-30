# Stage 3 reference-system status

Date: 2026-12-26
Branch: `stage3/active-orbitals` (from `stage2/models` at `43bb9ed`)
`program/` is byte-unchanged.  Molecular minimal-basis diagnostics are recorded
below; no Stage 3 gate claim is made yet.

## On-atom pair reference (task 2)

`on_atom_pair_reference.py` solves the one-closed-pair plus M equivalent empty-orbital
reference model (D = 1, pair cost 2D) with pair hopping `hop*J` between the empty orbitals.
The exact matrix in the hole-pair plus M particle-pair basis is

```
[[0, J, ..., J],
 [J, 2, hop*J, ..., hop*J],
 ...
```

The old independent-mode expression `M*mode(J)` ignores the coupling among empty orbitals.
The corrected pair-form prescription diagonalises the particle-pair energy block including
the empty-orbital hopping (aligning the coupling vector inside any degenerate eigenspace),
places the pair chemical potential halfway between the hole-pair energy 0 and each resulting
particle-pair energy `e` (`A = B = e/2` in the pair-form propagators), and evaluates the
universal pair-form trace on the aligned coupling modes.

Results over `M = 1..6`, `hop = 0, 0.5`, and `J = 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1, 2, 3, 5`
(132 points, `on_atom_pair_reference_results.json`):

- maximum relative error of the corrected pair form against exact diagonalisation: `1.38e-7`;
- maximum relative error of the old independent-mode expression: `2.52`;
- for `M=3`, `hop=0.5J`, the corrected ratio is `1.000000` at every J (e.g. `J=0.3` exact
  `-0.111943`, old ratio `1.1800`, corrected `1.000000`; `J=1` exact `-0.791288`, old
  ratio `1.5704`, corrected `1.000000`).

The reference system with hopping `0.5J` is therefore exact under the corrected prescription,
as required by Stage 3 task 2. The corrected formula also reproduces the `hop=0` exact matrix
after handling the degenerate empty-orbital block; both cases are recorded.

## Corrected pair form on BH, BF and Li2 (task 2 molecular check)

`pair_form_corrected.py` implements the diagonalised particle-pair energy block with
off-diagonal empty-orbital hopping and per-mode midpoint chemical potential for the
molecule interface.  The diagonal pair energies are left unchanged: adding diagonal
self-interaction broke the exact L1/L2 one-bond limits (31-34% law errors); with
off-diagonal hopping only L1 remains 0.00% and L2 0.64%.  `run_stage3_pair_form.py`
evaluates minimal-basis BH, BF and Li2 at scales 1.0/1.3/1.7 against the stored FCI
references (`PAIR_FORM_MOLECULES.md`):

- equilibrium absolute errors improve for all three: BH 25.92 -> 24.06, BF 20.85 -> 18.24,
  Li2 12.70 -> 11.80 kcal/mol; BH improves at all three distances;
- across the nine target points 7/9 absolute errors improve; BF and Li2 worsen slightly at
  x1.7 (BF +2.76 -> +4.91; Li2 -9.80 -> -12.74 kcal/mol);
- full minimal-basis L7: error 34.22% -> 36.35%, bias -19.68% -> -33.16%, worst
  250.28% -> 279.08%, 42/63 points improve in absolute error.

`joining_analysis.py` and `basis_isolation.py` record the preliminary joining test
(`JOINING_ANALYSIS.md`) and basis isolation: Li2 overcorrection persists in 6-31G
(-2.58 -> -8.44, -4.10 -> -8.09, -3.43 -> -6.08 kcal/mol old -> corrected) and cc-pVDZ
(+1.75 -> -6.52, -0.45 -> -7.74, -1.02 -> -5.36), so the stretched degradation is
pair-form/multi-partner driven rather than merely minimal-basis.  The simple joined form
`exc + pair - second order` fails in strong coupling even on L1 (64.95%) and is not a
usable global rule; the partner-count rule awaits task 4.  No tuning or parameter was
introduced.

## Variable-filling reference (task 4)

`variable_filling_reference.h` implements the two-electron Hubbard variable-filling
reference on the complete graph `K_M` and the ring `C_M` for `M = 2..6`, `N = 2`, `t = 1`,
`U >= 0`, with the 27-point grid in `U/t` (21 compact `x = u/(1+u)` points including the
exact projected `U = infinity` row, plus six supplemental points).  The delivered tables and
log are `variable_filling_K.csv`, `variable_filling_C.csv`,
`variable_filling_iso_sigma.csv`, `variable_filling_ph.csv`, and
`variable_filling_reference.log`; `VARIABLE_FILLING.md` records the definitions, anchoring
checks, header corrections, acceptance checks and analysis protocol.

Acceptance after minimal header repairs (`CHECKS analytic=1.386e-13 sector=1.350e-13
symmetry=2.026e-15 triplet=1.021e-14 extraction=1.666e-11 PH=2.501e-11
pairformK=1.386e-13 S2=7.870e-29 inflimit=3.553e-14`, `ACCEPTANCE: PASS`): 270 primary rows
(135 `K_M`, 135 `C_M`), 45 iso-sigma rows, and 78 finite-`U` particle-hole rows.  The
proposed acceptance text asks for 81 PH rows but its own table specification and solver use
26 finite `U/t` values per even ring; the `U = infinity` projected basis for `N = 2M-2` is
empty, so the three nonexistent infinity rows are not fabricated.  Independent audits match
the family-A closed forms (`P_AB`/`docc` to `2e-15`, `D_eff`/`sigma_eff` to `1.7e-11`/
`3.8e-13`, pair-form error `1.03e-13`, triplet `1.1e-14`), PH error `<=2.5e-11`, and a rerun
reproduces all four CSVs byte-for-byte.  Family B pair form is the header's single-mode
approximation (max error `3.46`, mean `1.04`; exact for `M = 2, 3`) and is not a literal call
of the task-2 aligned-mode routine; this is recorded as a discrepancy rather than tuned.

Anchoring confirmations/discrepancies against the programme:
- stage-2 dimer coupling/gap `D_2 = 2t` confirmed; `sigma = U/(4t)`; the task-2 Python routine
  uses `D = 1` as half the pair cost and `J` as coupling (symbol collision, no factor-2 error);
- the analytic pair form `f(sigma) = sigma - sqrt(1+sigma^2)` equals the integrated pair-mode
  trace (the task-2 numerical quadrature has its stated `1.38e-7` floor and reaches `4.9e-7`
  relative at `u = 0.001`; the delivered header uses analytic `f_pair`);
- programme section 2.4 prose omits the `B != A` exclusion in `Q_A`; `program/harness/laws.py`
  and all implementations exclude it, and use `T_A = P_AA - (P_AA)^2` (block matrix square);
  the prose should be corrected for owner review.

Analysis verdict: `4 nu(1-nu)` is exact along the maximally connected `K_M` family where
coordination is locked to filling; the ring discriminator disagrees (e.g. at `u = 0`,
`D_eff/M = 0.5073` for `M = 4` and `0.1997` for `M = 6`, against `0.8660` and `0.7454`), and
`C_corr` depends on `u` as well as `nu`, so no pure filling factor with the dimer `sigma`
can replace the coupling correction.

## Files

- `on_atom_pair_reference.py`, `on_atom_pair_reference_results.json`,
  `on_atom_pair_reference.log`.
- `pair_form_corrected.py`, `run_stage3_pair_form.py`,
  `pair_form_molecules_results.json`, `pair_form_molecules_results.log`,
  `PAIR_FORM_MOLECULES.md`.
- `joining_analysis.py`, `joining_analysis_results.json`, `joining_analysis_results.log`,
  `basis_isolation.py`, `basis_isolation_results.json`, `basis_isolation_results.log`,
  `JOINING_ANALYSIS.md`.
- `variable_filling_reference.h`, `variable_filling_K.csv`, `variable_filling_C.csv`,
  `variable_filling_iso_sigma.csv`, `variable_filling_ph.csv`,
  `variable_filling_reference.log`, `VARIABLE_FILLING.md`.
