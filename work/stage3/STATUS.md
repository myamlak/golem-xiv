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

## Open definition for variable filling (task 4)

The variable-filling task is not yet run: the programme wording leaves the M-site geometry
(periodic ring, open chain, or complete graph) and the definitions of `sigma` and the filling
`nu` in `4nu(1-nu)` implicit. A short definition decision is needed before a reproducible
table is built.

## Files

- `on_atom_pair_reference.py`, `on_atom_pair_reference_results.json`,
  `on_atom_pair_reference.log`.
- `pair_form_corrected.py`, `run_stage3_pair_form.py`,
  `pair_form_molecules_results.json`, `pair_form_molecules_results.log`,
  `PAIR_FORM_MOLECULES.md`.
- `joining_analysis.py`, `joining_analysis_results.json`, `joining_analysis_results.log`,
  `basis_isolation.py`, `basis_isolation_results.json`, `basis_isolation_results.log`,
  `JOINING_ANALYSIS.md`.
