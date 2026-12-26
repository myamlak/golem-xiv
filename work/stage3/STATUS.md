# Stage 3 reference-system status

Date: 2026-12-26
Branch: `stage3/active-orbitals` (from `stage2/models` at `43bb9ed`)
`program/` is byte-unchanged. No molecular Stage 3 result is claimed here.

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

`pair_form_corrected.py` implements the diagonalised particle-pair energy block and
per-mode midpoint chemical potential for the molecule interface.  `run_stage3_pair_form.py`
evaluates minimal-basis BH, BF and Li2 at scales 1.0/1.3/1.7 against the stored FCI
references (`PAIR_FORM_MOLECULES.md`):

- equilibrium absolute errors improve for all three: BH 25.92 -> 12.58, BF 20.85 -> 9.88,
  Li2 12.70 -> 5.72 kcal/mol;
- across the nine target points only 4/9 absolute errors improve; stretched distances
  become under-correlated and worsen (BH 1.7: -7.46 -> +32.71 kcal/mol, BF 1.7:
  +2.76 -> +45.63, Li2 1.7: -9.80 -> +15.59);
- full minimal-basis L7: error 34.22% -> 35.01%, bias -19.68% -> +30.00%, worst
  250.28% -> 152.41%, 21/63 improved.

So the exact-reference correction does not uniformly improve BH/BF/Li2 in the minimal
basis; no tuning or parameter was introduced.  This is a first diagnostic result.

## Open definition for variable filling (task 4)

The variable-filling task is not yet run: the programme wording leaves the M-site geometry
(periodic ring, open chain, or complete graph) and the definitions of `sigma` and the filling
`nu` in `4nu(1-nu)` implicit. A short definition decision is needed before a reproducible
table is built.

## Files

- `on_atom_pair_reference.py`, `on_atom_pair_reference_results.json`,
  `on_atom_pair_reference.log`.
