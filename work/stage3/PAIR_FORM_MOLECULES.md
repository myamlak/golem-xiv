# Stage 3 corrected pair form on minimal-basis BH, BF and Li2

Date: 2026-12-26
Branch: `stage3/active-orbitals`
`program/` is byte-unchanged.  Results use the reference minimal-basis models and
cached full-CI references in `program/harness/laws.py` and `molecules-fci.json`.

## Prescription

`pair_form_corrected.py` builds the particle-pair energy block in the singlet and triplet
sectors from the local-potential virtual orbitals and the full virtual-virtual pair
interaction, diagonalises it, transforms the hole-to-particle coupling matrix into that
eigenbasis, and places the pair chemical potential halfway between each hole-pair and
particle-pair mode energy in the frequency-scaled coupling matrix before taking singular
values.  This is the prescription that makes the one-pair plus M-empty-orbital reference
exact at `hop = 0.5 J` (see `on_atom_pair_reference.py`).

`minimal_basis_model_safe` reproduces `laws.minimal_basis_model` exactly (same STO-3G
orthogonalisation, frozen core and `E_HF`; checked against the stored minimal-model
values) while forming J/K from the small two-electron integral array directly; PySCF's
general J/K allocation requested a larger buffer than the available memory on this host.

## BH, BF and Li2 (errors in kcal/mol relative to full CI)

| molecule | scale | HF error | old pair-form error | corrected error | old E_corr | corrected E_corr |
|---|---:|---:|---:|---:|---:|---:|
| BH | 1.0 | 35.880 | -25.923 | 12.583 | -0.098 | -0.037 |
| BH | 1.3 | 47.078 | -16.251 | 17.769 | -0.101 | -0.047 |
| BH | 1.7 | 73.211 | -7.457 | 32.707 | -0.129 | -0.065 |
| BF | 1.0 | 53.685 | -20.847 | 9.878 | -0.119 | -0.070 |
| BF | 1.3 | 66.578 | -14.929 | 21.117 | -0.130 | -0.072 |
| BF | 1.7 | 96.192 | 2.755 | 45.628 | -0.149 | -0.081 |
| Li2 | 1.0 | 17.365 | -12.705 | 5.718 | -0.048 | -0.019 |
| Li2 | 1.3 | 19.465 | -12.511 | 7.055 | -0.051 | -0.020 |
| Li2 | 1.7 | 32.631 | -9.802 | 15.591 | -0.068 | -0.027 |

Equilibrium (scale 1.0) absolute errors improve for all three molecules (BH 25.9 to
12.6, BF 20.8 to 9.9, Li2 12.7 to 5.7 kcal/mol).  Across all nine points only 4/9
improve; at stretched geometries the corrected correlation magnitude becomes too small
and the positive errors grow.  No tuning was applied.

## Full minimal-basis L7 context

Over the 63 stored minimal-basis molecule points:

- old pair form: error 34.22%, bias -19.68%, worst 250.28%;
- corrected pair form: error 35.01%, bias +30.00%, worst 152.41%;
- 21 points improve in absolute error, 42 worsen; the worst-case error falls.

Thus the corrected prescription reduces the long-standing over-correlation bias and
worst-case error but does not improve the overall L7 mean absolute error or all stretched
BH/BF/Li2 points in the minimal-basis set.  This is a first diagnostic result; no claim
of passing Stage 3 task 2 is made beyond the exact reference system and the equilibrium
improvement.

## Files

- `pair_form_corrected.py`, `run_stage3_pair_form.py`,
  `pair_form_molecules_results.json`, `pair_form_molecules_results.log`.
