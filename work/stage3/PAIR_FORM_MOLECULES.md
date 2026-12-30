# Stage 3 corrected pair form on minimal-basis BH, BF and Li2

Date: 2026-12-26
Branch: `stage3/active-orbitals`
`program/` is byte-unchanged.  Results use the reference minimal-basis models and
cached full-CI references in `program/harness/laws.py` and `molecules-fci.json`.

## Prescription

`pair_form_corrected.py` builds the particle-pair energy block in the singlet and triplet
sectors from the local-potential virtual orbitals, adds the off-diagonal virtual-virtual
pair hopping between distinct empty pair states, diagonalises that block, transforms the
hole-to-particle coupling matrix into that eigenbasis, and places the pair chemical
potential halfway between each hole-pair and particle-pair mode energy in the
frequency-scaled coupling matrix before taking singular values.

The diagonal pair energies are left at the local-potential pair energies: adding the
diagonal self-interaction in the particle-pair block breaks the exact one-bond L1/L2
limits (it shifts the M=1 pair energy and gives 31-34% law errors).  With off-diagonal
hopping only, L1 remains exact and L2 remains 0.64%, matching the reference pair form;
the on-atom reference at `hop=0.5J` is exact as required.

`minimal_basis_model_safe` reproduces `laws.minimal_basis_model` exactly (same STO-3G
orthogonalisation, frozen core and `E_HF`) while forming J/K from the small two-electron
integral array directly; PySCF's general J/K allocation requested a larger buffer than
available memory on this host at times.

## BH, BF and Li2 (all entries in kcal/mol relative to full CI)

| molecule | scale | HF error | old pair-form error | corrected error | old E_corr | corrected E_corr |
|---|---:|---:|---:|---:|---:|---:|
| BH | 1.0 | 35.880 | -25.923 | -24.060 | -61.803 | -59.940 |
| BH | 1.3 | 47.078 | -16.251 | -13.866 | -63.329 | -60.943 |
| BH | 1.7 | 73.211 | -7.457 | -6.168 | -80.668 | -79.379 |
| BF | 1.0 | 53.685 | -20.847 | -18.235 | -74.532 | -71.920 |
| BF | 1.3 | 66.578 | -14.929 | -11.513 | -81.507 | -78.090 |
| BF | 1.7 | 96.192 | 2.755 | 4.911 | -93.437 | -91.281 |
| Li2 | 1.0 | 17.365 | -12.705 | -11.804 | -30.070 | -29.169 |
| Li2 | 1.3 | 19.465 | -12.511 | -12.304 | -31.976 | -31.770 |
| Li2 | 1.7 | 32.631 | -9.802 | -12.744 | -42.433 | -45.375 |

Equilibrium absolute errors improve for all three molecules; BH improves at all three
distances; BF and Li2 worsen slightly at x1.7.  Across all nine points 7/9 absolute
errors improve.  No tuning was applied.

## Full minimal-basis L7 context

Over the 63 stored minimal-basis molecule points:

- old pair form: error 34.22%, bias -19.68%, worst 250.28%;
- corrected pair form: error 36.35%, bias -33.16%, worst 279.08%;
- 42 points improve in absolute error, 21 worsen; mean MAE 30.38 -> 32.27 kcal/mol.

The corrected prescription reduces the equilibrium and single-bond errors but worsens the
overall minimal-basis L7 error and over-correlation bias.

## Basis and law isolation

`joining_analysis.py` and `basis_isolation.py` (results in
`joining_analysis_results.json` and `basis_isolation_results.json`) give:

- L1-bond exact (0.00%) and L2-polar 0.64% for both old and corrected pair forms, so
  the off-diagonal hopping correction preserves the one-bond limits;
- L4-poor (1 occupied, 3 empty) improves 35.06 -> 20.59%; L3-chain (2,2) worsens
  8.93 -> 11.78%; L4-rich (3,1) worsens 16.00 -> 21.64%; L5-shell (2,2) worsens
  38.50 -> 42.07%;
- larger basis for Li2: old/corrected errors are -12.70/-11.80, -12.51/-12.30,
  -9.80/-12.74 kcal/mol in STO-3G; -2.58/-8.44, -4.10/-8.09, -3.43/-6.08 in 6-31G;
  and +1.75/-6.52, -0.45/-7.74, -1.02/-5.36 in cc-pVDZ.  The Li2 overcorrection
  persists and is larger in 6-31G/cc-pVDZ, so it is not a minimal-basis artifact;
- BH in 6-31G gives mixed results: old/corrected -17.56/-26.19 (x1.0), -14.78/-17.72
  (x1.3), -8.75/-4.93 kcal/mol (x1.7).

## Files

- `pair_form_corrected.py`, `run_stage3_pair_form.py`,
  `pair_form_molecules_results.json`, `pair_form_molecules_results.log`;
- `basis_isolation.py`, `basis_isolation_results.json`, `basis_isolation_results.log`.
