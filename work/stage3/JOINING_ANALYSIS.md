# Stage 3 preliminary joining analysis and stretched-degradation isolation

Date: 2026-12-26
Branch: `stage3/active-orbitals`
`program/` is byte-unchanged.  Task-4 variable-filling conventions remain untouched
pending the definition answer.

## Joining test

`joining_analysis.py` compares, on exact reference and L1-L5 models:

- `exc`: the unweighted excitation form (`laws.spin_channel`);
- `pair`: the corrected pair form with off-diagonal empty-orbital hopping;
- `E2`: the shared second-order energy (the weak-coupling limit of both forms;
  verified against scaled L2 models);
- `joined = exc + pair - E2`.

On the on-atom one-pair plus M-empty-orbital reference, the corrected pair form is exact
(e.g. `M=3, hop=0.5J, J=0.3`: pair error `+4e-11 Eh`, excitation error `-2.01e-2 Eh`,
joined error `+2.91e-3 Eh`; at `J=1`: pair `+1e-9`, excitation `-0.451`, joined
`+0.257 Eh`).

On the L1-L5 lattice laws (seed 1; percentage error relative to missing HF):

| law | n_occ | n_virt | old pair | corrected pair | excitation | joined |
|---|---:|---:|---:|---:|---:|---:|
| L1-bond | 1 | 1 | 0.00 | 0.00 | 0.00 | 64.95 |
| L2-polar | 1 | 1 | 0.64 | 0.64 | 0.64 | 60.27 |
| L3-chain | 2 | 2 | 8.93 | 11.78 | 6.87 | 75.74 |
| L4-poor | 1 | 3 | 35.06 | 20.59 | 60.88 | 28.18 |
| L4-rich | 3 | 1 | 16.00 | 21.64 | 29.95 | 837.73 |
| L5-shell | 2 | 2 | 38.50 | 42.07 | 7.35 | 4389.84 |

The shared-second-order subtraction is correct only in the weak-coupling limit; it fails
badly at strong coupling even for the exact L1 bond (`joined` error 64.95%) and
catastrophically for multi-mode L4-rich/L5.  It cannot be used as a global joined form.

Provisional partner-count pattern (before task 4, not yet a final rule):

- one occupied pair with many empty partners: pair form wins (on-atom reference exact;
  L4-poor 1x3 corrected pair 20.59% vs excitation 60.88%);
- both sides multiple / multiple active orbitals (L3 and L5, 2x2): excitation form wins
  (6.87 vs 11.78% and 7.35 vs 42.07%);
- many occupied with one empty (L4-rich 3x1): pair form still beats excitation
  (21.64 vs 29.95%, though old pair form 16.00% was better);
- one occupied and one empty (L1/L2): all three simple forms tie.

The final rule must be derived from the task-4 variable-filling exact energies once the
Q-766 definitions are available; no molecular fit has been used.

## Stretched-degradation isolation

With the off-diagonal-only correction (the earlier full-W diagonal shift was rejected
because it broke the exact L1/L2 limits), `basis_isolation.py` compares STO-3G with
6-31G for BH and Li2 and cc-pVDZ for Li2; errors in kcal/mol relative to FCI:

| molecule | basis | scale | missing HF | old pair error | corrected error |
|---|---|---:|---:|---:|---:|
| BH | STO-3G | 1.0/1.3/1.7 | 35.88/47.08/73.21 | -25.92/-16.25/-7.46 | -24.06/-13.87/-6.17 |
| BH | 6-31G | 1.0/1.3/1.7 | 39.37/45.30/55.99 | -17.56/-14.78/-8.75 | -26.19/-17.72/-4.93 |
| Li2 | STO-3G | 1.0/1.3/1.7 | 17.37/19.47/32.63 | -12.70/-12.51/-9.80 | -11.80/-12.30/-12.74 |
| Li2 | 6-31G | 1.0/1.3/1.7 | 17.02/17.05/22.59 | -2.58/-4.10/-3.43 | -8.44/-8.09/-6.08 |
| Li2 | cc-pVDZ | 1.0/1.3/1.7 | 19.46/18.39/22.08 | +1.75/-0.45/-1.02 | -6.52/-7.74/-5.36 |

Finding: for Li2 the corrected pair-form degradation persists in 6-31G and cc-pVDZ and
becomes larger relative to the old pair form there, so the stretched degradation is
pair-form/multi-partner driven rather than a minimal-basis artifact.  BH improves at all
three STO-3G distances but is mixed in 6-31G (worsens x1.0/x1.3, improves x1.7), so its
remaining degradation is basis/regime sensitive.  Exact L1/L2 lattice limits show that the
single-bond pair-form correction itself is sound; the multi-orbital/multi-partner joining
rule remains open pending task 4.

## Files

- `joining_analysis.py`, `joining_analysis_results.json`, `joining_analysis_results.log`;
- `basis_isolation.py`, `basis_isolation_results.json`, `basis_isolation_results.log`.
