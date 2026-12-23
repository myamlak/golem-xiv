# Stage 6 task 4: double-excitation benchmark

Protocol: Kossoski 2024 set, basis 6-31+G* (Pople), LC-BLYP, automatic active space
(state-averaged TDA NTOs, nst = 2, threshold 0.12), static screening, current-weighted
rotations, unweighted fit (eps = infinity).  Reference: TBE/Pop (Table 1 of Kossoski
et al. 2024).  Matching rule: G states to roots with doubles weight > 0.8, P states to
roots with 0.05 < doubles weight < 0.8 and singles weight > doubles weight; within a
class and multiplicity published states (by TBE) pair with computed roots (by energy).

- states in the published set: 47
- molecules run: 8
- matched states: 9; unmatched or failed: 1

## Benchmark table

| molecule | state | class | TBE/Pop (eV) | computed (eV) | error (eV) | doubles weight | active space (k, nel, orbitals) |
|---|---|---|---|---|---|---|---|
| Carbon_trimer | 1Pi_g | P | 4.042 | - | - | - | k=3, nel=2, act=[8, 9, 10]; no matching root in the automatic active space |
| Carbon_trimer | 1Delta_g | G | 5.263 | 7.535 | +2.272 | 1.00 | k=3, nel=2, act=[8, 9, 10] |
| Carbon_trimer | 1Sigma_g+ | G | 5.924 | 7.561 | +1.637 | 1.00 | k=3, nel=2, act=[8, 9, 10] |
| Criegees_Intermediate | 1A'' | P | 2.474 | 2.410 | -0.064 | 0.11 | k=3, nel=4, act=[10, 11, 12] |
| Criegees_Intermediate | 1A' | P | 3.807 | 3.686 | -0.121 | 0.19 | k=3, nel=4, act=[10, 11, 12] |
| Ethylene | 1Ag | G | 13.387 | 13.279 | -0.108 | 0.99 | k=3, nel=2, act=[7, 8, 9] |
| Formaldehyde | 1A1 | G | 10.859 | 11.065 | +0.206 | 1.00 | k=3, nel=2, act=[7, 8, 9] |
| Nitrosomethane | 1A' | G | 4.861 | 4.736 | -0.125 | 0.99 | k=4, nel=4, act=[10, 11, 12, 13] |
| Nitrous_acid | 1A' | G | 8.170 | 8.278 | +0.108 | 0.97 | k=3, nel=4, act=[10, 11, 12] |
| Nitroxyl | 1A' | G | 4.511 | 4.172 | -0.339 | 0.99 | k=4, nel=4, act=[6, 7, 8, 9] |

## Error statistics (matched states)

- all matched (9): ME +0.385 eV, MAE 0.553 eV, RMS 0.946 eV, max |err| 2.272 eV
- class G (7): ME +0.521 eV, MAE 0.685 eV, RMS 1.072 eV
- class P (2): ME -0.092 eV, MAE 0.092 eV, RMS 0.097 eV
- multiplicity 1 (9): ME +0.385 eV, MAE 0.553 eV

## Active orbitals used

- Be: k=4, nel=2, orbitals 
- Carbon_trimer: k=3, nel=2, orbitals 
- Criegees_Intermediate: k=3, nel=4, orbitals 
- Ethylene: k=3, nel=2, orbitals 
- Formaldehyde: k=3, nel=2, orbitals 
- Nitrosomethane: k=4, nel=4, orbitals 
- Nitrous_acid: k=3, nel=4, orbitals 
- Nitroxyl: k=4, nel=4, orbitals 

## Comparison with published particle-particle RPA (Yu et al. 2025)

pp-RPA values are published in aug-cc-pVTZ against TBE/AVTZ; our values are in
6-31+G* against TBE/Pop.  Overlap is by molecule, class and ordering of the
published states of that class.

| molecule | class | TBE basis | our computed | our error | ppRPA@B3LYP | ppRPA error | ppRPA@CAM-B3LYP | ppRPA CAM error |
|---|---|---|---|---|---|---|---|---|

Overlap-based error summary (same rows as the table above):

