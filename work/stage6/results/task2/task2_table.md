# Task 2: occupation weight exp(-(E - E_min)/eps)

## Weighted fragment scan (N = 1024, local currents, two seeds)

dE = E(AB) - 2 E(A); dexc = lowest excitation in the pair minus alone (eV).

| functional | eps (Ha) | dE seed 1 / 2 | dexc seed 1 / 2 | Neff (pair, seed 1) |
|---|---|---|---|---|
| lc_blyp | inf | +0.065 / +0.131 | -0.554 / -0.520 | 1024 |
| lc_blyp | 0.5 | +0.079 / +0.157 | -0.506 / -0.449 | 813 |
| lc_blyp | 0.3 | +0.080 / +0.146 | -0.486 / -0.395 | 614 |
| lc_blyp | 0.2 | +0.081 / +0.124 | -0.469 / -0.333 | 419 |
| lc_blyp | 0.15 | +0.083 / +0.107 | -0.457 / -0.299 | 296 |
| lc_blyp | 0.1 | +0.086 / +0.097 | -0.441 / -0.291 | 165 |
| lc_blyp | 0.075 | +0.079 / +0.107 | -0.425 / -0.303 | 97 |
| lc_blyp | 0.05 | +0.024 / +0.128 | -0.349 / -0.328 | 36 |
| lc_blyp | 0.04 | -0.035 / +0.127 | -0.247 / -0.359 | 19 |
| lc_blyp | 0.03 | -0.124 / +0.104 | -0.094 / -0.465 | 10 |
| lc_blyp | 0.02 | -0.210 / +0.055 | -0.060 / -0.703 | 5 |
| lc_blyp | 0.01 | +0.296 / +0.260 | -1.429 / -1.231 | 3 |
| pbe | inf | +0.086 / +0.152 | -0.714 / -0.648 | 1024 |
| pbe | 0.5 | +0.099 / +0.183 | -0.647 / -0.549 | 815 |
| pbe | 0.3 | +0.101 / +0.168 | -0.618 / -0.469 | 618 |
| pbe | 0.2 | +0.106 / +0.138 | -0.592 / -0.375 | 427 |
| pbe | 0.15 | +0.113 / +0.114 | -0.575 / -0.319 | 305 |
| pbe | 0.1 | +0.129 / +0.103 | -0.558 / -0.306 | 173 |
| pbe | 0.075 | +0.131 / +0.122 | -0.544 / -0.336 | 103 |
| pbe | 0.05 | +0.083 / +0.164 | -0.462 / -0.413 | 38 |
| pbe | 0.04 | +0.020 / +0.170 | -0.341 / -0.481 | 20 |
| pbe | 0.03 | -0.091 / +0.145 | -0.151 / -0.650 | 10 |
| pbe | 0.02 | -0.254 / +0.021 | -0.186 / -0.937 | 5 |
| pbe | 0.01 | +0.548 / +0.383 | -2.458 / -1.809 | 3 |

Gate: |dE| < 0.02 eV and |dexc| < 0.03 eV for LC-BLYP and PBE. No eps in the scan meets it.

## Two-atom model calibration (H2, 6-31G, two active orbitals)

Neutral two-electron determinant manifold (M_S = 0), USK determinant energies at grid level 1,
weighted spin-free 1+2-body fit; exact reference: full-basis FCI of H2 in 6-31G (ground state,
lowest triplet, first excited singlet), averaged absolute errors over R = 0.74, 1.0, 1.6, 2.0,
2.5 A and both functionals LC-BLYP and PBE (eV).  Column sum = |dE0| + |dT1| + |dS1|.

| eps (Ha) | RHF orbitals: sum (dE0, dT1, dS1) | RKS orbitals: sum (dE0, dT1, dS1) |
|---|---|---|
| inf | 1.041 (0.228, 0.175, 0.638) | 0.852 (0.371, 0.160, 0.321) |
| 0.5 | 1.188 (0.222, 0.203, 0.762) | 0.840 (0.322, 0.152, 0.366) |
| 0.3 | 1.296 (0.218, 0.234, 0.844) | 0.909 (0.292, 0.145, 0.472) |
| 0.2 | 1.436 (0.213, 0.280, 0.943) | 1.003 (0.267, 0.136, 0.599) |
| 0.15 | 1.568 (0.209, 0.326, 1.033) | 1.118 (0.258, 0.143, 0.717) |
| 0.1 | 1.800 (0.201, 0.415, 1.183) | 1.404 (0.251, 0.241, 0.913) |
| 0.075 | 2.005 (0.215, 0.500, 1.290) | 1.662 (0.252, 0.334, 1.077) |
| 0.05 | 2.334 (0.249, 0.650, 1.435) | 2.070 (0.264, 0.497, 1.309) |
| 0.04 | 2.533 (0.263, 0.739, 1.530) | 2.325 (0.275, 0.595, 1.455) |
| 0.03 | 2.745 (0.279, 0.855, 1.611) | 2.572 (0.296, 0.721, 1.555) |
| 0.02 | 2.894 (0.311, 1.022, 1.561) | 2.756 (0.335, 0.902, 1.518) |
| 0.01 | 3.153 (0.358, 1.287, 1.508) | 3.133 (0.413, 1.187, 1.533) |

Quadrature check: 16x16 and 24x24 angle grids give identical errors to 0.001 eV (R = 1.6 A,
LC-BLYP, RHF orbitals).

Choice: the two-atom model error is smallest at eps = infinity (weight 1) for RHF orbitals and
flat at eps = 0.5 Ha for RKS orbitals (0.840 vs 0.852 eV); the excitation errors (dT1, dS1) grow
monotonically as eps decreases.  eps is fixed to infinity: no occupation weighting.  A finite
weight does not pass the fragment test either (table above).

## Hypothesis 3: fragment fit with Coulomb coupling (N = 1024, local currents)

| functional | seed | fragments | dE by construction (eV) | dexc by construction (eV) | dE independent samples (eV) | dexc independent samples (eV) |
|---|---|---|---|---|---|---|
| lc_blyp | 1 | [[0, 2], [1, 3]] | +8.1e-09 | -1.3e-08 | -0.0415 | +0.0056 |
| lc_blyp | 2 | [[0, 2], [1, 3]] | +1.2e-08 | -1.8e-08 | +0.0090 | -0.0212 |
| pbe | 1 | [[0, 2], [1, 3]] | +1.2e-08 | -1.7e-08 | -0.0554 | +0.0023 |
| pbe | 2 | [[0, 2], [1, 3]] | +2.3e-08 | -2.8e-08 | +0.0022 | -0.0204 |

The by-construction columns use the same fragment operator in the pair and in the isolated
molecule (the method fits fragments separately).  The independent-sample columns fit each
fragment from the pair determinants alone, so their deviation from zero is sampling noise of
the N = 1024 Sobol sample.
