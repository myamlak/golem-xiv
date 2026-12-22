# Fragment test: reproduction and fit residual by fragment charge

N = 1024 scrambled Sobol samples per mode and seed, H2 at 1.6 A, pair at 50 A.

## Probe output (eV)

| functional | mode | seed | E(AB)-2E(A) | exc alone | exc pair | rms one | rms pair |
|---|---|---|---|---|---|---|---|
| lc_blyp | haar | 1 | -0.506 | 2.898 | 2.579 | 0.252 | 0.420 |
| lc_blyp | haar | 2 | -0.747 | 2.899 | 2.563 | 0.247 | 0.429 |
| lc_blyp | local | 1 | +0.065 | 2.677 | 2.123 | 0.263 | 0.320 |
| lc_blyp | local | 2 | +0.131 | 2.671 | 2.151 | 0.256 | 0.325 |
| pbe | haar | 1 | -2.006 | 2.780 | 1.995 | 0.358 | 1.242 |
| pbe | haar | 2 | -2.565 | 2.780 | 1.822 | 0.349 | 1.288 |
| pbe | local | 1 | +0.086 | 2.525 | 1.811 | 0.379 | 0.476 |
| pbe | local | 2 | +0.152 | 2.511 | 1.863 | 0.370 | 0.489 |

## Fit residual RMS by fragment charge q (local currents, eV; seed 1 / seed 2)

Determinant energy offset from the neutral mean in parentheses (eV).

**lc_blyp, one H2**

| q | n | rms (seed 1) | rms (seed 2) | share of squared residual |
|---|---|---|---|---|
| -2 | 29 | 0.032 | 0.033 | 0.0% |
| -1 | 228 | 0.230 | 0.227 | 17.3% |
| +0 | 510 | 0.316 | 0.306 | 71.5% |
| +1 | 229 | 0.174 | 0.178 | 10.3% |
| +2 | 28 | 0.150 | 0.146 | 0.9% |

**lc_blyp, H2 pair**

| q | n | rms (seed 1) | rms (seed 2) | share of squared residual |
|---|---|---|---|---|
| -2 | 28 | 0.045 | 0.044 | 0.1% |
| -1 | 225 | 0.292 | 0.275 | 17.0% |
| +0 | 515 | 0.354 | 0.374 | 63.9% |
| +1 | 227 | 0.306 | 0.291 | 19.0% |
| +2 | 29 | 0.012 | 0.004 | 0.0% |

Determinant energy offsets of the pair by charge: q=-2 +38.3 eV, q=-1 +8.3 eV, q=+0 +0.0 eV, q=+1 +8.4 eV, q=+2 +38.3 eV

**pbe, one H2**

| q | n | rms (seed 1) | rms (seed 2) | share of squared residual |
|---|---|---|---|---|
| -2 | 29 | 0.018 | 0.016 | 0.0% |
| -1 | 228 | 0.315 | 0.310 | 15.5% |
| +0 | 510 | 0.458 | 0.443 | 72.1% |
| +1 | 229 | 0.271 | 0.277 | 12.0% |
| +2 | 28 | 0.148 | 0.142 | 0.4% |

**pbe, H2 pair**

| q | n | rms (seed 1) | rms (seed 2) | share of squared residual |
|---|---|---|---|---|
| -2 | 28 | 0.042 | 0.041 | 0.0% |
| -1 | 225 | 0.422 | 0.400 | 16.0% |
| +0 | 515 | 0.535 | 0.571 | 66.2% |
| +1 | 227 | 0.441 | 0.422 | 17.8% |
| +2 | 29 | 0.002 | 0.027 | 0.0% |

Determinant energy offsets of the pair by charge: q=-2 +38.9 eV, q=-1 +8.6 eV, q=+0 +0.0 eV, q=+1 +8.7 eV, q=+2 +38.9 eV

