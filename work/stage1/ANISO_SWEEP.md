# Anisotropic two-electron wells: matched-J shape sweep

Date: 2026-12-26
Branch: `stage1/pair-and-hole`
No changes to `program/`; no atom or molecule fitting; no new numeric anisotropy threshold is set.

## Scope and grid

`run_aniso_sweep.py` evaluates 18 wells with the independent coupled-channel PDE/HF solvers
(`aniso_pde.py`), not the Gaussian L3/L4 bases:

- prolate shapes `q = wz/wp` in `{1.0, 0.7, 0.5, 0.35, 0.2}` plus an oblate `q = 2.0` control;
- three matched-J anchors taken from the `q = 1` rows of `pair_table.csv`:
  `J = 0.36962286` (`low`), `0.47893557` (`mid`), `0.70124717` (`high`);
- for each non-isotropic shape the overall width `wp` is solved so the independent HF
  `J_self` (`h^2` Richardson extrapolation in N) equals the anchor; `wz = q wp`.
  The maximum relative J mismatch is `6.2e-6` (`q = 0.5` high); the `q = 1` anchors use the
  pair-table widths directly and match the independent HF J to `9e-9`.

The held-out split is fixed before fitting: training is `q = {1.0, 0.7, 0.5, 0.2}` at low/high J
(8 wells); held-out rows are the `q = 0.35` shape (3), the oblate `q = 2.0` control (3), and the
mid-J scale rows (6, including one overlap with `q = 0.35`), giving 10 unique held-out wells.

## Convergence and controls

For each shape the exact and HF ladders were evaluated at the mid-J anchor; the working `lmax`
is the last ladder value. Both the final lmax step and the spread between the two `h^2` radial
Richardson pairs are below the `0.002 mHa` correlation-convergence target everywhere:

| q | lmax ladder | lmax work | last lmax diff (mHa) | N ladder HF | N ladder exact | N extrap spread (mHa) | passed |
|---:|---|---:|---:|---|---|---:|---|
| 1.00 | 2, 4 | 4 | 0.000000 | 800, 1600, 3200 | 1400, 2800, 5600 | 0.000000 | yes |
| 0.70 | 8, 12, 16 | 16 | 0.000000 | 900, 1800, 3600 | 1500, 3000, 6000 | 0.000000 | yes |
| 0.50 | 12, 16, 20 | 20 | 0.000000 | 1000, 2000, 4000 | 1700, 3400, 6800 | 0.000001 | yes |
| 0.35 | 16, 20, 24 | 24 | 0.000000 | 1100, 2200, 4400 | 1800, 3600, 7200 | 0.000034 | yes |
| 0.20 | 20, 24, 28 | 28 | 0.000303 | 1200, 2400, 4800 | 2000, 4000, 8000 | 0.000069 | yes |
| 2.00 | 12, 16, 20, 24 | 24 | 0.000000 | 900, 1800, 3600 | 1500, 3000, 6000 | 0.000000 | yes |

All 18 wells pass the one-orbital controls: normalization error below `4e-14`, `max|p|_fd`
below `2.42e-5` (rho-weighted node mean below `5.9e-7`, volume-weighted mean below
`8.7e-7`), and constant `J_self` recorded for each well. The `q = 1` recovery of the scalar
table is within `1.9e-5 mHa` at all three anchors.

## Scalar baseline M0 versus exact correlation (primary result)

The scalar baseline is evaluated at each well's own independent HF `J_self` from
`pair_table.csv` (`mu = 0`); `mu = 0.4` is recorded only as sensitivity. Across all 18 wells:

- exact correlation range: `35.3147 .. 95.2805 mHa`;
- scalar baseline range: `35.3147 .. 40.8978 mHa`;
- deficit `E_exact_corr - E_scalar`: `-0.00002 .. 54.3826 mHa`, mean `15.0825 mHa`,
  median `6.7796 mHa`;
- scalar/exact fraction: `0.4084 .. 1.0000`, mean `0.7827`.

The three `q = 1` controls have zero deficit by construction; among the 15 anisotropic wells
the mean deficit is `18.099 mHa`, from `1.97 mHa` (`q = 0.7`) to `54.38 mHa` (`q = 0.2`).
The `mu = 0.4` baseline gives an overall RMSE of `26.00 mHa` (max `57.27 mHa`) against exact,
compared with `23.75 mHa` for the `mu = 0` primary baseline.

| id | q | J anchor | wp | wz | J_self | E_corr (mHa) | scalar mu=0 (mHa) | deficit (mHa) | scalar/exact | scalar mu=0.4 (mHa) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| q1.00_low | 1.00 | low | 0.272833 | 0.272833 | 0.3696229 | 35.3147 | 35.3147 | -0.0000 | 1.0000 | 29.2061 |
| q1.00_mid | 1.00 | mid | 0.437548 | 0.437548 | 0.4789356 | 37.7980 | 37.7980 | -0.0000 | 1.0000 | 34.9142 |
| q1.00_high | 1.00 | high | 0.888624 | 0.888624 | 0.7012472 | 40.8978 | 40.8978 | -0.0000 | 1.0000 | 40.2249 |
| q0.70_low | 0.70 | low | 0.311802 | 0.218261 | 0.3696233 | 37.4573 | 35.3147 | 2.1427 | 0.9428 | 29.2061 |
| q0.70_mid | 0.70 | mid | 0.499227 | 0.349459 | 0.4789355 | 39.8649 | 37.7980 | 2.0670 | 0.9482 | 34.9142 |
| q0.70_high | 0.70 | high | 1.011871 | 0.708309 | 0.7012470 | 42.8692 | 40.8978 | 1.9713 | 0.9540 | 40.2249 |
| q0.50_low | 0.50 | low | 0.363848 | 0.181924 | 0.3696238 | 44.3325 | 35.3147 | 9.0178 | 0.7966 | 29.2061 |
| q0.50_mid | 0.50 | mid | 0.579876 | 0.289938 | 0.4789356 | 46.5016 | 37.7980 | 8.7036 | 0.8128 | 34.9142 |
| q0.50_high | 0.50 | high | 1.168522 | 0.584261 | 0.7012429 | 49.1529 | 40.8978 | 8.2551 | 0.8321 | 40.2249 |
| q0.35_low | 0.35 | low | 0.441630 | 0.154570 | 0.3696246 | 57.3754 | 35.3147 | 22.0606 | 0.6155 | 29.2062 |
| q0.35_mid | 0.35 | mid | 0.698650 | 0.244527 | 0.4789357 | 59.5286 | 37.7980 | 21.7306 | 0.6350 | 34.9142 |
| q0.35_high | 0.35 | high | 1.394023 | 0.487908 | 0.7012471 | 61.7545 | 40.8978 | 20.8567 | 0.6623 | 40.2249 |
| q0.20_low | 0.20 | low | 0.631201 | 0.126240 | 0.3696245 | 86.4734 | 35.3147 | 51.1587 | 0.4084 | 29.2062 |
| q0.20_mid | 0.20 | mid | 0.985619 | 0.197124 | 0.4789362 | 91.3086 | 37.7980 | 53.5107 | 0.4140 | 34.9143 |
| q0.20_high | 0.20 | high | 1.928656 | 0.385731 | 0.7012482 | 95.2805 | 40.8978 | 54.3826 | 0.4292 | 40.2249 |
| q2.00_low | 2.00 | low | 0.226809 | 0.453619 | 0.3696242 | 40.4225 | 35.3147 | 5.1078 | 0.8736 | 29.2062 |
| q2.00_mid | 2.00 | mid | 0.362138 | 0.724275 | 0.4789355 | 43.0146 | 37.7980 | 5.2166 | 0.8787 | 34.9142 |
| q2.00_high | 2.00 | high | 0.731452 | 1.462904 | 0.7012471 | 46.2019 | 40.8978 | 5.3040 | 0.8852 | 40.2249 |

Held-out M0 diagnostics:

| held-out group | n | bias (mHa) | RMSE (mHa) | max abs (mHa) |
|---|---:|---:|---:|---:|
| all held-out | 10 | -14.4558 | 21.0208 | 53.5107 |
| held-out shape q=0.35 | 3 | -21.5493 | 21.5553 | 22.0606 |
| held-out oblate q=2.0 | 3 | -5.2095 | 5.2101 | 5.3040 |
| held-out mid-J scale | 6 | -15.2047 | 23.9543 | 53.5107 |

## Updated descriptor table (both C and tau tensors)

All 18 wells; `c_perp`, `c_z` and `t_perp`, `t_z` are normalized eigenvalues of the
conditional-hole covariance and kinetic-energy-density tensors; `A2`, `A3`, `A2_tau`,
`A3_tau` are their rotational invariants.  At `q = 1` both are spherical (`A2=0`, `A3=1`).

| id | q | c_perp | c_z | A2 | A3 | t_perp | t_z | A2_tau | A3_tau | kinetic_trace |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| q1.00_low | 1.00 | 0.333333 | 0.333333 | 0.000000 | 1.000000 | 0.333333 | 0.333333 | 0.000000 | 1.000000 | 0.163961 |
| q1.00_mid | 1.00 | 0.333333 | 0.333333 | 0.000000 | 1.000000 | 0.333333 | 0.333333 | 0.000000 | 1.000000 | 0.274107 |
| q1.00_high | 1.00 | 0.333333 | 0.333333 | 0.000000 | 1.000000 | 0.333333 | 0.333333 | 0.000000 | 1.000000 | 0.584963 |
| q0.70_low | 0.70 | 0.275334 | 0.449331 | 0.030275 | 0.919711 | 0.382328 | 0.235344 | 0.021604 | 0.928836 | 0.170022 |
| q0.70_mid | 0.70 | 0.278645 | 0.442711 | 0.026918 | 0.928080 | 0.380063 | 0.239875 | 0.019653 | 0.935532 | 0.283156 |
| q0.70_high | 0.70 | 0.282453 | 0.435093 | 0.023299 | 0.937216 | 0.377354 | 0.245291 | 0.017441 | 0.943071 | 0.601754 |
| q0.50_low | 0.50 | 0.216056 | 0.567889 | 0.123787 | 0.715745 | 0.419322 | 0.161357 | 0.066546 | 0.766029 | 0.187609 |
| q0.50_mid | 0.50 | 0.222649 | 0.554702 | 0.110259 | 0.742447 | 0.415944 | 0.168112 | 0.061421 | 0.785294 | 0.309291 |
| q0.50_high | 0.50 | 0.230438 | 0.539124 | 0.095287 | 0.772966 | 0.411721 | 0.176557 | 0.055302 | 0.808083 | 0.649801 |
| q0.35_low | 0.35 | 0.156679 | 0.686642 | 0.280861 | 0.455109 | 0.447734 | 0.104531 | 0.117788 | 0.565785 | 0.220798 |
| q0.35_mid | 0.35 | 0.165366 | 0.669269 | 0.253918 | 0.494146 | 0.444326 | 0.111348 | 0.110875 | 0.593538 | 0.358570 |
| q0.35_high | 0.35 | 0.176182 | 0.647637 | 0.222270 | 0.542771 | 0.439778 | 0.120443 | 0.101975 | 0.628947 | 0.739827 |
| q0.20_low | 0.20 | 0.085694 | 0.828612 | 0.551928 | 0.164291 | 0.474189 | 0.051621 | 0.178564 | 0.313397 | 0.310924 |
| q0.20_mid | 0.20 | 0.093734 | 0.812531 | 0.516669 | 0.192753 | 0.471859 | 0.056282 | 0.172705 | 0.338341 | 0.493003 |
| q0.20_high | 0.20 | 0.104822 | 0.790356 | 0.469957 | 0.234472 | 0.468414 | 0.063173 | 0.164220 | 0.374241 | 0.984862 |
| q2.00_low | 2.00 | 0.414824 | 0.170353 | 0.059766 | 0.791480 | 0.226190 | 0.547620 | 0.103317 | 0.756468 | 0.186757 |
| q2.00_mid | 2.00 | 0.412072 | 0.175856 | 0.055798 | 0.806245 | 0.230688 | 0.538624 | 0.094825 | 0.773926 | 0.308735 |
| q2.00_high | 2.00 | 0.408766 | 0.182468 | 0.051211 | 0.823191 | 0.236055 | 0.527890 | 0.085168 | 0.794206 | 0.650647 |

## Exploratory shape-augmented fits (not primary)

Both fits use only the eight training wells (six informative anisotropic rows; the two `q = 1`
training rows have zero shape columns and zero residual), with `J0 = 0.47893557`.

- **M1** `C0(J)[1 + a A2 + b (A3 - 1)]`: `a = 3.56642`, `b = 0.54167`;
  design-matrix condition `20.63` raw (`18.45` column-scaled).  Training RMSE `1.374 mHa`,
  held-out RMSE `1.557 mHa`, max held-out error `2.890 mHa`.  Held-out RMSE by group:
  `q = 0.35` `2.236 mHa` (bias `+2.155`), oblate `q = 2.0` `1.663 mHa` (bias `-1.661`),
  mid-J scale `1.176 mHa`.
- **M2** adds `A2 ln(J/J0)` and `(A3-1) ln(J/J0)` columns (four parameters on six informative
  rows): coefficients `[3.94259, 0.78764, 1.00486, 0.34374]`, design condition `68.85`
  raw (`21.98` column-scaled).  Training RMSE `0.105 mHa` (near interpolation), held-out
  RMSE `1.605 mHa`, worse than M1; held-out oblate RMSE `2.684 mHa`.  M2 is unstable on the
  held-out set and is **not** presented as a fitted model; its interpretation is dropped.

M0 remains the primary result.  M1 and M2 are diagnostic only; no numeric threshold, fitted
ansatz, or atom/molecule correction is adopted from this sweep.

## Files

- `run_aniso_sweep.py` — matched-J sweep, convergence ladders, descriptors and diagnostics.
- `aniso_sweep_results.json`, `aniso_sweep_results.log` — full records and summary.
- `aniso_pde.py`, `aniso_descriptors.py` — independent PDE/HF solver and descriptor routines.
