# Anisotropic two-electron well: independent reference and descriptor diagnostics

Date: 2026-12-26
Branch: `stage1/pair-and-hole` (from `6aad848`, with the earlier paused round-two files preserved)
No changes to `program/`. No atom or molecular fitting; no anisotropic pair table was built.

## Scope

This implements priorities 1 and 2 of the anisotropy assessment:

1. independent two-dimensional `m=0` relative-coordinate PDE reference for the two-electron
   anisotropic harmonic well at `q=wz/wp=0.2` and `q=1`, with isotropic and Gaussian cross-checks;
2. conditional-hole covariance and kinetic-energy-density-tensor descriptor diagnostics for
   one-orbital wells.

The small shape sweep (priority 3) has not been started.

## Method

`aniso_pde.py` solves the relative Hamiltonian

```
H_rel = -d^2/drho^2 - (1/rho) d/drho - d^2/dz^2
        + (1/4)(wp^2 rho^2 + wz^2 z^2) + 1/sqrt(rho^2 + z^2)
```

in spherical coordinates with an even-`l` spherical-harmonic coupled-channel expansion and a
uniform radial finite-difference grid; the sparse matrix is solved by shift-invert Lanczos
(`scipy.sparse.linalg.eigsh`).  The centre-of-mass energy is `E_CM = wp + wz/2`.  A restricted
HF orbital in the same representation (self-consistent Hartree potential from the axisymmetric
multipole expansion) supplies the RHF energy independently.  No Gaussian basis from the existing
series is used in the PDE reference.

## Reference results

### Isotropic control (q=1, wp=wz=1, lmax=2)

Existing radial `pair_lib.exact_pair(1.0) = 3.7301209314 Eh`:

| N | PDE E_total (Eh) | difference (Eh) |
|---:|---:|---:|
| 2000 | 3.7301177680 | -3.163e-6 |
| 4000 | 3.7301201573 | -7.740e-7 |
| 6000 | 3.7301206001 | -3.313e-7 |

The `h^2` Richardson extrapolation from N=4000 and N=6000 is `3.7301209542 Eh`, within
`+2.29e-8 Eh` of the existing exact pair energy.

### q=0.2, wp=1, wz=0.2

Relative-energy angular convergence at N=2000:

| lmax | E_rel (Eh) |
|---:|---:|
| 12 | 1.5350940116 |
| 16 | 1.5347350045 |
| 20 | 1.5347187356 |
| 28 | 1.5347180906 |
| 36 | 1.5347180899 |

Radial convergence at lmax=36:

| N | E_rel (Eh) |
|---:|---:|
| 2000 | 1.5347180899 |
| 4000 | 1.5347197382 |
| 6000 | 1.5347200436 |

With `h^2` Richardson extrapolation from N=4000 and N=6000, `E_rel = 1.5347202879 Eh`.
Adding `E_CM = 1.1 Eh` gives the independent total energy

```
E_exact(q=0.2, w=1) = 2.6347202879 Eh.
```

Independent RHF convergence at lmax=20 (lmax 20 vs 28 at N=1200 differs by `5.3e-7 Eh`):

| N | E_HF (Eh) |
|---:|---:|
| 1200 | 2.7261292808 |
| 2400 | 2.7261480976 |

`h^2` Richardson extrapolation gives `E_HF = 2.7261543699 Eh`, and therefore

```
E_c(q=0.2, w=1) = E_HF - E_exact = 0.0914340820 Eh = 91.4341 mHa.
```

The independent correlation energy is **18.476 mHa larger** than the Gaussian L3/L4
extrapolation `72.958 mHa` used in the assessment.  The scalar pair-gas model gave
`38.660 mHa`; against the independent reference the deficit is `52.774 mHa`, i.e. 57.7% of
the exact correlation magnitude (the scalar model is 42.3% of the reference).

### Gaussian-basis discrepancy found during the cross-check

The earlier report quoted `E_HF = 2.875255 Eh` for all Gaussian bases L2-L4.  Direct PySCF RHF
evaluation of the same full basis gives:

| Gaussian basis | nao | E_HF (Eh) |
|---|---:|---:|
| full L2 | 86 | 2.8752550027 |
| full L3 | 142 | 2.8752550027 |
| full L4 | 205 | 2.7780143681 |

(The reduced L4 entry in the paused round-two data is `2.7787191409 Eh`.)  Thus `E_HF` is not
constant across L2-L4; the L4 angular shell lowers it by about 97 mHa.  The converged PDE RHF
value is lower still, `2.7261543699 Eh`, about 51.86 mHa below full L4, so the Gaussian angular
series is not HF-converged either.  The qualitative anisotropic counterexample is unchanged and
strengthened by the independent reference, but the numerical `72.958 mHa` extrapolation is not
a converged correlation energy at q=0.2.

## One-orbital descriptor diagnostics

`aniso_descriptors.py` evaluates from the independent HF orbital:

- the conditional-hole covariance tensor, which for one occupied orbital is the orbital-density
  covariance `C = <r r^T> - <r><r>^T` (independent of the reference point because
  `h(r,r') = |phi(r')|^2`);
- normalized eigenvalues and rotational invariants
  `A2 = (3/2) Tr[(C_hat - I/3)^2]`, `A3 = 27 det(C_hat)`;
- the kinetic-energy-density tensor `tau_ab = (1/2) grad_a phi grad_b phi` and its normalized
  invariants;
- `p = 1 - tau_W/tau` and the one-orbital self-repulsion `J_self`.

Descriptors use the independent HF orbital (q=1: `N=2400`, `lmax=4`; q=0.2: `N=1200`,
`lmax=20`, the same grid as the RHF reference calculation), a fourth-order radial derivative
and a spectral Legendre angular derivative.

| q | c_perp | c_z | A2 | A3 | t_perp | t_z | A2_tau | A3_tau | max|p|_fd | J_self |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.0 | 0.333333 | 0.333333 | 0.0 | 1.0 | 0.333333 | 0.333333 | 0.0 | 1.0 | 2.1e-6 | 0.746706 |
| 0.2 | 0.093997 | 0.812006 | 0.515537 | 0.193709 | 0.471781 | 0.056439 | 0.172509 | 0.339174 | 5.3e-5 | 0.482984 |

The isotropic case gives the spherical values `A2=0`, `A3=1` for both tensors.  The one-orbital
identity `p=0` holds analytically; an independent check from numerical derivatives of the density
`n=phi^2` gives density-weighted mean `|p|` of `4.1e-8` (q=1) and `1.15e-6` (q=0.2), with the
maximum residual `5.3e-5` in the low-density tail.  The q=0.2 orbital has strongly anisotropic
covariance and kinetic tensors, confirming that the shape information lost by the scalar `j`
contraction is present in both descriptors.  Normalization quadrature error is below `1e-13`.

## Files

- `aniso_pde.py` — coupled-channel relative solver and independent RHF solver.
- `run_aniso_reference.py` — convergence suite and Gaussian/basis cross-check; outputs
  `aniso_reference_results.json`, `aniso_reference_results.log`.
- `aniso_descriptors.py` — descriptor diagnostics; output `aniso_descriptors_results.json`.
