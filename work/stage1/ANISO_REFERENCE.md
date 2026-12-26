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

The matched-J small shape sweep (priority 3) is reported separately in `ANISO_SWEEP.md` and
`aniso_sweep_results.json/.log`; it evaluates 18 independent PDE/HF wells across the prolate
shapes and an oblate control, with the scalar baseline at each well's independent HF `J_self`.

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

Independent RHF convergence at lmax=20:

| N | E_HF (Eh) |
|---:|---:|
| 1200 | 2.7261292808 |
| 2400 | 2.7261480976 |
| 4800 | 2.7261527537 |

The `h^2` Richardson extrapolations from the 1200/2400 and 2400/4800 pairs are `2.7261543699`
and `2.7261543057 Eh`, a spread of `0.000064 mHa`.  The angular check at N=1200 gives
`2.7261292808 Eh` at lmax=20 and `2.7261287479 Eh` at lmax=28 (`-0.000533 mHa`).  Using the
finer 2400/4800 extrapolation,

```
E_c(q=0.2, w=1) = E_HF - E_exact = 0.0914340177 Eh = 91.4340 mHa.
```

The two radial extrapolations give `91.4340` and `91.4341 mHa`, staying within `0.000065 mHa`
of each other (well inside `0.001 mHa`).

The independent correlation energy is **18.476 mHa larger** than the empirical reduced-basis
L3/L4 extrapolation `72.958 mHa` used in the assessment.  The scalar pair-gas baseline must be
evaluated at the independent HF orbital's constant `J_self = 0.4829836` (N=1200), not at a
Gaussian-orbital `j`.  Interpolating `pair_table.csv` at that `J_self` gives `37.8714 mHa` at
`mu=0` and `35.0557 mHa` at `mu=0.4`; the N=2400 `J_self` changes the `mu=0` value by only
`0.00046 mHa`.  Against the independent reference, the scalar model is `41.4%` of the exact
correlation magnitude and the deficit is `53.5627 mHa`, i.e. `58.6%`.

### Gaussian-basis discrepancy found during the cross-check

The earlier notes quote `E_HF = 2.875255 Eh` for full L2 and full L3, not for all L2-L4.
Direct PySCF RHF evaluation gives:

| Gaussian basis | nao | E_HF (Eh) |
|---|---:|---:|
| full L2 | 86 | 2.8752550027 |
| full L3 | 142 | 2.8752550027 |
| full L4 | 205 | 2.7780143681 |
| reduced L3 | 78 | 2.8754186056 |
| reduced L4 | 105 | 2.7787191409 |

Full L2 and full L3 agree because the shell list adds l=3 (odd f) at L3; the f shell is
parity-inert for the even ground state.  L4 adds the even l=4 (g) shell, which couples through
the anisotropic quadrupole potential and lowers `E_HF` by `97.24 mHa`.  The converged PDE RHF
value is lower still, `2.7261543057 Eh`, about `51.86 mHa` below full L4, so the Gaussian
angular series is not HF-converged either.  The `72.958 mHa` figure is an empirical reduced-basis
L3/L4 extrapolation (reduced L3 correlation `66.830 mHa`, reduced L4 `70.373 mHa`) that the
independent PDE reference supersedes; it is not a converged correlation energy at q=0.2.  The
qualitative anisotropic counterexample is unchanged and strengthened by the independent
reference.

## One-orbital descriptor diagnostics

`aniso_descriptors.py` evaluates from the independent HF orbital:

- the conditional-hole covariance tensor, which for one occupied orbital is the orbital-density
  covariance `C = <r r^T> - <r><r>^T` (independent of the reference point because
  `h(r,r') = |phi(r')|^2`).  By parity and axisymmetry `<r>=0` and the off-diagonal second
  moments vanish, so the computed second moments `C_perp`, `C_z` equal the covariance entries;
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
identity `p=0` holds analytically.  An independent check from numerical density derivatives
`n=phi^2` gives a `rho`-weighted node mean `|p|` of `4.1e-8` (q=1) and `1.15e-6` (q=0.2), and a
volume-weighted (with `dV`) mean `|p|` of `3.4e-8` (q=1) and `3.62e-6` (q=0.2).  `max|p|_fd` in
the table is the maximum over the mask `rho > 1e-6 max(rho)` with the first and last two radial
rows excluded (`2.1e-6` at q=1, `5.3e-5` at q=0.2).  The q=0.2 orbital has strongly anisotropic
covariance and kinetic tensors, confirming that the shape information lost by the scalar `j`
contraction is present in both descriptors.  Normalization quadrature error is below `1e-13`.

## Files

- `aniso_pde.py` — coupled-channel relative solver and independent RHF solver.
- `run_aniso_reference.py` — convergence suite and Gaussian/basis cross-check; outputs
  `aniso_reference_results.json`, `aniso_reference_results.log`.
- `aniso_descriptors.py` — descriptor diagnostics; output `aniso_descriptors_results.json`.
