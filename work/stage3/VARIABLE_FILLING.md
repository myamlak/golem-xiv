# Stage 3 variable-filling reference system

Date: 2026-12-26
Branch: `stage3/active-orbitals`
`program/` is byte-unchanged.

## Frozen definitions and implementation

- Family A: complete graph `K_M`, `M = 2..6`, one orbital per site, `N = 2` electrons,
  singlet, `t = 1`, `U >= 0`.
- Family B: ring `C_M`, `M = 2..6`; `C_2` is the single-bond dimer, `C_3 = K_3`.
- Hamiltonian: `H = -t sum_{i<j,sigma}(c^dag_{i sigma} c_{j sigma} + h.c.)
  + U sum_i n_{i up} n_{i down}`, every unordered pair once, no other terms, `t > 0`.
- Pair coupling and gap: `a = -2t(M-2)` for family A, `D_M = 2t sqrt(M-1)`,
  `Delta_M = U + 2t(M-2)`, `sigma_M = Delta_M/(2D_M) = (U + 2t(M-2))/(4t sqrt(M-1))`,
  `mu_M = (U - 2t(M-2))/2`.
- Grid: 27 values of `u = U/t`: 21 compact points `x = k/20` with `u = x/(1-x)` (`k = 20`
  is the exact `U = infinity` projected row) plus `u = 0.001, 0.01, 0.1, 10, 100, 1000`.
- Outputs: `variable_filling_K.csv` (135 rows), `variable_filling_C.csv` (135 rows),
  `variable_filling_iso_sigma.csv` (45 rows), `variable_filling_ph.csv` (78 finite-`U` rows).
- Source: `variable_filling_reference.h`, self-contained C++17, no external dependencies.
  Build with a C++17 compiler defining `VARIABLE_FILLING_REFERENCE_MAIN`; the delivered
  run used MSVC 14.51 with `/O2 /std:c++17 /EHsc`.

## Anchoring checks against the repository

1. **Stage-2 meaning of `D`.** Confirmed `D_2 = 2t` (restricted orbital gap/coupling),
   not `t`. `program/DFT-TDDFT-proposals.md:230-236` states the two-site hopping-`t`
   restricted orbital gap `Delta = 2t` and exact correlation energy
   `E_c = Delta[1 - sqrt(1 + s0^2/4)]` with `s0 = U/Delta = U/(2t)`. With `D = 2t` and
   `sigma = U/(4t) = s0/2`, the pair form `D f(sigma)` gives the exact dimer energy.
   A direct Hubbard-dimer check in the Stage 2 harness (`h=[[0,-t],[-t,0]]`, on-site `U`)
   gives gap `2t`, exchange `K=U/2`, and `flow_spin` equal to the exact correlation energy
   for `U/t = 1, 2, 4, 8` within `9.5e-9 Eh` (below the stated `1.38e-7` anchoring floor). One naming caveat: `work/stage3/on_atom_pair_reference.py`
   uses its parameter `D = 1` as half the ionic pair cost (pair cost `2D`) and calls the
   coupling `J`; the dimer coupling maps to `J = 2t` there, not to its `D`. No factor-2
   rescaling of the task-4 formulas is needed.

2. **Universal pair form `f(sigma) = sigma - sqrt(1 + sigma^2)`.** Confirmed in substance.
   `program/PHASE2-programs.md` section 2.3 and `program/harness/laws.py` implement the
   spectral function `F` (`f_plus`) and its frequency trace; `program/DFT-TDDFT-proposals.md:230`
   fixes the dimer energy. For a single pair mode with half pair cost `D = 1` and coupling
   `c`, the integrated trace `mode(c)` of `on_atom_pair_reference.py:35` equals
   `1 - sqrt(1 + c^2)`, and with pair cost `Delta` and coupling `D` the analytic pair form
   `a + D f(Delta/(2D))` reproduces the exact two-state ground energy. All 130 finite family-A
   rows agree with the analytic formula to `1.03e-13`; `mode(c)` equality was checked
   numerically. The task-2 Python quadrature has its documented `1.38e-7` floor (and reaches
   `4.9e-7` relative at `u=0.001` on this grid), so the delivered header uses the exact
   analytic `f_pair` rather than the quadrature; this is a numerical-accuracy distinction,
   not a change of `f`.

3. **Task-2 routine signature and sector convention.** On `stage3/active-orbitals`
   (`work/stage3/on_atom_pair_reference.py` at `c2b97a5`):
   - `mode(c)` (line 35) evaluates one pair mode at `D = 1`;
   - `reference_matrix(J, hop, M, D=1.0)` (line 41) builds the `(M+1) x (M+1)` matrix in
     the hole-pair plus `M` particle-pair basis: hole energy `0`, particle diagonal `2D`,
     particle hopping `hop*J`, coupling vector `J` to every particle state;
   - `exact_energy(J, hop, M, D=1.0)` (line 49);
   - `_aligned_modes(Hp, v, tol=1e-10)` (line 53) diagonalises the particle block and aligns
     the coupling vector inside degenerate blocks;
   - `corrected_energy(J, hop, M, D=1.0)` (line 83) uses the aligned modes with midpoint
     `A = B = e/2`.
   The task-4 header does not import or call this Python routine; it uses the analytic
   single-mode fallback of the proposed prescription. Family A is equivalent to it (one
   aligned mode, exact). **Discrepancy to record:** for family B the header uses
   `apf = C[0][0]` and a fixed `Dpf = 2*sqrt(2)*t` for `M > 2`, rather than diagonalising the
   `floor(M/2)`-dimensional covalent block and aligning the coupling as the task-2 routine
   does. Its family-B pair form is therefore the header's stated single-mode approximation,
   not a literal call of the task-2 aligned-mode routine; its errors are reported below,
   without rescaling or tuning.

4. **Programme section 2.4 `Q_A` and `T_A`.** **Protocol-text discrepancy for owner review:**
   `program/PHASE2-programs.md:107-108` writes `T_A = P_AA - P_AA^2` and
   `Q_A = sum_B P_AB P_BB P_BA` without explicitly excluding `B = A`. The harness
   implementation `program/harness/laws.py:210-212` does exclude `B = A`
   (`if b != a: ...`) and computes `T = PA - PA@PA` (the matrix square of the block
   `P_AA`, not `[P - P^2]_AA`); Stage 2 and `fillings()` in the task-4 header follow the
   same exclusion and block-square convention. For the one-orbital-per-site models of this
   task, `P_AA` is scalar and `T_A = p - p^2` agrees with the required element square. The
   `B != A` exclusion is required for the half-filling limit and should be made explicit
   in the programme text.

## Corrections applied to the extracted header

The archived task-4 source required the following minimal fixes before it could build and
pass its own acceptance checks; no physics definition or fitting parameter was changed:

1. `build_H` used `M` without declaring it (`int M = b.M;` added).
2. `Obs::P` was declared two-dimensional but indexed as `P[spin][i][j]`; changed to a
   three-dimensional vector and fixed the `assign` element type.
3. At the `U = infinity` row, the sector check compared the projected energy against the
   `U = 0` sector Hamiltonian, causing a spurious `2t` error; it now compares against the
   projected/covalent sector.
4. At `U = infinity, M = 2`, the ground state is degenerate (singlet/triplet at `E = 0`);
   arbitrary diagonalisation picked a non-spin eigenstate with `<S^2> = 1`. The solver now
   resolves the degenerate ground multiplet by diagonalising `S^2` and takes the `S = 0`
   branch (following the stated exception handling).
5. The `sigma_dimer` column at `U = infinity` printed `0`; it now prints `inf`.
6. The analytic check used `sqrt(Del^2 + 4D^2)`, which overflows at the `U = 1e300`
   sentinel; changed to `std::hypot`. The CHECKS block now also checks `sigma_eff`
   extraction and the uniform `P_AB` symmetry for family A.
7. At `U = infinity` on the ring, `docc = 0` makes the exact pair extraction undefined,
   so `sigma_eff` and `Delta_eff` are printed as NaN (both rings); family A prints the
   analytic `sigma_eff = inf` and `D_eff = 2 sqrt(M-1)`. No acceptance criterion depends on
   the ring infinity extraction columns.

## Acceptance results

`variable_filling_reference.log` records:

```text
CHECKS analytic=1.386e-13 sector=1.350e-13 symmetry=2.026e-15 triplet=1.021e-14
extraction=1.666e-11 PH=2.501e-11 pairformK=1.386e-13 S2=7.870e-29 inflimit=3.553e-14
ACCEPTANCE: PASS
```

Independent audits of the generated tables:

- Row counts: family A 135, family B 135 (270 primary), iso-sigma 45, PH 78.
  **Row-count discrepancy:** the proposed acceptance text asks for 81 PH rows
  (3 even rings times 27 grid values), but its own table specification and the extracted
  header count only the 26 finite-`U` values per ring (78 rows). At `U = infinity`, the
  projected no-double-occupancy basis for `N = 2M-2` on three or more sites is empty, and
  the expected shift `(M-2)U` diverges; the 78 finite PH rows are delivered and the three
  nonexistent infinity rows are not fabricated.
- Family-A limits and symmetries: `P_AB` and `docc` match closed forms to `2e-15`;
  `E_T` matches closed forms to `1.1e-14`; `D_eff` and `sigma_eff` match the analytic
  `2 sqrt(M-1)` and `sigma_M` to `1.7e-11` and `3.8e-13` respectively; iso-sigma points
  match their nine nominal `sigma` values to `1e-13`.
- PH control errors: `M = 2` 0, `M = 4` `1.14e-12`, `M = 6` `2.50e-11`.
- Reproducibility: a second run reproduces all four CSV files byte-for-byte (equal SHA-256).
- Family-A pair-form error: maximum `1.03e-13` over 130 finite rows.
- Family-B pair-form (header's single-mode approximation): maximum error `3.46`,
  mean `1.04`; exact at `M = 2, 3`, nonzero for `M = 4..6`. At `u = 0`, both `M = 4` and
  `M = 6` give `E_pairform = -2*sqrt(2) = -2.828427` against `E_exact = -4` (error
  `1.171573`), matching the proposed text's `U = 0, M = 4` example and also occurring at
  `M = 5, 6`.

## Analysis protocol results

1. **Collapse test (family A).** `max |(E_exact - a)/D - f(sigma)| = 1.50e-14` over the
   finite rows; the pair form reproduces exact diagonalisation to `1.03e-13`.
2. **Filling-factor test.** For family A, `D_eff/M = sqrt(4 nu(1-nu)) = 2 sqrt(M-1)/M`
   exactly at `u = 0` and all finite `u`. For the ring at `u = 0`:
   `M = 4: D_eff/M = 0.507306` against `0.866025`; `M = 6: 0.199718` against `0.745356`;
   at `u = 4`: `0.502226` and `0.193913`. The per-site pair amplitude is therefore not a
   universal function of `nu`.
3. **Correction / no-go test (family A).** For `M = 6`, `C_corr = 0.200000` at `u = 0`,
   `0.641192` at `u = 4`, `2.400563` at `u = 19`, `4.920796` at `u = 1000` (limit `5` from
   the exact `U = infinity` row, where `C_corr` is NaN by design); `M = 2` gives `C_corr = 1`
   within `2e-12` at all finite `u`. The correction depends on `u` as well as `nu`; no pure
   filling factor `g(nu)` can absorb it while keeping the dimer `sigma = u/4`.
4. **`nu_A` diagnostics.** Family A `nu_A_raw(U = infinity)` for `M = 2..6` is
   `0.25, 0.208333, 0.180556, 0.15625, 0.136667`; the particle-hole-symmetrised column is
   `0.5, 0.395833, 0.319444, 0.265625, 0.226667`; at `u = 0` all three fillings equal the
   nominal `1/M`. The raw correlated definition is not particle-hole covariant and its
   exact limits hold only in the idempotent (HF/valence) density-matrix limit, as stated
   in the task-4 definitions.
5. **Verdict on `4 nu(1-nu)`.** Along the maximally connected family `K_M` the energy
   amplitude is exactly `2t sqrt(M-1)` per mode, the half-filling-anchored form balances
   this amplitude, and `C_corr` shows the empty-site shift and alignment enhancement. The
   ring discriminator disagrees strongly with a filling-only reading, so the derivation is
   scoped to the maximally connected family (where coordination is locked to filling) and
   does not establish `4 nu(1-nu)` as universal in `nu` alone; the filling dependence must
   enter through the coupling (empty-site shift and coordination) rather than a pure
   filling factor with the dimer `sigma`.
