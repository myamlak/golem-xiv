# Three foundational DFT problems: proposals, tests and verdicts

> The work programs in `PHASE2-programs.md` contain newer results and replace this document on four points: A's short-range part, B's sharing weights and dynamic correlation, C's orbital choice and sampling, and the comparison of A with many-body dispersion on hydrogen chains.

22 December 2026. Energies of excitation are in eV, total energies in hartree, C6 and polarizabilities in atomic units.

## 0. Summary

All three problems now have a candidate worth continuing. B is new in this version: the earlier B, built on energies of electron pairs, failed its tests and has been replaced. We searched the literature for all three and found no equivalent of A or B. For C we found close relatives, which narrow its claim. We read the two recent preprints closest to A and the supporting information of the paper closest to C. None contains the proposal. A web search cannot prove novelty, so each verdict keeps that condition.

| Problem | Best candidate | Verdict |
|---|---|---|
| A. Dispersion-inclusive functional | Field of zero-point oscillators set by the exchange hole of the Kohn-Sham (KS) determinant | **Pursue only after a novelty check.** No fitted parameter. Mean C6 error 12% for 21 systems, correct growth along hydrogen chains where VV10 fails, dimers bound 14 to 44% too strongly. |
| B. DFT beyond one determinant | Static correlation functional taken from the exactly solvable two-site model | **Pursue only after a novelty check.** Breaks the bonds of N2, H2O, F2 and an H8 chain from one restricted determinant, with a mean error of 7.5 kcal/mol over 25 geometries where restricted HF errs by up to 700. Polar bonds are worse and CO fails, and a matching dynamic correlation term is missing. |
| C. Multiply excited states | Active-space Hamiltonian read from KS energies of rotated determinants | **Pursue only after a novelty check.** Mean error 0.32 eV for five pure double excitations with nothing fitted to excitation data. |

**The idea of A.** The occupied orbitals already say how far each electron's position fluctuates. That one quantity sets both the frequency and the size of an oscillator at every point, and the electric coupling of these oscillators gives dispersion. It supplies the closure that your flux-form proposal (SFR-DFT) left open.

**The idea of B.** LDA borrows its formula from the uniform electron gas because that system is solved exactly. A breaking bond has its own solved system, the two-site Hubbard model. We derive from it one universal function and apply it to the spin response of an ordinary restricted determinant.

**The idea of C.** A density functional assigns an energy to every Slater determinant. The energies of enough determinants fix one, and only one, Hamiltonian with one- and two-electron terms. Diagonalising it gives ground, singly excited and doubly excited states with correct spin.

**What the literature check changed.** For A, the link between fluctuation and polarizability turns out to be Kirkwood's formula of 1932, which a September 2026 preprint uses atom by atom. A's claim is now its local form and the coupled field. For C, two parts are already published. Ligand-field DFT (Atanasov, Daul and Rauzy, 2003) fits a Hamiltonian to KS energies of d-shell determinants. Density-matrix downfolding fits model Hamiltonians to states that are not eigenstates, and de Sousa and Sayfutyarova (2025) applied it to benzene, naphthalene, FeSe and an iron-oxo complex. Their sampled states are active-space wavefunctions, not DFT energies. What remains for C is the combination: KS energies of *rotated* determinants, aimed at double excitations.

**Your decision.** On 22 December you chose to build B and C on one shared idea, KS energies of determinants. C still follows it. B on that idea failed, and you then asked for a different B, which section 3 presents. The two are now independent.

## 1. How the candidates were tested

All calculations are small PySCF probes on a few processor cores; the scripts and logs are in the zip. They are designed to break an idea, not to benchmark it. Molecular geometries are approximate, near-experimental ones, basis sets are small, and each table says which. Reference values come from the literature or from calculations at the same geometry and basis, as stated.

### Directions examined

| Problem | Direction | Origin | Outcome |
|---|---|---|---|
| A | Local functions plus derivative ("backflow") operators as a compact response space | liquid helium | Accurate, but a standard Krylov expansion is as good or better at equal size. Not original. |
| A | Oscillator field set by the exchange hole | localisation theory of insulators; zero-point motion | Developed below. |
| A | Hypernetted-chain closure for the electron pair density | quantum fluids | Good for He and Ne (C6 +1 and -5%), wrong for Ar, Be and Mg (+17, +64%, cut-off dependent). Atoms were treated this way by Campbell, Krotscheck and Pang (1989, 1992). |
| A | Coupled oscillators on localised orbitals | many-body dispersion | Already published as projected oscillator orbitals (Mussard and Ángyán, 2015). |
| B | Spin-response function taken from the solved two-site model | Hubbard model as reference system, in the way LDA uses the uniform gas | Developed below. |
| B | Pair lattice with a Hamiltonian from KS energies | nuclear and ligand-field mappings | N2 works with exact exchange plus LYP, but the same choice leaves F2 unbound by 0.8 eV. No single functional described N2, F2 and HF together. |
| B | Zero-point energy of spin waves on a broken-symmetry determinant | quantum magnets | Exact for weak and for very strong correlation, but overshoots badly where the symmetry breaks. |
| B | The same with a self-consistently weakened interaction | renormalised spin-fluctuation theory | Repairs the middle and loses the strong limit. |
| B | Quantised rotation of a broken-symmetry spin | nuclear collective motion | Fails near the point where the spin symmetry breaks. |
| B | Integrable pairing model as reference | Richardson-Gaudin models | Not computed; an active literature already uses these states in chemistry. |
| C | Active-space Hamiltonian from KS energies | nuclear and ligand-field mappings | Developed below. |
| C | Pairs of interacting TDDFT modes | nuclear multiphonon theory | Close to Tretiak, Chernyak and Mukamel in the 1990s; slow to converge in our Be test. |
| C | Semiclassical quantisation of KS orbits | Bohr-Sommerfeld rule | Wrong by several eV even for Hartree-Fock. |

### The proposals you supplied

| Earlier proposal | Assessment |
|---|---|
| Flux-form local response for dispersion (SFR-DFT) | The field equation is sound, but it is known: it is the determinant of a Poisson-type operator with a position-dependent dielectric function (Rapcewicz and Ashcroft, 1991, and successors). The proposal leaves its coefficients open, and our control shows that this choice decides everything. Proposal A keeps the equation and supplies the coefficients. |
| Local gapped response field for dispersion | Unsound as written. Its local field contains no Coulomb coupling between distant points, so it cannot produce the R^-6 law. |
| Correlator-manifold DFT | Formally a generalised KS scheme (Seidl et al., 1996) with a circuit wavefunction. The circuit is the hard part and is not made cheaper. |
| Number-projected pairing DFT | Projected pairing states are known geminal states, global projection is not size-consistent, and projecting a density functional produces the spurious poles known in nuclear physics (Anguiano et al., 2001; Dobaczewski et al., 2007). |
| Adaptive operator-Krylov response | The first layer reproduces CIS(D)-type doubles, and the recursion itself is standard. Its metric needs higher density matrices. |
| Pair-space excited-state proposal | Its own text reaches a no-go conclusion, and we agree. |

---

## 2. Proposal A

### 2.1 Title
A dispersion-inclusive functional from a field of zero-point oscillators set by the exchange hole

### 2.2 Thesis
How far an electron's position fluctuates in the KS determinant is already known from the occupied orbitals. We use that single quantity twice at every point of the molecule: it fixes how fast the electron cloud oscillates there, and how wide each oscillator is. The oscillators interact through their electric field, and the change in their zero-point energy is the long-range correlation energy. The model has no fitted parameter, uses no empty orbital and needs no atoms-in-molecules partition.

### 2.3 Bottleneck
Dispersion functionals need a local energy gap, meaning the typical frequency at which the density at a point responds. VV10 takes it from the density gradient with a fitted constant. A gradient cannot tell a chain of separate H2 molecules from a metallic chain of evenly spaced atoms, so the calculated dispersion per electron stays constant when it should grow several-fold. The missing information is how delocalised the electrons are, and that is held by the density matrix rather than by the density.

### 2.4 Prior art and novelty firewall

| Method | What it does | Shared | What would be new | Why it is not a relabelling | Where an equivalent could hide |
|---|---|---|---|---|---|
| SFR-DFT (your flux-form proposal) and earlier local dielectric models (Rapcewicz and Ashcroft, 1991) | Correlation energy as the determinant of a Poisson-type operator | The field equation | A definite closure: gap, direction dependence and width from one orbital quantity | SFR-DFT leaves its channel coefficients open; the control in 2.9 shows that the choice decides success or failure | "local dielectric function", "continuum MBD" |
| Projected oscillator orbitals (Mussard and Ángyán, 2015) | RPA with one dipole oscillator set per localised orbital | Position fluctuations of occupied orbitals; no virtual orbitals in the working formulas | A continuous field instead of orbitals chosen by localisation; frequency from the fluctuation alone, with no Fock matrix; smearing | Different unknown, different equation, invariant to orbital rotation | "local RPA", "oscillator orbitals" |
| Exchange-hole dispersion: XDM (Becke and Johnson, 2005, 2007), Ángyán (2007), Heßelmann (2009) | C6 from the exchange hole | The hole as the source of fluctuations | Coupled field; frequency and width from the hole's second moment | XDM uses the hole's dipole, atomic polarizabilities and damping parameters | "second moment of the exchange hole" |
| Kirkwood polarizability (Kirkwood, 1932) and the non-empirical XDM built on it (Price and Otero-de-la-Roza, arXiv 2609.21971) | Static polarizability of a whole atom, α = 4⟨r²⟩²/9N, in place of tabulated values | The same static closure: our local response at zero frequency is this formula applied at one point, with the hole's variance instead of ⟨r²⟩ | Local and direction-dependent use, averaging over the hole, smearing, coupled field, no atoms | Applied locally without our averaging step the formula fails: C6 is 82 to 184% too large (section 2.9). Theirs keeps atomic partitions, pairwise terms and two fitted damping parameters | "local Kirkwood", "Buckingham polarizability" |
| Koide-XDM (Huh, arXiv 2612.09914) | Damping of XDM's pair terms from the unexpanded Coulomb operator, without fitting | No empirical damping | The finite size of each oscillator removes the divergence inside one field equation | Their damping functions come from the hydrogen dimer and act between atom pairs | "charge-overlap damping" |
| Response from the exchange hole (Mussard and Ángyán, 2015, second paper) | Static response with one constant effective energy | Closure on the hole | A position- and direction-dependent frequency, and an energy functional | The authors call a position-dependent energy work in progress, so a follow-up may exist | Later papers of the same group |
| MBD and MBD-NL (2012, 2020) | Coupled atomic oscillators | Zero-point energy of coupled oscillators | No atoms, no polarizability functional, no range-separation parameter | The oscillator density is the electron density itself | "continuum many-body dispersion" |
| Quantum Drude oscillators (Góger et al., 2023) | Atomic oscillators fitted to reference polarizability and C6 | Oscillator width as a physical quantity | Width and frequency from the orbitals | Their input is reference data | "optimised Drude" |
| VV10 (2010) | Pair kernel with a gradient-based gap | Local gap, oscillator strength n(r) | Different gap, and all-order coupling | With VV10's gap the same equations fail | "nonlocal polarizability density" |

Localisation tensors and the quantum metric are established measures of the same fluctuation (Resta and Sorella, 1999). A 2026 preprint resolves the metric by chemical bond and relates it to polarizability, without dispersion. The relation between fluctuation and polarizability is even older: it is Kirkwood's formula of 1932. The novelty claim is therefore neither the fluctuation nor the closure for a whole atom. It is the local form with hole averaging, which makes the closure work at a point, together with the use of the same quantity as the width of the oscillators in one coupled field.

### 2.5 Core construction
Let γ(r,r') be the occupied density matrix and n(r) the density. The mean square position fluctuation per electron at r, resolved by direction a,b, is

    s_ab(r) = (1/4n) ∫ |γ(r,r')|² (r-r')_a (r-r')_b dr'.

It is then averaged once over the exchange hole, which spreads it over the electrons that share an orbital:

    s̄_ab(r) = (1/2n) ∫ |γ(r,r')|² s_ab(r') dr'.

This leaves the total fluctuation ∫ n s unchanged. For a single doubly occupied orbital it makes s̄ the same everywhere, as it must be. A harmonic oscillator with position variance s has frequency 1/(2s) in atomic units, so the frequency matrix and the local response at imaginary frequency iu are

    W(r) = ½ s̄(r)⁻¹,     χ(r,iu) = n(r) [W(r)² + u²]⁻¹.

Each oscillator is not a point: it is a Gaussian cloud of variance σ²(r) = tr s̄(r)/3, its own zero-point spread. Expand the potential in functions P, and let P̃(r) be P averaged over the cloud at r. With

    K_PQ = (1/4π) ∫ ∇P·∇Q dr,     M_PQ(iu) = ∫ ∇P̃·χ(iu)·∇Q̃ dr,

the correlation energy of the field is

    E_field = (1/2π) ∫₀^∞ du Tr[ ln(1 + K⁻¹M) - K⁻¹M ].

The same matrices give the polarizability, and hence C6. The energy functional is exact exchange, plus E_field, plus a short-range correlation term that is not yet built:

    E = E_HF[γ] + E_field[γ] + E_sr[n, s̄].

E_sr should be the uniform-gas correlation energy minus the field energy of a uniform medium with the same density and fluctuation. That construction removes double counting without a damping function. It is a plan, not a result.

### 2.6 Algorithm
1. Compute the occupied orbitals and their dipole and quadrupole matrix elements.
2. Evaluate s on the grid, average it over the hole, and diagonalise a 3 by 3 matrix per point.
3. Build K once. Build M at about ten imaginary frequencies.
4. Obtain the energy from log-determinants and the polarizability from linear solves.

### 2.7 Complexity
For N_g grid points and N_P potential functions, the prototype costs O(N_g N_P²) + O(N_P³) per frequency. There is no sum over occupied-empty pairs, so the total is cubic with a small prefactor. K is a kinetic-energy matrix. In an insulator M also couples only nearby functions, because the clouds are small. Both are then sparse, although the field they describe is long-ranged. This is a reason to expect lower scaling from sparse factorisation, which we have not tested. The number of functions grows linearly with the system, and we claim no rank reduction.

### 2.8 Formal properties
- **Oscillator strength.** χ has the exact high-frequency limit n/u² at every point.
- **Exact case.** For independent electrons filling the lowest level of a harmonic well, W is exactly the well frequency.
- **Long range.** Finite fragments interact as -C6/R⁶ with C6 from their own polarizabilities, and all orders of dipole coupling are included.
- **Additivity.** For closed-shell fragments far apart, γ has no element between them and the energy is additive.
- **Invariance.** The result does not depend on the choice of occupied orbitals or on the axes.
- **Known gap.** In an ideal metal the fluctuation diverges with size. The frequency goes to zero, as it should, but the cloud width also grows and suppresses the coupling. The metallic limit is therefore unproven and may be wrong.

### 2.9 Prototype results
"PBE" and "HF" name the source of the occupied orbitals. Nothing was adjusted in any row.

**C6 for 21 atoms and small molecules** (aug-cc-pVTZ; He, Be, Ne, Mg, Ar, Kr, H2, HF, N2, CO, H2O, NH3, CH4, HCl, H2S, Cl2, CO2, CS2, C2H2, C2H4, C2H6):

| Model | Mean absolute error | Largest error |
|---|---|---|
| This model, PBE orbitals | 12% | 29% |
| This model, HF orbitals | 19% | 40% |
| VV10 polarizability model (one fitted constant; 22 systems, with benzene) | 9.5% | 36% |
| New gap in VV10's own local formula (22 systems) | 8.3% | 30% |

VV10 is as good or better on this everyday set. The non-empirical XDM reports 10.3% on a different set of 1,176 pairs, so accuracy near equilibrium is not where the new model stands out. The two tests below show what the new gap adds and which ingredients are needed.

**C6 of hydrogen chains**, percentage error against coupled Hartree-Fock in the same basis (aug-cc-pVDZ):

| Chain | This model, HF orbitals | This model, PBE orbitals | VV10 model |
|---|---|---|---|
| 1 H2 molecule | -5 | not run at this basis | -13 |
| 4 H2 molecules | -7 | +21 | -16 |
| 8 H2 molecules | -7 | +32 | -21 |
| 4 evenly spaced H atoms | -1 | +19 | -41 |
| 8 evenly spaced H atoms | -9 | +44 | -68 |
| 16 evenly spaced H atoms | -24 | +87 | -88 |

HF orbitals are the consistent input here because the reference is built on them. PBE orbitals are too delocalised, and the model passes that error on.

**Interaction energies** in kcal/mol, counterpoise corrected. The total is exact exchange plus the field, with no short-range correlation:

| Dimer | HF orbitals | PBE orbitals | VV10 functional | Reference |
|---|---|---|---|---|
| Argon, 3.76 Å | -0.33 | -0.51 | not run | -0.28 |
| Methane | -0.62 | -0.67 | -0.49 | -0.53 |
| Ethene | -2.11 | -2.10 | -1.40 | -1.50 |
| Ammonia | -3.76 | -3.81 | -3.62 | -3.17 |
| Water | -5.70 | -5.67 | -5.56 | -5.02 |
| Benzene, stacked | not run | -3.76 | not run | -2.62 |

The basis is def2-TZVPP, except aug-cc-pVTZ for argon and def2-SVP for benzene. Every dimer is bound too strongly, by 14 to 44%. With HF orbitals the argon curve has its minimum between 3.5 and 3.76 Å; the experimental distance is about 3.76 Å.

**What each ingredient does:**

| Change | Effect |
|---|---|
| VV10's gap in place of the new one | C6 errors from +36% (He) to +839% (Be); methane dimer -4.42 kcal/mol |
| No averaging over the exchange hole | C6 too large by 82 to 184% for nine atoms and molecules |
| No smearing | Energy diverges: -72 hartree for neon |
| Cloud variance halved or doubled | Argon dimer total -0.77 or -0.27 kcal/mol with PBE orbitals, against -0.51 |
| Larger potential basis | Argon dimer field energy changes by 0.01 kcal/mol at 3.76 Å |

At 6 Å the argon field energy is -0.0183 kcal/mol, against -0.0168 from the model's own C6 alone. At 8 Å and beyond the Gaussian potential basis is too compact and the interaction is lost. A production version needs potentials with the correct long-range tail.

### 2.10 Competitors
VV10 and MBD are cheaper and more accurate for ordinary molecules today. RPA is the reference for delocalised systems and costs more. The non-empirical XDM needs no polarizability data and is accurate for molecular crystals, but its authors note that a sum of atomic polarizabilities cannot follow the superlinear growth along conjugated chains. The niche to aim at lies there and between the other methods: conjugated chains, small-gap molecules, clusters and layered systems, where pairwise gradient-based models fail. MBD was not run here because its library did not build, and it must be the first competitor in any follow-up.

### 2.11 Failure modes and kill criteria
- **Overbinding.** Adding ordinary short-range correlation would normally bind the dimers further. Stop if a parameter-free E_sr leaves the mean error on the S22 dimers above 15%.
- **Dependence on orbitals.** Stop if no single, self-consistent orbital choice works for both molecules and chains.
- **Metals.** Stop claiming universality if the interaction between two metallic chains or sheets does not follow RPA at long distance.
- **MBD already suffices.** Stop if MBD-NL matches the model on the hydrogen chains and polyenes.
- **Prior art.** Stop if a local, hole-averaged form of the closure is found in the work listed in section 7.

### 2.12 Judgement
**Pursue only after a novelty check.** The two preprints that worried us most have now been read, and neither contains the proposal. One of them showed that the static closure is Kirkwood's, which narrows the claim. Scores: originality 7 (provisional), soundness 6, viability 7, universality 6, clarity 8; weighted 6.8.

*First-paper claim, if the check passes:* "A local, hole-averaged form of Kirkwood's closure fixes both the frequency and the width of a continuous oscillator field, and gives C6 coefficients and noncovalent binding from occupied orbitals alone, without parameters, including the growth of dispersion with delocalisation."

*Go decision:* E_sr built, then S22 and polyenes up to about 20 carbons against RPA and MBD-NL. That is a few weeks of work with the scripts supplied.

---

## 3. Proposal B

### 3.1 Title
Static correlation from an exactly solvable two-site reference: a spin-response functional of the restricted determinant

### 3.2 Thesis
LDA takes its formula from the uniform electron gas because that system can be solved exactly. The uniform gas knows nothing about a breaking bond, so we take the formula for static correlation from the smallest system that does: the two-site Hubbard model, whose exact energy fits on one line. The formula acts on the spin response of an ordinary restricted KS determinant. It breaks no symmetry, uses no configuration interaction and has no parameter fitted to molecules.

### 3.3 Bottleneck
When a bond stretches, the restricted determinant keeps half of its weight on ionic structures that should disappear. The signal of this failure is in the determinant's own spin response, which diverges as the bond breaks. Perturbation theory and RPA-type sums break down exactly there. What is needed is a rule that turns a diverging response into the correct finite energy, and a way to recognise which orbitals are shared between atoms and which are inert lone pairs.

### 3.4 Prior art and novelty firewall

| Method | What it does | Shared | What would be new | Why it is not a relabelling | Where an equivalent could hide |
|---|---|---|---|---|---|
| Power-series kernel (Erhard, Bleiziffer and Görling, 2016) | Correlation energy as a function of response eigenvalues; dissociates N2 | Function of response eigenvalues, no symmetry breaking | Spin channel; function derived from an exactly solved model; sharing weights | Theirs has three coefficients fitted to 24 reaction energies and works in the density channel | "correlation kernel approximation" |
| σ-functionals (Görling and co-workers; scaled version 2022) | Fitted or gas-derived function of RPA eigenvalues | Form ∫ Σ F(σ) | Same three points | Built for normal reaction energies; no two-site reference found | "strong-correlation σ-functional" |
| Static correlation in RPA (Fuchs et al., 2005) | Shows that RPA dissociates H2 with an artificial barrier | Restricted reference | Finite and accurate at all bond lengths for the two-site system | Plain transverse RPA has no real energy past the instability | "RPA+", "RPA with exchange kernel" |
| Hubbard dimer as a test case (Carrascal et al., 2015) | Exact density functional of the dimer | The reference system | Use as the source of a functional for molecules | They study the dimer itself | "dimer functional", "LDA from the Hubbard model" |
| Strong-correlation functionals (Becke, 2013) and interaction-strength interpolation (Seidl et al., 2000) | Real-space models or interpolation between two limits | Same aim, single determinant | Response-based and size-consistent by construction | Their inputs are energy densities | "B13", "ISI" |
| Natural orbital functionals (Piris, 2021), geminals and pair coupled cluster | Pairing energies for each electron pair | Restricted, polynomial, no determinant expansion | No pairing scheme, no orbital-by-orbital optimisation of pairs | The unknown is the KS determinant | "GNOF", "seniority zero" |
| Gutzwiller and slave-particle DFT | Reduces ionic weight on atoms | Same physics | No local many-body problem to solve | Closed formula in response eigenvalues | "Gutzwiller DFT molecules" |

We found no method that uses the two-site model as the reference system of a response functional. The search was limited to the web, and σ-functional papers from 2023 onward were not all read.

### 3.5 Core construction
**The reference system.** Two sites with hopping t and on-site repulsion U have the restricted orbital gap Δ = 2t. The exact correlation energy relative to the restricted determinant is

    E_c = Δ [ 1 - √(1 + s₀²/4) ],     s₀ = U/Δ.

The spin response of the determinant at imaginary frequency iω, multiplied by the interaction, has the single eigenvalue σ(ω) = s₀ Δ²/(Δ² + ω²). We demand that a universal function F give the exact energy for every U:

    ∫_{-∞}^{∞} (dω/2π) F(σ(ω)) = Δ [ 1 - √(1 + s₀²/4) ].

This fixes F completely:

    F(σ) = -2√π Σ_{k≥1} binom(½,k) (σ²/4)^k Γ(2k)/Γ(2k-½),

continued analytically as a hypergeometric function. For small σ it is -σ²/2, the second-order energy. For large σ it approaches -σ, which removes the spurious ionic energy.

**A molecule.** Let i, j be occupied and a, b empty KS orbitals, with real orbitals and gaps D_{ia,jb} from a local potential. The spin-flip interaction is K_{ia,jb} = (ib|ja). Define

    σ_n(ω) = eigenvalues of [2D/(D²+ω²)]^{1/2} K̃ [2D/(D²+ω²)]^{1/2},
    E_static = ∫ (dω/2π) Σ_n sign(σ_n) F(|σ_n|).

The sign rule for negative σ is a choice. We compared three rules on N2, and only this one gives the correct energy of separated atoms with several unpaired electrons. The prototype takes D from one evaluation of the PBE exchange potential on the HF density.

**Sharing weights.** For atom A let S^A be the occupied-orbital overlap restricted to that atom, and V^A the same for the empty orbitals. Define W_o = Σ_A min(S^A, 1 - S^A) and W_v = Σ_A min(V^A, 1 - V^A), where the minimum acts on eigenvalues. Then K̃ = (W_o⊗W_v)^{1/2} K (W_o⊗W_v)^{1/2}. An evenly shared bond has weight 1, and a lone pair or a function localised on one atom has weight 0.

The total energy is E = E_HF[Φ] + E_static[Φ] + E_dyn, where E_dyn is a dynamic correlation functional that must not count static correlation again.

### 3.6 Algorithm
1. Obtain a restricted determinant and one local KS potential from its density.
2. Compute atomic overlaps in intrinsic atomic orbitals and form the two weight matrices.
3. Build or apply K̃, find the eigenvalues at each frequency and sum F.
4. For polar bonds, minimise the total energy with respect to the orbitals.

### 3.7 Complexity
Let N be the system size, with N_o occupied and N_v empty orbitals. The prototype diagonalises matrices of dimension N_o N_v and scales as N⁶. This is polynomial, but not competitive. The sum of F over eigenvalues can instead be estimated with Lanczos steps that only apply K̃ to a vector, which costs N⁴ with density fitting. The weights also remove all functions that are not shared, so the effective space is the valence space. No step grows exponentially with the number of broken bonds. We have not implemented the fast version.

### 3.8 Formal properties
- **Exact reference.** The two-site model is exact at every U.
- **Separated atoms.** In a minimal valence space the total tends to the energy of high-spin atoms, including Hund's exchange. This follows from the trace of K̃ and is confirmed numerically for N2 to 0.1 kcal/mol at 5 Å.
- **Size consistency.** Verified for pairs of distant stretched molecules to 0.0002 kcal/mol.
- **Orbital invariance.** The result does not change if occupied orbitals are mixed among themselves, or empty ones among themselves.
- **Spin.** The reference is a singlet and stays one.
- **Not guaranteed.** The energy is not a variational bound. The sign rule for negative eigenvalues is chosen to reproduce the separated-atom limit, and the second-order energy is then no longer exact in those channels.

### 3.9 Prototype results
**Hubbard models.** Error per site in units of the hopping t, half filling. Only the two-site system was used to define F:

| System | U | Restricted | Broken symmetry | New functional |
|---|---|---|---|---|
| 8-site chain | 2 | 0.089 | 0.077 | 0.004 |
| 8-site chain | 4 | 0.340 | 0.116 | 0.037 |
| 8-site chain | 10 | 1.557 | 0.073 | 0.206 |
| 6-site ladder | 4 | 0.327 | 0.327 | 0.042 |
| 6-site ring | 4 | 0.278 | 0.139 | 0.032 |

These rows were run before the sharing weights were added; for the chain the weights change nothing. Away from half filling the weights reduce the restricted error by only about 15 to 60% for U up to 10.

**Bond breaking**, STO-3G, error against full CI with frozen core, in kcal/mol. No parameter was fitted:

| System | Distances (Å) | New functional | Restricted HF |
|---|---|---|---|
| N2 | 1.1, 1.4, 1.7, 2.0, 2.5, 3.5, 5.0 | 22, 2, -26, -30, -13, -1, 0 | 99 to 696 |
| H2O, both bonds | 0.96, 1.4, 1.8, 2.4, 3.5 | 15, 10, -1, -8, 3 | 31 to 430 |
| H8 chain | 0.8, 1.2, 1.6, 2.0, 3.0 | 7, -3, -2, 6, 2 | 59 to 695 |
| F2 | 1.3, 1.42, 1.7, 2.0, 3.0, 5.0 | 4, 1, -5, -6, 38, 0 | 38 to 279 |
| C2 | 1.24, 1.6, 2.0, 2.8 | 9, 46, 39, 25 | 99 to 338 |

Three molecules do worse. Stretched HF errs by 9 to 28 kcal/mol, LiH (6-31G) by 12 to 68, and CO by 77 to 175. H2 in cc-pVDZ stays within 9 kcal/mol up to 3 Å, but at 5 Å the fixed potential gives a slightly negative gap and the static term vanishes. Broken-symmetry HF for N2 is exact at long distance and in error by 99, 91, 46 and 15 at the first four distances.

**N2 in cc-pVTZ**, exact exchange plus the static term, energies in eV relative to two atoms:

| Distance (Å) | 1.1 | 1.4 | 1.8 | 2.4 | 4.0 |
|---|---|---|---|---|---|
| Restricted HF | -4.9 | 0.4 | 8.8 | 16.9 | 24.4 |
| HF + static term | -8.0 | -5.6 | -2.8 | -1.5 | 0.1 |
| NEVPT2 (cc-pVDZ, relative to 4 Å) | -8.7 | -5.9 | -1.6 | -0.1 | 0.0 |

**Which ingredient matters.** Mean absolute error in kcal/mol over 25 geometries of N2, H2O, H8, F2 (up to 2 Å) and H2, STO-3G. This set excludes the difficult cases named above, so it compares variants and is not a measure of overall accuracy:

| Variant | Mean error | Largest error |
|---|---|---|
| Exact two-site function, sharing weights | 7.5 | 30 |
| Simple rational function with the same two limits | 46 | 138 |
| Large-σ limit only | 169 | 506 |
| Exact two-site function, no sharing weights | 21 | 70 |

**Bond energies**, cc-pVTZ, kcal/mol, HF orbitals, dynamic correlation from LYP. Reference atomisation energies are quoted from memory:

| Molecule | HF + LYP | HF + LYP + static | Reference |
|---|---|---|---|
| H2 | 108 | 121 | 110 |
| LiH | 56 | 56 | 58 |
| HF | 122 | 123 | 141 |
| H2O | 207 | 211 | 233 |
| N2 | 176 | 247 | 229 |
| F2 | -17 | 30 | 39 |
| CO | 217 | 222 | 259 |
| CH4 | 413 | 443 | 419 |
| C2H2 | 373 | 444 | 405 |
| O3 | 5 | 51 | 148 |

The mean absolute error falls from 38 to 28 kcal/mol. The gain is large for F2, N2 and O3, and C-H bonds become worse because LYP and the static term overlap there.

**Other tests.** Ethylene twisted by 85° costs 3.1 eV, against about 3.3 eV for 90° from NEVPT2; at exactly 90° the restricted reference is degenerate and the method fails. For an H4 rectangle in cc-pVDZ the error is 4 to 20 kcal/mol, largest at the square, where restricted HF errs by 93. For stretched HF (STO-3G) and LiH (6-31G), letting a one-parameter field adjust the orbitals reduces the error at 2.0 Å from 10 to -4 and at 5 Å from 50 to 6 kcal/mol.

**Calculation plan.** Each step costs days, not months, and each can end the project.
1. Make the orbitals self-consistent and repeat CO, HF and LiH.
2. Replace LYP by a dynamic correlation functional that vanishes for separated open-shell atoms, and repeat N2 and the ten bond energies.
3. Compare N2, F2, CO, H2O and C2H4 curves in cc-pVTZ with multireference results and with the power-series functional.
4. Implement the matrix-free evaluation and run hydrogen and acene chains against density-matrix renormalisation.

### 3.10 Competitors
CASSCF-based methods are more accurate but need a chosen active space and grow exponentially with it. Görling's power-series functional is the closest rival: it describes N2 dissociation well at N⁵ cost and is far better for ordinary thermochemistry today. Natural orbital functionals also break several bonds at polynomial cost. The advantage to prove is a parameter-free static term that can be added to a semilocal functional and needs no choice of active space or pairs.

### 3.11 Failure modes and kill criteria
- **Double counting.** LYP evaluated on the restricted density overbinds separated N atoms by 1.5 eV. Stop if no parameter-free dynamic functional removes this.
- **Polar bonds.** CO fails with fixed orbitals: the error stays above 70 kcal/mol at every distance. Stop if full self-consistency does not repair it.
- **Atoms in the definition.** The weights need atomic projections. Stop if results depend strongly on how atoms are defined.
- **Very strong correlation and doping.** Errors grow for U ≥ 10t and away from half filling.
- **Degenerate references.** C2, square H4 and 90° ethylene need a better starting determinant.

### 3.12 Judgement
**Pursue only after a novelty check.** Scores: originality 8 (provisional), soundness 6, viability 7, universality 6, clarity 8; weighted 7.1.

*First-paper claim, if the check passes:* "A static correlation functional derived from the exactly solvable two-site model breaks multiple bonds from a restricted determinant, without symmetry breaking, configuration interaction or parameters fitted to molecules."

*Go decision:* steps 1 and 2 of the plan. If CO is repaired and the atomic limit of N2 survives with dynamic correlation included, the rest is a normal benchmark study.

---

## 4. Proposal C

### 4.1 Title
Doubly excited and mixed states from an active-space Hamiltonian determined by KS energies of rotated determinants

### 4.2 Thesis
Adiabatic TDDFT describes small oscillations about one determinant and has no double excitations. The same density functional, however, also gives the energies of determinants far from the ground state. A finite set of these energies fixes a complete one- and two-electron Hamiltonian for a few active orbitals. Its eigenstates contain single, double and higher excitations together, with their mixing, and with correct spin.

### 4.3 Bottleneck
The missing information is the energy cost and the coupling of simultaneous excitations. Dressed TDDFT inserts them state by state. Methods with explicit doubles pay for the full doubles space. The irreducible part is small: the interactions among a few active orbitals, screened by all the others.

### 4.4 Prior art and novelty firewall

| Method | What it does | Shared | What changes | Why it is not trivial | Where an equivalent could hide |
|---|---|---|---|---|---|
| Ligand-field DFT (2003 onward) | Fits KS energies of unrotated d- and f-shell determinants, then diagonalises | The central step | Rotated determinants, general orbitals, screening | Unrotated determinants cannot fix the elements that mix singles and doubles (section 4.9) | "LFDFT extension", "non-empirical CI from DFT" |
| DFT/MRCI (Grimme and Waletzke, 1999) | CI with KS orbitals and fitted damping of integrals | CI on KS input | No fitted scaling parameters | Matrix elements come from the functional | "DFT/MRCI redesigned" |
| Dressed TDDFT (Maitra et al., 2004; Taylor and Maitra, arXiv 2611.33377) | Adds a chosen double excitation to the response | Same target | No double excitation is selected | Several roots in one diagonalisation | "undownfolded dressed TDDFT" |
| Particle-particle RPA (Yu et al., 2025) | Adds two electrons to an (N-2)-electron reference | Doubles at low cost | N-electron reference; excitations from several occupied orbitals | Different space | "pp-RPA active space" |
| TDDFT with one double (Athavale, Teh and Subotnik) | Adds one optimised double excitation | Functional-based doubles | Full active space, no optimised single double | Couplings are determined, not modelled | "TDDFT-1D" |
| State-by-state orbital optimisation (Hait and Head-Gordon, 2021) | Self-consistent excited determinants | KS energies of excited determinants | All states at once, with mixing | Handles states with no dominant determinant | "ΔSCF non-orthogonal CI" |
| Density-matrix downfolding (Changlani et al., 2015; Zheng et al., 2018; Chang, Joshi and Wagner, 2024; de Sousa and Sayfutyarova, 2025) | Fits a model Hamiltonian to energies and density matrices of sampled states, including states that are not eigenstates | Regression from non-eigenstates to a Hamiltonian, for molecules too | The energy comes from a density functional; the sampled states are single determinants chosen so that the fit is unique; the aim is double excitations | A functional has no energy for correlated states, so sampling must be restricted to determinants, and it must be shown that these suffice | Main text of the 2025 paper. We read its abstract and supporting information, which describe configuration-interaction states in an active space (CASCI), with DFT used only to make starting orbitals |

### 4.5 Core construction
Choose k active orbitals with N_a electrons; keep the others in the reference determinant. For a determinant Φ with active density matrices D↑ and D↓, let D = D↑ + D↓. A spin-free Hamiltonian with parameters E₀, h and g has the expectation value

    E(Φ) = E₀ + Σ_pq h_pq D_pq + ½ Σ_pqrs g_pqrs [ D_pq D_rs - Σ_σ D^σ_ps D^σ_rq ].

**Uniqueness.** Determinants are generalised coherent states of the orbital rotation group. For such states an operator is determined by its diagonal expectation values, a property established by Berezin and used by Simon (1980). The parameters are therefore fixed by the energies, apart from the trivial freedom of shifting terms between h and g at fixed electron number. We confirmed this for real orbitals: random determinants with Hartree-Fock energies reproduce a direct active-space calculation to 10⁻¹² eV for HNO and a distorted H4.

**Projection.** For an approximate functional E_KS(Φ) is not exactly of this form. We fit it by least squares over random rotated determinants. The remaining misfit measures how far the functional is from any two-body Hamiltonian, and serves as a diagnostic.

**Screening.** When the active electrons move, the inactive ones relax. Let u(Φ) be the change of the inactive occupied-virtual KS matrix and M the KS orbital Hessian of the inactive space. Second-order relaxation adds, for charge and spin changes separately, a term proportional to -uᵀM⁻¹u. This is the same response matrix as in static TDDFT. It is quadratic in D, so it enters the same fit.

### 4.6 Algorithm
1. Ground-state KS calculation.
2. A few singlet and triplet states in the Tamm-Dancoff approximation. Their averaged natural transition orbitals above a fixed weight (0.12) define the active space.
3. Solve the static response equations for the active orbital products.
4. Evaluate non-self-consistent KS energies of 700 to 4000 random active determinants.
5. Fit, diagonalise, and assign spin and excitation rank.

### 4.7 Complexity
The fit has about k⁴/8 parameters: 66 for k = 4 and 253 for k = 6, and about 700 for k = 8. Each energy costs O(N_g k²) for N_g grid points once orbital products are stored. Screening needs about k²/2 static response solutions, each comparable to one TDDFT iteration sequence. Memory is O(N_g k²). No molecular doubles space appears.

The final diagonalisation grows exponentially with k and is trivial up to about k = 10. The method is therefore suited to a fixed number of low states of one chromophore. It is not a route to many coupled chromophores without replacing that step, and this is the honest answer to the "no hidden CI" requirement.

### 4.8 Formal properties
The result is a DFT-based excited-state Hamiltonian method, neither response theory nor a new functional. It gives the exact active-space CI for the Hartree-Fock functional, pure spin states, and a balanced ground state. It avoids off-diagonal functional kernels and their spurious poles. Double counting is not removed by proof; it is limited because each KS energy refers to a single determinant. Point-group symmetry can be used by sampling symmetry-related determinants together, which qcx's Abelian subgroups would support. Forces need derivatives of the fit and the response equations; both are linear problems. Size consistency holds only if the active space sits on one fragment. With active orbitals spread over two distant stretched H2 molecules the result differed from twice one molecule by 0.4 eV with LC-BLYP.

### 4.9 Prototype results
**Five pure double excitations**, automatic active space, screening included. Basis def2-TZVP for HNO and CH2O and def2-SVP for the others.

| Molecule | LC-BLYP | PBE0 | PBE | Best estimate (2024) | NEVPT2, same geometry and basis |
|---|---|---|---|---|---|
| HNO | 4.02 | 4.53 | 4.42 | 4.33 | 4.27 |
| CH2O | 10.79 | 10.86 | 11.11 | 10.43 | 10.96 |
| Ethylene | 13.24 | 13.23 | 12.66 | 12.90 | not obtained |
| Cyclobutadiene | 4.45 | 4.48 | 4.11 | 4.04 | 4.19 |
| Glyoxal | 5.35 | 5.01 | 4.70 | 5.50 | 5.59 |
| **Mean absolute error against best estimate** | **0.32** | **0.38** | **0.38** | | |

**Controls on the same five states.**

| Variant | Mean absolute error |
|---|---|
| Hartree-Fock energies, no screening (plain active-space CI) | 1.72 |
| Hartree-Fock energies with screening | 1.02 |
| LC-BLYP energies, no screening | 0.99 |
| LC-BLYP energies with screening | 0.32 |
| Exact exchange + LYP with screening | 0.94 |

Both ingredients are needed. Exact exchange with LYP is a poor choice here.

**Mixed states in polyenes**, full π active space chosen by hand, 6-31G, LC-BLYP, model geometries, one random sample.

| Dark 2Ag state | Rotated determinants | Unrotated only | Best estimate |
|---|---|---|---|
| Butadiene | 6.60, doubles weight 0.45 | no mixed state below 9.5 eV | 6.52 |
| Hexatriene | 5.45, doubles weight 0.51 | no mixed state among the lowest eight | 5.44 |

This is the clearest evidence for what rotated determinants add over ligand-field DFT. For the symmetric molecules in the first table, unrotated determinants give the same double excitations.

**Known weaknesses.**
- The automatic choice of orbitals fails for butadiene: it gives 7.1 eV or higher instead of 6.3 to 6.6.
- The bright ππ* states are too high, for example 5.94 eV in hexatriene, and in ethylene about 8.6 to 8.7 eV.
- In butadiene the def2-SVP result is 6.30 eV, so basis changes matter at the 0.3 eV level. Random sampling adds up to 0.1 eV.
- Beryllium gives 7.8 to 7.9 eV with LC-BLYP against a best estimate of 7.15. NEVPT2 in the same basis gives 7.97, so the basis is part of this error.

**Calculation plan.**

| Step | Systems | Pass criterion |
|---|---|---|
| 1. Literature check | Section 7, items 4 to 6 | No earlier use of KS energies of rotated determinants |
| 2. Deterministic sampling | Existing seven molecules | Sampling error below 0.02 eV |
| 3. Automatic orbital space | Butadiene, hexatriene, octatetraene | Same 2Ag as the full π space within 0.1 eV |
| 4. Benchmark | The 2024 double-excitation set, its geometries, aug-cc-pVTZ | Mean error at most 0.3 eV for pure and mixed states |
| 5. Two fragments | Chromophore plus distant molecule; two distant ethylenes | Excitation energies unchanged within 0.02 eV |

Steps 2 and 3 are small enough for PySCF. Step 4 would benefit from qcx's grid and response code.

### 4.10 Competitors
Particle-particle RPA with B3LYP is the strongest competitor. From its published values (Yu et al., 2025), its mean error on the same five states is 0.17 eV, better than ours, and it also gives butadiene at 6.48 eV. It describes only excitations out of the two highest electrons of the reference. Our case must rest on excitations from several occupied orbitals, multireference ground states and one consistent spectrum. That case has not yet been shown.

### 4.11 Failure modes and kill criteria
Stop if ligand-field DFT, density-matrix downfolding or a related method already uses KS energies of rotated determinants; if step 3 needs manual orbital choices; if step 4 is not better than particle-particle RPA for any identifiable class of states; or if step 5 fails.

### 4.12 Judgement
**Pursue only after a novelty check.** Scores: originality 7 (provisional), soundness 6, viability 7, universality 6, clarity 9; weighted 6.9. The originality score is the weakest of the three. Fitting a Hamiltonian to non-eigenstates is published for molecules, and so is fitting one to KS determinant energies. If either literature already combines rotated determinants with a density functional, originality falls below 7 and the verdict becomes "Do not pursue". First-paper claim: "KS energies of rotated determinants define an active-space Hamiltonian that describes mixed single and double excitations without fitted parameters or selected configurations."

---

## 5. Cross-problem synthesis

The three proposals share a principle, not a formula. Each reads from the KS determinant a piece of information that semilocal functionals discard, and each passes it through a small system that can be solved exactly.

| Proposal | What is read from the determinant | Solved system |
|---|---|---|
| A | How far each electron's position fluctuates | Harmonic oscillator |
| B | How strongly the spins respond, and which orbitals are shared between atoms | Two-site Hubbard model |
| C | Energies of rotated determinants | Few-orbital Hamiltonian |

A and B can become one functional. A describes slow charge fluctuations at long range, and B describes spin fluctuations within a bond. Both are functions of the occupied orbitals added to exact exchange, both have the form of a frequency integral over a response, and both lack the same third part: a short-range dynamic correlation term that does not count anything twice. In A its absence limits the binding energies, and in B it spoils the separated-atom limit when LYP is used. One well-designed term could serve both, so this is the most valuable single piece of follow-up work. We have not tested A and B together. The lone pairs that dominate dispersion have small weights in B, which suggests little overlap, but this is an expectation.

C remains separate. It needs approximate exchange at short range, while A and B need exact exchange. Its present form is a method for spectra of small chromophores, and forcing it into the same functional would weaken it.

## 6. Decision table and next step

Weights: originality 30%, soundness 20%, viability 25%, universality 15%, clarity 10%. A candidate below 7 in originality or viability cannot be recommended.

| Rank | Candidate | Originality | Soundness | Viability | Universality | Clarity | Total | Verdict |
|---|---|---|---|---|---|---|---|---|
| 1 | B: two-site spin-response functional | 8* | 6 | 7 | 6 | 8 | 7.1 | Pursue only after a novelty check |
| 2 | A: exchange-hole oscillator field | 7* | 6 | 7 | 6 | 8 | 6.8 | Pursue only after a novelty check |
| 3 | C: Hamiltonian from rotated determinants | 7* | 6 | 7 | 6 | 9 | 6.9 | Pursue only after a novelty check |
| 4 | B: pair lattice | 6 | 5 | 6 | 4 | 8 | 5.7 | Do not pursue in present form |
| 5 | A: hypernetted-chain functional | 7 | 5 | 3 | 4 | 8 | 5.3 | Do not pursue |
| 6 | A: backflow response space | 4 | 7 | 7 | 6 | 9 | 6.2 | Do not pursue: Krylov is as good |
| 7 | C: interacting TDDFT modes | 5 | 6 | 5 | 6 | 7 | 5.6 | Do not pursue |
| 8 | B: quantised spin rotation | 6 | 4 | 6 | 3 | 8 | 5.4 | Do not pursue |
| 9 | C: semiclassical orbits | 7 | 2 | 4 | 3 | 8 | 4.8 | Do not pursue |

*Provisional. Rank follows originality and viability together, as the brief asks, so it does not follow the total in every row. A stands above C because C's originality rests on a narrower claim. The two spin-wave variants of B were stopped at the model stage and are not scored.

**Recommended next step.** Start with B. Its first two steps, self-consistent orbitals and a matching dynamic correlation term, take little code and decide quickly whether CO and the N2 atomic limit can be repaired. The second step also supplies what A needs. Before starting, read the papers on response functionals named in question 1 below. For A and C, an expert's answer to questions 4, 7 and 8 is worth more than further web searching.

## 7. Novelty questions for an expert

1. (B) Has the Hubbard dimer, or any other solved lattice model, been used to derive a σ-functional or a power-series correlation kernel? Groups: Görling, Fauser, Trushin, Erhard.
2. (B) Is there a transverse, or spin-flip, version of these functionals for restricted determinants?
3. (B) Have atomic overlap eigenvalues been used to separate shared orbitals from lone pairs in a correlation functional? Natural orbital and embedding theories are the likely places.
4. (C) Has density-matrix downfolding ever been driven by KS energies of determinants instead of correlated wavefunctions? The versions we found use quantum Monte Carlo or active-space wavefunctions. Groups: Wagner, Sayfutyarova.
5. (C) Has any ligand-field DFT work used rotated or hybridised orbitals to fix off-diagonal two-electron elements? Groups: Daul, Atanasov, Ramanantoanina, Zbiri. The papers we read do not.
6. (C) Do DFT/MRCI, multistate DFT or the spin-restricted ensemble method (Filatov and Shaik, 1999) contain an equivalent projection under another name?
7. (A) Has Kirkwood's or Buckingham's polarizability formula been used locally, point by point, with the exchange hole's variance, in any van der Waals functional? The two 2026 preprints we read do not do this.
8. (A) Did Mussard, Ángyán or co-workers publish the position-dependent effective excitation energy that their 2015 paper calls work in progress? We found no follow-up.
9. (A) Does any continuum version of many-body dispersion set the oscillator width by its zero-point spread? The groups of Tkatchenko, Hermann and Ambrosetti would know.

## 8. Limits of this study

The searches were web searches, and many papers were read only as abstracts or in part. The absence of a hit is not evidence of priority; the ligand-field precedent itself appeared only after several searches had missed it. The probes use small bases and few molecules. For B, most bond-breaking tests use a minimal basis, where dynamic correlation is small, and the orbitals are not self-consistent. The rule for negative response eigenvalues was selected after comparing three rules on N2, so N2 is not an independent test of that rule. For C, the hexatriene result is a single case until repeated. For A, molecular reference C6 values are standard literature numbers quoted from memory, and the dimer references are the S22 values distributed with the ASE package. All A energies were computed from fixed PBE or HF orbitals, not self-consistently, and only for closed shells.

## 9. Bibliography

DOIs in this first list were checked against publisher records through Crossref.

- Alhassid, Bertsch, Fang, Sabbey, Phys. Rev. C 74, 034301 (2006). https://doi.org/10.1103/physrevc.74.034301
- Anguiano, Egido, Robledo, Nucl. Phys. A 696, 467 (2001). https://doi.org/10.1016/s0375-9474(01)01219-2
- Ángyán, J. Chem. Phys. 127 (2007). https://doi.org/10.1063/1.2749512
- Atanasov, Daul, Rauzy, Chem. Phys. Lett. 367, 737 (2003). https://doi.org/10.1016/s0009-2614(02)01762-1
- Atanasov, Daul, Rauzy, Struct. Bond. 106, 97 (2004). https://doi.org/10.1007/b11308
- Ayati, Burton, Bultinck, De Baerdemacker, J. Chem. Phys. 163 (2025). https://doi.org/10.1063/5.0275507
- Becke, J. Chem. Phys. 138 (2013). https://doi.org/10.1063/1.4790598
- Becke, Johnson, J. Chem. Phys. 122 (2005). https://doi.org/10.1063/1.1884601
- Becke, Johnson, J. Chem. Phys. 127 (2007). https://doi.org/10.1063/1.2795701
- Borel, Daul, J. Mol. Struct. THEOCHEM 762, 93 (2006). https://doi.org/10.1016/j.theochem.2005.09.023
- Campbell, Krotscheck, Pang, Phys. Rep. 223, 1 (1992). https://doi.org/10.1016/0370-1573(92)90119-k
- Carrascal, Ferrer, Smith, Burke, J. Phys.: Condens. Matter 27, 393001 (2015). https://doi.org/10.1088/0953-8984/27/39/393001
- Chang, Joshi, Wagner, Phys. Rev. B 110, 195103 (2024). https://doi.org/10.1103/physrevb.110.195103
- Changlani, Zheng, Wagner, J. Chem. Phys. 143 (2015). https://doi.org/10.1063/1.4927664
- Derevianko, Porsev, Babb, At. Data Nucl. Data Tables 96, 323 (2010). https://doi.org/10.1016/j.adt.2009.12.002
- Dharma-wardana, Perrot, Phys. Rev. Lett. 84, 959 (2000). https://doi.org/10.1103/physrevlett.84.959
- Dion, Rydberg, Schröder, Langreth, Lundqvist, Phys. Rev. Lett. 92, 246401 (2004). https://doi.org/10.1103/physrevlett.92.246401
- Dobaczewski, Stoitsov, Nazarewicz, Reinhard, Phys. Rev. C 76, 054315 (2007). https://doi.org/10.1103/physrevc.76.054315
- Erhard, Bleiziffer, Görling, Phys. Rev. Lett. 117, 143002 (2016). https://doi.org/10.1103/physrevlett.117.143002
- Erhard, Fauser, Trushin, Görling, J. Chem. Phys. 157 (2022). https://doi.org/10.1063/5.0101641
- Filatov, Shaik, Chem. Phys. Lett. 304, 429 (1999). https://doi.org/10.1016/s0009-2614(99)00336-x
- Fuchs, Niquet, Gonze, Burke, J. Chem. Phys. 122 (2005). https://doi.org/10.1063/1.1858371
- Góger, Khabibrakhmanov, Vaccarelli, Fedorov, Tkatchenko, J. Phys. Chem. Lett. 14, 6217 (2023). https://doi.org/10.1021/acs.jpclett.3c01221
- Gräfenstein, Cremer, Mol. Phys. 103, 279 (2005). https://doi.org/10.1080/00268970512331318858
- Grimme, Waletzke, J. Chem. Phys. 111, 5645 (1999). https://doi.org/10.1063/1.479866
- Hait, Head-Gordon, J. Phys. Chem. Lett. 12, 4517 (2021). https://doi.org/10.1021/acs.jpclett.1c00744
- Head-Gordon, Rico, Oumi, Lee, Chem. Phys. Lett. 219, 21 (1994). https://doi.org/10.1016/0009-2614(94)00070-0
- Heßelmann, J. Chem. Phys. 130 (2009). https://doi.org/10.1063/1.3077939
- Hermann, Tkatchenko, Phys. Rev. Lett. 124, 146401 (2020). https://doi.org/10.1103/physrevlett.124.146401
- Jurečka, Šponer, Černý, Hobza, Phys. Chem. Chem. Phys. 8, 1985 (2006), the S22 set. https://doi.org/10.1039/b600027d
- Kooi, Gori-Giorgi, J. Phys. Chem. Lett. 10, 1537 (2019). https://doi.org/10.1021/acs.jpclett.9b00469
- Kooi, Weckman, Gori-Giorgi, J. Chem. Theory Comput. 17, 2283 (2021). https://doi.org/10.1021/acs.jctc.1c00102
- Kossoski, Boggio-Pasqua, Loos, Jacquemin, J. Chem. Theory Comput. 20, 5655 (2024), source of the best estimates. https://doi.org/10.1021/acs.jctc.4c00410
- Lacroix, Duguet, Bender, Phys. Rev. C 79, 044318 (2009). https://doi.org/10.1103/physrevc.79.044318
- Li Manni et al., J. Chem. Theory Comput. 10, 3669 (2014). https://doi.org/10.1021/ct500483t
- Loos, Boggio-Pasqua, Scemama, Caffarel, Jacquemin, J. Chem. Theory Comput. 15, 1939 (2019). https://doi.org/10.1021/acs.jctc.8b01205
- Lu, Gao, J. Phys. Chem. Lett. 13, 7762 (2022). https://doi.org/10.1021/acs.jpclett.2c02088
- Lu, Gao, WIREs Comput. Mol. Sci. 15 (2025). https://doi.org/10.1002/wcms.70043
- Maitra, Zhang, Cave, Burke, J. Chem. Phys. 120, 5932 (2004). https://doi.org/10.1063/1.1651060
- Mussard, Ángyán, Comput. Theor. Chem. 1053, 44 (2015), response from the exchange hole. https://doi.org/10.1016/j.comptc.2014.10.039
- Mussard, Ángyán, Theor. Chem. Acc. 134 (2015). https://doi.org/10.1007/s00214-015-1751-2
- Nakatsukasa, Matsuyanagi, Matsuo, Yabana, Rev. Mod. Phys. 88, 045004 (2016). https://doi.org/10.1103/revmodphys.88.045004
- Noodleman, J. Chem. Phys. 74, 5737 (1981). https://doi.org/10.1063/1.440939
- Pang, Campbell, Krotscheck, Chem. Phys. Lett. 163, 537 (1989). https://doi.org/10.1016/0009-2614(89)85182-6
- Petersilka, Gossmann, Gross, Phys. Rev. Lett. 76, 1212 (1996). https://doi.org/10.1103/physrevlett.76.1212
- Piris, Phys. Rev. Lett. 127, 233001 (2021). https://doi.org/10.1103/physrevlett.127.233001
- Rapcewicz, Ashcroft, Phys. Rev. B 44, 4032 (1991). https://doi.org/10.1103/physrevb.44.4032
- Resta, Sorella, Phys. Rev. Lett. 82, 370 (1999). https://doi.org/10.1103/physrevlett.82.370
- Rowe, Ryman, Rosensteel, Phys. Rev. A 22, 2362 (1980). https://doi.org/10.1103/physreva.22.2362
- Scuseria, Henderson, Sorensen, J. Chem. Phys. 129 (2008). https://doi.org/10.1063/1.3043729
- Seidl, Görling, Vogl, Majewski, Levy, Phys. Rev. B 53, 3764 (1996). https://doi.org/10.1103/physrevb.53.3764
- Seidl, Perdew, Kurth, Phys. Rev. Lett. 84, 5070 (2000). https://doi.org/10.1103/physrevlett.84.5070
- Simon, Commun. Math. Phys. 71, 247 (1980). https://doi.org/10.1007/bf01197294
- Tkatchenko, DiStasio, Car, Scheffler, Phys. Rev. Lett. 108, 236402 (2012). https://doi.org/10.1103/physrevlett.108.236402
- Tretiak, Chernyak, Mukamel, Chem. Phys. Lett. 259, 55 (1996). https://doi.org/10.1016/0009-2614(96)00790-7
- Vydrov, Van Voorhis, J. Chem. Phys. 133 (2010). https://doi.org/10.1063/1.3521275
- Yu, Li, Zhu, Yang, J. Chem. Phys. 162 (2025). https://doi.org/10.1063/5.0251418
- Zheng, Changlani, Williams, Busemeyer, Wagner, Front. Phys. 6, 43 (2018). https://doi.org/10.3389/fphy.2018.00043
- Ziegler, Rauk, Baerends, Theor. Chim. Acta 43, 261 (1977). https://doi.org/10.1007/bf00551551

Read or located as preprints or web pages, without a publisher check:

- Athavale, Teh, Subotnik, "On the inclusion of one double within CIS and TDDFT" (title seen in search only; year not checked). https://subotnikgroup.chemistry.princeton.edu/publications/athavale_tddft1d_calculate.pdf
- de Sousa, Sayfutyarova, J. Chem. Theory Comput. 21, 8375 (2025), abstract and supporting information read. https://doi.org/10.1021/acs.jctc.5c00663
- Fallot et al., "Anharmonic vibrations in nuclei" (2001). https://arxiv.org/abs/nucl-th/0111013
- Ljungberg, Boström, Carlsson, Idini, Rotureau (2022). https://arxiv.org/abs/2212.07673
- Mussard, "Random phase approximation in projected oscillator orbitals" (2018). https://arxiv.org/abs/1811.03544
- "The quantum geometry of the chemical bond" (2026). https://arxiv.org/abs/2610.12746
- Price, Otero-de-la-Roza, "Development of a non-empirical exchange-hole dipole moment dispersion model" (2026), read. https://arxiv.org/abs/2609.21971
- Huh, "Short-range multipolar resolution of London dispersion without empirical damping" (2026), introduction and method read. https://arxiv.org/abs/2612.09914
- Taylor, Maitra (2026). https://arxiv.org/abs/2611.33377
- Verzijl, Förster (2026). https://arxiv.org/abs/2606.07287

Cited through arXiv 2609.21971: Kirkwood, Phys. Z. 33, 57 (1932); Buckingham, Proc. R. Soc. A 160, 94 (1937).

From memory, not checked: F. A. Berezin's work on covariant and contravariant symbols of operators (1970s).
