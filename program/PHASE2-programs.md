# A research and implementation program for A, B and C

22 December 2026. This document replaces the earlier version of the same name completely.

- **A** is dispersion, the weak attraction between separate molecules.
- **B** is the energy of breaking and multiply bonded systems, computed from one Kohn-Sham determinant.
- **C** is excited states in which two electrons move at once.

---

## 0. Read this first

**The goal.** One density functional with four parts that share the same ingredients and contain no parameter fitted to molecules. It should describe ordinary bonds, breaking bonds and dispersion with one closed-shell calculation, and supply the energies from which C builds excited states.

**The method of work.** We do not repair molecules one by one. We write down laws that every molecule must obey, we derive each part of the functional from a small system that can be solved exactly, and we test each law on hundreds of random systems before a molecule is touched. A part that breaks a law is changed by derivation, never by fitting.

**Where we stand.**

| Part | State | Strongest result | Largest open problem |
|---|---|---|---|
| Base (short range) | Exchange settled, correlation must be new | Hydrogen atom exact at range parameter 0.40 | Bonds are too weak by 23 kcal/mol per molecule on average |
| B (bonds) | General rule found | Passes all five bonding laws on models it had never seen (Hartree-Fock orbitals) | One pair with several empty orbitals on its atom (BH, BF); stretched bonds after orbital optimisation |
| A (dispersion) | Works alone, not yet joined | Five dimers within 9% | Which part of the correlation belongs to A and which to B |
| C (excited states) | Principle sound, sampling not | Doubles within 0.32 eV on five states | Two separate fragments |

**How you use it.** The program has seven stages. Each ends with a checkpoint, which states the runs, the numerical gates, what to send back, and what I decide from it. You come back after every checkpoint with one zip file. Stage 1 and Stage 2 can start today and need no change in qcx.

**What to do first:**

1. Unpack the zip, enter `harness`, and run `python3 laws.py --candidate flow_spin`. It takes about a minute and shows what a law test looks like.
2. Give your agent Section 6, Stage 1 and Section 7.
3. Keep the C++ patch from the earlier version on hold. Section 7.4 explains what remains valid.

---

## 1. Destination

The final functional is finished when it reaches these numbers with one fixed definition. They are targets, not predictions.

| Property | Test set | Target | Comparison today |
|---|---|---|---|
| Ordinary chemistry | GMTKN55, all 55 subsets | Weighted error (WTMAD-2) below 6 kcal/mol | Good hybrids reach about 6 to 8, the best double hybrids 2 to 3 |
| Atomisation | W4-11 | Mean error below 4 kcal/mol | |
| Bond breaking | 30 dissociation curves, polar, multiple and metal bonds | Error at most 5 kcal/mol at the minimum, at most 10 everywhere else, no artificial barrier | Restricted hybrids fail by 100 and more |
| Weak interaction | S66x8, L7 | At most 0.3 kcal/mol, and 10% for the large complexes | Fitted dispersion corrections reach this |
| Double excitations | At least 30 states | Mean error below 0.25 eV | Linear-response TDDFT has no such states |
| Cost | 100 atoms, triple-zeta basis | At most three times a range-separated hybrid | |

The comparison values in the first row are from general knowledge and must be checked before they are quoted.

A single row that is reached only by changing a parameter does not count.

---

## 2. The general theory

### 2.1 The exact starting point

The electron repulsion is split into a long-range part erf(μr)/r and the short-range rest. The exact ground-state energy is then

    E = min over determinants Φ of { <Φ| T + V + W_long |Φ> + E_short[Φ] + E_c,long[Φ] } .

W_long contains exact long-range Coulomb and exchange. E_short is the short-range exchange-correlation energy. E_c,long is the long-range correlation energy, which the determinant misses. With exact functionals this is exact for every μ. The approximations are only in E_short and E_c,long, and each has its own ladder below.

### 2.2 Two channels

Long-range correlation can be computed from two kinds of fluctuation: charge moves from one place to another, or a spin is flipped and moves. Let i, j be occupied and a, b empty orbitals, and D the orbital gaps from a local potential. Define

    J(ia,jb) = (ia|jb) ,    K(ia,jb) = (ib|ja) ,
    spin channel:   S = K ,
    charge channel: C = 2J − K ,
    g(ω) = [ 2D / (D² + ω²) ]^½ .

The central formula is

    E_c = ∫ dω/2π  { ¾ Tr f( g S g ) + ¼ Tr f( g C g ) } .

The weights ¾ and ¼ are not a choice. There are three spin directions and one charge.

**Weak interaction.** If f(σ) → −σ²/2, the formula equals second-order perturbation theory for any molecule, with opposite-spin and same-spin pairs and without double counting. The proof takes two lines: the frequency integral turns two propagators into 2/(D₁+D₂), and ¼[3K² + (2J−K)²] = K² + J² − JK sums to 2J² − JK after exchanging a and b. I checked it numerically to 2·10⁻⁹.

**Strong interaction.** If f(σ) → −σ for both signs, the energy tends to −Tr K. This removes exactly the ionic error of a stretched bond, including bonds of several orbitals with Hund's exchange. For two atoms with two orbitals each, and Hund's exchange equal to a tenth of the repulsion, the formula is within 2% of the exact energy for interaction strengths U/t from 20 upwards. The largest deviation, 23%, occurs near U/t = 3. Hund's exchange was never used to construct it.

### 2.3 The function f comes from reference systems

Any universal f that is exact for a small system defines an approximation for all systems. We choose the smallest systems that fix it completely.

| Step | Reference system | What it fixes | Status |
|---|---|---|---|
| 1 | Two atoms, one orbital each | f for positive eigenvalues, called F | Closed formula |
| 2 | Two atoms, two equivalent orbitals each | f for negative eigenvalues, called F₋ | Solved numerically, table supplied |
| 3 | One atom with a closed pair and an empty shell | On-atom correlation, needed for BH, BF, BeO | One empty orbital: F is exact. Several: Stage 3 |
| 4 | Rings and clusters of four to six atoms | Correlation between bonds | Only if step 3 is not enough |

    F(σ) = −4 ∫₀^∞ B(½σ sech²y) dy ,    B(x) = x²/√(1+x²) − ½(√(1+x²) − 1) .

This ladder is the general path. Each step contains the previous one, each is exact for a wider class of systems, and none needs data from molecules. The idea of using an exactly solvable reference system comes from condensed-matter theory; applying it to fix a function of the molecular response is new as far as I could find.

**A third channel is available.** The same F is also exact for one bond when it is applied to pairs of particles instead of particle-hole pairs, because the one-bond model has a symmetry that exchanges the two. For systems with few electrons the pair channel is much better. Section 4.2 shows the numbers. It is the reserve for Stage 3.

### 2.4 The bond-flow weight

The formula must not count correlation inside one atom with full strength, because the short-range functional already contains most of it. It must count a bond fully, however polar it is. It must be reduced where a molecule has fewer or more electrons than bonding orbitals. The earlier sharing weight failed on the second point.

The three demands lead to one physical statement: **charge can flow along bonds, so what counts is not the filling of an orbital but the filling averaged over the orbital and its bond partners.** With the one-spin density matrix P over orthonormal valence orbitals and P_AB its block between atoms A and B,

    T_A = P_AA − P_AA²                     (electrons of A that are shared)
    Q_A = Σ_B P_AB P_BB P_BA               (filling of the partners)
    ν_A = ½ [ P_AA + T_A^−½ Q_A T_A^−½ ]   (averaged filling)
    L_A = [ 4 ν_A (1 − ν_A) ]^¼            (factor on every orbital leg)

J and K are built from L φ instead of φ. A bond between two atoms has ν = ½ and full weight for any polarity. A lone pair, a core or an isolated atom has T = 0 and no weight. The rule contains no parameter and does not depend on how orbitals of one atom are rotated.

**What is derived and what is not.** The limits ν = ½, 0 and 1 are exact requirements. The form 4ν(1−ν) between them is the simplest function with these values. I chose it after seeing the design set, then tested it on new models. A derivation from a reference system with variable filling is a task of Stage 3.

### 2.5 Dispersion is the charge channel at long distance

Two separate molecules are correlated only through J. A describes this channel with one oscillator at each point of space, whose frequency follows from the size of the exchange hole. The full formula of 2.2 must not be used for that, because the function f was built for bonds. Law L6 below shows large errors when it is.

A therefore carries the charge channel between orbitals that share no bond, and B carries both channels inside bonds. Stage 4 has to turn this sentence into an equation. The factor L already marks which part of an orbital takes part in bonds, so the natural candidate is

    E_c,long = E_A[ full response ] − E_A[ response of L φ ] + E_B[ L φ ] .

The subtraction removes from A exactly what B describes.

### 2.6 The short-range part from two electrons in a well

This answers your question whether we need a new base functional. We need a new short-range *correlation*. Exchange can stay.

The proposal uses the same principle as B. Two electrons in a harmonic well form a system that can be solved exactly for every width. At each point of a molecule, the exchange hole has a size: the averaged variance s̄(r), which A already computes. The electron and its partner are treated as a pair in a well whose Hartree-Fock orbital has this variance:

    E_c,short = ∫ n(r)/2 · N(r) · e_pair( s̄(r), μ ) dr .

e_pair is the exact correlation energy of the pair, with the long-range part removed. N(r) is the number of opposite-spin partners that an electron meets in its hole.

A first test with the full interaction and N = 1 is encouraging for systems of one pair, and there is no parameter in it:

| Correlation energy, millihartree | H⁻ | He | Li⁺ | Be²⁺ | Ne⁸⁺ | H₂ |
|---|---|---|---|---|---|---|
| Two electrons in a well | −34.1 | −42.8 | −45.3 | −46.5 | −48.6 | −40.0 |
| Exact | −39.9 | −42.2 | −43.5 | −44.3 | −46.3 | −41.0 |

With several pairs, N = 1 is not enough. The ratio of the exact energy to the model is 1.02 for LiH, 1.18 for Be, 1.44 for CH₄ and 1.7 to 1.9 for Ne, Ar, H₂O, HF, N₂, CO and F₂. The ratio is smooth and saturates, which suggests that a law for N exists. My first guess, the overlap of the hole with the total density, counts two to four times too many. **Finding N(r) is the central question of Stage 1.**

### 2.7 C: a determinant energy defines the Hamiltonian

Slater determinants of a few active orbitals form a family of coherent states. For such families, the expectation values over all members determine an operator uniquely. So if a functional assigns an energy to every determinant, and this energy is that of a two-electron operator, the operator is fixed. Its eigenstates contain single and double excitations on equal footing.

A real functional is not exactly a two-electron operator. The best operator is then defined by least squares *over a probability distribution of determinants*, and this distribution is part of the method. Uniform rotations are the obvious choice, but they are wrong for two separate fragments, because they mix orbitals that never meet. Stage 6 looks for a distribution that respects distance.

---

## 3. The laws

Every candidate for any part must pass these tests. The first seven are automatic.

| Law | Statement | Test | Gate |
|---|---|---|---|
| L1 | Exact for one symmetric bond at every strength | 20 random models | 0.1% |
| L2 | Correct for one polar bond of any polarity | 60 random models | 5% |
| L3 | Correct for connected bonds | 40 random chains of four atoms | 10% |
| L4 | Correct for too few and too many electrons | 2 × 40 random networks | 15% each |
| L5 | Correct for two active orbitals per atom | 40 random models with Hund's exchange | 15% |
| L6 | Correct dispersion between separate systems (for A and B together) | 30 random pairs | 15% |
| L7 | Holds for real molecules in a minimal basis | 21 molecules at 3 distances against the exact result | 15% |
| L8 | One electron has no correlation energy and exact exchange | H, He⁺, H₂⁺ at several distances | 0.3 kcal/mol; stretched H₂⁺ 2 kcal/mol |
| L9 | One pair has the exact correlation energy | H⁻, He, Li⁺, Be²⁺, H₂ | 5%, H⁻ 10% |
| L10 | Two separate systems have the sum of their energies | Any two molecules at 50 Å | 10⁻⁸ hartree |
| L11 | A slowly varying electron gas is recovered | Uniform gas, r_s from 0.5 to 20 | 5% |
| L12 | Orbitals of one atom may be rotated freely, molecules may be turned | Any molecule | 10⁻⁹ and grid error |

Errors in L1 to L7 are given in per cent of the energy that Hartree-Fock theory misses. The random models contain two to four atoms, one or two orbitals each, random couplings, site energies and repulsions, and are solved exactly.

**Protection against self-deception.** Seeds 1 to 999 are for design and may be used without limit. Seeds from 1000 are for the final test of a finished candidate, once per checkpoint. A candidate that is changed after a final test needs a new final seed. The molecules of Section 4.4 may reject a candidate but may not choose a number in it.

---

## 4. What has been measured

### 4.1 Old and new weight on the laws

Hartree-Fock orbitals, errors in per cent. The first three columns use design seed 1.

| Law | Old sharing weight | No weight | **Bond-flow weight** | Bond-flow, final seeds 1000 and 1001 |
|---|---|---|---|---|
| L1 bond | 0.0 | 0.0 | **0.0** | 0.0 / 0.0 |
| L2 polar | 8.9 | 0.6 | **0.6** | 0.3 / 0.7 |
| L3 chain | 12.3 | 6.9 | **7.3** | 6.6 / 6.2 |
| L4 poor | 9.6 | 60.9 | **10.7** | 10.9 / 13.0 |
| L4 rich | 5.8 | 29.9 | **8.6** | 14.5 / 12.9 |
| L5 shell | 24.0 | 7.3 | **7.3** | 11.4 / 10.2 |
| L7 molecules | 33.1 | 15.9 | **17.5** | not random |

The old weight fails L2, L3 and L5 on the final seeds as well. The new weight passes L1 to L5 on both. It fails L7 narrowly. With both channels and F₋ included, L7 is 16.5% with a mean error close to zero (+1.2%).

**Optimised orbitals.** When the determinant is chosen to minimise the total energy instead of the Hartree-Fock energy, L3 falls to 1.2%, and the worst case of L5 falls from 68% to 28%. For 24 molecular points of BH, HF, LiF, BeO, BF, CO, N₂ and H₂O the mean error changes little, from 27 to 24 kcal/mol for the spin channel and from 21 to 21 for both channels, out of 88 missing in Hartree-Fock. Orbital optimisation is therefore the answer for connected bonds. It does not help when several orbitals of one atom are active. It also uncovers two new weak points.

*Electron-poor models.* With optimised orbitals the error of L4 grows from 11% to 21% (poor) and from 9% to 13% (rich), measured on 20 models each. The poor case misses its gate. The optimisation finds determinants for which the formula gives too much energy.

*Stretched molecules become too stable.* At 1.7 times the equilibrium distance the error changes from +7 to −16 kcal/mol for HF, from +18 to −41 for LiF and from +80 to −29 for N₂. I found one cause and tested its repair. The gap D is computed with one exchange potential per atom, averaged over all its orbitals. The lone pairs of fluorine dominate this average, although the bond electrons do not feel it in this way. The repair averages over the shared electrons only, with T_A as the weight:

    x_A = Tr(T_A X_AA) / Tr T_A ,    X = exchange matrix of the occupied orbitals.

| Bond-flow weight, spin channel | L5 | L7 | HF ×1.7, optimised | LiF ×1.7, optimised | N₂ ×1.7, optimised |
|---|---|---|---|---|---|
| Average over all orbitals | 7.3% | 17.5% | −16 | −41 | −29 |
| Average over shared electrons | 9.7% | 16.0% | +3 | −48 | −29 |

HF is repaired, LiF and N₂ are not. For the Hartree-Fock orbitals of stretched N₂ the smallest gap D is negative with either average, and for LiF it becomes negative with the average over shared electrons. An occupied orbital then lies above an empty one in the local potential. The formula was derived for positive gaps, and the code replaces negative ones by a small positive number, which gives the full correlation energy at no cost. This is the next suspect, and Stage 2 treats it.

**Molecules one by one.** Errors at the equilibrium distance in kcal/mol, minimal basis, Hartree-Fock orbitals, spin channel. Positive means that energy is still missing.

| | H₂O | NH₃ | CH₄ | HF | BH₃ | F₂ | HCN | N₂ | LiF | CO | BF | BH | Li₂ | C₂ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Missing in Hartree-Fock | 31 | 41 | 49 | 16 | 33 | 52 | 104 | 99 | 45 | 87 | 54 | 36 | 17 | 167 |
| Left with bond-flow weight | 5 | 3 | −2 | 3 | 2 | 8 | 9 | 27 | 24 | 35 | 37 | 26 | 10 | −17 |
| Left without a weight | −1 | −2 | −2 | −1 | −3 | −11 | 7 | 8 | 24 | 11 | −4 | −42 | −29 | −17 |

Molecules with ordinary bonds are described well. The errors sit where an atom has both a lone pair and an empty orbital.

### 4.2 The pair channel

The same F in the particle-particle channel, compared with the unweighted particle-hole channel. Error in per cent.

| Random models | Particle-hole | Pair |
|---|---|---|
| Polar bond | 3 | 10 |
| Four atoms, 2 electrons | 67 | 27 |
| Four atoms, 4 electrons | 7 | 22 |
| Four atoms, 6 electrons | 35 | 30 |

### 4.3 The base functional and one electron

| Hydrogen atom, short-range part at μ = 0.40 | kcal/mol |
|---|---|
| Exact exchange | −84.03 |
| Short-range PBE exchange | −84.04 |
| Short-range PBE correlation, which should be zero | −4.06 |

The correlation error disappears when the same-spin part is multiplied by 1 − τ_W/τ, where τ is the kinetic energy density and τ_W its value for one orbital. The hydrogen atom then fixes μ = 0.40 without any molecule.

### 4.4 Broad set: all closed-shell molecules of G2/97

Atomisation energies, def2-TZVP, Hartree-Fock orbitals, 107 molecules that were completed with every functional. No molecule was treated individually. "After shifts" is the mean error after removing one constant per chemical element. It measures how consistent the chemistry is, because errors of the free atoms drop out.

| Base | Term added | Mean error | Mean absolute | Largest | After shifts |
|---|---|---|---|---|---|
| Short-range LDA, μ = 0.57 | none | −1.5 | 6.8 | 32 | 3.84 |
| | B, bond-flow, spin channel | +7.5 | 9.2 | 39 | 2.79 |
| Short-range PBE, μ = 0.40 | none | −27.2 | 27.2 | 56 | 1.97 |
| | B, bond-flow, spin channel | −23.9 | 23.9 | 49 | 1.61 |
| **The same without one-electron correlation** | none | −21.5 | 21.5 | 44 | 1.92 |
| | B, bond-flow, spin channel | −18.3 | 18.3 | 38 | 1.65 |
| | B, bond-flow, both channels | −15.2 | 15.2 | 34 | 1.56 |
| Opposite-spin part scaled to make He exact (1.42) | none | +9.4 | 10.8 | 30 | 2.43 |

Three conclusions follow.

1. **The small error of the LDA base is a cancellation.** Its consistency is half as good, and adding correct physics makes it worse. It must not be the base.
2. **The error of the better base is systematic.** Every molecule is underbound, by an amount that grows with its size. Such an error can be removed by one missing term.
3. **Rescaling is not the solution.** One factor cannot serve helium and molecules.

**What is the missing term?** I computed the long-range second-order energy for 116 molecules at μ = 0.40. It reduces the mean error from −23.2 to −14.6 kcal/mol, and together with B to −11.1. For H₂ it contributes 0.3 of the 8 kcal/mol that are missing. So about a third of the gap is long-range correlation, which A and B can supply. The larger part is short-range correlation between opposite spins. This is why Stage 1 comes first.

### 4.5 Dispersion and excited states

A alone gives the interaction energies of Ar₂ and the dimers of methane, ammonia, water and ethylene within 9%, at μ = 0.5. On hydrogen chains its C₆ coefficients have a mean error of 9%, against 12% for the atomic oscillators of many-body dispersion. This small advantage does not justify a separate paper yet.

For C, two H₂ molecules at 1.6 Å bond length and 50 Å distance give this error of the additive ground-state energy:

| Functional | Uniform rotations | Rotations weighted by orbital currents |
|---|---|---|
| LC-BLYP | −0.8 eV | +0.2 and −0.2 eV |
| B3LYP | −2.4 and −2.7 eV | +0.2 and −0.3 eV |
| PBE | −3.0 and −3.3 eV | +0.2 and −0.4 eV |

The two numbers are independent samples. The local rule removes most of the error. The lowest excitation, however, is 2.0 to 2.3 eV in the pair and 2.7 eV in one molecule alone with LC-BLYP, so the method is not yet correct.

---

## 5. From weak point to law to stage

| Weak point | Cause | Repair | Stage |
|---|---|---|---|
| Good numbers only by cancellation | LDA base | New short-range correlation from two electrons in a well | 1 |
| Range parameter chosen on molecules | No law fixed it | μ = 0.40 from the hydrogen atom | done, retest in 1 |
| Correlation energy of a single electron | PBE correlation | 1 − τ_W/τ now, exact by construction later | 1 |
| CO and other polar bonds | Old weight | Bond-flow weight | 2 |
| Chains of bonds | Hartree-Fock determinant is not the right one | Orbitals optimised for the total energy | 2 |
| Stretched HF too stable after optimisation | Lone pairs enter the exchange potential of the bond | Average over shared electrons; tested, works | 2 |
| Stretched LiF and N₂ too stable, electron-poor models after optimisation | Probably negative orbital gaps | Potential optimised instead of orbitals, or a shift of the gaps | 2 |
| BH, BF, BeO, C₂ | One pair competes for several empty orbitals; found with an exact reference system | Pair form joined with the excitation form | 3 |
| Electron-poor and electron-rich systems | Filling | Bond-flow weight now; the pair form halves the error without any weight, joining is open | 2, 3 |
| Double counting between A and B | No division of the response | Subtraction with the factor L | 4 |
| One electron attracts itself in A | A lacks exchange in its response | Charge channel 2J − K instead of 2J | 4 |
| Open shells | Closed-shell formula | Spin-resolved channels | 5 |
| C depends on the sample | Distribution not defined | Distribution from a law | 6 |
| Few test molecules | No broad set | Laws first, then G2/97, W4-11, GMTKN55 | every stage |

---

## 6. The stages

Every stage has the same structure: question, starting hypothesis, tasks for your agents, gates, what to send back, and what happens next.

### Stage 1. A new short-range correlation functional

**Question.** Which correlation energy does an electron get from its opposite-spin partners at short range, as a function of the exchange hole?

**Starting hypothesis.** The formula of 2.6. Three candidates for the partner number N, in the order in which I would try them:

1. **Two pairs in a well.** Solve four electrons in a harmonic well exactly. The ratio of its correlation energy to that of one pair gives N as a function of the hole variance divided by the variance of the whole density. This is reference step 2 for short range, and I expect it to be the right one.
2. **Local density of partners.** N depends on the ratio of n(r) to the peak density of a single Gaussian pair with variance s̄(r). For one pair this ratio is a fixed function; for many pairs it is larger. The uniform gas fixes the limit of large values.
3. **Correlation hole.** Scale the exact pair-correlation hole of the well and integrate it with the actual opposite-spin density. This has no N at all, but costs a numerical integral per point.

**Tasks.**

1. *Table of the pair.* Solve the relative motion for 40 widths and for μ = 0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8 and 1. `probes/r3_harmonium.py` does μ = 0 and contains the solver for erf(μr)/r. The short-range part is defined by subtraction at fixed density, E_c(full) − E_c(long range), and the density must be that of the full problem. Check convergence with twice the number of grid points: 10⁻⁵ hartree.
2. *Four electrons.* Full CI in a well with s, p and d functions up to at least six shells, for 10 widths. Extrapolate in the number of shells.
3. *Hole variance.* s̄(r) needs two passes over the grid and occupied orbitals only. Equations are in Section 7.2, working C++ in `cpp/correlation/hole_moment`.
4. *Evaluate the three candidates* on the atoms He to Ar, on L8, L9 and L11, and then on the G2/97 set.
5. *Reserve functional.* In parallel, evaluate short-range versions of an existing one-electron-free functional. The two natural ones are the multideterminant functional of Toulouse, Gori-Giorgi and Savin with the on-top pair density, and a short-range form of SCAN correlation. Stage 1 can end with one of these if all own candidates fail.

**Gates.**

| Test | Pass | Fail |
|---|---|---|
| L8, hydrogen | 0.3 kcal/mol | above 1 |
| L9, one pair | 5% | above 10% |
| Atoms He to Ar, total correlation energy with full interaction | Mean error 5% | above 10% |
| L11, uniform gas | 5% | above 15% |
| G2/97, base alone plus long-range second order | Mean absolute error below 6 kcal/mol, after shifts below 1.7 | above 12, or after shifts above 2.5 |

**Send back.** The tables of tasks 1 and 2 as text, one table of atoms, `broad_set.py` scores for each candidate, and the source code.

**Then.** If one candidate passes, it becomes the base, and I derive its potential. If candidates fail in the *same* direction, N is at fault, and I derive it from the four-electron solution. If they fail in different directions, the hole variance is not the right variable, and we take the reserve functional. **Stop rule:** after two rounds without a pass, the program continues with the reserve functional, because B, A and C do not depend on the base being new.

*Effort:* one to two weeks of agent work, mostly Python, no change in qcx.

### Stage 2. B with optimised orbitals

**Question.** Do the bond-flow weight and optimised orbitals give correct bonds in general?

**Tasks.**

1. *Reproduce* `laws.py` for `flow_spin` and `flow_two_channel` with seed 1, then run `--relax` for L2 to L5. My relaxed runs used half the number of models. Decide between the two exchange averages by the laws L2b, L4 and L5.
2. *Extend the model set* to six atoms, to three orbitals per atom, and to repulsion between neighbouring atoms. The generator `lattice` takes these as small changes. Send the extension before using it for decisions.
3. *Analytic gradient.* The numerical one in `relax` is for tests. Section 7.3 lists the four terms.
4. *Stretched molecules and negative gaps.* This is the most important task of the stage.
   - Add a law L2b: a polar bond in which one atom has an additional lone pair, with random exchange and repulsion between pair and bond. Solve it exactly and optimise the orbitals, with and without the option `--shared-exchange`.
   - Record the smallest gap in every run and plot the error against it. If errors above 10% occur only for small or negative gaps, the gap is the cause.
   - Test two repairs. The first occupies the orbitals of the local potential strictly from below, so negative gaps cannot occur, and optimises the potential instead of the orbitals. The second replaces D by D + κ, where κ ≥ 0 is the smallest shift that keeps all gaps positive, the same for all orbitals of a connected fragment.
   - Repeat L4 with optimised orbitals for both. Send this result as soon as you have it, without waiting for the checkpoint.
5. *Two starting points* for every calculation: the Hartree-Fock orbitals and the orbitals of a broken-symmetry solution. Take the lower energy and record both.
6. *Dissociation curves.* H₂, LiH, HF, F₂, N₂, CO, BF, H₂O (both bonds), C₂H₄ (double bond), C₂H₆, NaCl and LiF, with 12 distances each, against MRCI or NEVPT2 in the same basis. Use the base of Stage 1 if ready, otherwise the base of 4.3.

**Gates.**

| Test | Pass | Fail |
|---|---|---|
| L1 to L5, relaxed, final seed | All gates | More than one missed |
| L2b, polar bond next to a lone pair | 5% | Above 15% |
| L4 and L5, worst case | Below 40% | Above 100% |
| L7, relaxed, both channels | 15% | Above 25% |
| Curves with single bonds | Error below 5 kcal/mol at every distance, no barrier above 1 | Above 15 in more than two |
| Curves of N₂, CO, C₂H₄ | Below 10 kcal/mol | Above 25 in all |
| Convergence | 95% of all runs | Below 80% |

**Send back.** The JSON files of the harness, the curves as text files with columns distance, Hartree-Fock, base, each correlation part, reference, and a list of all calculations that failed or had two solutions.

**Then.** If everything passes, go to Stage 4, and Stage 3 becomes an extension. If only multiple bonds and BH-like systems fail, go to Stage 3. If single bonds fail with the correct determinant, the division between base and B is wrong, and I revisit μ. **Stop rule:** if polar single bonds fail after optimisation, the method keeps its restriction to weakly polar bonds, and we publish it as such.

*Effort:* two weeks. Tasks 1 to 5 need no change in qcx.

### Stage 3. Several active orbitals on one atom

**Question.** What is the correct treatment when an atom has a lone pair and an empty valence orbital, as in BH, or several bonds, as in N₂ and transition metals?

**What we know.** The random models of this type pass with 7 to 11%. Real molecules do not. BH still misses 26 of 36 kcal/mol, because its error is correlation *inside* boron, where the weight is zero by construction. Without a weight the formula gives 42 kcal/mol too much. In a real calculation a part of this energy sits in the short-range functional, so the minimal-basis test exaggerates the problem.

**The cause is already found.** I solved the smallest reference system for it, one atom with a closed pair and M equivalent empty orbitals (`probes/r3_onatom.py`). J is the coupling and D the orbital gap.

| Ratio of formula to exact energy | J/D = 0.1 | 0.3 | 1 | 3 |
|---|---|---|---|---|
| One empty orbital | 1.000 | 1.000 | 1.000 | 1.000 |
| Three empty orbitals | 1.005 | 1.041 | 1.24 | 1.51 |
| Three, with pair hopping of 0.5 J between them | 1.05 | 1.18 | 1.57 | 1.99 |

So the function F, taken from a bond between two atoms, is *exact* for one pair and one empty orbital inside an atom. No new function is needed. What fails is competition: one pair can be in only one place, but the formula lets it visit three orbitals independently. The electron-poor models of L4 fail without a weight for the same reason. One repair may therefore solve both.

**Hypothesis.** The same couplings can be arranged in a second way. So far a matrix connects the excitation i→a with the excitation j→b. In the *pair form* it connects the pair of occupied orbitals (i,j) with the pair of empty orbitals (a,b):

    M(ij,ab) = (ia|jb) ± (ib|ja) ,    E = ∫ dω/2π { Σ F(s⁺) + 3 Σ F(s⁻) } ,

where s⁺ and s⁻ are the singular values for singlet and triplet pairs, scaled with the pair energies. This form is also exact in second order and exact for the single bond. Singular values are never negative, so F₋ is not needed. One pair coupled to M orbitals is now *one* mode of strength √M·J, and F(√M·J) is the exact energy, D − √(D² + M·J²), when the empty orbitals do not couple to each other.

I implemented it (`harness/pair_form.py`) and ran the laws with design seed 1. Errors in per cent:

| | L2 polar | L3 chain | L4 poor | L4 rich | L5 shell | L7 molecules |
|---|---|---|---|---|---|---|
| Excitation form, no weight | 0.6 | 6.9 | 61 | 30 | 7 | 16 |
| **Pair form, no weight** | 0.6 | 8.9 | 35 | 16 | 39 | 34 |
| Pair form, bond-flow weight | 0.6 | 9.3 | 11 | 18 | 39 | 33 |

The hypothesis is half right. The pair form halves the error of electron-poor and electron-rich systems without any weight, and the error of BH falls from −42 to −26 kcal/mol. It fails for multiple bonds, where it gives N₂ 76 kcal/mol too much. Each form is good where the other is poor: excitations for several bonds between the same atoms, pairs for one pair with several places to go. Stage 3 has to join them.

**Tasks.**

1. *Separate the two contributions.* For BH, BF, BeO, C₂, Be, B⁺ and C (closed-shell singlet), compute the on-atom part of the long-range second-order energy at μ = 0.40. If it is below 3 kcal/mol, the base absorbs the problem, and this stage reduces to N₂-like bonds.
2. *Repulsion between the empty orbitals.* The pair form still ignores that a pair hops between the empty orbitals. Diagonalise the pair energies including this hopping before the singular values are taken. Place μ halfway between the energies of the hole pair and the particle pair. The reference system with hopping 0.5 J must then become exact, and BH, BF and Li₂ must improve.
3. *Join the two forms.* They share the second order, so a sum minus the second order is correct for weak interaction but not for strong. Start from the exact energies of task 4 and find for each system which form is right. The natural control is the number of partners: how many modes share the same occupied or the same empty orbital. Derive the rule from the reference systems, not from molecules.
4. *Variable filling.* Solve two electrons on M equivalent sites for M = 2 to 6 at all interaction strengths. This gives the energy as a function of σ and filling, and a derivation of, or a correction to, 4ν(1−ν).
5. *A weight for on-atom modes.* When tasks 2 to 4 are done, replace the bond-flow weight for modes inside an atom: give on-atom modes the weight 1 and let the long-range interaction alone decide how much of their energy is counted. Check that no energy is counted twice with the new base of Stage 1: atoms from He to Ar must keep their errors within 5%.
6. *Transition metals.* Cr₂ is excluded. Use ScH, TiO, CuH, NiCO and the spin-paired state of ferrocene.

**Gates.** L5 with three orbitals per atom below 15%. L7 below 12%. BH, BF, BeO and C₂ within 8 kcal/mol at all three distances in a real basis. No loss of L1 to L4.

**Send back.** Tables for the pair form in the reference system and for variable filling, the harness files, and the five metal compounds with all energy parts.

**Then.** A pass completes B. If tasks 2 and 3 pass and task 6 fails, B is restricted to main-group elements for the first paper. If task 2 already fails, the function needs the filling as a second argument, and I derive it from the table of task 4. **Stop rule:** two rounds.

### Stage 4. A and B as one functional

**Question.** Does the subtraction of 2.5 give correct dispersion and correct bonds at the same time?

**Tasks.**

1. *Model test first.* Extend L6 to pairs of chains and pairs of polar bonds. Evaluate A in its simplest form, the charge channel with the function ln(1+σ) − σ and weight ½, on the full orbitals and on the bond-flow orbitals. The sum with B must pass L6 and must not lose L1 to L5.
2. *One electron.* In A, replace the coupling 2J by 2J − K. In the oscillator form this is an exchange kernel, −|γ(r,r′)|²/(2 n(r) n(r′) |r−r′|), where γ is the density matrix. For one electron it cancels the Coulomb coupling exactly. `probes/a_field_pgg.py` implements it for C₆; its largest eigenvalues need the grid convergence of close points to be improved.
3. *Real systems.* S22, then S66x8. Compare with VV10, D4 and many-body dispersion on the same geometries and with the same base.
4. *Large π systems.* Benzene, naphthalene and coronene dimers, and C₆ of polyenes from C₄ to C₂₀.
5. *Bonds again.* G2/97 and the curves of Stage 2 with the complete functional.

**Gates.**

| Test | Pass | Fail |
|---|---|---|
| L6 | 15% | Above 40% |
| L8, hydrogen with A | 0.3 kcal/mol | Above 1 |
| S66x8 | 0.3 kcal/mol | Above 0.6 |
| Large π dimers | 10% | Above 25% |
| G2/97 | Below 4 kcal/mol | Above 8 |

**Send back.** L6 rows, the S66x8 table with all energy parts, G2/97 score, timing of the largest dimer.

**Then.** A pass gives the first complete functional, and Stage 7 starts. If dispersion fails for π systems only, one oscillator per point is not enough. The next level has two frequencies per point, fixed by the fourth moment of the hole. If the subtraction fails in the models, we use D4 with the damping determined by μ and drop A. **This is the point where A can end.** Many-body dispersion was nearly as good on chains, so A has to win something here.

### Stage 5. Open shells, self-consistency, derivatives

**Question.** Is the functional a normal method, with radicals, gradients and stable convergence?

**Tasks.** Spin-resolved channels: the spin channel splits into up-to-down and down-to-up modes, and an atom in its high-spin state must have zero energy from B. Potential of all parts. Nuclear gradient. Spin states of a few metal complexes.

**Gates.** Atoms and radicals: atomisation energies of the open-shell part of G2/97 with the same error as the closed-shell part, within 1 kcal/mol. Gradient against finite differences to 10⁻⁷ hartree/bohr. Closed-shell results reproduced to 10⁻⁸ by the open-shell code. Convergence in 98% of GMTKN55.

**Send back.** Radical table, gradient test, convergence statistics.

**Then.** Implementation problems are solved at your side. If the high-spin atom has a nonzero B energy, the weight needs a spin-resolved form, and I derive it.

### Stage 6. C, in parallel from now

**Question.** Which distribution of determinants makes C correct for separate fragments, and is C then better than existing methods?

**Hypotheses.**

1. *Currents* (tested): rotations with covariance ∫(φ_p∇φ_q − φ_q∇φ_p)·(φ_r∇φ_s − φ_s∇φ_r). They vanish between separate fragments and do not depend on the choice of active orbitals. The ground state is much improved, the excited states are not.
2. *Occupation weighting.* The fit treats charged fragments with the same importance as neutral ones. A weight exp(−E/ε), with ε a typical excitation energy, concentrates it on low-energy determinants. My first guess is that this is the cause of the wrong excitation energies.
3. *Cumulant form.* Fit fragments separately and couple them only by Coulomb terms, with a smooth criterion from the current matrix. This is additive by construction and is the safe fallback.

**Tasks.**

1. Reproduce `probes/r3_c_local.py`. Plot the fit error against the charge of the fragments. This decides between hypotheses 1 and 2.
2. Implement hypothesis 2 and choose ε once, from the exact two-atom model, not from molecules.
3. Convergence with the number of points: two independent samples of 1,024, 4,096 and 16,384 for butadiene, formaldehyde and glyoxal.
4. Benchmark: at least 30 states with double-excitation character from the published reference sets, with the automatic orbital choice.

**Gates.** Fragment test: ground state below 0.02 eV and excitation energies below 0.03 eV for LC-BLYP and PBE. Two samples agree within 0.03 eV. Benchmark error below 0.30 eV, and better than particle-particle RPA by 0.1 eV in one clearly defined class.

**Send back.** Fit errors resolved by charge, convergence table, benchmark table with the active orbitals used.

**Then.** If hypothesis 2 fails, use hypothesis 3. If the benchmark fails while the fragment test passes, the functional is the limit, and C waits for the functional of Stage 4. **Stop rule:** if C is never better than particle-particle RPA after that, it ends.

### Stage 7. Generality

**Question.** Does the finished functional hold for chemistry in general?

**Tasks.** GMTKN55, W4-11, 30 curves, L7 complexes, ten transition-metal reaction energies, ten barrier heights with multireference character, one polymer series. All with one definition, frozen before the first run and recorded with its commit.

**Gates.** The table of Section 1. Three rows may be missed by at most 50% for a first publication, provided that the reason is known.

**Send back.** All energies, not only the statistics.

**Then.** Every subset with an error more than twice that of a good hybrid becomes a new weak point. It enters the table of Section 5 with its law, and the cycle starts again.

### The decision tree on one page

    Stage 1  new short-range correlation
      pass  -> new base          fail twice -> reserve functional
    Stage 2  bond-flow weight, optimised orbitals        (starts at once, old base allowed)
      pass  -> Stage 4           only multiple bonds fail -> Stage 3
      polar single bonds fail -> restrict B, publish, continue with A and C
    Stage 3  several active orbitals
      pass  -> B complete        metals fail -> B for main-group elements
    Stage 4  A and B together
      pass  -> Stage 5           pi systems fail -> two oscillators per point
      models fail -> D4 replaces A
    Stage 5  open shells, gradients
    Stage 6  C, parallel         never better than pp-RPA -> stop C
    Stage 7  GMTKN55 and more -> new weak points -> new laws

---

## 7. Implementation guide for your agents

### 7.1 Tools in the folder `harness`

| File | Purpose |
|---|---|
| `laws.py` | Tests L1 to L7 for any candidate; exact solutions included |
| `example_candidate.py` | Template of a candidate in ten lines |
| `check_limits.py` | Weak and strong limit of the two-channel formula |
| `pair_form.py` | Second arrangement of the couplings, start of Stage 3 |
| `relax_molecules.py` | Optimised orbitals for minimal-basis molecules |
| `broad_set.py` | Exports G2/97 geometries, scores a list of energies |
| `return_package.py` | Builds the zip for a checkpoint with a form to fill in |
| `f_minus.json`, `harmonium.txt` | Tables of F₋ and of the pair in a well |

A candidate is one function. This is a complete one:

```python
from laws import trace, weighted_pairs, f_both

def my_functional(model):
    K, J = weighted_pairs(model)                       # bond-flow weight on every leg
    spin = trace(model, K, f_both)                     # integral over frequency included
    charge = trace(model, 2*J - K, f_both)
    return 0.75*spin + 0.25*charge
```

```
python3 laws.py --candidate my_file.py:my_functional --seed 1
python3 laws.py --candidate my_file.py:my_functional --seed 1 --relax --laws L3-chain,L5-shell --scale 0.5
python3 laws.py --candidate my_file.py:my_functional --shared-exchange   # gaps seen by the shared electrons
python3 laws.py --candidate my_file.py:my_functional --seed 1002       # final test, once
```

`model` also offers the density matrix, orbital energies, gaps, bare K and J, and the atom index of every orbital.

### 7.2 Equations for the hole variance

For a closed shell with occupied orbitals φ_i, let Γ(r,r′) = Σ φ_i(r)φ_i(r′). The hole is h(r,r′) = 2Γ²/n(r). Its second moment about r follows from the integrals of x and xx′ over the orbitals, so no double integral is needed:

    s_ab(r) n(r)/2 = (n/2) r_a r_b − r_a Σφ_iφ_j<i|b|j> − r_b Σφ_iφ_j<i|a|j> + Σφ_iφ_j<i|ab|j> ,
    s̄_ab(r) = ½ ∫ h(r,r′) s_ab(r′) dr′ .

The second line is again a quadratic form in the occupied orbitals. First pass: integrate φ_iφ_j s_ab over the grid. Second pass: evaluate the quadratic form. For one orbital, s̄ is its variance everywhere.

### 7.3 Gradient of B with respect to the orbitals

The energy depends on the orbitals through four routes: the integrals K and J, the gaps D, the factor L, and the short-range functional through its spin polarisation. Each has a clean derivative:

1. *Integrals:* the derivative of the trace is the matrix f′ in the same eigenbasis, contracted with integrals of exchange type.
2. *Gaps:* divided differences of 2a/(a² + ω²). The case of equal eigenvalues must be handled separately; the code is below.
3. *Factor L:* a matrix function of P_AA, T and Q. Apply divided differences twice. `proto_b/tsr.py` shows automatic differentiation of such chains and can check the C++ code.
4. *Polarisation:* chain rule through the on-top pair density.

```cpp
// Derivative of f(A) = 2A / (A^2 + omega^2) in the eigenbasis of A.
double DividedDifference(double ai, double aj, double omega) {
    const auto f = [omega](double a) { return 2.0 * a / (a * a + omega * omega); };
    const double scale = std::abs(ai) + std::abs(aj);

    if (std::abs(ai - aj) < 1e-7 * scale)
    {
        const double a = 0.5 * (ai + aj);
        const double q = a * a + omega * omega;
        return 2.0 * (omega * omega - a * a) / (q * q);
    }

    return (f(ai) - f(aj)) / (ai - aj);
}
```

Test each route alone: switch the others off and compare with finite differences to 10⁻⁸.

### 7.4 What remains of the C++ module

The patch `0001-correlation-module.patch` from the earlier version adds a module `correlation` to qcx. **Do not merge it yet.** It contains the old weight.

- *Remains valid:* the function F, the reduced pair space, the frequency integration, the hole moments, the oscillator field, the determinant fit, and their 21 tests.
- *Changes at checkpoint 2:* the weight. The new factor is written and tested in `cpp/next/bond_flow.hpp`. It agrees with the Python version to 10⁻¹⁵ for six molecules. It acts on the valence-orbital coefficients before the integrals are built, so `BuildSharingWeights` disappears, and `occupiedSharing` and `virtualSharing` become Lᵀ-weighted projections.
- *New at checkpoint 2:* the charge channel, which needs J over the same reduced orbitals, and F₋ from the table.

```cpp
const Eigen::MatrixXd valence = projector * occupied;            // valence orbitals x occupied
const Eigen::MatrixXd density = valence * valence.transpose();   // one spin
const Eigen::MatrixXd factors = qcx::correlation::BondFlowFactors(density, atoms);
const Eigen::MatrixXd weightedOccupied = factors * valence;
const Eigen::MatrixXd weightedVirtuals = factors * projector * virtuals;
```

I will write the updated patch after checkpoint 2, when the definition is final. This avoids two reviews of the same module.

### 7.5 Place in Phase 2

| Phase 2 item | Needed by | Can start |
|---|---|---|
| none, Python only | Stages 1, 2 (models), 3 (models), 6 | now |
| 1.10 range-separated functionals | Stage 2 curves in qcx, Stage 4 | with 1.10 |
| 1.11 long-range exchange, also for unsymmetric densities | B in qcx | with 1.11 |
| 2.2, 2.3 paired response | Screening in C, open shells | after 2.3 |
| 3.1 excited states | C benchmark in qcx | with 3.1 |
| New: module `correlation` | Everything in qcx | after checkpoint 2 |
| New: short-range correlation functional in excgrid | Stage 4 | after checkpoint 1 |

No stage delays a milestone of Phase 2. Until checkpoint 2 all research runs in Python beside the project. After it, B needs one feature slot for the module and one for optimised orbitals.

### 7.6 Rules for the agents

1. Report every failed run. A missing molecule is a result.
2. Never adjust a number to improve the broad set.
3. Change one thing at a time, and keep the control that must fail: weight set to 1, f replaced by second order, L replaced by the identity.
4. Use the final seeds once.
5. If a gate is missed, stop and send the package. Do not search for a repair for more than one day.

---

## 8. The checkpoint loop

At each checkpoint, run

```
python3 return_package.py 2 laws-*.json curves/*.txt scores.json notes.md
```

and fill in the form in the zip. It asks for five things: the result against each gate, deviations from the program, failed runs, surprises, and files. Send me the zip in this thread.

You get back:

1. a verdict for each gate: pass, repair or stop;
2. the derivation for the next step, or the repair, with tested code;
3. updated laws, if a new failure shows that one is missing;
4. the next stage with gates adjusted to what was learned.

| Checkpoint | After | Decision | Your choice, if any |
|---|---|---|---|
| 1 | Stage 1 | New base or reserve functional | none |
| 2 | Stage 2 | Definition of B; patch for qcx | Whether B enters qcx before Stage 4 |
| 3 | Stage 3 | Range of validity of B | Whether metals are worth another round |
| 4 | Stage 4 | A continues or is replaced | Whether to publish A and B together |
| 5 | Stage 5 | Method usable by others | Release as an experimental feature |
| 6 | Stage 6 | C continues or stops | none |
| 7 | Stage 7 | Publication, next cycle | Journal |

You can also come back earlier, whenever something contradicts the program.

---

## 9. Publications

| Paper | Content | Earliest | Condition |
|---|---|---|---|
| 1 | Correlation from exactly solved reference systems: two channels, F and F₋, bond-flow weight, laws and random-model tests, curves | After checkpoint 2 | Curves pass |
| 2 | Short-range correlation from two electrons in a well | After checkpoint 1 | Candidate passes, novelty confirmed |
| 3 | The complete functional with dispersion, broad benchmarks | After checkpoint 4 | A passes |
| 4 | Excited states from determinant energies | After checkpoint 6 | Better than particle-particle RPA in one class |

All must go to journals without publication charges. J. Chem. Phys. and J. Chem. Theory Comput. are the natural ones, as decided for your other papers.

**Novelty.** I searched for each idea and found no equal. Nearest neighbours: parquet theory for molecules (Marie and Loos), which treats several channels but computes ionisation energies; σ-functionals, which use fitted functions of the density response; the correlation functional of Modrzejewski and co-workers, which joins short range and dispersion with a model hole and fitted parameters; range-separated functionals of the on-top pair density. For the pair in a well I made only two searches, so this needs a proper check in Stage 1. A search that finds nothing is not a proof.

---

## 10. Limits of this document

- All molecular results of Section 4.4 use Hartree-Fock orbitals and one basis set. Reference values come from experimental enthalpies in the G2/97 set.
- A and B have not been computed together for any molecule.
- The bond-flow weight was found on four-atom models. Larger models are the first extension in Stage 2.
- The gates are my judgement. They are strict enough to stop a bad idea and can be discussed at any checkpoint.
- The probes are research scripts, not library code. `harness` is written to be read and extended.

## 11. Files

| Folder | Content |
|---|---|
| `harness` | Test tools for the checkpoints |
| `probes` | Scripts and logs of all numbers. New here: `r3_models`, `r3_twochannel`, `r3_ppchannel`, `r3_dispersion`, `r3_g2`, `r3_srgga`, `r3_budget`, `r3_harmonium`, `r3_pairs`, `r3_onatom`, `r3_c_local`; `g2json` has all molecular energies |
| `cpp/next` | Bond-flow factor in C++ with test |
| `cpp`, `patches` | Module of the earlier version, on hold |
| `proto_b` | Self-consistent prototype with automatic differentiation, old weight |
| `DFT-TDDFT-proposals.md` | Earlier proposals, background and literature |

## 12. References

Read, or read in abstract:

- Marie, Loos, parquet theory for molecular systems. https://arxiv.org/abs/2509.03253
- Giarrusso, Pribram-Jones, adiabatic connections for the asymmetric Hubbard dimer. https://arxiv.org/abs/2305.09591
- Modrzejewski et al., correlation functional with short range and dispersion. https://arxiv.org/abs/1405.1466
- Exchange-correlation hole of Hooke's atoms. https://arxiv.org/abs/2303.17149
- Ferté, Giner, Toulouse, on-top pair density in range separation, abstract only. https://arxiv.org/abs/1901.08321
- Knizia, intrinsic atomic orbitals. https://doi.org/10.1021/ct400687b
- Ángyán et al., range separation and dispersion. https://doi.org/10.1103/physreva.72.012510
- Atanasov, Daul, Rauzy, ligand-field density functional theory. https://doi.org/10.1016/s0009-2614(02)01762-1

From memory, to be checked before use: Goll, Werner, Stoll (short-range PBE correlation, 2005); Toulouse, Gori-Giorgi, Savin (multideterminant short-range functional, 2005); Potthoff (self-energy functional theory with reference systems, 2003); Erhard, Bleiziffer, Görling (power-series functionals, 2016); Curtiss et al. (G2/97); Goerigk et al. (GMTKN55, 2017).
