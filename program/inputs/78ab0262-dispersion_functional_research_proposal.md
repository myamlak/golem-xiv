# Research proposal 1

# A conserving spectral-flux density functional for dispersion and collective correlation

**Working title:** Spectral-Flux Response Density Functional (SFR-DFT)  
**Date:** 20 December 2026  
**Status:** Original research hypothesis; novelty is plausible but not certified by a systematic patent/database search.

## Executive decision

The project should **not** attempt to make full ACFDT/RPA cheap by implementing another response-matrix algorithm. It should also **not** propose another atom-centred oscillator model, another pairwise dispersion correction, or another conventional two-point nonlocal kernel.

The proposed target is different:

> Construct a density-derived, spatially dispersive, positive and sum-rule-conserving model of the *irreducible charge response*, represented as a small set of coupled continuum fields. Obtain dispersion and many-body screening from the collective fluctuation energy of those fields. Evaluate that energy with matrix-free elliptic solves and trace-function methods.

The key research object is not a fitted C6 coefficient or a list of atomic polarizabilities. It is a **compact operator approximation to the frequency-dependent charge response**, generated from the ground-state density and kinetic-stress descriptors, and constrained by exact response identities.

This is the only version of the idea worth pursuing. A dense continuum ACFDT calculation would inherit RPA-like cost and would fail the practical-value test. A continuum response model with a few local spectral channels and a matrix-free operator implementation has a credible route to an incremental cost close to O(N log N), at fixed spatial resolution and fixed accuracy per atom. That scaling is a target to prove, not a result to assume.

The proposed functional is intended to be a single, self-consistent, density-derived framework for molecules, molecular solids, layered materials and interfaces. It must not switch between D3-like, MBD-like and surface-specific corrections depending on the system.

---

## 1. The problem worth solving

The exact exchange-correlation functional contains dispersion. The failure is in the approximations: local and semilocal functionals cannot recover the algebraic interaction between separated fragments because their cross-fragment contribution decays with density overlap, whereas the leading dipole-dipole dispersion energy decays as R^-6.

The relevant physics is the correlated response of the electron system. For two well-separated fragments A and B,

\[
C_6^{AB}=\frac{3}{\pi}\int_0^\infty
\alpha_A(i\omega)\alpha_B(i\omega)\,d\omega
\]

for isotropic fragments. In extended systems, the response is screened collectively; a sum of isolated pair coefficients is not generally sufficient.

The project should therefore approximate the response, not fit the final interaction energy. However, computing the full Kohn-Sham response and performing ACFDT/RPA is too expensive to be the default functional for large-scale chemistry. Recent real-space and stochastic RPA algorithms reduce prefactors and improve scaling, but they remain algorithms for evaluating a much richer response than the proposed density-derived closure needs to carry.

The central question is:

**Can a small, physically constrained set of continuum response fields reproduce the parts of the charge-response spectrum that control dispersion and screening, without constructing the full transition-space response matrix?**

This question is both more precise and more computationally meaningful than asking for a better C6 model.

## 2. Prior art: what this proposal explicitly does not claim as new

The following ideas are established and must not be presented as the novelty:

1. **Nonlocal density correlation kernels.** The Dion vdW-DF family and VV10/rVV10 already introduce nonlocal correlation based on density-derived local response models.
2. **Local polarizability-density approaches.** Shahbaz and Szalewicz proposed a regularized dispersion functional using a dynamic polarizability density in 2019. The general idea of distributing polarizability in space is therefore not new.
3. **Many-body oscillator models.** MBD couples atomic quantum harmonic oscillators to include collective dipolar screening.
4. **Combining atom-centred MBD with nonlocal functionals.** MBD-NL explicitly unifies these two approaches. A proposal that merely replaces the MBD atomic polarizabilities with a density-derived quantity would be too close to existing work.
5. **Nonlocal polarizability density as a route to many-body DFT.** The 2022 Góger–Szabó–Fedorov–Tkatchenko conference contribution explicitly discusses nonlocal polarizability density and a coarse-grainable many-body model. It is a particularly important overlap to investigate in a full literature audit.
6. **Response moments, continued fractions and Lanczos compression.** These are established tools in linear-response theory. The 2006 block-Lanczos TDDFT work and later low-rank response-moment approaches mean that neither continued fractions nor Lanczos are novel by themselves.
7. **Fast RPA evaluation.** Stochastic trace methods, localized RI methods and the 2026 real-space matrix-free Lanczos RPA work already address the cost of evaluating RPA. This proposal is not a claim to have invented matrix-free trace-log evaluation.

Relevant primary references are listed in Section 12.

### The proposed originality boundary

The proposed contribution is the **specific combination** of:

- a density-only *irreducible charge-response closure* (not an atom-centred polarizability model);
- a small, positive, multi-channel spectral representation constrained by response moments and charge conservation;
- spatial propagation through local differential operators, so that the response is not a set of independent point oscillators;
- a collective fluctuation functional of this operator, with no atom partition and no pair list;
- an analytically differentiable energy and potential;
- and a matrix-free implementation whose incremental cost is targeted at O(N log N), rather than a dense response diagonalization.

A systematic search may still find a close precedent for some or all of this architecture. The first work package must test that possibility. No priority claim should be made until the response-operator construction has been compared line by line with local-plasmon vdW-DF, nonlocal polarizability density, hydrodynamic response models and continuum MBD proposals.

---

## 3. Proposed physical model: a spectral-flux response operator

### 3.1 Use charge response, not an origin-dependent dipole-density partition

The primary object should be the irreducible number-density response

\[
\Pi(\mathbf r,\mathbf r';iu)
=\frac{\delta n(\mathbf r)}{\delta v_{\rm eff}(\mathbf r')}
\bigg|_{iu},
\]

or its equivalent longitudinal polarization representation. The charge response is the safer variable: a local dipole/polarizability density can carry origin or gauge ambiguities, whereas the physical density response is defined directly by the response to a scalar potential and obeys particle-number conservation.

Represent the induced charge as the divergence of a polarization-flux field,

\[
\delta n(\mathbf r,iu)=-\nabla\cdot\mathbf P(\mathbf r,iu).
\]

This makes the zero-net-charge response and gauge invariance built-in properties rather than constraints imposed after fitting.

### 3.2 A finite-channel, spatially dispersive susceptibility

The proposed ansatz is

\[
\boxed{
\Pi_{\theta}(iu)
=-\nabla\cdot\left[
\sum_{p=1}^{P}
\mathbf B_p(\mathbf r)\,
\mathcal L_p(iu)^{-1}\,
\mathbf B_p^{\mathsf T}(\mathbf r)
\right]\nabla .
}
\]

Here each channel has a positive, self-adjoint differential operator

\[
\mathcal L_p(iu)
=u^2+\Omega_p^2(\mathbf r)
-\nabla\cdot\mathbf C_p(\mathbf r)\nabla,
\]

with the understanding that the tensor/operator indices are chosen so the channel acts on vector polarization fields. The coefficients have the following roles:

- \(\mathbf B_p(\mathbf r)\): coupling of the local electronic environment to a fluctuation channel;
- \(\Omega_p(\mathbf r)\): local characteristic frequency for that channel;
- \(\mathbf C_p(\mathbf r)\): spatial-dispersion or propagation tensor.

The local data are constructed from density-derived quantities such as

\[
n,\quad \nabla n,\quad \nabla^2 n,\quad
\tau_{ij}(\mathbf r),
\]

where \(\tau_{ij}\) is a gauge-invariant kinetic-stress tensor formed from the occupied Kohn-Sham orbitals. Scalar meta-GGA variables are insufficient for strongly anisotropic environments; the tensorial kinetic information is included to distinguish, for example, in-plane and out-of-plane response in conjugated and layered systems.

The important feature is the inverse differential operator \(\mathcal L_p^{-1}\). It creates a spatially nonlocal response by propagation through a continuum field. This is not a collection of independent atomic oscillators and not merely a two-point kernel tabulated as a function of two local inverse length scales.

The first implementation should use P = 2 or 3 channels. A one-channel limit is a useful diagnostic but is unlikely to describe the range of molecular and metallic response spectra adequately.

### 3.3 Construct the channel spectrum from moments, not fitted C6 values

The model must be passive and causal on the imaginary-frequency axis. Enforce positivity through

\[
\Omega_p^2(\mathbf r)\ge 0,\qquad
\mathbf C_p(\mathbf r)\succeq 0,
\]

and a positive spectral-weight construction for \(\mathbf B_p\).

The channel parameters should be determined by matching a hierarchy of response moments and exact limiting constraints:

1. **Particle conservation:** a constant shift in the scalar potential cannot change the total particle number; the response must have the corresponding null mode.
2. **f-sum rule:** the high-frequency coefficient of the density response must be fixed by the local density and the continuity equation. In the proposed parameterization this constrains the sum of channel oscillator strengths, rather than leaving it as a fit parameter.
3. **Static/compressibility limit:** the zero-frequency response must reproduce the uniform-electron-gas limit and the appropriate long-wavelength compressibility constraint.
4. **Gradient expansion:** the first nonuniform correction must reproduce the known second-order response/energy constraints where available.
5. **Anisotropy:** the tensorial response must transform covariantly under rotations and reproduce the correct isotropic limit when the environment is isotropic.
6. **Stable spectrum:** the spectral representation must remain positive and must not generate unstable negative-frequency modes when fragments are brought together.

A practical construction is a positive Stieltjes/continued-fraction representation of the imaginary-frequency response, with the first few moments fixed by the constraints above. The coefficients are generated from local density and kinetic-stress invariants. This is not a claim that continued fractions are new; the research question is whether a *density-only, spatially dispersive, conserving closure* can be built from a small number of channels and remain transferable.

A useful hierarchy is P = 1, 2, 3, with each increase required to improve independent response data, not merely fitted binding energies. The channel count must remain bounded as the system grows.

### 3.4 Metals must not be treated as an afterthought

A universal response model cannot contain only a finite set of gapped molecular oscillators. Metallic and low-dimensional systems have gapless particle-hole response and nontrivial long-wavelength screening.

The proposal therefore includes a low-frequency transport/continuum channel in the *same* spectral representation. Its coefficient should evolve continuously with the local response descriptors; there should not be a separate “metal correction” selected by a material label. A finite rational representation may approximate the imaginary-axis response, but the model must be tested against the correct small-q scaling and metallic asymptotics. If a bounded number of channels cannot reproduce these limits, the method is not universal enough and should be rejected or substantially redesigned.

The first prototype may be restricted to finite-gap systems, but that restriction must be described as a prototype boundary, not as the final scientific objective.

---

## 4. From the response operator to a single many-body correlation functional

Couple the model irreducible response through the Coulomb interaction. Define

\[
\chi_{\lambda}=\Pi_{\theta}
+\lambda\Pi_{\theta}v\chi_{\lambda},
\]

where \(v(\mathbf r,\mathbf r')=|\mathbf r-\mathbf r'|^{-1}\). The collective fluctuation contribution can be written in ACFDT form,

\[
E_{\rm coll}[n]
=-\frac{1}{2\pi}\int_0^\infty du\int_0^1d\lambda\,
\mathrm{Tr}\{v[\chi_{\lambda}(iu)-\Pi_{\theta}(iu)]\},
\]

with signs fixed consistently with the response convention. Equivalently, it can be expressed as a trace-log of the corresponding positive imaginary-frequency operator.

The purpose of this expression is not to claim that ACFDT is new. It is to let all orders of Coulomb-mediated coupling between the continuum response channels emerge from one energy expression. At second order in the interfragment Coulomb coupling, the expression reduces to the Casimir-Polder structure and therefore produces an R^-6 asymptote if the isolated-fragment frequency-dependent response is correct. Higher orders provide collective screening and nonadditive interactions without adding explicit three-body or four-body corrections.

### 4.1 Why the model can produce pair and many-body dispersion together

For two separated fragments, the response operator becomes approximately block diagonal before the fragments are coupled. The interfragment Coulomb operator links the two blocks. Expanding the trace-log to second order gives a term of the form

\[
E_{AB}^{(2)}\sim -\int_0^\infty du\,
\mathrm{Tr}[\Pi_A v_{AB}\Pi_B v_{BA}],
\]

whose dipole limit is the Casimir-Polder interaction. The next terms in the same trace-log contain repeated coupling and collective screening. There is no separate pairwise-versus-many-body switch.

### 4.2 Short-range correlation and double counting

This is a central theoretical risk. The collective response model will contain some short-range correlation. Adding it to an ordinary semilocal correlation functional without a consistent counterterm would double count correlation.

The proposal is to define one matched functional,

\[
E_{xc}^{\rm SFR}
=E_x^{\rm base}+E_c^{\rm base}
+\Delta E_{\rm coll}^{\rm SFR},
\]

where \(\Delta E_{\rm coll}^{\rm SFR}\) is not an empirical damped correction. It is the collective response energy minus a local reference contribution fixed by requiring:

- the uniform-electron-gas limit to be correct;
- the known second-order gradient coefficient/response limit to be recovered where applicable;
- the nonlocal increment to vanish in the uniform limit;
- and the high-wavevector short-range contribution not to duplicate the chosen base correlation.

The exact algebraic form of this counterterm is a deliverable of Work Package 1. If it can only be obtained by introducing several empirical damping parameters, the proposal has failed its own “universal functional” criterion.

A range-separated Coulomb derivation may be used as a *mathematical route* to obtain the complement, but range separation itself is not claimed as novel and the final method must not depend on system-specific damping.

---

## 5. Computational complexity: the go/no-go criterion

### 5.1 What must be avoided

The following implementation is rejected:

- explicitly form a dense response matrix of dimension proportional to the number of grid points or transitions;
- diagonalize a dense coupled-oscillator matrix for every geometry;
- enumerate atom pairs or triples;
- run a conventional RPA calculation at each SCF iteration;
- use a number of frequency poles or oscillator channels that grows with system size.

Any of these choices would make the method either an RPA variant or an expensive post-SCF correction, not a practical universal functional.

### 5.2 Matrix-free implementation

Discretize the response fields on a real-space grid or adaptive multiresolution basis with M points. For a fixed number P of channels:

- local differential operators are applied with sparse stencils or multigrid;
- Coulomb applications use FFTs, multigrid or a hierarchical FMM/H-matrix representation;
- trace-log quantities are evaluated using stochastic Lanczos quadrature or a controlled polynomial approximation;
- all random vectors are reused between nearby geometries to reduce noise in energy differences and forces;
- the same operator actions are used for energy, density derivative and nuclear forces.

The intended complexity at fixed accuracy per atom is

\[
O(N_{\rm probe}N_{\rm Lanczos}P M\log M),
\]

where the number of channels, probes and Lanczos steps should remain approximately bounded for the targeted systems. Since M is proportional to system size at fixed resolution, the target incremental scaling is O(N log N), not O(N^3).

This is a *conditional target*, not a theorem. The stochastic error, the number of Lanczos steps, the low-frequency metallic convergence and the preconditioner may all worsen with system size. They must be measured. A fixed number of random probes is acceptable only if self-averaging or correlated sampling maintains the required error per atom and in relative energies.

A second implementation route is to rewrite the finite-pole model as a block oscillator operator and evaluate a zero-point-energy trace involving a square-root matrix function. This may remove explicit frequency quadrature, but it does not remove the need for matrix-free trace-function evaluation. It is an alternative implementation, not a separate physical model.

### 5.3 Practical acceptance targets

The method is worth continuing only if all of the following are reached:

1. No dense diagonalization and no atom-pair enumeration.
2. The response-model contribution is no more than about 2x the cost of its parent meta-GGA calculation for systems with several hundred to a few thousand atoms, after warm-up and parallel efficiency are included.
3. The incremental cost shows near-linear or N log N growth over at least one decade in system size at fixed accuracy per atom. A nominal asymptotic label is not enough; wall-clock data are required.
4. The number of response channels remains fixed (target P ≤ 3 initially).
5. Forces and the density derivative converge smoothly enough for geometry optimization and molecular dynamics.
6. The model is materially cheaper than a converged RPA calculation while improving substantially on a semilocal functional for dispersion-dominated systems.

If the response model requires tens or hundreds of frequency channels, dense eigenvalue decompositions, or a rapidly growing stochastic sample count, stop. The scientific idea may remain interesting, but it is not the practical functional sought here.

---

## 6. Self-consistency, derivatives and numerical stability

The functional must be self-consistent. It is not sufficient to evaluate a dispersion energy on a frozen density.

For the density-dependent response operator,

\[
v_c^{\rm SFR}(\mathbf r)
=\frac{\delta E_c^{\rm SFR}}{\delta n(\mathbf r)},
\]

including the implicit dependence of \(\mathbf B_p\), \(\Omega_p\), \(\mathbf C_p\), and the counterterm on density and kinetic-stress descriptors.

The derivative of the trace-log can be organized using

\[
\delta\ln\det A=\mathrm{Tr}(A^{-1}\delta A),
\]

and implemented through the same linear solvers used for the energy. Nuclear forces require the explicit derivatives of the response coefficients and grid/basis representation; they must not omit density-mediated terms.

Required numerical tests include:

- invariance under translation and rotation;
- correct response to a constant scalar-potential shift;
- positive imaginary-frequency response and stable coupled modes;
- smooth forces across changes in local density descriptors;
- grid and boundary-condition convergence;
- size consistency for infinitely separated fragments;
- correct periodic-cell stress and vacuum convergence.

A functional derivative that is formally available but too noisy or too expensive to use in SCF is not acceptable.

---

## 7. Validation strategy: test the response before the binding energy

Do not start by fitting S66 or another equilibrium dimer energy set. That would reward cancellation between exchange and correlation and would hide a defective response model.

### Phase A: isolated response

Test atoms and small molecules against independent frequency-dependent polarizability data:

- static polarizabilities;
- imaginary-frequency polarizability curves;
- oscillator-strength sum rules;
- anisotropy of aromatic and conjugated molecules;
- integrated C6 values.

The response model is trained/derived from uniform-gas and response constraints, not fitted to the same molecular C6 values used in the test.

### Phase B: asymptotic dimers

Use rare-gas dimers, H2, methane, benzene and naphthalene dimers. Evaluate the full interaction curve, not just the minimum. Check that

\[
-R^6 E_{\rm disp}(R)\to C_6
\]

after non-dispersion contributions are separated or become negligible. Also test anisotropic orientations.

A reasonable initial gate is a median C6 error below 5–10% for closed-shell atoms and small molecules, with no systematic element- or orientation-dependent bias. If the spectral closure cannot reach this level without molecule-specific fitting, stop or improve the response construction.

### Phase C: nonadditivity

Use water trimers, aromatic trimers and the 3B-69-type many-body benchmark family. Compare the explicit three-body component and total trimer nonadditivity against high-level references. A target of roughly 10–15% error for the leading nonadditive contribution is a reasonable early threshold; it should be tightened for a mature functional.

### Phase D: extended systems

Test molecular crystals, ice, graphite/graphene, layered insulators and molecule–surface adsorption. Crucially include a metal-surface case and a low-dimensional system. A molecular-only benchmark is insufficient to support a universal claim.

### Phase E: cost and robustness

Scale from tens to thousands of atoms with fixed numerical tolerances. Report energy error per atom, energy-difference noise, number of operator applications, SCF iterations, wall time, memory, parallel efficiency and force error. Report performance against PBE-D4, a meta-GGA plus rVV10, MBD-NL and RPA where feasible.

---

## 8. Work plan and decision gates

### WP1 — Prior-art kill search and exact operator derivation

**Goal:** determine whether the proposed spectral-flux closure is genuinely distinct from existing local-plasmon, nonlocal polarizability-density, hydrodynamic response, continuum MBD and response-moment methods.

Deliverables:
- a technical comparison table with equations, not just titles;
- exact conservation and f-sum derivation;
- uniform-electron-gas limit;
- short-range counterterm derivation;
- a clear statement of which coefficients are fixed by theory and which require approximation.

**Stop condition:** a close prior method already contains the same density-derived multi-channel differential response operator and collective trace-log energy. If so, do not rename it; identify a real missing limitation or abandon this direction.

### WP2 — One-dimensional and homogeneous tests

Implement the response channels in 1D toy models and homogeneous electron gas. Verify positivity, asymptotic moments, compressibility and the exact limiting response available for these models.

**Stop condition:** the local closure violates sum rules or produces unstable modes unless extensive empirical fitting is introduced.

### WP3 — Three-dimensional isolated molecules

Implement the operator on a real-space grid. Test polarizability spectra and C6 for small molecules. Derive analytic density derivatives.

**Stop condition:** accuracy is not competitive with rVV10/MBD at similar cost, or forces are unstable.

### WP4 — Collective response and extended matter

Add periodic Coulomb solvers, the gapless response channel and nonadditive benchmarks. Test size scaling.

**Stop condition:** metallic/low-dimensional response requires a number of modes or a dense response treatment that destroys the cost advantage.

### WP5 — General-purpose functional and release

Only after the physics and complexity gates pass should the base exchange/short-range correlation be optimized. Publish the response closure, functional, implementation and validation dataset separately so the source of each improvement is identifiable.

---

## 9. What would count as a real scientific result?

A successful paper would not merely report a lower dimer MAE. It would demonstrate all of the following:

1. A new, explicitly defined density-derived response operator with a controlled spectral representation.
2. Exact compliance with particle conservation and the leading response sum rules by construction.
3. A derivation of the short-range complement that prevents correlation double counting without system-specific damping.
4. Correct R^-6 asymptotics and useful C6 coefficients across different electronic environments.
5. Nonadditive collective dispersion emerging from the same operator, not added by a separate correction.
6. A self-consistent functional derivative and analytic forces.
7. Demonstrated near-linear or N log N incremental cost over realistic system sizes.
8. Competitive accuracy against MBD-NL and RPA, including an honest failure analysis for metals and layered systems.

If the method only improves small molecular dimers, it is not a universal solution. If it captures many-body response but costs as much as RPA, it is not a practical functional. Both conditions are mandatory.

## 10. Main scientific risks

| Risk | Why it matters | Required response |
|---|---|---|
| Local descriptors do not determine enough of the response spectrum | Two environments can share similar local descriptors but have different excitation spectra | Increase the moment order or add spatial propagation; do not fit pair energies as a workaround |
| Too few spectral channels | One/two poles may miss low-lying charge-transfer or continuum response | Establish a convergence hierarchy in P; reject if P grows with N |
| Metallic response is not represented | A finite gapped oscillator model gives the wrong low-frequency asymptotics | Add a physically derived gapless channel in the same operator; no metal-specific correction |
| Short-range double counting | The response model includes local correlation already represented in the base DFA | Derive the counterterm from UEG and gradient constraints; no empirical damping |
| Stochastic trace noise | Energy differences and forces may be unusable | Correlated sampling, deterministic control and error bars; stop if sampling grows badly |
| Response instability | Coupled channels can develop negative modes | Enforce positive spectral weights and a stable Coulomb-coupling construction |
| Prior-art overlap | Related nonlocal response and continuum MBD ideas exist | Complete WP1 before claiming novelty |

---

## 11. Why this is preferable to the obvious alternatives

- **Better D3/D4:** efficient and useful, but remains an atom-centred correction and does not provide a single continuous response theory.
- **A new MBD parametrization:** risks repeating existing oscillator models and still has difficulties with delocalized or metallic response.
- **Another VV10/vdW-DF kernel:** may improve a benchmark but does not address the response representation and collective screening in a fundamentally new way.
- **Full RPA/ACFDT:** more systematic but too expensive for the intended role. Existing low-scaling implementations are impressive, but the target here is a much smaller density-derived response model.
- **An unconstrained ML model of binding energies:** offers no guarantee of sum rules, causality, or asymptotic transferability.

The spectral-flux proposal is attractive only if its compact operator is demonstrably sufficient. It is not attractive merely because it has an elegant field-theory formulation.

---

## 12. Selected prior literature

1. M. Dion et al., “ van der Waals Density Functional,” *Phys. Rev. Lett.* **92**, 246401 (2004). DOI: [10.1103/PhysRevLett.92.246401](https://doi.org/10.1103/PhysRevLett.92.246401).
2. O. A. Vydrov and T. Van Voorhis, “Nonlocal van der Waals density functional: The simpler the better,” *J. Chem. Phys.* **133**, 244103 (2010). DOI: [10.1063/1.3521275](https://doi.org/10.1063/1.3521275).
3. M. Shahbaz and K. Szalewicz, “Dispersion Energy from Local Polarizability Density,” *Phys. Rev. Lett.* **122**, 213001 (2019). DOI: [10.1103/PhysRevLett.122.213001](https://doi.org/10.1103/PhysRevLett.122.213001).
4. J. Hermann and A. Tkatchenko, “Density Functional Model for van der Waals Interactions: Unifying Many-Body Atomic Approaches with Nonlocal Functionals,” *Phys. Rev. Lett.* **124**, 146401 (2020). DOI: [10.1103/PhysRevLett.124.146401](https://doi.org/10.1103/PhysRevLett.124.146401).
5. P. Szabó et al., “Four-Dimensional Scaling of Dipole Polarizability in Quantum Systems,” *Phys. Rev. Lett.* **128**, 070602 (2022). DOI: [10.1103/PhysRevLett.128.070602](https://doi.org/10.1103/PhysRevLett.128.070602).
6. S. Góger, P. Szabó, D. V. Fedorov and A. Tkatchenko, “Non-Local Polarizability Density and DFT,” Psi-k Conference contribution (2022), [record and poster](https://orbilu.uni.lu/handle/10993/54823). This is a poster, not a peer-reviewed functional paper, but its stated research objective overlaps strongly and must be examined.
7. B. Walker, A. M. Saitta, R. Gebauer and S. Baroni, “Efficient Approach to Time-Dependent Density-Functional Perturbation Theory for Optical Spectroscopy,” *Phys. Rev. Lett.* **96**, 113001 (2006). DOI: [10.1103/PhysRevLett.96.113001](https://doi.org/10.1103/PhysRevLett.96.113001).
8. A. Scherrer and D. Sebastiani, “Moment expansion of the linear density-density response function,” *J. Comput. Chem.* **37**, 665–674 (2016). DOI: [10.1002/jcc.24248](https://doi.org/10.1002/jcc.24248).
9. “Subquadratic-scaling real-space random phase approximation correlation energy calculations for periodic systems with numerical atomic orbitals,” *Phys. Rev. B* **109**, 035103 (2024). DOI: [10.1103/PhysRevB.109.035103](https://doi.org/10.1103/PhysRevB.109.035103).
10. A. Haque et al., “Highly Parallel Real-Space Random Phase Approximation Using Lanczos Quadrature and Interpolation,” arXiv:2609.16408 (2026), [arXiv:2609.16408](https://arxiv.org/abs/2609.16408). This is an important 2026 preprint on matrix-free real-space RPA and must be considered when evaluating the cost advantage.

---

## Final recommendation

**Proceed only with WP1 and WP2 initially.** Do not begin a large implementation or tune a molecular benchmark before the response operator, sum-rule closure and short-range complement are derived.

The strongest scientific possibility is a density-derived, spatially dispersive response theory whose collective fluctuations generate both pair dispersion and many-body screening. The strongest reason to stop is equally clear: if the local spectral closure cannot reproduce the required response with a bounded number of channels, or if its trace-functional evaluation does not remain near O(N log N), it is not worth pursuing as a practical universal functional.
