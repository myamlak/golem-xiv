# Research-agent prompt: find genuinely original, computationally viable directions for three foundational DFT problems

## Mission

Act as an independent theoretical/computational electronic-structure research group. Develop **genuinely original and scientifically promising** research proposals for all three problems below:

1. A universal dispersion-inclusive exchange–correlation functional.
2. A theoretically sound and computationally tractable DFT framework that is not restricted to a single Kohn–Sham determinant.
3. A DFT-based excited-state theory that can handle states with substantial double and higher excitation character, where ordinary adiabatic TDDFT/TDA/RPA are structurally inadequate.

The output must contain **three separate research proposals**, one per problem, plus a short section identifying useful cross-connections among them. Do not assume that one grand unified construction is automatically better.

**Originality is mandatory. Computational viability is mandatory. Scientific significance is mandatory.** A proposal that is merely a new parameterization, a new acronym for an existing method, a machine-learning fit to a known model, or a brute-force calculation made fashionable by a new implementation does not qualify.

Do not merely write a literature review. Think constructively: formulate new mathematical objects, derive possible working equations, identify algorithms, estimate costs, and specify experiments that could falsify the proposal. But do not invent novelty. If the literature already contains an equivalent method, say so and reject the idea.

## Context and constraints

The research target is a practical, general-purpose quantum-chemistry/DFT method, not a small-system demonstration that scales exponentially or an approach that is only useful for one narrow chemical class. Assume a serious electronic-structure codebase and numerical library are available, so matrix-free algorithms, tensor factorizations, low-rank linear algebra, GPU/CPU kernels, and rigorous numerical diagnostics are realistic implementation options. However, the method must remain useful beyond toy systems.

The current date is 20 December 2026. Search and assess relevant literature up to that date. Prioritize primary papers, theoretical derivations, recent reviews, and implementations. Compare publication dates with online posting dates where relevant. Do not treat absence from a quick web search as proof of originality.

## The three problems

### Problem A — Universal dispersion-inclusive DFT

Goal: design a genuinely universal exchange–correlation functional that includes dispersion and collective electronic correlation intrinsically, rather than relying on a collection of D3/D4/MBD/post-hoc corrections or a narrow family of empirically damped nonlocal kernels.

Requirements:
- Correct asymptotic dispersion and physically meaningful frequency-dependent response.
- Many-body screening and nonadditive interactions, not only pairwise C6 terms.
- Transferability across finite molecules, molecular crystals, layered materials, surfaces, insulators, semiconductors, and metals—or an explicit, physically justified domain of validity.
- Self-consistent functional derivative, forces, and ideally stress tensors.
- Computational scaling that is meaningfully closer to semilocal/hybrid DFT than full RPA/ACFDT. Derive the scaling and rank/accuracy dependence. Do not merely write “linear scaling.”
- No hidden atom-pair enumeration, unbounded number of oscillator channels, or expensive full response calculation.

Do not simply repeat: vdW-DF/vdW-DF2/vdW-DF3/VV10/rVV10, MBD/MBD-NL, TS/XDM/D3/D4, nonlocal polarizability-density functionals, plasmon-pole kernels, or ML models that predict C6/dispersion energies. Treat the continuum polarizability-response idea, tensorial response kernels, and response-learning proposal already considered in prior work as **known/occupied territory to distinguish from**, not as new contributions by themselves.

### Problem B — DFT beyond a single Kohn–Sham determinant

Goal: formulate a theoretically justified reference and functional framework whose basic correlated object is richer than one Slater determinant, but whose cost is polynomial and practically competitive for medium and large systems.

Requirements:
- A clear variational, constrained-search, or otherwise rigorous foundation.
- Correct fermionic antisymmetry, particle number, spin, size consistency, and representability constraints.
- A route to treat static and dynamic correlation without double counting.
- A tractable approximation to the correlated reference and its energy/derivatives.
- Explicit computational complexity in basis size, active/local rank, and system size.
- It must not be a disguised full CI, exponentially deep circuit, or a method whose formal exactness makes implementation impractical.

Do not simply repeat: multiconfiguration KS, MC-PDFT, CAS-srDFT, GOK/N-centered ensemble DFT, RDM/v2RDM functionals, multistate DFT/MSDFT and NOSI, pair-density DFT, DFT-MRCI, selected CI, ordinary Jastrow/AGP/Pfaffian ansätze, or the previously considered “correlator-manifold constrained-search” proposal. Explain exactly what unresolved structural limitation remains in each nearby method before proposing an alternative.

### Problem C — DFT-based excited states beyond single excitations

Goal: develop a general theory that predicts multi-excitation-dominated states without the ad hoc selection and pole fitting characteristic of many dressed approaches, and without the cost of explicitly constructing the full 2p2h/3p3h space.

Requirements:
- Correctly distinguish exact TDDFT from the practical adiabatic-kernel limitation. The exact frequency-dependent kernel can, in principle, describe multi-excitation poles.
- Treat genuinely mixed single/double/higher states, near-degeneracies, avoided crossings, dark states, charge-transfer states, and state-specific transition properties.
- Do not assume all relevant excited states are dipole allowed. A pure double excitation may have zero one-body oscillator strength; its energy may require a pair or other higher-body probe.
- No manually selected double excitations, no hand-tuned pole frequencies, no target-specific couplings, and no training/test leakage.
- Must be computationally cheaper than explicit full doubles-space approaches at a useful accuracy level.
- Explain whether the result is a new density functional, a response theory, an excited-state variational method, or a hybrid—and do not blur these categories.

Treat as prior art, not novelty: dressed TDDFT (DSPA/DTDA/DSMA and variants), frequency-dependent BSE-derived kernels, ADC and EOM-CC, CIS(D), second RPA/SRPA, ERPA, TDDM/BBGKY closures, RDM-based response, ensemble and multistate DFT, XDFT/constrained DFT, spin-flip TDDFT, pp-RPA, particle-vibration coupling, tensor-network dynamics, and ordinary Liouville–Lanczos TDDFT.

An operator-Krylov hierarchy generated by commutators and compressed pair channels has already been floated as a **candidate**. Do not simply restate it. First test whether it is genuinely distinct from SRPA/ERPA/ADC, whether its metric can be evaluated without expensive high-order RDMs, and whether its retained rank scales favourably. If it fails, find a different direction.

## Originality standard: apply a novelty firewall

For every serious candidate, provide a “nearest prior art” table with at least five entries. For each entry state:

1. What the prior method actually does (not just its name).
2. Which mathematical object or approximation is shared with the proposed idea.
3. What the proposed idea changes in a substantive, testable way.
4. Why that difference could not be described as a parameter change, a trivial combination, or an implementation optimization.
5. What search terms, citations, and adjacent fields could still reveal an earlier equivalent.

Search across quantum chemistry, condensed-matter response, nuclear many-body theory, quantum statistical mechanics, Green’s functions, reduced-density-matrix theory, field theory, tensor networks, and mathematical numerical analysis. The most relevant idea may exist under a different name in another field.

A proposal is **not original** if its only differences are:
- different names for existing variables;
- additional fitted parameters;
- using a neural network in place of a known parametrization;
- changing an atom-centered representation to a grid representation without new physics;
- combining two known methods without a new theorem or meaningful computational benefit;
- using a standard low-rank decomposition or Lanczos solver on an unchanged high-cost problem.

If no sufficiently original candidate survives, explicitly report “no credible original proposal found” for that problem and explain what remains open. Do not manufacture novelty to fill the page.

## Computational viability standard

For every candidate derive:

- asymptotic time complexity in basis dimension \(M\) and electron count \(N\);
- memory complexity;
- the dependence on any retained rank, number of modes, active space, auxiliary channels, frequency points, or stochastic samples;
- the likely scaling of that auxiliary dimension with system size;
- dominant contractions and realistic bottlenecks;
- how screening, locality, hierarchical matrices, density fitting, tensor hypercontraction, stochastic estimators, or matrix-free methods could help;
- what happens in delocalized, metallic, strongly correlated, or near-degenerate limits;
- whether analytic gradients/forces and self-consistency remain tractable.

Do not assume the low-rank dimension stays small. Prove it where possible, or propose a systematic size-series experiment to measure it. State the failure condition explicitly.

A method that inherits full RPA/ACFDT cost is not an acceptable “efficient functional.” A method that requires the complete doubles space is not an acceptable “efficient excited-state theory.” A beyond-KS method that only works in tiny active spaces is not a universal solution unless its embedding cost is demonstrably controlled.

## Theoretical soundness standard

For each candidate, identify:

- the exact formal starting point (Hohenberg–Kohn/Levy constrained search, Runge–Gross/van Leeuwen, ensemble variational principle, ACFDT, BBGKY, Green’s functions, Feshbach projection, etc.);
- assumptions and domain of validity;
- symmetries and conservation laws;
- antisymmetry/representability constraints where applicable;
- size consistency/separability;
- stability, positivity, causality, and sum rules;
- functional derivatives and forces;
- double-counting risks;
- limiting cases in which the exact or known answer is recovered.

Distinguish a mathematically exact formal expression from a practical approximation. “The exact functional exists” is not a proposal.

## How to think: required workflow

### Step 1 — Build a current prior-art map

For each problem, produce a concise map of the methods closest to the desired goal. Include primary citations and publication years. Explicitly include the relevant 2025–2026 developments. Search adjacent fields, not just DFT keywords.

### Step 2 — Identify the real bottleneck

Do not begin with a fashionable tool. Identify the structural information missing from the conventional method and why existing approaches pay too much computationally or introduce arbitrariness. State which information is irreducible and which is a representation artifact.

### Step 3 — Generate multiple genuinely different hypotheses

Generate at least three conceptually distinct approaches for each problem. Do not merely vary a parameter, basis, or ML architecture. At least one approach per problem should be a non-obvious connection to another field, but the connection must be derived rather than name-dropped.

### Step 4 — Derive the strongest candidate

Choose the candidate with the best joint score for originality, physics, and cost. Derive its core equations far enough that a specialist can identify errors. Show a minimal working construction and how the approximation enters.

### Step 5 — Try to kill it

Act as a hostile but fair referee. Search directly for equivalent methods. Derive the worst-case scaling. Test limiting cases analytically. Identify any hidden need for full RDMs, full response functions, full doubles spaces, or exponential wavefunctions. Compare with the strongest existing competitor at equal accuracy, not equal method labels.

### Step 6 — Set a small decisive prototype

Choose the smallest model systems that can decisively prove or disprove the central claim. Specify exact benchmarks, reference data, observables, tolerances, and computational measurements. Avoid large software implementation before the decisive physics and scaling tests pass.

### Step 7 — Give an explicit go/no-go recommendation

The recommendation must say one of:
- **Pursue:** the concept appears both original and computationally promising; identify first implementation milestone.
- **Pursue only after a novelty check:** technically promising but priority is uncertain; name the exact literature gap to verify.
- **Do not pursue:** novelty is weak, physics is unsound, cost is too high, or a known method is already superior.

## Required format of each research proposal

1. **Working title** (non-marketing, descriptive).
2. **One-paragraph thesis**: what is new and why it matters.
3. **The real scientific bottleneck**.
4. **Nearest prior art and novelty firewall**.
5. **Core mathematical construction**, with equations and definitions.
6. **Algorithm**, step by step.
7. **Computational complexity**, including scaling of adaptive ranks.
8. **Formal properties**: exact limits, conservation, causality/positivity, representability, size consistency, derivatives.
9. **First prototype** and exact benchmark systems.
10. **Strongest competing methods** and comparison at equal cost/accuracy.
11. **Failure modes and kill criteria**.
12. **Go/no-go judgement** and a realistic first paper claim.

## Scoring rubric

Score each final candidate from 0 to 10 on:

- Originality (weight 30%).
- Theoretical soundness (weight 20%).
- Computational viability (weight 25%).
- Universality/transferability (weight 15%).
- Implementation and validation clarity (weight 10%).

A candidate cannot be recommended for pursuit if it scores below 7/10 for originality or below 7/10 for computational viability, regardless of its total score. Explain each score with evidence.

## Important intellectual rules

- Do not confuse “not found in the first search page” with “new.”
- Do not hide uncertainty about priority. Provide a novelty-risk assessment.
- Do not use “universal” unless the same construction has a defensible route across distinct electronic regimes.
- Do not claim linear scaling without showing why the rank or screening length does not grow with system size.
- Do not equate an accurate equilibrium energy with correct long-range response, excited-state pole structure, or many-body physics.
- Do not assume a density functional must be an integral of a semilocal energy density; consider nonlocal, operator-valued, ensemble, and response-functional objects, but justify them.
- Do not assume the best solution must remain conventional TDDFT. It may be a new DFT-based variational or response framework, but state clearly what it is.
- Preserve the user's requirement: **originality is a hard constraint, not a desirable bonus**.

## Prior work already discussed with the user — explicitly avoid superficial repetition

The following directions have already been proposed and should not be presented again without a substantive new derivation and a clear prior-art distinction:

- **Dispersion:** a continuum tensorial frequency-dependent response/polarizability field coupled through a Dyson/ACFDT-like equation; a machine-learned spectral response model; range-separated short-/long-range matching. These concepts overlap with known vdW-DF, MBD-NL, nonlocal polarizability-density, plasmon-response, and ML nonlocal-functional literature. Find a genuinely different physical representation or computational principle.
- **Beyond single KS determinant:** a constrained-search correlated reference built from sparse particle-number/spin-conserving correlator circuits or a low-depth correlator manifold, with a residual correlation functional. Do not simply rename tensor-network, Jastrow, AGP, multiconfigurational KS, v2RDM, or multistate DFT.
- **Excited states:** an adaptive operator-Krylov response hierarchy in which commutators generate pair/higher-rank channels that are compressed and controlled by response moments. This may be a promising candidate, but it must be challenged against SRPA, ERPA/TDDM, ADC/EOM-CC, Liouville–Lanczos, and low-rank doubles response. Do not repeat it unless you prove a substantive distinction and a real scaling advantage; otherwise propose a different approach.

## Final deliverable

Produce:

- one self-contained Markdown research proposal for each of the three problems;
- one cross-problem synthesis explaining any shared mathematical ideas without forcing artificial unification;
- one concise decision table ranking all candidates by originality and computational viability;
- a full bibliography with DOI/URL and publication year;
- a separate list of unresolved novelty questions that require human expert verification.

Be rigorous, inventive, and skeptical. The objective is not to generate three attractive stories. The objective is to find at least one research programme that an expert could plausibly spend several years pursuing because it is both **new and worth the effort**.
