# Probe scripts

Small PySCF tests behind the proposals. Logs sit next to the scripts under the same name.

- Proposal A, final model: `a_field_smear.py` (C6, dimers, controls through environment variables XC, GAP, NOAVG, SM, AN, GR, RR). Logs: `a_field_smear.log` (PBE orbitals), `a_field_hf.log` (HF orbitals), `a_field_smear2.log` (VV10-gap control, more dimers), `a_field_checks.log` (argon curve, no averaging), `a_field_benzene.log`.
- Proposal A, chains: `a_chain_ref_aug.py` (coupled Hartree-Fock references), `a_lt_aniso.py` (VV10 polarizability model and local version of the new gap).
- Proposal A, steps on the way: `a_loctensor_c6.py` (its LTt column depends on the axes and must not be used), `a_lt_s22.py` with `nlk.c`, `a_field_coupled.py`, `a_field_tensor.py`, `a_field_hole.py`, `a_field_lambda.py`, `a_field_pgg.py`, `a_field_dimer.py` (diverges, kept as the no-smearing control).
- Proposal B, final model: `b_lib.py` (library), `b_dimerF_hubbard.py` (derives the two-site function, Hubbard tests, needs mpmath), `b_shared2.py` (all molecules, column "odd"), `b_controls.py` (which ingredient matters), `b_checks.py` (size consistency, ethylene twist, H4, N2 in cc-pVTZ), `b_relax.py` and `b_bond.py` (orbital adjustment and bond energies, common log `b_relax_bond.log`).
- Proposal B, steps on the way: `b_dimerF_mol.py`, `b_dimerF_ks.py`, `b_shared.py`. Rejected ideas: `b_magnon_hubbard.py`, `b_renorm_hubbard.py`.
- Rejected pair lattice: the other files starting with `b_`. Shared by the pair lattice and C: `bc_`, `theorem_check.py`. Proposal C: `c_`.

Example: `XC=hf GR=30,110 python3 a_field_smear.py Methane_dimer def2-tzvpp`. Needs pyscf, numpy, scipy and ase. Some scripts contain absolute paths to the folder they ran in; adjust these first. Run the new B scripts from the probes folder with `PYTHONPATH=. OMP_NUM_THREADS=1`.

## Added for the Phase 2 programs

- A and B on one range-separated base: `b4_rsh.py` (environment: MU, AMP=G for the unpaired response, BAS), `ab_dimer.py`.
- B: `b2_lib.py` (energy and pair density), `b2_n2.py`, `b2_bond.py`, `b2_ref_n2.py`, `b2_scf.py`, `b3_weights.py`. Self-consistent version in `../proto_b`.
- A: `a_rsh.py` (dimers), `a_rsh_c6.py` (C6), `a_mbd_chain.py` (atomic oscillators), `a_esr.py` (rejected short-range term).
- C: `c2_design.py`, `c2_run.py` (sampling), `c3_space.py` (orbital choice).

## Added for the general research program (files `r3_*`)

These scripts read and write in `/tmp/w`; create it first or adjust the paths. Results are in the logs and in `g2json`.

- Models: `r3_models.py` (random systems), `r3_twochannel.py` (both channels, F for negative values), `r3_ppchannel.py` (pair channel), `r3_dispersion.py` (two distant systems), `r3_onatom.py` (one pair and several empty orbitals).
- Molecules: `r3_g2.py` with `r3_srgga.py` (G2/97; environment MU, BASE=lda|gga|mgga, KOS, BAS), `r3_budget.py` (long-range second order), `r3_errormap.py`; analysis `g2an.py`, `g2anf.py`, `budan.py`.
- Base functional: `r3_harmonium.py` (two electrons in a well), `r3_pairs.py` (many pairs), `he*.py`, `h1e.py` (atoms).
- C: `r3_c_local.py` (two separate molecules).
