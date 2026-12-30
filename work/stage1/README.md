# Stage 1 work directory

Scripts and results for the short-range correlation stage.

## Task 1: two electrons in a well
- `pair_lib.py` exact relative-motion solver and oscillator-basis radial HF solver.
- `task1_pair_table.py` computes the 40-width x 8-mu pair table.
- Results: `pair_table.csv` (long), `pair_table_shortrange.csv` and `.txt` (e_pair by s and mu),
  `pair_table_samewell.csv` (same-well sensitivity), `pair_table_convergence.json` (grid check).

## Task 2: four electrons in a well
- `ho_integrals.py` real oscillator basis ERIs; `ho_complex.py` complex basis ERIs;
  `fci4.py` four-electron FCI in the M_S=0, M_L=0, even-parity sector;
  `hf_well.py` RHF and UHF references; `well4_grid.py`/`well4_averages.py`/`well4_fields.py`
  four-electron hole-variance averages.
- `task2_four_electrons.py`, `task2_worker.py`, `task2_width_worker.py`,
  `task2_extrapolate.py` run and extrapolate the table.
- Results: `task2_table_N2_N5.json`, `task2_N5.json`, `task2_N6.json` (when present),
  `task2_four_electrons_table.txt`, `task2_extrapolated.json`.

## Task 3: hole variance
- `hole_variance.py` two-pass grid implementation and tests; output `hole_variance_test.log`.

## Task 4: candidate N functions and gates
- `candidates.py`, `pair_interp.py`, `atoms_probe.py`, `atoms_gate.py`,
  `l9_eval.py`, `l9_cand.py`, `l8_check.py`, `l11_check.py`.
- `srxc.py`, `reserve_eval.py`, `g2_score_reserve.py` reserve evaluation.
- `molecule_eval.py`, `g2_run.py`, `g2_export_scores.py`, `g2_score_candidates.py` G2/97
  evaluation (base functional and `broad_set.py` scores in `g2_broad_set_*.out`).
- Tables: `atoms_table.txt`, `gate_tables.txt`, `g2_cand_scores.json`, `g2_reserve_score.json`.

## Notes
`NOTES.md` is the running log of definitions, verification, failed runs and open questions;
`summary_results.md` lists the gate outcomes.
