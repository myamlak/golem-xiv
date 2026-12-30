# golem-xiv

Research programme on a correlation functional with four parts that share their ingredients: a
short-range base correlation from two electrons in a well, bond correlation with a bond-flow
weight and optimised orbitals, dispersion as the long-range charge channel with the bond part
subtracted, and double excitations from a determinant energy. The master document is
[program/PHASE2-programs.md](program/PHASE2-programs.md); it defines seven stages, their gates,
checkpoints, stop rules and publication conditions.

## Layout

| Path | Content |
|---|---|
| `program/` | The supplied programme snapshot, kept as delivered. `PHASE2-programs.md` is the master document; `harness/` holds the law tests (`laws.py`), model verifier (`check_limits.py`), and checkpoint packer (`return_package.py`); `probes/` holds the exploratory scripts and logs; `cpp/correlation` and `patches/` hold an earlier qcx module kept on hold; `inputs/` holds earlier proposals. |
| `tools/` | `check_laws.py` compares the law tests with recorded values and keeps the ledger of final tests; `pack_checkpoint.py` builds and verifies a checkpoint package; `provenance.py` records commit, uncommitted changes, packages and inputs. |
| `tests/` | Tests of the harness and the tools: `python -m pytest tests`. |
| `work/` | Active scripts, tables and results for the stages. |

## Environment

Python 3.12 or later (the pinned NumPy and SciPy need it) with the packages in [requirements.txt](requirements.txt). Install with
`python -m pip install -r requirements.txt`. The probe scripts read and write under `/tmp/w` by
default and some carry absolute paths; adjust those before running them. Run the harness from
`program/harness` with `OMP_NUM_THREADS=1`, for example:

```
python laws.py --list
python laws.py --candidate flow_spin
```

## Rules of the programme

- Report every failed run; a missing result is a result.
- Never adjust a number to improve the broad set.
- Change one thing at a time and keep the control that must fail.
- Seeds 1 to 999 are for design; seeds from 1000 are final tests, used once per checkpoint.
- Do not merge the held correlation module patch before checkpoint 2; it contains the earlier
  weight.
- A final test runs through `tools/check_laws.py --final SEED`, which refuses a used seed and
  uncommitted changes.
- Each checkpoint returns one zip built by `tools/pack_checkpoint.py` from a finished `REPORT.md`.
