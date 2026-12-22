# Test tools for the checkpoints

Needs Python 3.10 or later with numpy, scipy and pyscf. `broad_set.py` also needs ase. Run everything from this folder with `OMP_NUM_THREADS=1`.

| Command | What it does | Time |
| --- | --- | --- |
| `python3 laws.py --list` | Lists the built-in candidates and the laws | seconds |
| `python3 laws.py --candidate flow_spin` | Tests one candidate against L1 to L7 | under a minute |
| `python3 laws.py --candidate pair_form.py:pair_form` | Tests a candidate from a file | under a minute |
| `... --relax --scale 0.5 --laws L3-chain,L5-shell` | Same with optimised orbitals | minutes |
| `python3 check_limits.py` | Weak and strong limit of the two-channel formula | seconds |
| `python3 relax_molecules.py HF,N2` | Optimised orbitals for minimal-basis molecules | one to two minutes per molecule |
| `python3 broad_set.py --help` | G2/97 geometries and scoring | seconds |
| `python3 return_package.py 1 FILES...` | Builds the zip for checkpoint 1 | seconds |

Columns of the law table: number of models, mean error, mean signed error, median error and largest error, all in per cent of the energy that Hartree-Fock misses, then the gate. A positive signed error means that energy is still missing.

Seeds 1 to 999 are for design. Seeds from 1000 are for the final test of a finished candidate, once per checkpoint. Seeds 1000 and 1001 have been used for `flow_spin`.

`--shared-exchange` (in `laws.py` and `relax_molecules.py`) computes the gaps with the exchange potential averaged over the shared electrons of each atom. Logs: `relax_molecules.log` without it, `relax_molecules_shared.log` with it.
