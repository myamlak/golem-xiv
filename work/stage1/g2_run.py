"""G2/97 evaluation of the Stage 1 base candidates (mu = 0.4, def2-TZVP)."""
import json, sys, time, os
import numpy as np
from ase.data.g2 import data, molecule_names
from ase.symbols import Symbols, symbols2numbers
from molecule_eval import system_energy

MU = 0.4
BAS = 'def2-tzvp'
Z = {'H': 1, 'Li': 1, 'Be': 0, 'B': 1, 'C': 2, 'N': 3, 'O': 2, 'F': 1,
     'Na': 1, 'Mg': 0, 'Al': 1, 'Si': 2, 'P': 3, 'S': 2, 'Cl': 1}


def elements(n):
    return [str(s) for s in Symbols(symbols2numbers(data[n]['symbols']))]


def atom_args(n):
    el = elements(n); pos = data[n]['positions']
    return [(a, tuple(map(float, p))) for a, p in zip(el, pos)]


def closed_shell_names():
    out = []
    for n in molecule_names:
        el = elements(n)
        Zsum = sum(symbols2numbers([a])[0] for a in el)
        if Zsum % 2 or data[n]['magmoms'] is not None:
            continue
        out.append(n)
    return out


def run_atoms(outfn='g2_atoms_cand.json'):
    A = {}
    for sym, spin in Z.items():
        t = time.time()
        r = system_energy(sym, spin=spin, basis=BAS, mu=MU, grid_level=2,
                          force_uhf=True, use_df=False)
        r['time'] = time.time() - t
        A[sym] = r
        print(f'atom {sym}: base_lr {r["base_lr"]:.8f} N1 {r["E_corr"]["N1"]:.6f} '
              f'cand2 {r["E_corr"]["cand2"]:.6f} t {r["time"]:.2f}s', flush=True)
    json.dump(A, open(outfn, 'w'), indent=1)


def run_mols(part, npart, outfn=None):
    names = sorted(closed_shell_names(), key=lambda n: len(elements(n)) + 3 * sum(x != 'H' for x in elements(n)))
    names = names[part::npart]
    out = {}
    for n in names:
        t = time.time()
        try:
            r = system_energy(atom_args(n), basis=BAS, mu=MU, grid_level=2,
                              use_df=True)
            r['el'] = elements(n); r['name'] = n; r['time'] = time.time() - t
        except Exception as e:
            print(n, 'FAILED', repr(e), flush=True)
            continue
        out[n] = r
        print(f"{n:14s} t {r['time']:5.1f}s N1 {r['E_corr']['N1']:+.6f} cand2 {r['E_corr']['cand2']:+.6f}", flush=True)
        if outfn:
            json.dump(out, open(outfn, 'w'), indent=1)
    if outfn:
        json.dump(out, open(outfn, 'w'), indent=1)


if __name__ == '__main__':
    if sys.argv[1] == 'atoms':
        run_atoms()
    else:
        part, npart = int(sys.argv[1]), int(sys.argv[2])
        run_mols(part, npart, sys.argv[3] if len(sys.argv) > 3 else f'g2_cand_part{part}.json')
