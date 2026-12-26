"""Check rule U active spaces and symmetry closure for the design molecules."""
import json
import os
import sys
import time

import requant as RQ
import symmetry as SYM
import task4 as T4

DESIGN = ['Beryllium', 'Butadiene', 'Carbon_dimer', 'Carbon_trimer',
          'Criegees_Intermediate', 'Ethylene', 'Formaldehyde', 'Glyoxal',
          'Nitrosomethane', 'Nitrous_acid', 'Nitroxyl']


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else 'results/ruleU_check.json'
    xc = sys.argv[2] if len(sys.argv) > 2 else 'lc_blyp'
    mols = sys.argv[3].split(',') if len(sys.argv) > 3 else DESIGN
    res = {}
    if os.path.exists(out):
        try:
            res = json.load(open(out))
        except Exception:
            res = {}
    for name in mols:
        t = time.time()
        try:
            at = T4.geometry(name)
            info = SYM.analyze_group(at)
            space = dict(sym_closure=True, symmetry=info, tau_sym=1e-6)
            ctx = RQ.prepare(at, '6-31+g*', xc, 'auto', 2,
                             level=1, screen=False, mode='orbit', space=space)
            s = ctx['space']
            rec = dict(nel=int(ctx['nel']), k=int(ctx['k']), act=[int(x) for x in ctx['act']],
                       no_a=s['no_a'], nv_a=s['nv_a'],
                       occ_weights=[round(x, 3) for x in s['occ_weights']],
                       virt_weights=[round(x, 3) for x in s['virt_weights']],
                       tda_converged=s['tda_converged'],
                       tda=[(t_['singlet'], t_['number_used'],
                             [round(e, 2) for e in t_['energies_eV']]) for t_ in s['tda']],
                       doubles_clusters=s.get('doubles_clusters'),
                       doubles_selected=[d['name'] for d in s['doubles_selected']],
                       symmetry_closure=s.get('symmetry_closure'),
                       delta_E=s.get('delta_E'), delta_w=s.get('delta_w'),
                       kmax_exceeded=s.get('kmax_exceeded'),
                       seconds=round(time.time() - t, 1))
            print(f"{name} nel {ctx['nel']} k {ctx['k']} act {ctx['act']} {rec['seconds']}s", flush=True)
        except Exception as ex:
            rec = dict(error=f'{type(ex).__name__}: {ex}', seconds=round(time.time() - t, 1))
            print(f'{name} FAILED {rec["error"]}', flush=True)
        res[name] = rec
        tmp = out + '.tmp'
        json.dump(res, open(tmp, 'w'), indent=1)
        os.replace(tmp, out)


if __name__ == '__main__':
    main()
