"""Explicit auxiliary-basis convergence check for pp-RPA Davidson on small references."""
import json, os, time
import numpy as np
import pprpa_run as PR
import symmetry as SYM
import task4 as T4

def run_one(name, xc, aux, nroot=20, basis='6-31+g*'):
    mol, m = PR.build_reference(name, xc, basis=basis, charge=2,
                                auxbasis=aux)
    if not m.converged:
        raise RuntimeError(f'SCF not converged {name} {aux}')
    info = SYM.analyze_group(T4.geometry(name))
    no = mol.nelectron // 2
    nvir = mol.nao - no
    pr = PR.make_solver(m, solver='davidson', nroot=nroot, max_vec=400,
                        max_iter=150, residue=1e-8, auxbasis=aux)
    vals = {}
    for mu in ('s', 't'):
        exci, xy = PR.solve_spin(pr, 'davidson', mu, no, nvir)
        vals[mu] = np.sort(np.asarray(exci))[:nroot]
    e0 = min(vals['s'].min(), vals['t'].min())
    return dict(aux=PR.aux_metadata(m, aux), e0_common_eV=float(e0*PR.HA),
                omega_eV={mu: [float((x-e0)*PR.HA) for x in vals[mu]]
                          for mu in ('s', 't')},
                absolute_eV={mu: [float(x*PR.HA) for x in vals[mu]]
                             for mu in ('s', 't')},
                nroot=nroot)

def main():
    out = {'molecules': {}}
    for name in ['Beryllium', 'Formaldehyde']:
        res = {}
        for aux in ['def2-universal-jkfit', 'cc-pv5z-ri',
                    'aug-cc-pv5z-ri']:
            t = time.time()
            res[aux] = run_one(name, 'b3lyp', aux, nroot=20)
            res[aux]['seconds'] = round(time.time() - t, 1)
        cmp = {}
        for mu in ('s', 't'):
            base = np.array(res['def2-universal-jkfit']['omega_eV'][mu])
            for aux in ['cc-pv5z-ri', 'aug-cc-pv5z-ri']:
                a = np.array(res[aux]['omega_eV'][mu])
                n = min(len(a), len(base))
                cmp[f'def2_vs_{aux}_{mu}'] = dict(
                    max_diff_eV=float(np.max(np.abs(a[:n]-base[:n]))),
                    per_root_diff_eV=np.abs(a[:n]-base[:n]).tolist())
            a = np.array(res['cc-pv5z-ri']['omega_eV'][mu])
            b = np.array(res['aug-cc-pv5z-ri']['omega_eV'][mu])
            n = min(len(a), len(b))
            cmp[f'ccpv5zri_vs_aug_{mu}'] = dict(
                max_diff_eV=float(np.max(np.abs(a[:n]-b[:n]))),
                per_root_diff_eV=np.abs(a[:n]-b[:n]).tolist())
        out['molecules'][name] = dict(bases=res, comparisons=cmp)
    os.makedirs('results/pprpa_validation', exist_ok=True)
    json.dump(out, open('results/pprpa_validation/df_aux_convergence.json', 'w'),
              indent=1, default=float)
    for name, d in out['molecules'].items():
        print(name, {k: round(v['max_diff_eV'], 6)
                     for k, v in d['comparisons'].items()})

if __name__ == '__main__':
    main()
