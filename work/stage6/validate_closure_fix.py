"""Validate the group-averaged projector active-space closure.

Records a synthetic finite-group test with controlled symmetry-breaking noise,
the Benzene D6h active-space closure that motivated the fix, and a design-gate
molecule (Formaldehyde) whose already closed active space must be unchanged.
Writes results/closure_validation.json.
"""
import argparse
import json
import os
import subprocess
import time

import numpy as np

import bench as B
import symmetry as SYM
import task4 as T4

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'results', 'closure_validation.json')


def synthetic_tests():
    """D6 representation on A(1D) + E(2D) + B(1D) with noisy active vector."""
    def op(k, refl):
        t = 2 * np.pi * k / 6
        R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        if refl:
            R = R @ np.diag([1.0, -1.0])
        return R

    ops, A_list = [], []
    for refl in (False, True):
        for k in range(6):
            D = np.zeros((4, 4))
            D[0, 0] = 1.0
            D[1:3, 1:3] = op(k, refl)
            D[3, 3] = (-1.0 if refl else 1.0)
            A_list.append(D)
            ops.append(np.eye(3))

    class FakeMol:
        def intor(self, name):
            return np.eye(4)

    orig = SYM.ao_representations
    try:
        SYM.ao_representations = lambda mol, ops, center: (A_list, 0.0)
        u = np.zeros((4, 1))
        u[1, 0] = 1.0
        u[0, 0] = 1e-5
        u[3, 0] = 2e-5
        u /= np.linalg.norm(u)
        res = SYM.close_active_subspaces(
            FakeMol(), np.eye(4), 0, np.zeros((0, 0)), u, ops, np.zeros(3))
    finally:
        SYM.ao_representations = orig
    d = res['diagnostics']
    step = d['projection_steps'][0]['vir']
    return dict(
        group='D6 synthetic A + E + B',
        input_rank=1, output_rank=int(res['Uvir'].shape[1]),
        leakage_before=d['leakage_vir_before'],
        leakage_after=d['leakage_vir_after'],
        eigenvalues_kept=step['eigenvalues_kept'],
        next_eigenvalues=step['next_eigenvalues'],
        closure_weight_tol=d['closure_weight_tol'],
        expected_dim=2,
        pass_=bool(res['Uvir'].shape[1] == 2 and
                   d['leakage_vir_after'] <= d['tau_sym'] and
                   abs(step['eigenvalues_kept'][0] - 0.5) < 1e-6 and
                   abs(step['eigenvalues_kept'][1] - 0.5) < 1e-6))


def molecule_check(name):
    at = T4.geometry(name)
    t = time.time()
    ctx, sinfo = B.parse_ctx(at, '6-31+g*', 'lc_blyp', level=1, screen=False,
                             delta_H=1e-3)
    dt = time.time() - t
    sp = ctx.get('space') or {}
    d = sinfo.get('symmetry_diagnostics') or {}
    return dict(
        molecule=name, seconds=round(dt, 1),
        active=dict(nel=int(ctx['nel']), norb=int(ctx['k']),
                    irreps=list(sinfo['orb_labels']),
                    occ_weights=[float(x) for x in sp.get('occ_weights', [])],
                    virt_weights=[float(x) for x in sp.get('virt_weights', [])],
                    occ_pool=sp.get('pool_o'), virt_pool=sp.get('pool_v')),
        closure_residual=float(sinfo['closure']),
        leakage=sinfo.get('symmetry_leakage'),
        reference_symmetrization=sinfo.get('reference_symmetrization'),
        diagnostics=d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--commit', default=None)
    ap.add_argument('--out', default=OUT)
    ap.add_argument('--mols', default='Benzene,Formaldehyde')
    args = ap.parse_args()
    if args.commit:
        commit = args.commit
    else:
        try:
            commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'],
                                             text=True).strip()
        except Exception:
            commit = 'unknown'
    syn = synthetic_tests()
    rows = {}
    for name in args.mols.split(','):
        print('==', name, flush=True)
        rows[name] = molecule_check(name)
        r = rows[name]
        print(name, 'active', r['active']['nel'], r['active']['norb'],
              'leakage', r['leakage'], 'closure', r['closure_residual'],
              'iterations', (r['diagnostics'] or {}).get('iterations'),
              f"({r['seconds']}s)", flush=True)
        if r['diagnostics']:
            print(' steps', json.dumps(r['diagnostics'].get('projection_steps')),
                  flush=True)
    benz = rows.get('Benzene')
    form = rows.get('Formaldehyde')
    design = None
    fp = os.path.join(HERE, 'results', 'bench', 'lc_blyp', 'Formaldehyde.json')
    if os.path.exists(fp):
        dj = json.load(open(fp))
        design = dict(nel=int(dj['active']['nel']),
                      norb=int(dj['active']['norb']))
    benz_leak = None
    if benz is not None and benz['leakage'] is not None:
        lk = benz['leakage']
        benz_leak = max(lk.values()) if isinstance(lk, dict) else float(lk)
    checks = dict(
        synthetic=syn['pass_'],
        benzene=bool(benz is not None and
                     benz['diagnostics'].get('closed', False) and
                     (benz_leak is None or benz_leak <= 1e-6) and
                     benz['active']['norb'] == 4 and
                     benz['diagnostics'].get('leakage_vir_before', 0.0) > 1e-6),
        formaldehyde=bool(form is not None and
                          design is not None and
                          form['active']['nel'] == design['nel'] and
                          form['active']['norb'] == design['norb'] and
                          form['diagnostics'].get('iterations') == 0))
    rec = dict(
        schema='closure-validation/1', commit=commit,
        timestamp=time.strftime('%Y-%m-%d %H:%M:%S'),
        method=('group-averaged projector closure; keep symmetry components '
                'with projector weight above tau_sym'),
        synthetic=syn, molecules=rows, design_formaldehyde=design,
        checks=checks, all_pass=bool(all(checks.values())))
    with open(args.out, 'w', encoding='utf-8') as fh:
        json.dump(rec, fh, indent=1, default=float)
    print(json.dumps(rec, indent=1, default=float)[:4000])
    print('wrote', args.out, 'all_pass', rec['all_pass'])


if __name__ == '__main__':
    main()
