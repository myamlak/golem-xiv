"""Write the frozen Stage 6 test configuration after the design gate check."""
import argparse
import hashlib
import json
import os
import subprocess

import bench as B
import bench_report as BR
import main_orbitals as MO


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--benchdir', default='results/bench')
    ap.add_argument('--frozen', default='results/class_h_frozen_test.json')
    ap.add_argument('--out', default='results/frozen_settings.json')
    ap.add_argument('--table', default='results/benchmark_table_design.md')
    ap.add_argument('--jsonl', default='results/bench_records_design.jsonl')
    ap.add_argument('--summary', default='results/bench_summary_design.json')
    ap.add_argument('--commit', default=None)
    args = ap.parse_args()
    recs = BR.load_results(args.benchdir)
    ppr = BR.load_pprpa('results/pprpa/pprpa_matched.json')
    metrics = BR.metrics(recs, 'lc_blyp', sets=['design'], classes=['genuine'])
    metrics_all = BR.metrics(recs, 'lc_blyp', sets=['design'])
    rows = []
    for r in sorted(recs, key=lambda x: (int(x.get('target_id') or -1),
                                         str(x.get('functional')))):
        if str(r.get('functional')).lower() != 'lc_blyp' or r.get('set') != 'design':
            continue
        res = r['result']
        rows.append(dict(
            target_id=int(r['target_id']), molecule=r['molecule'], state=r['state'],
            cls=r['class'], status=res['status'],
            energy_eV=res.get('energy_eV'), tbe_eV=r['reference']['tbe_eV'],
            err_eV=(None if res.get('energy_eV') is None
                    else res['energy_eV'] - r['reference']['tbe_eV']),
            seed_difference_eV=res.get('seed_difference_eV'),
            doubles_weight=res.get('doubles_weight'), W=r.get('W', r.get('W_below_homo')),
            class_H=r.get('class_H'),
            irrep=res.get('irrep'), multiplicity=res.get('multiplicity')))
    fz = json.load(open(args.frozen))
    frows = list(fz.get('rows', {}).values())
    class_h_test = [dict(target_id=int(r['target_id']), molecule=r['molecule'],
                         state=r['state'], W=r['W'], class_H=r['class_H'],
                         status=r['status'])
                    for r in sorted(frows, key=lambda x: int(x['target_id']))]
    nH = sum(1 for r in class_h_test if r['class_H'])
    commit = args.commit or subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], text=True).strip()
    val_path = 'results/rule_u_batch_validation.json'
    val_sha = sha256(val_path) if os.path.exists(val_path) else None
    aos_path = 'results/ao_symmetry_validation.json'
    aos_sha = sha256(aos_path) if os.path.exists(aos_path) else None
    ref_path = 'results/reference_fock_validation.json'
    ref_sha = sha256(ref_path) if os.path.exists(ref_path) else None
    clo_path = 'results/closure_validation.json'
    clo_sha = sha256(clo_path) if os.path.exists(clo_path) else None
    mo_path = 'results/naphthalene_mo_validation.json'
    mo_sha = sha256(mo_path) if os.path.exists(mo_path) else None
    cfg = dict(
        schema='stage6-frozen/1',
        code_commit=commit,
        branch='stage6/hypothesis-2',
        provenance=dict(
            implementation='47f6a6f54c247816837e9889ce4acf798eae9a21',
            class_h_freeze_fix='bee66ec70bf314ffd4009cf7bfa8f769bff69885',
            rule_u_batch_scan='772023aea3c6620e3958ad1cbbf37aa27d5f882d',
            ao_symmetry='f4a5fcd178b56f05f4d80c2e1d9597bb58b41e42',
            reference_fock_symmetrization='c25364a157da70bfbd683673018f61685db38947',
            freeze_worker_isolation='8afecb9665941254da2278daa42ceecbf9bb3d33',
            closure_projection='c0d3e35aa6074bd1a054750bde52714e682be028',
            mo_column_index='1b6d9e19f53dfcbf37463a8c8174bba776202dea',
            rule_u_batch_validation=val_path,
            rule_u_batch_validation_sha256=val_sha,
            ao_symmetry_validation=aos_path,
            ao_symmetry_validation_sha256=aos_sha,
            reference_fock_validation=ref_path,
            reference_fock_validation_sha256=ref_sha,
            closure_validation=clo_path,
            closure_validation_sha256=clo_sha,
            mo_column_validation=mo_path,
            mo_column_validation_sha256=mo_sha),
        functional='LC-BLYP',
        basis='6-31+G*',
        N=4096, seeds=[1, 2],
        matching=dict(rule=MO.RULE, table='refdata/main_orbitals.json',
                      table_sha256=MO.load_table()[1], min_weight=MO.MIN_WEIGHT,
                      clear_margin=MO.CLEAR_MARGIN, valence_min=MO.VALENCE_MIN),
        sigma=3.0, delta=1e-3, ridge=1e-3,
        rule=dict(name='U/2', window_eV=5.0, nlow=2, thr=0.12, nst=6,
                  ddeg_eV=0.02, delta_E=0.02, delta_w=1e-3, tau_sym=1e-6,
                  closure_weight_tol=1e-6, delta_H=1e-3),
        class_h=dict(threshold=0.5, definition='bare CASCI fixed-u projector probability',
                     frozen_file=args.frozen, frozen_sha256=sha256(args.frozen),
                     n_test=len(class_h_test), n_test_class_H=nH,
                     n_test_matched=sum(1 for r in class_h_test
                                        if r['status'] == 'matched'),
                     rows=class_h_test),
        screening=dict(small_medium='dense exact oracle',
                       large_molecules=['Benzoquinone', 'Octatetraene', 'Naphthalene'],
                       large_method='iter', large_df=True,
                       large_auxbasis='cc-pv5z-ri', max_memory=1200,
                       batch_size=8, tol=1e-10, precond='gap', check=True),
        commands=dict(
            freeze_class_h='OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 '
                           'python freeze_class_h.py --set test '
                           '--out results/class_h_frozen_test.json --jobs 3 --force',
            dense_shards=[
                'OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python bench.py '
                '--mols Benzene,Borole,Diazete,Oxalyl_fluoride --xc lc_blyp '
                '--N 4096 --seeds 1,2 --nstates 40 --workers 2 '
                '--outdir results/bench',
                'OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python bench.py '
                '--mols Cyclopentadienethione,Cyclopentadiene,Hexatriene,'
                'Pyrazine --xc lc_blyp --N 4096 --seeds 1,2 --nstates 40 '
                '--workers 2 --outdir results/bench',
                'OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python bench.py '
                '--mols Cyclopentadienone,Cyclobutadiene,Acrolein,Tetrazine '
                '--xc lc_blyp --N 4096 --seeds 1,2 --nstates 40 --workers 2 '
                '--outdir results/bench'],
            large_shards=[
                'OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python bench.py '
                '--mols Benzoquinone --xc lc_blyp --N 4096 --seeds 1,2 '
                '--nstates 40 --workers 2 --screen-method iter --screen-df '
                '--screen-auxbasis cc-pv5z-ri --outdir results/bench',
                'OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python bench.py '
                '--mols Octatetraene --xc lc_blyp --N 4096 --seeds 1,2 '
                '--nstates 40 --workers 2 --screen-method iter --screen-df '
                '--screen-auxbasis cc-pv5z-ri --outdir results/bench',
                'OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python bench.py '
                '--mols Naphthalene --xc lc_blyp --N 4096 --seeds 1,2 '
                '--nstates 40 --workers 2 --screen-method iter --screen-df '
                '--screen-auxbasis cc-pv5z-ri --outdir results/bench'],
            launch_order=('run the three dense_shards commands concurrently '
                          '(at most 3 PySCF processes), then the three '
                          'large_shards commands concurrently; --workers 2 '
                          'are sampling threads inside each process')),
        design_gate=dict(metrics=metrics, metrics_all=metrics_all, rows=rows),
        deliverables=dict(table=args.table, jsonl=args.jsonl, summary=args.summary),
    )
    json.dump(cfg, open(args.out, 'w'), indent=1, default=float)
    print(json.dumps({k: v for k, v in cfg.items() if k not in ('class_h',)},
                     indent=1, default=float)[:2000])
    print('class_H test', nH, '/', len(class_h_test))
    print('wrote', args.out)


if __name__ == '__main__':
    main()
