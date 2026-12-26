"""Write the frozen Stage 6 test configuration after the design gate check."""
import argparse
import hashlib
import json
import os
import subprocess

import bench as B
import bench_report as BR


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
    cfg = dict(
        schema='stage6-frozen/1',
        code_commit=commit,
        branch='stage6/hypothesis-2',
        functional='LC-BLYP',
        basis='6-31+G*',
        N=4096, seeds=[1, 2],
        sigma=3.0, delta=1e-3, ridge=1e-3,
        rule=dict(name='U/2', window_eV=5.0, nlow=2, thr=0.12, nst=6,
                  ddeg_eV=0.02, delta_E=0.02, delta_w=1e-3, tau_sym=1e-6,
                  delta_H=1e-3),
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
            bench_dense='OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 '
                        'python bench.py --mols Acrolein,Benzene,Borole,'
                        'Cyclobutadiene,Cyclopentadiene,Cyclopentadienethione,'
                        'Cyclopentadienone,Diazete,Hexatriene,Oxalyl_fluoride,'
                        'Pyrazine,Tetrazine --xc lc_blyp --N 4096 --seeds 1,2 '
                        '--nstates 40 --workers 4 --outdir results/bench',
            bench_large='OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 '
                        'python bench.py --mols Benzoquinone,Octatetraene,Naphthalene '
                        '--xc lc_blyp --N 4096 --seeds 1,2 --nstates 40 --workers 4 '
                        '--screen-method iter --screen-df '
                        '--screen-auxbasis cc-pv5z-ri --outdir results/bench'),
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
