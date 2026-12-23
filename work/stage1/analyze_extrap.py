import json, numpy as np
from extrap_models import ref_l3l4, two_point, three_point, geometric

import os
REF = os.environ.get('REF_WELL_DATA', 'reference_well_data') + '/'
wpair = [json.loads(l) for l in open(REF + 'w_pair.jsonl')]
wiso = [json.loads(l) for l in open(REF + 'w_iso8.jsonl')]
iso2 = json.load(open('well_series_iso8.json'))
pair2 = json.load(open('well_series_pair.json'))
ptrue = json.load(open('pair_true_widths.json'))

def recover(row, tag):
    exact = row['exact']; ext = row['ext']
    E4 = exact - ext
    E3 = E4 - ext * 37.0 / 27.0
    return E3, E4

print('PAIR calibration: true exact vs L-series models')
models = [
    ('ref p=3 (L3,L4)', lambda E2,E3,E4: ref_l3l4(E3,E4)),
    ('two-point p=4', lambda E2,E3,E4: two_point(E3,E4,4)),
    ('two-point p=5', lambda E2,E3,E4: two_point(E3,E4,5)),
    ('three-point (3,5)', lambda E2,E3,E4: three_point(E2,E3,E4,3,5)),
    ('three-point (3,4)', lambda E2,E3,E4: three_point(E2,E3,E4,3,4)),
    ('three-point (2,3)', lambda E2,E3,E4: three_point(E2,E3,E4,2,3)),
    ('three-point (4,6)', lambda E2,E3,E4: three_point(E2,E3,E4,4,6)),
    ('geometric', lambda E2,E3,E4: geometric(E2,E3,E4)),
]
pair_rows = []
for w, key in [(0.1,'pair_w0.1_L2'), (1.0,'pair_w1_L2'), (10.0,'pair_w10_L2')]:
    row = [r for r in wpair if abs(r['wp'] - float(w)) < 1e-9][0]
    E3, E4 = recover(row, key)
    E2 = -pair2[key]['e_corr'] * 1e3
    true = ptrue[str(w)]['Ec_mHa']
    print(f'w={w}: E2 {E2:.4f} E3 {E3:.4f} E4 {E4:.4f} ref {row["exact"]:.4f} true {true:.4f}')
    pair_rows.append((w, E2, E3, E4, true))
for name, f in models:
    errs = []
    for w, E2, E3, E4, true in pair_rows:
        val = f(E2, E3, E4)
        errs.append(val - true)
    print(f'  {name:22s} errors mHa: ' + ' '.join(f'{e:+.3f}' for e in errs) + f'  maxabs {max(abs(e) for e in errs):.3f}')

print('\nISO8 comparison of E_inf models (mHa)')
rows = []
for row in wiso:
    w = row['wp']; tag = f'iso8_w{w:g}_L2'
    E3, E4 = recover(row, tag)
    E2 = -iso2[tag]['e_corr'] * 1e3
    rows.append((w, E2, E3, E4, row['exact']))
    print(f'w={w:g}: E2 {E2:.3f} E3 {E3:.3f} E4 {E4:.3f} ref {row["exact"]:.3f}')
for name, f in models:
    vals = [f(E2,E3,E4) for w,E2,E3,E4,ref in rows]
    diff = [v-ref for v,(*_,ref) in zip(vals, [r[4] for r in rows]+[])] if False else [v-r[4] for v,r in zip(vals,rows)]
    print(f'  {name:22s} diff from ref: ' + ' '.join(f'{d:+.2f}' for d in diff) + f'  maxabs {max(abs(d) for d in diff):.2f}')
