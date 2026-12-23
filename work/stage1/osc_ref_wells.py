"""Oscillator-basis CCSD(T) correlation energies for the reference wells (lmax=4, Nmax=5)."""
import json, time
import numpy as np
from osc_well import make_eri, run_osc_well
import os
REF = os.environ.get('REF_WELL_DATA', 'reference_well_data') + '/'
rows = []
for fn in ('w_pair.jsonl', 'w_cigar.jsonl', 'w_pan.jsonl', 'w_iso8.jsonl'):
    for line in open(REF + fn):
        rows.append(json.loads(line))
t = time.time()
b, eri = make_eri(5, 4, nr=120, mq=50, nt=28, nphi=48)
print('eri built', b.norb, time.time() - t, flush=True)
out = []
for r in rows:
    t0 = time.time()
    res = run_osc_well(int(r['ne']), float(r['wp']), float(r['wz']), Nmax=5, lmax=4,
                       eri=eri, basis=b, nstarts=1)
    d = dict(ne=r['ne'], wp=r['wp'], wz=r['wz'], exact=r['exact'],
             E_HF=float(res['E_HF']), Ec_mHa=float(-1e3 * res['e_corr_total']),
             Ec_CCSD_mHa=float(-1e3 * res['e_ccsd']), Ec_T_mHa=float(-1e3 * res['e_t']),
             ratio=float((-1e3 * res['e_corr_total']) / r['exact']), t=time.time() - t0)
    out.append(d)
    print(d, flush=True)
json.dump(out, open('osc_ref_wells.json', 'w'), indent=1)
