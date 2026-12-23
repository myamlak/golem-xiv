"""CCSD(T) energies for the harmonic-well Gaussian series at requested L."""
import sys, time, json
from well_gaussian import run_ccsd

outfile = sys.argv[1]
jobs = json.loads(sys.argv[2])   # list of [ne, wp, wz, L, tag]
out = {}
try:
    out = json.load(open(outfile))
except Exception:
    pass
for ne, wp, wz, L, tag in jobs:
    if tag in out and out[tag].get('ok'):
        continue
    t = time.time()
    r = run_ccsd(ne, wp, wz, L)
    r.pop('mol', None); r.pop('mf', None); r['time'] = time.time() - t
    out[tag] = r
    print(tag, 'nao', r['nao'], 'E_HF', r['E_HF'], 'Ec mHa', -1e3 * r['e_corr'],
          'ok', r['ok'], 't %.1f' % r['time'], flush=True)
    json.dump(out, open(outfile, 'w'), indent=1)
json.dump(out, open(outfile, 'w'), indent=1)
