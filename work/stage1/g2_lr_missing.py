"""Complete the two missing long-range second-order energies (C5H8, C6H6)."""
import json, time, sys, numpy as np
sys.path.insert(0, '../../program/harness')
import broad_set
from longrange_mp2 import molecule_lr_mp2
R = broad_set.references(); K = 627.5095
AT = json.load(open('../../program/probes/g2json/bud_at_0.4.json'))
out = {}
for n in sys.argv[1:]:
    t = time.time()
    atom = [(a, x) for a, x in zip(R[n]['elements'], R[n]['xyz'])]
    r = molecule_lr_mp2(atom)
    els = R[n]['elements']
    at_os = sum(AT[e][0] for e in els)
    at_ss = sum(AT[e][1] for e in els)
    os_kcal = (at_os - r['raw_os']) * K
    ss_kcal = (at_ss - r['raw_ss']) * K
    out[n] = dict(os=float(os_kcal), ss=float(ss_kcal), raw_os=r['raw_os'],
                  raw_ss=r['raw_ss'], E_HF=r['E_HF'], time=time.time() - t)
    print(n, 'os', os_kcal, 'ss', ss_kcal, 'raw', r['raw_os'], r['raw_ss'], 't', time.time()-t, flush=True)
    json.dump(out, open('g2_lr_missing.json', 'w'), indent=1)
