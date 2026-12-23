import sys, os, time, json, numpy as np
REF_MODEL_DIR = os.environ.get('REF_MODEL_DIR', '.')
sys.path.insert(0, os.path.abspath(REF_MODEL_DIR))
import spinmodel
from pairgas import system as ours, PairTableJ
PT=PairTableJ()
cases=[('He','He',0,False),('N','N',3,True),('Ne','Ne',0,False),
       ('H2O','O 0 0 .1173; H 0 .7572 -.4692; H 0 -.7572 -.4692',0,False)]
out={}
for name,atom,spin,uhf in cases:
    t=time.time(); r_ref=spinmodel.system(atom,spin=spin,basis='def2-tzvp',level=2,uhf=uhf); tr=time.time()-t
    t=time.time(); r_our=ours(atom,spin=spin,basis='def2-tzvp',level=2,uhf=uhf,PT=PT); to=time.time()-t
    print(f'== {name} ref {tr:.1f}s ours {to:.1f}s EHF diff {r_ref["E_HF"]-r_our["E_HF"]:.2e} N diff {r_ref["N"]-r_our["N"]:.2e}')
    for k in ('pair0.0','gas0.0','k1.5_0.0','k2.0_0.0','k3.0_0.0','pair0.4','gas0.4','k1.5_0.4','k2.0_0.4','k3.0_0.4','Ex'):
        d=r_ref[k]-r_our[k]
        print(f'  {k:10s} ref {r_ref[k]:16.10f} ours {r_our[k]:16.10f} diff {d:+.2e}')
    out[name]={'ref':r_ref,'ours':r_our}
json.dump(out,open('compare_ref.json','w'),indent=1,default=float)
