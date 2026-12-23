"""Round one, item 4: level-4 grid for the twenty largest G2/97 errors."""
import sys, os, time, json
sys.path.insert(0, '../../program/harness')
import broad_set
from pairgas import PairTableJ
from pairgas_stream import system_closed_stream

PART = int(sys.argv[1]); NPART = int(sys.argv[2])
OUT = sys.argv[3] if len(sys.argv) > 3 else f'g2_pg_L4_part{PART}.json'
names = json.load(open('worst20_ours.json'))
PT = PairTableJ()
R = broad_set.references()
sel = names[PART::NPART]
out = {}
if os.path.exists(OUT):
    out = json.load(open(OUT))
for n in sel:
    if n in out:
        continue
    t = time.time()
    atom = [(a, x) for a, x in zip(R[n]['elements'], R[n]['xyz'])]
    try:
        r = system_closed_stream(atom, df=True, level=4, conv_tol=1e-9, PT=PT)
        r['el'] = R[n]['elements']; r['time'] = time.time() - t
    except Exception as e:
        print(n, 'FAILED', repr(e), flush=True)
        continue
    out[n] = r
    print(f"{n:14s} L4 t {r['time']:6.1f}s k2_0.4 {r['k2.0_0.4']:+.6f} conv {r['conv']}", flush=True)
    json.dump(out, open(OUT, 'w'), indent=1, default=float)
json.dump(out, open(OUT, 'w'), indent=1, default=float)
