"""Round one, item 4: pair-gas functional on G2/97 closed-shell molecules."""
import sys, os, time, json
sys.path.insert(0, '../../program/harness')
import broad_set
from pairgas import system, PairTableJ

PART = int(sys.argv[1]); NPART = int(sys.argv[2])
LEVEL = int(sys.argv[3]) if len(sys.argv) > 3 else 2
OUT = sys.argv[4] if len(sys.argv) > 4 else f'g2_pg_L{LEVEL}_part{PART}.json'
PT = PairTableJ()
R = broad_set.references()
names = sorted(R, key=lambda n: len(R[n]['elements']) + 3 * sum(x != 'H' for x in R[n]['elements']))[PART::NPART]
out = {}
for n in names:
    t = time.time()
    atom = [(a, x) for a, x in zip(R[n]['elements'], R[n]['xyz'])]
    try:
        r = system(atom, df=True, level=LEVEL, conv_tol=1e-9, PT=PT)
        r['el'] = R[n]['elements']; r['time'] = time.time() - t
    except Exception as e:
        print(n, 'FAILED', repr(e), flush=True)
        continue
    out[n] = r
    print(f"{n:14s} L{LEVEL} t {r['time']:5.1f}s k2_0.4 {r['k2.0_0.4']:+.6f} conv {r['conv']}", flush=True)
    json.dump(out, open(OUT, 'w'), indent=1, default=float)
json.dump(out, open(OUT, 'w'), indent=1, default=float)
