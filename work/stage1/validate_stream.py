"""Compare the streaming grid evaluator with the direct evaluator."""
import json, time, sys
from pairgas import system, PairTableJ
from pairgas_stream import system_closed_stream

atom = sys.argv[1] if len(sys.argv) > 1 else 'O 0 0 .1173; H 0 .7572 -.4692; H 0 -.7572 -.4692'
level = int(sys.argv[2]) if len(sys.argv) > 2 else 2
PT = PairTableJ()
t = time.time(); a = system(atom, df=True, level=level, conv_tol=1e-9, PT=PT); ta = time.time() - t
t = time.time(); b = system_closed_stream(atom, df=True, level=level, conv_tol=1e-9, PT=PT); tb = time.time() - t
print('direct %.2fs stream %.2fs' % (ta, tb))
keys = [k for k in a if k not in ('time', 'el')]
diffs = {k: float(abs(a[k] - b[k])) for k in keys if isinstance(a[k], (int, float))}
for k in sorted(diffs):
    print(f'{k:10s} {a[k]:+.12f} {b[k]:+.12f} diff {diffs[k]:.2e}')
print('max diff', max(diffs.values()))
