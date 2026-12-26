"""Check rule-U active-space symmetry closure and prior invariance for a molecule."""
import json
import sys
import time

import numpy as np

import requant as RQ
import symmetry as SYM
import task4 as T4

name = sys.argv[1] if len(sys.argv) > 1 else 'Carbon_trimer'
xc = sys.argv[2] if len(sys.argv) > 2 else 'lc_blyp'
out = sys.argv[3] if len(sys.argv) > 3 else None
at = T4.geometry(name)
info = SYM.analyze_group(at)
space = dict(sym_closure=True, symmetry=info, tau_sym=1e-6)
t = time.time()
ctx = RQ.prepare(at, '6-31+g*', xc, 'auto', 2, level=1, screen=False,
                 mode='orbit', space=space)
sp = ctx['space']
print(f'{name} {xc}: nel {ctx["nel"]} k {ctx["k"]} act {ctx["act"]} '
      f'group {info["group"]} {time.time()-t:.0f}s', flush=True)
symd = sp.get('symmetry_closure')
print('closure:', json.dumps(symd, sort_keys=True), flush=True)
Us, closure, aores = SYM.active_group_matrices(ctx['mol'], ctx['Ca'], info['ops'],
                                               info['center'])
energies = ctx['moe'][ctx['act']]
labels, blocks = SYM.orbital_irreps(Us, ctx['k'], info, energies)
print('orbital irreps', labels, 'legacy closure', closure, 'ao fit', aores, flush=True)
h1, gJ = ctx['h1'], ctx['gJ']
hi = max(float(np.abs(U.T @ h1 @ U - h1).max()) for U in Us)
gi = max(float(np.abs(np.einsum('ap,bq,cr,ds,abcd->pqrs', U, U, U, U, gJ,
                                optimize=True) - gJ).max()) for U in Us)
gl = 0.0
for Ug in Us:
    for Uh in Us:
        gl = max(gl, min(float(np.linalg.norm(Ug @ Uh - Uk, 2)) for Uk in Us))
print('prior invariance h', hi, 'g', gi, 'group law', gl, flush=True)
rec = dict(molecule=name, xc=xc, nel=int(ctx['nel']), k=int(ctx['k']),
           act=list(map(int, ctx['act'])), symmetry_closure=symd,
           orbital_irreps=labels, legacy_closure=float(closure),
           ao_fit=float(aores), prior_h=hi, prior_g=gi, group_law=gl,
           seconds=round(time.time() - t, 1))
if out:
    json.dump(rec, open(out, 'w'), indent=1)
