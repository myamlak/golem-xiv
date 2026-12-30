"""Symmetry check on a molecule: closure, prior invariance, symmetrised C3 Delta_g splitting."""
import json
import sys
import time

import numpy as np

import requant as RQ
import symmetry as SYM
import task4 as T4

name = sys.argv[1] if len(sys.argv) > 1 else 'Carbon_trimer'
xc = sys.argv[2] if len(sys.argv) > 2 else 'lc_blyp'
N = int(sys.argv[3]) if len(sys.argv) > 3 else 512

t = time.time()
at = T4.geometry(name)
info = SYM.analyze_group(at)
space = dict(sym_closure=True, symmetry=info, tau_sym=1e-6)
ctx = RQ.prepare(at, '6-31+g*', xc, 'auto', 2, level=1, screen=True, mode='orbit',
                 space=space)
print(f'prepared {name} {xc} nel {ctx["nel"]} k {ctx["k"]} act {ctx["act"]} group {info["group"]} '
      f'{time.time()-t:.0f}s', flush=True)
symd = (ctx.get('space') or {}).get('symmetry_closure')
if symd:
    print('symmetry closure: before', symd.get('leakage_before'),
          'after', symd.get('leakage_after'),
          'added', symd.get('added_occ'), symd.get('added_vir'),
          'unitarity', symd.get('unitarity_residual'),
          'group_law', symd.get('group_law_residual'), flush=True)
Us, closure, aores = SYM.active_group_matrices(ctx['mol'], ctx['Ca'], info['ops'], info['center'])
print('legacy closure', closure, 'ao fit', aores, flush=True)
k = ctx['k']
energies = ctx['moe'][ctx['act']]
labels, blocks = SYM.orbital_irreps(Us, k, info, energies)
print('orbital irreps', labels, flush=True)
for U in Us[:4]:
    print('U unitary err', np.abs(U.T@U - np.eye(k)).max())
h1, gJ = ctx['h1'], ctx['gJ']
hi = max(np.abs(U.T@h1@U - h1).max() for U in Us)
gi = max(np.abs(np.einsum('ap,bq,cr,ds,abcd->pqrs', U, U, U, U, gJ, optimize=True) - gJ).max()
         for U in Us)
# group law of the compressed matrices
gl = 0.0
for Ug in Us:
    for Uh in Us:
        gl = max(gl, min(float(np.linalg.norm(Ug@Uh - Uk, 2)) for Uk in Us))
print('prior invariance h', hi, 'g', gi, 'group law U', gl, flush=True)
for symflag in (False, True):
    t = time.time()
    r = RQ.orbit_fit(ctx, N, 1, sigma=3.0, delta=1e-3, ridge=1e-3, nstates=24,
                     sym=Us, symmetrize=symflag, detail=True)
    mults = SYM.assign_multiplets(r['spectrum'], Us, k, info)
    e0 = mults[0]['e']
    print(f'symmetrize={symflag} rms {r["rms"]:.3f} {time.time()-t:.0f}s', flush=True)
    for m in mults:
        print(f"  {m['mult']}{m['irrep']} deg {m['deg']}/{m['dim']} e {(m['e']-e0)*RQ.HA:.4f} "
              f"w2 {m['w2']:.2f} w1 {m['w1']:.2f} err {m['char_err']:.1e}", flush=True)
    if symflag:
        json.dump(dict(molecule=name, xc=xc, N=N, closure=closure,
                       symmetry_closure=symd, group_law=float(gl),
                       prior_h=float(hi), prior_g=float(gi),
                       orbital_irreps=labels,
                       multiplets=[{kk: (vv if not isinstance(vv, np.ndarray) else vv.tolist())
                                    for kk, vv in m.items() if kk != 'states'} for m in mults]),
                  open(f'results/sym_check_{name}_{xc}.json', 'w'), indent=1)
