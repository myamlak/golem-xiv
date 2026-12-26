#!/usr/bin/env python3
"""Record the L5-shell floor-boundary relaxation pathology without tuning.

Runs the first two seed-1 L5-shell models with the original clip policy and the
analytic-gradient relaxer; nonconverged records are preserved as observations.
"""
import json, time
import numpy as np

import laws_stage2 as s2
import relax_stage2 as rs


def main():
    s2.SHARED_EXCHANGE = False; s2.GAP_POLICY = 'clip'
    rng = np.random.default_rng([1, s2.LAW_IDS['L5-shell']])
    out = []; lines = []
    for idx in range(2):
        m = s2.LAWS['L5-shell'][1](rng)
        e_fci = float(s2.exact_energy(m))
        if not m.prepare():
            lines.append(f'L5-shell {idx} prepare failed'); continue
        t = time.time()
        res = rs.relax_stage2(m, s2.flow_spin, kind='spin', policy='clip',
                              shared=False, maxiter=20, gtol=1e-5)
        secs = round(time.time() - t, 2)
        rows = []
        for r in res['records']:
            rr = {k: v for k, v in r.items() if k not in ('C', 'P')}
            rows.append(rr)
            line = (f"L5-shell idx={idx} start={rr['start_name']} "
                    f"converged={rr['converged']} success={rr.get('success')} "
                    f"it={rr.get('iterations')} E={rr.get('energy_total')} "
                    f"ginf={rr.get('gradient_inf')} gap={rr.get('min_gap_raw')} "
                    f"term={rr.get('termination')}")
            print(line, flush=True); lines.append(line)
        out.append(dict(law='L5-shell', index=idx, E_FCI=e_fci, E_HF=m.e_hf,
                        seconds=secs, records=rows))
    json.dump(out, open('stage2_l5_pathology_seed1.json', 'w'), indent=1, default=float)
    open('stage2_l5_pathology_seed1.log', 'w').write('\n'.join(lines) + '\n')
    print('written stage2_l5_pathology_seed1.json', flush=True)


if __name__ == '__main__':
    main()
