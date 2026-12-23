"""Evaluate the independent pair-gas functional on the reference closed-shell wells."""
import json, time
import numpy as np
from pairgas import PairTableJ, CX
from wells_pairgas import build_well, eval_well

import os
REF = os.environ.get('REF_WELL_DATA', 'reference_well_data') + '/'
PT = PairTableJ()
rows = []
for fn in ('w_pair.jsonl', 'w_cigar.jsonl', 'w_pan.jsonl', 'w_iso8.jsonl'):
    for line in open(REF + fn):
        rows.append(json.loads(line))
out = []
for r in rows:
    tag = f"{r['kind']}_{r['ne']}_{r['wp']}_{r['wz']}"
    t0 = time.time()
    w = build_well(int(r['ne']), float(r['wp']), float(r['wz']), L=4)
    res = eval_well(w, mu_list=(0.0, 0.4), PT=PT)
    ch, _ = res['_channels']
    n = ch['n']; p = ch['p']; j = ch['j']
    # total density weights (closed shell): two spins
    wt = w['w'] * 2.0 * n
    rs_mean = float((wt * CX / j).sum() / wt.sum())
    p_mean = float((wt * p).sum() / wt.sum())
    pair = -1e3 * res['pair0.0']; gas = -1e3 * res['gas0.0']
    d = dict(tag=tag, kind=r['kind'], ne=r['ne'], wp=r['wp'], wz=r['wz'],
             exact=r['exact'], ref_pair=r['pair'], ref_gas=r['gas'], ref_p2=r['p2'],
             ref_p1=r['p1'], ref_p15=r['p15'], ref_p3=r['p3'],
             ref_rs=r['rs'], ref_pav=r['pav'], ref_need=r['need'],
             pair=pair, gas=gas,
             p1=-1e3 * res['k1.5_0.0'] if False else None,
             k15=-1e3 * res['k1.5_0.0'], k2=-1e3 * res['k2.0_0.0'], k3=-1e3 * res['k3.0_0.0'],
             k2_mu04=-1e3 * res['k2.0_0.4'], rs=rs_mean, pav=p_mean,
             need=(r['exact'] - pair) / (gas - pair),
             E_HF=float(w['mf'].e_tot), t=time.time() - t0)
    out.append(d)
    print(f"{tag:22s} ex {r['exact']:7.2f} pair {pair:7.2f} (ref {r['pair']:7.2f}) gas {gas:8.2f} (ref {r['gas']:8.2f}) k2 {d['k2']:7.2f} (ref {r['p2']:7.2f}) rs {rs_mean:.3f} (ref {r['rs']:.3f}) p {p_mean:.4f} (ref {r['pav']:.4f}) t {d['t']:.1f}s", flush=True)
json.dump(out, open('wells_pairgas_ref.json', 'w'), indent=1)
