"""Compare pair-gas G2/97 energies on level 2 and level 4 grids."""
import json, glob
L2 = {}
for f in sorted(glob.glob('g2_pg_L2_part*.json')):
    L2.update(json.load(open(f)))
L4 = {}
for f in sorted(glob.glob('g2_pg_L4_part*.json')):
    L4.update(json.load(open(f)))
print('level4 completed:', len(L4), 'of', len(json.load(open('worst20_ours.json'))))
diffs = []
for n in sorted(L4):
    d = L4[n]['k2.0_0.4'] - L2[n]['k2.0_0.4']
    e = L4[n]['E_HF'] - L2[n]['E_HF']
    diffs.append(abs(d))
    print(f'{n:14s} Ec L2 {L2[n]["k2.0_0.4"]:+.6f} L4 {L4[n]["k2.0_0.4"]:+.6f} d {d*627.5:+.2f} kcal/mol EHFdiff {e:.2e} time {L4[n]["time"]:.0f}s')
print('max |d| kcal/mol', max(diffs) * 627.5095, 'mean', sum(diffs)/len(diffs)*627.5095)
