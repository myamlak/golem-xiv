"""Score the pair-gas functional on G2/97 from round-one calculations.

Uses Hartree-Fock energies and short-range PBE exchange from the stored
checkpoint data, the independently computed pair-gas correlation energies,
and long-range second-order energies (the stored set plus the two completed
molecules).
"""
import json, glob, sys, numpy as np
sys.path.insert(0, '../../program/harness')
import broad_set

R = broad_set.references()
K = 627.5095
files = [f for f in sys.argv[1:] if f.endswith('.json')] or sorted(glob.glob('g2_pg_L2_part*.json'))
T = {}
for f in files:
    T.update(json.load(open(f)))
a4 = json.load(open('g2_atoms_cand.json'))
m4 = {}
for p in range(3):
    m4.update(json.load(open(f'g2_cand_part{p}.json')))
B = {}
for p in range(4):
    for x in json.load(open(f'../../program/probes/g2json/bud_0.4_{p}.json')):
        B[x['n']] = x
B.update(json.load(open('g2_lr_missing.json')))
# pair-gas atoms: prefer our independently calculated set
import os
atom_pg = json.load(open('atoms_g2_pg_def2-tzvp_L3.json'))

names = [n for n in R if n in T and n in m4 and n in B]
el = sorted({x for n in names for x in R[n]['elements']})
M = np.array([[R[n]['elements'].count(x) for x in el] for n in names], float)
print(len(names), 'molecules; HF max diff', max(abs(T[n]['E_HF'] - m4[n]['E_HF']) for n in names) * K, 'kcal/mol')

def ae(fm, fa):
    return np.array([K * (sum(fa(x) for x in R[n]['elements']) - fm(n)) for n in names])

ref = np.array([R[n]['reference_kcal'] for n in names])
lr = np.array([B[n]['os'] + B[n]['ss'] for n in names])

def show(l, e, do_worst=False):
    e = e - ref
    s = np.linalg.lstsq(M, e, rcond=None)[0]
    r = e - M @ s
    print(f'{l:64s} mean {e.mean():+7.2f} MAE {abs(e).mean():6.2f} max {abs(e).max():6.2f} shifts {abs(r).mean():5.2f}')
    if do_worst:
        o = np.argsort(-abs(e))
        print('   worst', [(names[i], round(float(e[i]), 1)) for i in o[:25]])
    return e, r

def A_pair(atom, key):
    # atom_pg entries may have same energy keys
    return atom_pg[atom][key]

show('HF', ae(lambda n: m4[n]['E_HF'], lambda x: a4[x]['E_HF']))
for k in ('pair0.4', 'k1.5_0.4', 'k2.0_0.4', 'k3.0_0.4'):
    e, r = show(f'sr PBE + model {k} + long-range MP2',
               ae(lambda n, k=k: m4[n]['base_lr'] + m4[n]['E_xsr'] + T[n][k],
                  lambda x, k=k: a4[x]['base_lr'] + a4[x]['E_xsr'] + A_pair(x, k)) + lr,
               do_worst=(k == 'k2.0_0.4'))
    if k == 'k2.0_0.4':
        o = np.argsort(-abs(e))
        json.dump([names[i] for i in o[:20]], open('worst20_ours.json', 'w'), indent=1)
        print('   worst20 saved', [names[i] for i in o[:20]])
for k in ('k2.0_0.4',):
    show(f'sr PBE + model {k} (no long-range)',
         ae(lambda n, k=k: m4[n]['base_lr'] + m4[n]['E_xsr'] + T[n][k],
            lambda x, k=k: a4[x]['base_lr'] + a4[x]['E_xsr'] + A_pair(x, k)))
show('HF + model k2.0 full interaction mu=0',
     ae(lambda n: m4[n]['E_HF'] + T[n]['k2.0_0.0'],
        lambda x: a4[x]['E_HF'] + A_pair(x, 'k2.0_0.0')))
