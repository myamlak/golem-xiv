import json, os, subprocess, numpy as np
A = json.load(open('g2_atoms_cand.json'))
M = {}
for p in range(3):
    M.update(json.load(open(f'g2_cand_part{p}.json')))
B = {x['n']: x for p in range(4)
     for x in json.load(open(f'../../program/probes/g2json/bud_0.4_{p}.json'))}
tp = json.load(open('nmap_two_pairs.json'))
xs = list(tp['x']) + [1.0]; Ns = list(tp['N']) + [1.0]
o = np.argsort(xs); xs = np.array(xs)[o]; Ns = np.array(Ns)[o]
def N_cand1(x): return np.interp(x, xs, Ns, left=Ns[0], right=Ns[-1])
def corr(rec, cand):
    if cand == 'N1': return rec['E_corr']['N1']
    if cand == 'cand2': return rec['E_corr']['cand2']
    if cand == 'cand1':
        edges = np.array(rec['E_corr']['x_edges']); hist = np.array(rec['E_corr']['x_hist'])
        c = 0.5 * (edges[:-1] + edges[1:])
        return float(np.sum(hist * N_cand1(c)))
def base(rec, cand): return rec['base_lr'] + rec['E_xsr'] + corr(rec, cand)
K = 627.5095
for cand in ('N1', 'cand1', 'cand2'):
    atoms = {el: base(rec, cand) for el, rec in A.items()}
    mols = {n: base(rec, cand) for n, rec in M.items()}
    json.dump(dict(atoms=atoms, **mols), open(f'g2_energies_{cand}.json', 'w'), indent=1)
    mols_lr = {n: base(rec, cand) - (B[n]['os'] + B[n]['ss']) / K if n in B else base(rec, cand)
               for n, rec in M.items()}
    json.dump(dict(atoms=atoms, **mols_lr), open(f'g2_energies_{cand}_lr.json', 'w'), indent=1)
