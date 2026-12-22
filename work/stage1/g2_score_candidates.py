"""Assemble G2/97 atomisation energies and scores for the Stage 1 candidates."""
import json, sys, os
import numpy as np

sys.path.insert(0, '../../program/harness')
import broad_set
R = broad_set.references()
K = 627.5095
A = json.load(open('g2_atoms_cand.json'))
M = {}
for p in range(3):
    fn = f'g2_cand_part{p}.json'
    if os.path.exists(fn):
        M.update(json.load(open(fn)))
B = {x['n']: x for p in range(4)
     for x in json.load(open(f'../../program/probes/g2json/bud_0.4_{p}.json'))}

# candidate 1 map: anchored piecewise linear through the 4e points and (1,1)
tp = json.load(open('nmap_two_pairs.json'))
xs = list(tp['x']) + [1.0]
Ns = list(tp['N']) + [1.0]
o = np.argsort(xs)
xs = np.array(xs)[o]; Ns = np.array(Ns)[o]

def N_cand1(x):
    return np.interp(x, xs, Ns, left=Ns[0], right=Ns[-1])

def corr_from_hist(rec):
    edges = np.array(rec['x_edges']); hist = np.array(rec['x_hist'])
    c = 0.5 * (edges[:-1] + edges[1:])
    return float(np.sum(hist * N_cand1(c)))

def base_energy(rec, cand):
    if cand == 'N1':
        ec = rec['E_corr']['N1']
    elif cand == 'cand1':
        ec = corr_from_hist(rec['E_corr'])
    elif cand == 'cand2':
        ec = rec['E_corr']['cand2']
    else:
        raise ValueError(cand)
    return rec['base_lr'] + rec['E_xsr'] + ec

def score(name, errs, names):
    e = np.array(errs); el = sorted({x for n in names for x in R[n]['elements']})
    Mmat = np.array([[R[n]['elements'].count(x) for x in el] for n in names], float)
    shift = np.linalg.lstsq(Mmat, e, rcond=None)[0]; rest = e - Mmat @ shift
    print(f'{name}: n={len(e)} mean {e.mean():+.2f} MAE {abs(e).mean():.2f} max {abs(e).max():.1f} | after shifts {abs(rest).mean():.2f}')
    return dict(n=len(e), mean=float(e.mean()), mae=float(abs(e).mean()),
                max=float(abs(e).max()), after=float(abs(rest).mean()))

res = {}
names = [n for n in M if n in R]
print('molecules scored', len(names), 'of', len(R), 'missing', sorted(set(R) - set(names)))
for cand in ('N1', 'cand1', 'cand2'):
    errs0 = []; errs1 = []
    for n in names:
        rec = M[n]; el = R[n]['elements']; ref = R[n]['reference_kcal']
        at = sum(base_energy(A[e], cand) for e in el)
        ae = (at - base_energy(rec, cand)) * K
        err = ae - ref
        b = B[n] if n in B else dict(os=0.0, ss=0.0)
        errs0.append(err); errs1.append(err + b['os'] + b['ss'])
    print('---', cand)
    res[cand] = dict(base_alone=score(cand + ' base alone', errs0, names),
                     with_lr=score(cand + ' base + long-range second order', errs1, names))
json.dump(res, open('g2_cand_scores.json', 'w'), indent=1)
