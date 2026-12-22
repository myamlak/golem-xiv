import json, sys, numpy as np
sys.path.insert(0, '../../program/harness')
import broad_set
R = broad_set.references()
K = 627.5095
A = json.load(open('../../program/probes/g2json/g2at_0.4_def2-tzvpgga.json'))
M = [x for p in range(4) for x in json.load(open(f'../../program/probes/g2json/g2f_0.4mgga_{p}.json'))]
B = {x['n']: x for p in range(4) for x in json.load(open(f'../../program/probes/g2json/bud_0.4_{p}.json'))}

def score(name, errs, names):
    e = np.array(errs); el = sorted({x for n in names for x in R[n]['elements']})
    Mmat = np.array([[R[n]['elements'].count(x) for x in el] for n in names], float)
    shift = np.linalg.lstsq(Mmat, e, rcond=None)[0]; rest = e - Mmat @ shift
    print(f'{name}: n={len(e)} mean {e.mean():+.2f} MAE {abs(e).mean():.2f} max {abs(e).max():.1f} | after shifts MAE {abs(rest).mean():.2f}')
    return dict(n=len(e), mean=float(e.mean()), mae=float(abs(e).mean()), max=float(abs(e).max()), after=float(abs(rest).mean()))

names = [x['n'] for x in M if x['n'] in R]
errs_base = []; errs_lr = []
for x in M:
    n = x['n']
    if n not in R: continue
    ref = R[n]['reference_kcal']; el = R[n]['elements']
    at = sum(A[e] for e in el)
    AE = (at - x['base']) * K
    err0 = AE - ref
    b = B[n]
    err1 = err0 + b['os'] + b['ss']
    errs_base.append(err0); errs_lr.append(err1)
print('total refs',len(R),'scored',len(names),'missing',sorted(set(R)-set(names)))
s0=score('reserve base alone (srPBE 1e-free, mu=0.4)',errs_base,names)
s1=score('reserve base + long-range second order',errs_lr,names)
json.dump(dict(base=s0,with_lr=s1),open('g2_reserve_score.json','w'),indent=1)
