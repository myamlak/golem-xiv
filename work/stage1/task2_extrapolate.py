"""Extrapolation of the four-electron well FCI and HF energies in the shell number Nmax."""
import json, glob, numpy as np, os
from scipy.optimize import least_squares

data = {}
t = json.load(open('task2_table.json'))['shells']
for k, v in t.items():
    data[int(k)] = v
for k in range(2, 9):
    fn = f'task2_N{k}.json'
    if os.path.exists(fn):
        d = json.load(open(fn))
        data[k] = d['rows']
Ns = sorted(data)
print('shells available', Ns)
W = [r['w'] for r in data[Ns[-1]]]
keys = ['E_3P', 'E_1D', 'E_1S', 'E_RHF', 'E_RHF_s', 'E_det_1s2s2', 'E_UHF_triplet']


def extrap_power(Ns, ys, p_fixed=None):
    """Fit E(N) = E_inf + a N^{-p} on the last three points (or more)."""
    Ns = np.array(Ns, float); ys = np.array(ys, float)
    if len(Ns) >= 3:
        def res(q):
            Einf, a, p = q
            return Einf + a * Ns ** (-p) - ys
        best = None
        for p0 in (2.0, 4.0, 6.0):
            r = least_squares(res, [ys[-1], (ys[-2] - ys[-1]) * Ns[-2] ** 2, p0],
                              bounds=([-np.inf, -np.inf, 0.2], [np.inf, np.inf, 20.0]))
            if best is None or r.cost < best.cost:
                best = r
        return best.x[0], best.x[2]
    return None, None


def extrap_two(Ns, ys):
    """Fit E(N) = E_inf + a/N + b/N^2 on the last three points."""
    Ns = np.array(Ns, float); ys = np.array(ys, float)
    if len(Ns) >= 3:
        Ns3 = Ns[-3:]; y3 = ys[-3:]
        M = np.array([[1.0, 1.0 / n, 1.0 / n ** 2] for n in Ns3])
        c = np.linalg.solve(M, y3)
        return c[0]
    return None


rows = []
for iw, w in enumerate(W):
    row = dict(w=w)
    for key in keys:
        ys = [data[N][iw][key] for N in Ns]
        e3, p = extrap_power(Ns[-3:], ys[-3:])
        e2 = extrap_two(Ns[-3:], ys[-3:])
        row[key] = dict(values={N: float(v) for N, v in zip(Ns, ys)},
                        extrap_power_power=float(p) if p else None,
                        extrap_e3=float(e3) if e3 is not None else None,
                        extrap_e2=float(e2) if e2 is not None else None)
        # correlation energy relative to closed-shell RHF (extrapolate difference directly)
    # correlations: extrapolate both state and RHF
    for lab, sk in (('1D', 'E_1D'), ('1S', 'E_1S'), ('3P', 'E_3P')):
        ys = [data[N][iw][sk] - data[N][iw]['E_RHF'] for N in Ns]
        e3, p = extrap_power(Ns[-3:], ys[-3:])
        e2 = extrap_two(Ns[-3:], ys[-3:])
        # more stable: extrapolate state and RHF separately, then subtract
        se3, ps = extrap_power(Ns[-3:], [data[N][iw][sk] for N in Ns[-3:]])
        re3, pr = extrap_power(Ns[-3:], [data[N][iw]['E_RHF'] for N in Ns[-3:]])
        row['Ec_%s_vs_RHF' % lab] = dict(values={N: float(v) for N, v in zip(Ns, ys)},
                                          extrap_e3=float(e3) if e3 is not None else None,
                                          extrap_e2=float(e2) if e2 is not None else None,
                                          extrap_sep=float(se3 - re3),
                                          p_state=float(ps), p_rhf=float(pr))
    rows.append(row)
    print(f"w {w:6.3f}: 1D E3 {row['E_1D']['extrap_e3']:.6f} E2 {row['E_1D']['extrap_e2']:.6f} "
          f"| Ec1D/E3 {row['Ec_1D_vs_RHF']['extrap_e3']:.6f} sep {row['Ec_1D_vs_RHF']['extrap_sep']:.6f} p {row['Ec_1D_vs_RHF']['p_state']:.2f}" 
          f"| 3P {row['E_3P']['extrap_e3']:.6f} | 1S {row['E_1S']['extrap_e3']:.6f}")
json.dump(dict(Ns=Ns, rows=rows), open('task2_extrapolated.json', 'w'), indent=1)
