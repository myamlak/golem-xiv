import numpy as np, json, pickle
from ho_integrals import HOBasis
from hf_well import integrals, rhf
from well4_grid import make_grid, basis_on_grid
from hole_variance import local_moment
from pair_interp import PairTable

pt = PairTable()
d = json.load(open('task2_table.json'))
rows = d['shells']['4']
Nmax = 4
b, eri1 = integrals(Nmax, 2, nr=160, mq=70)
grid = make_grid(nr=60, ntheta=10, nphi=16, rmax=18.0)
P = basis_on_grid(b, grid); wts = grid['weights']; rr = grid['coords']
fields = []
for row in rows:
    w = row['w']
    eri = eri1 * np.sqrt(w); h1 = np.array([w * (2 * n + l + 1.5) for (n, l, m) in b.states])
    r = rhf(h1, eri, nocc=2, nstarts=8, seed=1)
    C = r['C'][:, :2]
    Phi = P @ C; n = 2.0 * np.einsum('gi,gi->g', Phi, Phi); half = np.einsum('gi,gi->g', Phi, Phi)
    Dip = np.zeros((3, 2, 2)); Sec = np.zeros((3, 3, 2, 2))
    for a in range(3):
        for i in range(2):
            for j in range(2):
                Dip[a, i, j] = (Phi[:, i] * wts * rr[:, a] * Phi[:, j]).sum()
                for bb in range(3):
                    Sec[a, bb, i, j] = (Phi[:, i] * wts * rr[:, a] * rr[:, bb] * Phi[:, j]).sum()
    loc = local_moment(rr, Phi, Dip, Sec)
    A = np.zeros((3, 3, 2, 2))
    for a in range(3):
        for bb in range(3):
            A[a, bb] = (Phi * (wts * loc[:, a, bb])[:, None]).T @ Phi
    safe = half > 1e-14; inv = np.where(safe, 0.5 / np.maximum(half, 1e-300), 0)
    ss = np.zeros(len(rr))
    for a in range(3):
        for bb in range(3):
            q = np.einsum('gi,ij,gj->g', Phi, 0.5 * (A[a, bb] + A[a, bb].T), Phi)
            if a == bb: ss += q * inv / 3.0
    sbar = ss / w; nphys = w ** 1.5 * n; wp = wts / w ** 1.5
    V = float((wts * n * (rr ** 2).sum(1) / 3).sum() / (wts * n).sum() / w)
    Ec = row['E_1D'] - row['E_RHF']
    fields.append(dict(w=w, sbar=sbar, n=nphys, wp=wp, V=V, Ec=Ec,
                       E3P=row['E_3P'], E1D=row['E_1D'], E1S=row['E_1S'], ERHF=row['E_RHF']))
    print('stored', w, 'V', V, 'Ec', Ec)
pickle.dump(dict(fields=fields, states=b.states), open('well4_fields_N4.pkl', 'wb'))
