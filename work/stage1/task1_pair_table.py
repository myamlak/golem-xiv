"""Stage 1 task 1: pair table e_pair(s, mu) for two electrons in a 3D harmonic well.

Geometry of the calculation
---------------------------
40 well widths w on a geometric grid from 0.01 to 100 (full-interaction problem).
mu = 0 (full 1/r), 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0 (long-range erf(mu r)/r).
For every full width w the full-problem HF variance s(w) is the target density.
For mu > 0 the long-range correlation energy at that fixed density is obtained
from the long-range width w' with s_HF(w', mu) = s(w).
    e_pair(s, mu) = E_c(full; s) - E_c(long range; mu, s),   mu > 0
    e_pair(s, 0)  = E_c(full; s).
Exact energies use the radial grid n = 24000 and the convergence check doubles
it to 48000 (values in pair_table_convergence.json).  HF uses the oscillator
basis nmax = 20 with split Gauss-Legendre quadrature (nr = 80, m = 40 per side).
A second pair table in pair_table_samewell.csv records the alternative with the
external well held at w instead of the variance held at s (not the definition).
"""
import csv, json, time
import numpy as np
from pair_lib import exact_pair, hf_pair, variance_table, solve_width

W = np.geomspace(0.01, 100.0, 40)
MUS = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
N_GRID = 24000
N_CHECK = 48000

t0 = time.time()
full = []
for i, w in enumerate(W):
    hf = hf_pair(float(w), 0.0)
    ex = exact_pair(float(w), 0.0, N_GRID)
    ex2 = exact_pair(float(w), 0.0, N_CHECK)
    full.append(dict(w=float(w), s=hf['s'], E_HF=hf['E'], E_exact=ex,
                     Ec=ex - hf['E'], dE_grid=abs(ex - ex2)))
print(f'full: {len(full)} widths, max |E(24k)-E(48k)| = {max(r["dE_grid"] for r in full):.2e}  {time.time()-t0:.1f}s', flush=True)

rows = []
conv = dict(n=full[0]['dE_grid'], max_exact_full=max(r['dE_grid'] for r in full),
            max_exact_lr=0.0, max_epair=0.0)
for mu in MUS:
    if mu == 0.0:
        for r in full:
            rows.append(dict(mu=0.0, w_full=r['w'], s=r['s'], w_lr=r['w'],
                             E_HF_full=r['E_HF'], E_exact_full=r['E_exact'], Ec_full=r['Ec'],
                             E_HF_lr=r['E_HF'], E_exact_lr=r['E_exact'], Ec_lr=r['Ec'],
                             e_pair=r['Ec'], dE_grid=r['dE_grid'], dE_grid_lr=r['dE_grid'],
                             de_pair_grid=0.0))
        continue
    s_tab = np.array([r['s'] for r in full])
    w_tab, s_tab2 = variance_table(mu, W[0] * 0.2, W[-1] * 3.0, npts=48)
    for r in full:
        w_lr, hf_lr = solve_width(r['s'], mu, w_tab, s_tab2)
        ex_lr = exact_pair(w_lr, mu, N_GRID)
        ex_lr2 = exact_pair(w_lr, mu, N_CHECK)
        Ec_lr = ex_lr - hf_lr['E']
        # grid check of this entry: both exact energies doubled; the subtraction
        # uses the same HF energy, so the difference in Ec_lr is the difference
        d = abs(ex_lr - ex_lr2)
        de = abs((ex_lr - ex_lr2))
        rows.append(dict(mu=mu, w_full=r['w'], s=r['s'], w_lr=w_lr,
                         E_HF_full=r['E_HF'], E_exact_full=r['E_exact'], Ec_full=r['Ec'],
                         E_HF_lr=hf_lr['E'], E_exact_lr=ex_lr, Ec_lr=Ec_lr,
                         e_pair=r['Ec'] - Ec_lr, dE_grid=r['dE_grid'], dE_grid_lr=d,
                         de_pair_grid=abs(d)))
        conv['max_exact_lr'] = max(conv['max_exact_lr'], d)
        conv['max_epair'] = max(conv['max_epair'], abs(d))
    print(f'mu {mu}: done  {time.time()-t0:.1f}s  max |dE_lr| {conv["max_exact_lr"]:.2e}', flush=True)

# write long table
with open('pair_table.csv', 'w', newline='') as f:
    cols = ['mu', 'w_full', 's', 'w_lr', 'E_HF_full', 'E_exact_full', 'Ec_full',
            'E_HF_lr', 'E_exact_lr', 'Ec_lr', 'e_pair', 'dE_grid', 'dE_grid_lr', 'de_pair_grid']
    wr = csv.DictWriter(f, fieldnames=cols)
    wr.writeheader()
    for r in rows:
        wr.writerow({k: (f'{r[k]:.12e}' if isinstance(r[k], float) and k not in
                         ('mu', 's') else f'{r[k]:.12e}' if isinstance(r[k], float) else r[k]) for k in cols})

# wide table: s rows, mu columns for e_pair (hartree)
with open('pair_table_shortrange.csv', 'w', newline='') as f:
    wr = csv.writer(f)
    wr.writerow(['s', 'w_full'] + [f'e_pair_mu{mu:g}' for mu in MUS])
    for i, r in enumerate(full):
        vals = []
        for mu in MUS:
            if mu == 0.0:
                vals.append(r['Ec'])
            else:
                vals.append(next(x['e_pair'] for x in rows if x['mu'] == mu and x['w_full'] == r['w']))
        wr.writerow([f"{r['s']:.10e}", f"{r['w']:.10e}"] + [f'{v:.12e}' for v in vals])

# same-well sensitivity (external potential held at w instead of variance)
same = []
for mu in MUS[1:]:
    for r in full:
        hf_w = hf_pair(r['w'], mu)
        ex_w = exact_pair(r['w'], mu, N_GRID)
        Ec_lr_w = ex_w - hf_w['E']
        same.append(dict(mu=mu, s=r['s'], w=r['w'], e_pair_samewell=r['Ec'] - Ec_lr_w,
                         e_pair_matched=r['Ec'] - next(x['Ec_lr'] for x in rows
                                                      if x['mu'] == mu and x['w_full'] == r['w'])))
with open('pair_table_samewell.csv', 'w', newline='') as f:
    wr = csv.DictWriter(f, fieldnames=['mu', 's', 'w', 'e_pair_matched', 'e_pair_samewell', 'diff'])
    wr.writeheader()
    for x in same:
        wr.writerow(dict(x, diff=x['e_pair_samewell'] - x['e_pair_matched']))
max_same = max(abs(x['e_pair_samewell'] - x['e_pair_matched']) for x in same)

conv['max_samewell_epair_diff'] = max_same
conv['seconds'] = time.time() - t0
conv['widths'] = [float(x) for x in W]
conv['mus'] = MUS
json.dump(conv, open('pair_table_convergence.json', 'w'), indent=1)
print('convergence:', json.dumps({k: conv[k] for k in conv if k not in ('widths', 'mus')}, indent=1))
print('total time', time.time() - t0)
