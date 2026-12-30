#!/usr/bin/env python3
"""Matched-J shape sweep for anisotropic two-electron harmonic wells.

Independent coupled-channel PDE/HF reference energies and one-orbital descriptors
for 18 wells: q = wz/wp in {1.0, 0.7, 0.5, 0.35, 0.2} plus an oblate q = 2.0
control, each at three J anchors taken from the q = 1 pair table.  The scalar
baseline is evaluated at each well's own independent HF J; the shape-augmented
fits are exploratory and are fitted on a preselected training split only.
"""
import json
import math
import time
import numpy as np

import aniso_pde as ap
from aniso_descriptors import descriptors_from_hf
from pairgas import PairTableJ

SHAPES = [1.0, 0.7, 0.5, 0.35, 0.2, 2.0]
TRAIN_SHAPES = (1.0, 0.7, 0.5, 0.2)
ANCHORS = [
    ('low', 0.2728333376487, 0.36962286321083493),
    ('mid', 0.4375479375074, 0.47893556884400024),
    ('high', 0.8886238162743, 0.7012471743433517),
]
# Last value is the working lmax; the ladder records the convergence evidence.
LMAX_LADDER = {
    1.0: [2, 4],
    0.7: [8, 12, 16],
    0.5: [12, 16, 20],
    0.35: [16, 20, 24],
    0.2: [20, 24, 28],
    2.0: [12, 16, 20, 24],
}
LMAX_WORK = {q: LMAX_LADDER[q][-1] for q in SHAPES}
# Rough J at wp = 1, used only as an initial width guess; the final width is
# solved against the independent HF J_self at the working resolution.
J_UNIT = {
    1.0: 0.74672797,
    0.7: 0.69687064,
    0.5: 0.64479354,
    0.35: 0.58454392,
    0.2: 0.48301233,
    2.0: 0.82873422,
}
H_CF = 0.0235
H_EX = 0.014
J_TOL_REL = 2e-5
CONV_TOL_MHA = 0.002

PT = PairTableJ('pair_table.csv')
_hf_cache = {}
_rel_cache = {}


def _rich(e1, e2, n1, n2):
    """h^2 Richardson extrapolation using N+1 radial intervals."""
    h1 = 1.0 / (n1 + 1.0)
    h2 = 1.0 / (n2 + 1.0)
    return (h1 * h1 * e2 - h2 * h2 * e1) / (h1 * h1 - h2 * h2)


def _hf(wp, wz, lmax, n):
    key = (float(wp), float(wz), int(lmax), int(n))
    if key not in _hf_cache:
        _hf_cache[key] = ap.hf_energy(wp, wz, lmax=lmax, N=n, fac=1.4, maxiter=80)
    return _hf_cache[key]


def _rel(wp, wz, lmax, n):
    key = (float(wp), float(wz), int(lmax), int(n))
    if key not in _rel_cache:
        e, _ = ap.relative_energy(wp, wz, lmax=lmax, N=n, fac=1.4, tol=1e-10)
        _rel_cache[key] = float(e)
    return _rel_cache[key]


def _grids(wp, wz):
    L = 9.0 / math.sqrt(min(wp, wz)) * 1.4
    n_hf = max(400, int(round((L / H_CF) / 100.0)) * 100)
    n_ex = max(600, int(round((L / H_EX) / 100.0)) * 100)
    return dict(L=L, N_hf_coarse=n_hf, N_hf_fine=2 * n_hf,
                N_ex_coarse=n_ex, N_ex_fine=2 * n_ex)


def _eval_pair(wp, wz, lmax):
    g = _grids(wp, wz)
    hc = _hf(wp, wz, lmax, g['N_hf_coarse'])
    hf = _hf(wp, wz, lmax, g['N_hf_fine'])
    rc = _rel(wp, wz, lmax, g['N_ex_coarse'])
    rf = _rel(wp, wz, lmax, g['N_ex_fine'])
    e_hf = _rich(hc['E_HF'], hf['E_HF'], g['N_hf_coarse'], g['N_hf_fine'])
    j_self = _rich(hc['J'], hf['J'], g['N_hf_coarse'], g['N_hf_fine'])
    e_rel = _rich(rc, rf, g['N_ex_coarse'], g['N_ex_fine'])
    e_cm = ap.cm_energy(wp, wz)
    e_exact = e_rel + e_cm
    return dict(
        grids=g, E_HF_coarse=hc['E_HF'], E_HF_fine=hf['E_HF'], E_HF=e_hf,
        J_coarse=hc['J'], J_fine=hf['J'], J_self=j_self,
        E_rel_coarse=rc, E_rel_fine=rf, E_rel=e_rel, E_CM=e_cm,
        E_exact=e_exact, E_corr_mHa=1e3 * (e_hf - e_exact),
        hf_iterations=hf['iterations'], hf_diff=hf['diff'])


def _solve_scale(q, target_j, lmax):
    """Solve wp (with wz = q wp) for the independent HF J_self target."""
    w0 = (target_j / J_UNIT[q]) ** 2
    yt = math.log(target_j)

    def ev(wp):
        e = _eval_pair(wp, q * wp, lmax)
        return math.log(e['J_self']), e

    x0 = math.log(w0)
    y0, e0 = ev(math.exp(x0))
    evals = [dict(wp=math.exp(x0), J=math.exp(y0))]
    if abs(y0 - yt) <= J_TOL_REL:
        return math.exp(x0), e0, evals, abs(y0 - yt)
    x1 = x0 + (yt - y0) / 0.55
    if abs(x1 - x0) < 0.02:
        x1 = x0 + 0.05
    y1, e1 = ev(math.exp(x1))
    evals.append(dict(wp=math.exp(x1), J=math.exp(y1)))
    best = (abs(y1 - yt), math.exp(x1), e1)
    for _ in range(15):
        if abs(y1 - yt) <= J_TOL_REL:
            break
        den = y1 - y0
        if abs(den) < 1e-12:
            break
        x2 = x1 + (yt - y1) * (x1 - x0) / den
        step = max(-0.5, min(0.5, x2 - x1))
        x2 = x1 + step
        x0, y0 = x1, y1
        x1 = x2
        y1, e1 = ev(math.exp(x1))
        evals.append(dict(wp=math.exp(x1), J=math.exp(y1)))
        if abs(y1 - yt) < best[0]:
            best = (abs(y1 - yt), math.exp(x1), e1)
    return math.exp(x1), e1, evals, abs(y1 - yt)


def _descriptors(wp, wz, lmax):
    g = _grids(wp, wz)
    hf = _hf(wp, wz, lmax, g['N_hf_fine'])
    d = descriptors_from_hf(hf, lmax)
    keys = ('norm', 'C_perp', 'C_z', 'c_perp', 'c_z', 'A2', 'A3',
            'tau_xx', 'tau_zz', 't_perp', 't_z', 'A2_tau', 'A3_tau',
            'kinetic_trace', 'max_abs_p_fd',
            'rho_weighted_node_mean_abs_p_fd',
            'volume_weighted_mean_abs_p_fd',
            'p_fd_mask_rho_over_max', 'p_fd_mask_radial_excluded', 'J_self')
    return {k: d[k] for k in keys if k in d}


def _scalar(J, ec):
    e0 = -1e3 * float(PT(0.0, J))
    e04 = -1e3 * float(PT(0.4, J))
    return dict(
        e_pair_mu0_mHa=e0, e_pair_mu04_mHa=e04,
        deficit_mu0_mHa=ec - e0, fraction_mu0=e0 / ec,
        deficit_fraction_mu0=(ec - e0) / ec,
        deficit_mu04_mHa=ec - e04, fraction_mu04=e04 / ec)


def _split_tags(q, label):
    tags = []
    if q == 0.35:
        tags.append('held_out_shape')
    if q == 2.0:
        tags.append('held_out_oblate_control')
    if label == 'mid':
        tags.append('held_out_scale')
    is_train = (q in TRAIN_SHAPES and label in ('low', 'high'))
    return ('train' if is_train else 'held_out'), tags


def _conv_eval(wp, wz, lmax, nh, ne):
    hc = _hf(wp, wz, lmax, nh[0]); hf = _hf(wp, wz, lmax, nh[1])
    rc = _rel(wp, wz, lmax, ne[0]); rf = _rel(wp, wz, lmax, ne[1])
    e_hf = _rich(hc['E_HF'], hf['E_HF'], nh[0], nh[1])
    e_rel = _rich(rc, rf, ne[0], ne[1])
    e_cm = ap.cm_energy(wp, wz)
    e_ex = e_rel + e_cm
    return dict(E_HF=e_hf, E_rel=e_rel, E_CM=e_cm, E_exact=e_ex,
                E_corr_mHa=1e3 * (e_hf - e_ex))


def _run_convergence(q, wp, wz, lmax, pair):
    g = pair['grids']
    nh = (g['N_hf_coarse'], g['N_hf_fine'])
    ne = (g['N_ex_coarse'], g['N_ex_fine'])
    lrows = []
    for lm in LMAX_LADDER[q]:
        if lm == lmax:
            row = dict(lmax=lm, E_HF=pair['E_HF'], E_rel=pair['E_rel'],
                       E_CM=pair['E_CM'], E_exact=pair['E_exact'],
                       E_corr_mHa=pair['E_corr_mHa'])
        else:
            row = _conv_eval(wp, wz, lm, nh, ne)
            row['lmax'] = lm
        lrows.append(row)
    for i, row in enumerate(lrows):
        row['delta_from_previous_mHa'] = (
            None if i == 0 else row['E_corr_mHa'] - lrows[i - 1]['E_corr_mHa'])
    lmax_last_diff = abs(lrows[-1]['E_corr_mHa'] - lrows[-2]['E_corr_mHa'])

    levels = [(g['N_hf_coarse'], g['N_ex_coarse']),
              (g['N_hf_fine'], g['N_ex_fine']),
              (2 * g['N_hf_fine'], 2 * g['N_ex_fine'])]
    nrows = []
    for nh_i, ne_i in levels:
        hf = _hf(wp, wz, lmax, nh_i)
        rel = _rel(wp, wz, lmax, ne_i)
        e_ex = rel + ap.cm_energy(wp, wz)
        nrows.append(dict(N_hf=nh_i, N_ex=ne_i, E_HF=hf['E_HF'],
                          E_rel=rel, E_exact=e_ex,
                          E_corr_raw_mHa=1e3 * (hf['E_HF'] - e_ex)))
    extrap = []
    for i in (0, 1):
        e_hf = _rich(nrows[i]['E_HF'], nrows[i + 1]['E_HF'],
                     nrows[i]['N_hf'], nrows[i + 1]['N_hf'])
        e_rel = _rich(nrows[i]['E_rel'], nrows[i + 1]['E_rel'],
                      nrows[i]['N_ex'], nrows[i + 1]['N_ex'])
        e_ex = e_rel + ap.cm_energy(wp, wz)
        extrap.append(dict(N_hf_pair=(nrows[i]['N_hf'], nrows[i + 1]['N_hf']),
                           N_ex_pair=(nrows[i]['N_ex'], nrows[i + 1]['N_ex']),
                           E_HF=e_hf, E_rel=e_rel, E_exact=e_ex,
                           E_corr_mHa=1e3 * (e_hf - e_ex)))
    n_spread = abs(extrap[1]['E_corr_mHa'] - extrap[0]['E_corr_mHa'])
    passed = (lmax_last_diff <= CONV_TOL_MHA and n_spread <= CONV_TOL_MHA)
    return dict(
        lmax_ladder=lrows, lmax_last_diff_mHa=lmax_last_diff,
        N_ladder=nrows, N_extrap=extrap, N_extrap_spread_mHa=n_spread,
        N_hf_single=levels[-1][0], N_ex_single=levels[-1][1],
        passed=bool(passed))


def _metrics(pred, exact):
    err = np.asarray(pred) - np.asarray(exact)
    return dict(
        n=int(len(err)),
        bias_mHa=float(np.mean(err)),
        mae_mHa=float(np.mean(np.abs(err))),
        rmse_mHa=float(np.sqrt(np.mean(err ** 2))),
        max_abs_mHa=float(np.max(np.abs(err))))


def _fit_diagnostics(wells, failures):
    train = [w for w in wells if w['split'] == 'train']
    held = [w for w in wells if w['split'] == 'held_out']
    all_recs = wells

    def scalar_metrics(rows, model_key):
        pred = [r[model_key] for r in rows]
        exact = [r['E_corr_mHa'] for r in rows]
        return _metrics(pred, exact)

    # M0: scalar baseline at each well's independent HF J
    m0 = dict(
        all=scalar_metrics(all_recs, 'scalar_mu0_mHa'),
        train=scalar_metrics(train, 'scalar_mu0_mHa'),
        held_out=scalar_metrics(held, 'scalar_mu0_mHa'),
    )
    for key, tag in (('held_out_shape', 'held_out_shape'),
                     ('held_out_oblate', 'held_out_oblate_control'),
                     ('held_out_scale', 'held_out_scale')):
        rows = [w for w in held if tag in w['holdout_reasons']]
        m0[key] = scalar_metrics(rows, 'scalar_mu0_mHa')
        m0[key + '_n'] = len(rows)

    ec = np.array([r['E_corr_mHa'] for r in train])
    c0 = np.array([r['scalar_mu0_mHa'] for r in train])
    a2 = np.array([r['descriptors']['A2'] for r in train])
    a3m = np.array([r['descriptors']['A3'] - 1.0 for r in train])
    lnj = np.log(np.array([r['J_self'] for r in train]) / 0.47893556884400024)
    y = ec - c0

    X1 = np.column_stack([c0 * a2, c0 * a3m])
    coef1, *_ = np.linalg.lstsq(X1, y, rcond=None)
    cond1 = float(np.linalg.cond(X1))
    scale1 = np.linalg.norm(X1, axis=0)
    X1s = X1 / np.where(scale1 > 0, scale1, 1.0)
    cond1_scaled = float(np.linalg.cond(X1s))
    pred1 = {}
    for r in all_recs:
        c = r['scalar_mu0_mHa']; d = r['descriptors']
        pred1[r['id']] = c * (1.0 + coef1[0] * d['A2'] + coef1[1] * (d['A3'] - 1.0))
        r['M1_prediction_mHa'] = pred1[r['id']]

    m1 = dict(
        coefficients=[float(coef1[0]), float(coef1[1])],
        design_condition_number=cond1,
        design_condition_number_column_scaled=cond1_scaled,
        design_columns=['C_scalar*A2', 'C_scalar*(A3-1)'],
        train=scalar_metrics(train, 'M1_prediction_mHa'),
        held_out=scalar_metrics(held, 'M1_prediction_mHa'),
        all=scalar_metrics(all_recs, 'M1_prediction_mHa'),
    )
    for key, tag in (('held_out_shape', 'held_out_shape'),
                     ('held_out_oblate', 'held_out_oblate_control'),
                     ('held_out_scale', 'held_out_scale')):
        rows = [w for w in held if tag in w['holdout_reasons']]
        m1[key] = scalar_metrics(rows, 'M1_prediction_mHa')
        m1[key + '_n'] = len(rows)

    X2 = np.column_stack([c0 * a2, c0 * a3m,
                          c0 * a2 * lnj, c0 * a3m * lnj])
    coef2, *_ = np.linalg.lstsq(X2, y, rcond=None)
    cond2 = float(np.linalg.cond(X2))
    scale2 = np.linalg.norm(X2, axis=0)
    X2s = X2 / np.where(scale2 > 0, scale2, 1.0)
    cond2_scaled = float(np.linalg.cond(X2s))
    pred2 = {}
    for r in all_recs:
        c = r['scalar_mu0_mHa']; d = r['descriptors']
        lj = math.log(r['J_self'] / 0.47893556884400024)
        pred2[r['id']] = c * (1.0 + (coef2[0] + coef2[2] * lj) * d['A2']
                              + (coef2[1] + coef2[3] * lj) * (d['A3'] - 1.0))
        r['M2_prediction_mHa'] = pred2[r['id']]
    m2_train = scalar_metrics(train, 'M2_prediction_mHa')
    m2_held = scalar_metrics(held, 'M2_prediction_mHa')
    m2_all = scalar_metrics(all_recs, 'M2_prediction_mHa')
    ill = bool(cond2 > 1e3 or cond2_scaled > 1e3 or not np.all(np.isfinite(coef2)))
    unstable = bool(m2_held['rmse_mHa'] > m1['held_out']['rmse_mHa'] or ill)
    m2 = dict(
        coefficients=[float(x) for x in coef2],
        design_condition_number=cond2,
        design_condition_number_column_scaled=cond2_scaled,
        design_columns=['C_scalar*A2', 'C_scalar*(A3-1)',
                        'C_scalar*A2*ln(J/J0)', 'C_scalar*(A3-1)*ln(J/J0)'],
        train=m2_train, held_out=m2_held, all=m2_all,
        ill_conditioned=ill, held_out_unstable=unstable,
        interpretable=not (ill or unstable),
    )
    for key, tag in (('held_out_shape', 'held_out_shape'),
                     ('held_out_oblate', 'held_out_oblate_control'),
                     ('held_out_scale', 'held_out_scale')):
        rows = [w for w in held if tag in w['holdout_reasons']]
        m2[key] = scalar_metrics(rows, 'M2_prediction_mHa')
        m2[key + '_n'] = len(rows)
    if ill or unstable:
        m2['interpretation'] = ('drop fitted interpretation: ill-conditioned or '
                                'worse than M1 on held-out set')
    else:
        m2['interpretation'] = 'exploratory only; M0 is the primary result'

    all_exact = np.array([r['E_corr_mHa'] for r in all_recs])
    all_scal = np.array([r['scalar_mu0_mHa'] for r in all_recs])
    all_def = all_exact - all_scal
    all_frac = all_scal / all_exact
    summary = dict(
        n_wells=len(all_recs), n_train=len(train), n_held_out=len(held),
        exact_corr_mHa=dict(min=float(all_exact.min()), max=float(all_exact.max()),
                            mean=float(all_exact.mean())),
        scalar_mu0_mHa=dict(min=float(all_scal.min()), max=float(all_scal.max()),
                            mean=float(all_scal.mean())),
        deficit_mu0_mHa=dict(min=float(all_def.min()), max=float(all_def.max()),
                             mean=float(all_def.mean()),
                             median=float(np.median(all_def))),
        fraction_mu0=dict(min=float(all_frac.min()), max=float(all_frac.max()),
                          mean=float(all_frac.mean())),
        scalar_mu04=scalar_metrics(all_recs, 'scalar_mu04_mHa'),
        failures=failures,
    )
    return dict(M0=m0, M1=m1, M2=m2, summary=summary)


def _save(out, path='aniso_sweep_results.json'):
    with open(path, 'w') as f:
        json.dump(out, f, indent=1, default=float)


def _write_log(out):
    diag = out['diagnostics']
    failures = out['failures']
    lines = []
    lines.append('Anisotropic two-electron well matched-J shape sweep')
    lines.append(f"wells: {len(out['wells'])}; training: {diag['summary']['n_train']}; "
                 f"held-out: {diag['summary']['n_held_out']}")
    lines.append(f"convergence target: {CONV_TOL_MHA} mHa; failures: {failures}")
    for q in SHAPES:
        c = out['convergence'][f'q={q:.2f}']['mid']
        lines.append(f"q={q:.2f} lmax_work={LMAX_WORK[q]} "
                     f"lmax_last_diff={c['lmax_last_diff_mHa']:.6f} mHa "
                     f"N_spread={c['N_extrap_spread_mHa']:.6f} mHa "
                     f"passed={c['passed']}")
    lines.append('')
    lines.append('Primary M0 scalar baseline vs exact correlation (all 18 wells):')
    s = diag['summary']
    lines.append(f"  exact range {s['exact_corr_mHa']['min']:.4f}..{s['exact_corr_mHa']['max']:.4f} mHa")
    lines.append(f"  scalar mu0 range {s['scalar_mu0_mHa']['min']:.4f}..{s['scalar_mu0_mHa']['max']:.4f} mHa")
    lines.append(f"  deficit mu0 range {s['deficit_mu0_mHa']['min']:.4f}..{s['deficit_mu0_mHa']['max']:.4f} "
                 f"(mean {s['deficit_mu0_mHa']['mean']:.4f}, median {s['deficit_mu0_mHa']['median']:.4f}) mHa")
    lines.append(f"  scalar/exact fraction range {s['fraction_mu0']['min']:.4f}..{s['fraction_mu0']['max']:.4f} "
                 f"(mean {s['fraction_mu0']['mean']:.4f})")
    lines.append(f"  M0 held-out RMSE {diag['M0']['held_out']['rmse_mHa']:.4f} mHa, "
                 f"max {diag['M0']['held_out']['max_abs_mHa']:.4f} mHa")
    for name in ('held_out_shape', 'held_out_oblate', 'held_out_scale'):
        m = diag['M0'][name]
        lines.append(f"  M0 true {name}: n={diag['M0'][name+'_n']} "
                     f"bias={m['bias_mHa']:.4f} RMSE={m['rmse_mHa']:.4f} "
                     f"max={m['max_abs_mHa']:.4f} mHa")
    lines.append('')
    lines.append('Well table:')
    lines.append('id, q, J_label, wp, wz, J_self, E_corr_mHa, scalar_mu0_mHa, deficit_mHa, fraction_mu0, A2, A3, A2_tau, A3_tau')
    for r in out['wells']:
        lines.append(f"{r['id']}, {r['q']:.2f}, {r['J_label']}, {r['wp']:.6f}, {r['wz']:.6f}, "
                     f"{r['J_self']:.7f}, {r['E_corr_mHa']:.4f}, {r['scalar_mu0_mHa']:.4f}, "
                     f"{r['E_corr_mHa']-r['scalar_mu0_mHa']:.4f}, "
                     f"{r['scalar_baseline']['fraction_mu0']:.4f}, "
                     f"{r['descriptors']['A2']:.6f}, {r['descriptors']['A3']:.6f}, "
                     f"{r['descriptors']['A2_tau']:.6f}, {r['descriptors']['A3_tau']:.6f}")
    lines.append('')
    lines.append('Exploratory M1: coefficients ' + str(diag['M1']['coefficients']) +
                 f"; cond={diag['M1']['design_condition_number']:.3e}; "
                 f"cond_scaled={diag['M1']['design_condition_number_column_scaled']:.3e}; "
                 f"train RMSE={diag['M1']['train']['rmse_mHa']:.4f}; "
                 f"held-out RMSE={diag['M1']['held_out']['rmse_mHa']:.4f} mHa")
    for name in ('held_out_shape', 'held_out_oblate', 'held_out_scale'):
        mm = diag['M1'][name]
        lines.append(f"  M1 true {name}: n={diag['M1'][name+'_n']} "
                     f"bias={mm['bias_mHa']:.4f} RMSE={mm['rmse_mHa']:.4f} "
                     f"max={mm['max_abs_mHa']:.4f} mHa")
    lines.append('Exploratory M2: coefficients ' + str(diag['M2']['coefficients']) +
                 f"; cond={diag['M2']['design_condition_number']:.3e}; "
                 f"cond_scaled={diag['M2']['design_condition_number_column_scaled']:.3e}; "
                 f"train RMSE={diag['M2']['train']['rmse_mHa']:.4f}; "
                 f"held-out RMSE={diag['M2']['held_out']['rmse_mHa']:.4f} mHa; "
                 f"interpretable={diag['M2']['interpretable']}")
    for name in ('held_out_shape', 'held_out_oblate', 'held_out_scale'):
        mm = diag['M2'][name]
        lines.append(f"  M2 true {name}: n={diag['M2'][name+'_n']} "
                     f"bias={mm['bias_mHa']:.4f} RMSE={mm['rmse_mHa']:.4f} "
                     f"max={mm['max_abs_mHa']:.4f} mHa")
    if not diag['M2']['interpretable']:
        lines.append('M2: ' + diag['M2']['interpretation'])
    open('aniso_sweep_results.log', 'w').write('\n'.join(lines) + '\n')


def main():
    t0 = time.time()
    out = dict(meta=dict(
        shapes=SHAPES, train_shapes=list(TRAIN_SHAPES),
        anchors=[dict(label=l, J=J, w_iso=w) for l, w, J in ANCHORS],
        lmax_ladder=LMAX_LADDER, lmax_work=LMAX_WORK,
        H_CF=H_CF, H_EX=H_EX, J_tol_rel=J_TOL_REL,
        convergence_target_mHa=CONV_TOL_MHA,
        primary_model='M0 scalar baseline at independent HF J_self',
        model_notes='M1/M2 are exploratory diagnostics only',
    ), wells=[], convergence={}, failures=[])
    failures = out['failures']
    PT_local = PT
    print('Matched-J shape sweep: 18 wells, independent PDE/HF', flush=True)

    for q in SHAPES:
        lmax = LMAX_WORK[q]
        qconv = {}
        # mid anchor first, so the convergence ladders reuse its pair
        label, w_iso, j_target = ANCHORS[1]
        if q == 1.0:
            wp = w_iso
            pair = _eval_pair(wp, q * wp, lmax)
            wevals = [dict(wp=wp, J=pair['J_self'])]
            jerr = abs(pair['J_self'] / j_target - 1.0)
        else:
            wp, pair, wevals, jerr = _solve_scale(q, j_target, lmax)
        wz = q * wp
        conv = _run_convergence(q, wp, wz, lmax, pair)
        qconv['mid'] = conv
        if not conv['passed']:
            failures.append(f'q={q} convergence failed at mid anchor')
        if jerr > J_TOL_REL:
            failures.append(f'q={q} mid J mismatch {jerr:.3e}')
        print(f"q={q:4.2f} lmax={lmax} conv lmaxdiff={conv['lmax_last_diff_mHa']:.6f} "
              f"Nspread={conv['N_extrap_spread_mHa']:.6f} mHa", flush=True)

        def add_well(anchor_label, wp_use, pair_use, jerr_use, evals_use):
            wzw = q * wp_use
            target_j = next(jj for ll, _, jj in ANCHORS if ll == anchor_label)
            split, reasons = _split_tags(q, anchor_label)
            desc = _descriptors(wp_use, wzw, lmax)
            rec = dict(
                id=f"q{q:.2f}_{anchor_label}", q=q, J_label=anchor_label,
                J_target=target_j,
                wp=wp_use, wz=wzw, lmax=lmax,
                grids=pair_use['grids'],
                E_HF=pair_use['E_HF'], E_rel=pair_use['E_rel'],
                E_CM=pair_use['E_CM'], E_exact=pair_use['E_exact'],
                E_corr_mHa=pair_use['E_corr_mHa'],
                E_HF_coarse=pair_use['E_HF_coarse'],
                E_HF_fine=pair_use['E_HF_fine'],
                E_rel_coarse=pair_use['E_rel_coarse'],
                E_rel_fine=pair_use['E_rel_fine'],
                J_self=pair_use['J_self'],
                J_coarse=pair_use['J_coarse'], J_fine=pair_use['J_fine'],
                J_match_rel=pair_use['J_self'] / target_j - 1.0,
                width_evals=evals_use,
                split=split, holdout_reasons=reasons,
                descriptors=desc,
                scalar_mu0_mHa=-1e3 * float(PT_local(0.0, pair_use['J_self'])),
                scalar_mu04_mHa=-1e3 * float(PT_local(0.4, pair_use['J_self'])),
                scalar_baseline=_scalar(pair_use['J_self'], pair_use['E_corr_mHa']),
                hf_iterations=pair_use['hf_iterations'],
                hf_diff=pair_use['hf_diff'],
            )
            out['wells'].append(rec)
            print(f"  well {rec['id']}: wp={wp_use:.6f} wz={wzw:.6f} "
                  f"J={pair_use['J_self']:.7f} Ec={pair_use['E_corr_mHa']:.4f} "
                  f"scalar={rec['scalar_mu0_mHa']:.4f} "
                  f"deficit={rec['E_corr_mHa']-rec['scalar_mu0_mHa']:.4f} mHa",
                  flush=True)
            _save(out)

        add_well('mid', wp, pair, jerr, wevals)
        for anchor_label, w_iso2, j_target2 in ANCHORS:
            if anchor_label == 'mid':
                continue
            if q == 1.0:
                wp2 = w_iso2
                pair2 = _eval_pair(wp2, q * wp2, lmax)
                evals2 = [dict(wp=wp2, J=pair2['J_self'])]
                jerr2 = abs(pair2['J_self'] / j_target2 - 1.0)
            else:
                wp2, pair2, evals2, jerr2 = _solve_scale(q, j_target2, lmax)
            if jerr2 > J_TOL_REL:
                failures.append(f'q={q} {anchor_label} J mismatch {jerr2:.3e}')
            add_well(anchor_label, wp2, pair2, jerr2, evals2)
        out['convergence'][f'q={q:.2f}'] = qconv
        _save(out)

    # sort wells in a stable shape/anchor order
    order = {q: i for i, q in enumerate(SHAPES)}
    aorder = {l: i for i, (l, _, _) in enumerate(ANCHORS)}
    out['wells'].sort(key=lambda r: (order[r['q']], aorder[r['J_label']]))
    diag = _fit_diagnostics(out['wells'], failures)
    out['diagnostics'] = diag
    out['meta']['elapsed_seconds'] = round(time.time() - t0, 2)
    _save(out)

    _write_log(out)
    tail = open('aniso_sweep_results.log').read().splitlines()[-12:]
    print('\n'.join(tail), flush=True)
    print(f"done in {time.time()-t0:.1f}s; failures={failures}", flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
