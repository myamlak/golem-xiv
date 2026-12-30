#!/usr/bin/env python3
"""Stage 2 seed-1 design runs for L2b, Repair 2 controls and Repair 1 diagnostics."""
import argparse, json, time
import numpy as np

import laws_stage2 as s2
import relax_stage2 as rs


def _run_law(lawname, candidate_name, shared, policy, seed, scale):
    old_shared, old_policy = s2.SHARED_EXCHANGE, s2.GAP_POLICY
    s2.SHARED_EXCHANGE = shared; s2.GAP_POLICY = policy
    fn = s2.flow_spin if candidate_name == 'flow_spin' else s2.flow_two_channel
    try:
        t = time.time()
        r = s2.test_law(lawname, fn, seed, scale)
        r['candidate'] = candidate_name; r['shared_exchange'] = shared
        r['gap_policy'] = policy; r['seconds'] = round(time.time() - t, 2)
        return r
    finally:
        s2.SHARED_EXCHANGE, s2.GAP_POLICY = old_shared, old_policy


def run_laws(args):
    out = []; log = []
    for law in args.laws.split(','):
        for candidate in args.candidates.split(','):
            for shared in (False, True):
                for policy in args.policies.split(','):
                    r = _run_law(law, candidate, shared, policy, args.seed, args.scale)
                    out.append(r)
                    line = (f"{law:9s} {candidate:16s} shared={int(shared)} policy={policy:5s} "
                            f"models={r['models']:3d} err={r['error_percent']:7.2f} "
                            f"bias={r['bias_percent']:+7.2f} worst={r['worst_percent']:7.2f} "
                            f"median={r['median_relative_percent']:7.2f} gate={r['gate_percent']:4.1f} "
                            f"t={r['seconds']:.1f}s")
                    print(line, flush=True); log.append(line)
    json.dump(out, open(args.json, 'w'), indent=1, default=float)
    open(args.log, 'w').write('\n'.join(log) + '\n')
    print('written', args.json, flush=True)


def run_repair1(args):
    out = []; log = []
    for law in args.laws.split(','):
        for candidate in args.candidates.split(','):
            fn = s2.flow_spin if candidate == 'flow_spin' else s2.flow_two_channel
            for shared in (False, True):
                s2.SHARED_EXCHANGE = shared
                rng = np.random.default_rng([args.seed, s2.LAW_IDS[law]])
                count = max(4, int(args.scale * s2.LAWS[law][2]))
                for idx in range(min(args.nmodels, count)):
                    try:
                        m = (s2.lattice_l2b(rng, slot=idx) if law == 'L2b'
                             else s2.LAWS[law][1](rng))
                    except s2.L2BGenerationRefusal as exc:
                        out.append(dict(law=law, index=idx, refused=True, attempts=exc.attempts,
                                        reason=exc.reason, last_info=exc.last_info,
                                        candidate=candidate, shared_exchange=shared))
                        log.append(f'{law} model={idx} REFUSED after {exc.attempts}: {exc.reason}')
                        continue
                    if not m.prepare():
                        continue
                    s2.GAP_POLICY = 'clip'
                    try:
                        recs = s2.repair1_aufbau_scf(m, fn, shared=shared)
                    except Exception as exc:
                        rec = dict(law=law, index=idx, candidate=candidate, shared_exchange=shared,
                                   error=repr(exc))
                        out.append(rec); log.append(str(rec)); continue
                    for r in recs:
                        rec = dict(law=law, index=idx, candidate=candidate,
                                   shared_exchange=shared,
                                   **{k: v for k, v in r.items() if k not in ('C', 'P')})
                        out.append(rec)
                    nconv = sum(1 for r in recs if r['converged'])
                    best = min(recs, key=lambda r: r['energy_total'])
                    line = (f"{law:9s} {candidate:16s} shared={int(shared)} model={idx:2d} "
                            f"conv={nconv}/{len(recs)} best_start={best['start']} "
                            f"EHf={best['energy_hf']:.4f} EB={best['energy_B']:.4f} "
                            f"gap={best['min_full_local_gap']:.4f} "
                            f"rawmin={best['min_gap_raw']:.4f} "
                            f"term={best['termination']}")
                    print(line, flush=True); log.append(line)
    json.dump(out, open(args.json, 'w'), indent=1, default=float)
    open(args.log, 'w').write('\n'.join(log) + '\n')
    print('written', args.json, flush=True)


def run_relax(args):
    out = []; log = []
    for law in args.laws.split(','):
        for candidate in args.candidates.split(','):
            fn = s2.flow_spin if candidate == 'flow_spin' else s2.flow_two_channel
            kind = 'spin' if candidate == 'flow_spin' else 'two_channel'
            for shared in (False, True):
                s2.SHARED_EXCHANGE = shared
                rng = np.random.default_rng([args.seed, s2.LAW_IDS[law]])
                count = max(4, int(args.scale * s2.LAWS[law][2]))
                for idx in range(min(args.nmodels, count)):
                    try:
                        m = (s2.lattice_l2b(rng, slot=idx) if law == 'L2b'
                             else s2.LAWS[law][1](rng))
                    except s2.L2BGenerationRefusal as exc:
                        out.append(dict(law=law, index=idx, refused=True, attempts=exc.attempts,
                                        reason=exc.reason, last_info=exc.last_info,
                                        candidate=candidate, shared_exchange=shared))
                        log.append(f'{law} model={idx} REFUSED after {exc.attempts}: {exc.reason}')
                        continue
                    if not m.prepare():
                        continue
                    s2.SHARED_EXCHANGE = shared
                    for policy in args.policies.split(','):
                        res = rs.relax_stage2(m, fn, kind=kind, policy=policy,
                                              shared=shared, maxiter=args.maxiter, gtol=1e-5)
                        recs = []
                        for r in res['records']:
                            rr = {k: v for k, v in r.items() if k != 'C'}
                            recs.append(rr)
                        out.append(dict(law=law, index=idx, candidate=candidate,
                                        shared_exchange=shared, gap_policy=policy,
                                        records=recs,
                                        selected=res['selected']['start_name'] if res['selected'] else None))
                        sel = res['selected']
                        line = (f"{law:9s} {candidate:16s} sh={int(shared)} {policy:5s} m={idx:2d} "
                                f"starts={res['n_converged']}/{res['n_starts']} "
                                f"sel={'' if sel is None else sel['start_name']}"
                                + (f" Etot={sel['energy_total']:.6f} ginf={sel['gradient_inf']:.2e} "
                                   f"gap={sel['min_gap_raw']:.3f}" if sel is not None else ""))
                        print(line, flush=True); log.append(line)
    json.dump(out, open(args.json, 'w'), indent=1, default=float)
    open(args.log, 'w').write('\n'.join(log) + '\n')
    print('written', args.json, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=('laws', 'repair1', 'relax'), required=True)
    p.add_argument('--laws', default='L2b')
    p.add_argument('--candidates', default='flow_spin,flow_two_channel')
    p.add_argument('--policies', default='clip,shift')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--scale', type=float, default=1.0)
    p.add_argument('--nmodels', type=int, default=5)
    p.add_argument('--maxiter', type=int, default=60)
    p.add_argument('--json', default='stage2_results.json')
    p.add_argument('--log', default='stage2_results.log')
    a = p.parse_args()
    if a.mode == 'laws':
        run_laws(a)
    elif a.mode == 'repair1':
        run_repair1(a)
    else:
        run_relax(a)
