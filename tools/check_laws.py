#!/usr/bin/env python3
"""Run the law tests and compare them with recorded values.

    python tools/check_laws.py                     compare with tests/laws_expected.json
    python tools/check_laws.py --write             write that file
    python tools/check_laws.py --final 1000        one final-test run, refused if done before

The exit status is 1 when a value moved, a model was skipped that was not
skipped before, or an energy is not finite. A law that misses its gate is a
result and not an error: the gates are reported and compared, so a changed
verdict fails.
"""
import argparse
import importlib.util
import json
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import provenance  # noqa: E402

EXPECTED = ROOT / 'tests' / 'laws_expected.json'
LEDGER = ROOT / 'work' / 'final-tests.json'
CHECKED = ('error_percent', 'bias_percent', 'worst_percent')
SCALE = 0.1


def load_harness():
    path = ROOT / 'program' / 'harness' / 'laws.py'
    spec = importlib.util.spec_from_file_location('golem_laws', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules['golem_laws'] = module
    spec.loader.exec_module(module)
    return module


def run(laws, candidate, seed, scale):
    """Results of every model law and of the dispersion law, by law name."""
    function = laws.CANDIDATES[candidate]
    out = {}
    for name in laws.LAWS:
        out[name] = laws.test_law(name, function, seed, scale)
    out['L6-dispersion'] = laws.test_dispersion(function, seed, scale)
    for row in out.values():
        row['pass'] = bool(row['error_percent'] <= row['gate_percent'])
    return out


def differences(result, expected, tolerance):
    """Human-readable differences; an empty list means agreement."""
    out = []
    for law, row in result.items():
        old = expected.get(law)
        if old is None:
            out.append(f'{law}: no recorded value')
            continue
        for key in CHECKED:
            if not math.isfinite(row[key]):
                out.append(f'{law}: {key} is {row[key]}')
            elif abs(row[key] - old[key]) > tolerance:
                out.append(f'{law}: {key} {row[key]:.6f}, recorded {old[key]:.6f}')
        for key in ('models', 'skipped', 'pass'):
            if row.get(key) != old.get(key):
                out.append(f'{law}: {key} {row.get(key)}, recorded {old.get(key)}')
    out += [f'{law}: not run' for law in expected if law not in result]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--candidate', default='flow_spin')
    parser.add_argument('--tolerance', type=float, default=1e-5, help='percentage points')
    parser.add_argument('--write', action='store_true')
    parser.add_argument('--final', type=int, metavar='SEED')
    args = parser.parse_args()
    laws = load_harness()

    if args.final is not None:
        if args.final < 1000:
            raise SystemExit('final tests use a seed of 1000 or more')
        state = provenance.repository_state(__file__)
        if state['modified']:
            raise SystemExit('final test refused: uncommitted changes in '
                             + ', '.join(state['modified']))
        ledger = json.loads(LEDGER.read_text()) if LEDGER.exists() else []
        if any(x['seed'] == args.final and x['candidate'] == args.candidate for x in ledger):
            raise SystemExit(f'final test refused: seed {args.final} was used for '
                             f'{args.candidate}')
        ledger.append(dict(seed=args.final, candidate=args.candidate, status='started',
                           provenance=provenance.record(__file__)))
        # Written before the run, so that a stopped run still uses up the seed.
        LEDGER.write_text(json.dumps(ledger, indent=1) + '\n')
        ledger[-1].update(status='finished', results=run(laws, args.candidate, args.final, 1.0))
        LEDGER.write_text(json.dumps(ledger, indent=1) + '\n')
        print(f'recorded in {LEDGER}')
        return 0

    result = run(laws, args.candidate, 1, SCALE)
    for law, row in result.items():
        print(f"{law:14s}{row['models']:4d}{row['error_percent']:10.3f}"
              f"{row['gate_percent']:8.1f}  {'pass' if row['pass'] else 'FAIL'}")
    if args.write:
        keep = CHECKED + ('models', 'skipped', 'pass')
        EXPECTED.write_text(json.dumps(
            dict(candidate=args.candidate, seed=1, scale=SCALE,
                 laws={k: {x: v.get(x) for x in keep} for k, v in result.items()}),
            indent=1) + '\n')
        print(f'written {EXPECTED}')
        return 0
    recorded = json.loads(EXPECTED.read_text())
    if recorded['candidate'] != args.candidate:
        raise SystemExit(f"recorded values are for {recorded['candidate']}")
    moved = differences(result, recorded['laws'], args.tolerance)
    print('\n'.join(moved) if moved else 'agrees with the recorded values')
    return 1 if moved else 0


if __name__ == '__main__':
    raise SystemExit(main())
