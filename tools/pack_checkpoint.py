#!/usr/bin/env python3
"""Pack a checkpoint:  pack_checkpoint.py NAME REPORT.md FILE [FILE ...]

Writes return-NAME.zip with the report, the files under their paths in the
repository, and MANIFEST.json: the SHA-256 of every file, the commit of this
repository, the uncommitted changes and the package versions. The report must
be complete: a line with TODO is refused. ``--verify ZIP`` checks a package.
"""
import argparse
import hashlib
import json
import pathlib
import sys
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import provenance  # noqa: E402

FIXED_TIME = (1980, 1, 1, 0, 0, 0)


def _write(archive, name, data):
    info = zipfile.ZipInfo(name, FIXED_TIME)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o644 << 16
    archive.writestr(info, data)


def pack(name, report, files, folder='.', allow_dirty=False):
    """Create the package and return its path. Raises ValueError on a refusal."""
    text = pathlib.Path(report).read_text(encoding='utf-8')
    if 'TODO' in text:
        raise ValueError(f'{report} still has a TODO')
    entries = {}
    for item in map(pathlib.Path, files):
        if not item.is_file():
            raise ValueError(f'not found: {item}')
        path = item.resolve()
        key = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.name
        if key in entries or key in ('REPORT.md', 'MANIFEST.json'):
            raise ValueError(f'two files with the name {key}')
        entries[key] = path.read_bytes()
    record = provenance.record(ROOT)
    if record['repository']['modified'] and not allow_dirty:
        raise ValueError('uncommitted changes: ' + ', '.join(record['repository']['modified']))
    entries['REPORT.md'] = text.encode()
    manifest = dict(schema='golem-checkpoint/1', checkpoint=name, provenance=record,
                    files={k: hashlib.sha256(v).hexdigest() for k, v in sorted(entries.items())})
    target = pathlib.Path(folder) / f'return-{name}.zip'
    with zipfile.ZipFile(target, 'w') as archive:
        for key in sorted(entries):
            _write(archive, key, entries[key])
        _write(archive, 'MANIFEST.json', json.dumps(manifest, indent=1).encode())
    return target


def verify(path):
    """Problems of a package; an empty list means that it is intact."""
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist()) - {'MANIFEST.json'}
        files = json.loads(archive.read('MANIFEST.json'))['files']
        out = [f'not in the manifest: {n}' for n in sorted(names - set(files))]
        out += [f'missing: {n}' for n in sorted(set(files) - names)]
        out += [f'changed: {n}' for n in sorted(names & set(files))
                if hashlib.sha256(archive.read(n)).hexdigest() != files[n]]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--verify', metavar='ZIP')
    parser.add_argument('--allow-dirty', action='store_true')
    parser.add_argument('arguments', nargs='*')
    args = parser.parse_args()
    if args.verify:
        problems = verify(args.verify)
        print('\n'.join(problems) if problems else 'intact')
        return 1 if problems else 0
    if len(args.arguments) < 3:
        parser.error('NAME REPORT.md FILE [FILE ...]')
    name, report, *files = args.arguments
    try:
        print(pack(name, report, files, allow_dirty=args.allow_dirty))
    except ValueError as problem:
        raise SystemExit(f'refused: {problem}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
