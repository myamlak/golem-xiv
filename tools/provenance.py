"""Provenance of a run: repository state, packages, inputs and command line."""
import hashlib
import importlib.metadata
import pathlib
import platform
import subprocess
import sys

PACKAGES = ('numpy', 'scipy', 'mpmath', 'pyscf', 'ase')


def sha256(path):
    """SHA-256 of a file."""
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _git(repository, *arguments):
    result = subprocess.run(['git', '-C', str(repository), *arguments],
                            capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f'git {" ".join(arguments)}: {result.stderr.strip()}')
    return result.stdout


def repository_state(path=__file__):
    """Name, commit and uncommitted files of the repository that holds ``path``.

    ``modified`` lists tracked files that differ from the commit, ``untracked``
    the others. ``diff_sha256`` identifies the uncommitted change.
    """
    folder = pathlib.Path(path).resolve()
    folder = folder if folder.is_dir() else folder.parent
    root = pathlib.Path(_git(folder, 'rev-parse', '--show-toplevel').strip())
    status = _git(root, 'status', '--porcelain').splitlines()
    diff = _git(root, 'diff', 'HEAD')
    return dict(repository=root.name,
                commit=_git(root, 'rev-parse', 'HEAD').strip(),
                modified=sorted(x[3:] for x in status if not x.startswith('??')),
                untracked=sorted(x[3:] for x in status if x.startswith('??')),
                diff_sha256=hashlib.sha256(diff.encode()).hexdigest() if diff else None)


def packages():
    """Installed versions of the packages the programme pins; None if absent."""
    out = {}
    for name in PACKAGES:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def record(path=__file__, inputs=()):
    """Everything needed to repeat a run, as one JSON-ready dictionary."""
    return dict(repository=repository_state(path), python=platform.python_version(),
                platform=platform.platform(), packages=packages(), command=list(sys.argv),
                inputs={str(p): sha256(p) for p in inputs})
