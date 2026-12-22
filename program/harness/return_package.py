#!/usr/bin/env python3
"""Collect what a checkpoint must send back:  return_package.py CHECKPOINT FILE [FILE ...]
Writes return-CHECKPOINT.zip with the files and a filled-in form REPORT.md (edit the lines marked TODO before sending)."""
import sys, zipfile, platform, subprocess, pathlib, datetime
if len(sys.argv) < 3: raise SystemExit(__doc__)
name, files = sys.argv[1], [pathlib.Path(f) for f in sys.argv[2:]]; missing = [str(f) for f in files if not f.is_file()]
if missing: raise SystemExit('not found: '+', '.join(missing))
git = lambda *a: subprocess.run(['git', *a], capture_output=True, text=True).stdout.strip() or 'not in a repository'
form = f"""# Checkpoint {name}

- Date: {datetime.date.today()}
- Machine: {platform.platform()}, Python {platform.python_version()}
- qcx commit: {git('rev-parse', 'HEAD')}; uncommitted files: {len([l for l in git('status', '--porcelain').splitlines() if l])}

## Result against each gate (number and pass or fail)
TODO

## What was changed compared with the program, and why
TODO (write "nothing" if nothing)

## Runs that failed or were left out
TODO (list every one, with the reason)

## What surprised you
TODO

## Files
"""+''.join(f'- {f.name}\n' for f in files)
with zipfile.ZipFile(f'return-{name}.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    z.writestr('REPORT.md', form); [z.write(f, f.name) for f in files]
print(f'return-{name}.zip written; edit REPORT.md inside it')
