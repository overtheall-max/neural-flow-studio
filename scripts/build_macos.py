#!/usr/bin/env python3
"""Rebuild the native arm64 desktop app from pinned local dependencies."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def run(args, cwd=ROOT):
    print('+', ' '.join(map(str, args)), flush=True)
    subprocess.run(list(map(str, args)), cwd=cwd, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['all', 'frontend', 'backend', 'app', 'dmg'], default='all')
    args = parser.parse_args()
    if platform.system() != 'Darwin' or platform.machine() != 'arm64':
        raise SystemExit('This build must run on native macOS arm64.')
    (ROOT / 'build').mkdir(exist_ok=True)
    os.environ.setdefault('PYINSTALLER_CONFIG_DIR', str(ROOT / 'build/pyinstaller-cache'))
    if args.stage in {'all', 'frontend'}:
        run(['npm', 'run', 'build'], ROOT / 'frontend')
    if args.stage in {'all', 'backend'}:
        packages = ('torch', 'numpy', 'Pillow', 'scikit-learn', 'scipy', 'fastapi', 'uvicorn',
                    'python-multipart', 'pyinstaller', 'pyinstaller-hooks-contrib')
        record = {'python': platform.python_version(), 'architecture': platform.machine(),
                  'packages': {p: importlib.metadata.version(p) for p in packages}}
        (ROOT / 'build/backend-versions.json').write_text(json.dumps(record, indent=2) + '\n')
        run([sys.executable, '-m', 'PyInstaller', '--noconfirm', '--distpath', ROOT / 'build/backend',
             '--workpath', ROOT / 'build/pyinstaller-work', ROOT / 'packaging/backend.spec'])
    if args.stage in {'all', 'app'}:
        executable = ROOT / 'build/backend/neural-studio-backend/neural-studio-backend'
        if not executable.is_file():
            raise SystemExit('Build and validate the backend first.')
        run(['npm', 'run', 'pack'], ROOT / 'desktop')
        run(['/usr/bin/codesign', '--verify', '--deep', '--strict', ROOT / 'release/mac-arm64/Neural Flow Studio.app'])
    if args.stage in {'all', 'dmg'}:
        app = ROOT / 'release/mac-arm64/Neural Flow Studio.app'
        if not app.is_dir():
            raise SystemExit('Build and validate the app first.')
        run(['/usr/bin/codesign', '--verify', '--deep', '--strict', app])
        # Archive the validated artifact without silently rebuilding it.
        run(['npm', 'exec', '--', 'electron-builder', '--mac', 'dmg', '--arm64',
             '--prepackaged', app, '--publish', 'never'], ROOT / 'desktop')


if __name__ == '__main__':
    main()
