#!/usr/bin/env python3
"""Check a macOS bundle for escaped symlinks and non-system absolute load paths."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess


def inspect_binary(path):
    # otool-classic treats a trailing '(GPU)' as archive member syntax.
    # LLVM reads Electron helper filenames literally.
    result = subprocess.run(['/usr/bin/xcrun', 'llvm-objdump', '--macho', '--dylibs-used', str(path)], capture_output=True, text=True, check=True)
    errors = []
    for line in result.stdout.splitlines()[1:]:
        if not line.startswith((' ', '\t')):
            continue
        dependency = line.strip().split(' (', 1)[0]
        if dependency.startswith('/') and not dependency.startswith(('/usr/lib/', '/System/Library/')):
            errors.append({'binary': str(path), 'external_dependency': dependency})
    headers = subprocess.run(['/usr/bin/xcrun', 'llvm-objdump', '--macho', '--private-headers', str(path)], capture_output=True, text=True, check=True)
    rpath_command = False
    for line in headers.stdout.splitlines():
        value = line.strip()
        if value.startswith('cmd '):
            rpath_command = value == 'cmd LC_RPATH'
        elif rpath_command and value.startswith('path '):
            rpath = value[5:].split(' (offset ', 1)[0]
            if rpath.startswith('/') and not rpath.startswith(('/usr/lib/', '/System/Library/')):
                errors.append({'binary': str(path), 'external_rpath': rpath})
            rpath_command = False
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.bundle.resolve()
    if not root.is_dir():
        raise SystemExit('Bundle directory does not exist')
    binaries, escaped = [], []
    magic = {b'\xcf\xfa\xed\xfe', b'\xfe\xed\xfa\xcf', b'\xce\xfa\xed\xfe',
             b'\xfe\xed\xfa\xce', b'\xca\xfe\xba\xbe', b'\xbe\xba\xfe\xca', b'\xca\xfe\xba\xbf'}
    for path in root.rglob('*'):
        if path.is_symlink():
            if not path.resolve().is_relative_to(root):
                escaped.append({'symlink': str(path), 'target': str(path.resolve())})
        elif path.is_file():
            with path.open('rb') as stream:
                if stream.read(4) in magic:
                    binaries.append(path)
    with ThreadPoolExecutor(max_workers=6) as pool:
        external = [issue for issues in pool.map(inspect_binary, binaries) for issue in issues]
    report = {'bundle': str(root), 'macho_files': len(binaries), 'escaped_symlinks': escaped,
              'absolute_non_system_load_paths': external, 'passed': not escaped and not external}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
