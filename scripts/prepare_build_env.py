#!/usr/bin/env python3
"""Isolate the build venv while reusing a compatible, installed PyTorch.

Run with .build-venv/bin/python. This copies individual distribution-owned files,
not a complete site-packages tree or a virtual environment. The source interpreter
and native-library closure still require PyInstaller collection and final audit.
No package download, uninstall, or source-environment modification is performed.
"""
from __future__ import annotations

import argparse
from collections import deque
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import sys
import sysconfig

from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


ROOT = Path(__file__).resolve().parents[1]
# The sidecar explicitly uses asyncio + h11 and no websocket transport, so
# uvicorn's optional "standard" extras are not part of this runtime contract.
ROOT_REQUIREMENTS = [
    "torch>=2.2,<3", "numpy>=1.26,<3", "Pillow>=10,<13", "scikit-learn>=1.5,<2",
    "fastapi>=0.115,<1", "uvicorn>=0.30,<1", "python-multipart>=0.0.18,<1",
    "PyInstaller>=6.22,<7", "pytest>=8,<10", "httpx>=0.27,<1", "setuptools>=68",
]
DISALLOWED = {"pathlib", "typing", "enum34"}


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def distribution_index(paths: list[Path]):
    result = {}
    for path in paths:
        for dist in metadata.distributions(path=[str(path)]):
            name = dist.metadata.get("Name")
            if name:
                result.setdefault(canonicalize_name(name), dist)
    return result


def dependency_closure(index):
    selected, extras, checked = {}, {}, set()
    queue = deque(Requirement(text) for text in ROOT_REQUIREMENTS)
    environment = default_environment()
    while queue:
        requirement = queue.popleft()
        name = canonicalize_name(requirement.name)
        if name in DISALLOWED:
            raise RuntimeError(f"Unexpected obsolete stdlib backport in required closure: {name}")
        if name not in index:
            raise RuntimeError(f"Missing installed distribution: {requirement}")
        dist = index[name]
        if requirement.specifier and not requirement.specifier.contains(dist.version, prereleases=True):
            raise RuntimeError(f"Installed {name} {dist.version} does not satisfy {requirement}")
        selected[name] = dist
        requested = extras.setdefault(name, set())
        requested.update(requirement.extras)
        state = (name, tuple(sorted(requested)))
        if state in checked:
            continue
        checked.add(state)
        for text in dist.requires or []:
            dependency = Requirement(text)
            if dependency.marker is None or any(
                dependency.marker.evaluate({**environment, "extra": extra}) for extra in {"", *requested}
            ):
                queue.append(dependency)
    return selected, extras


def file_plan(selected, target: Path):
    copies, owners, report = {}, {}, []
    for name, dist in sorted(selected.items()):
        source_root = Path(dist.locate_file("")).resolve()
        local = source_root == target
        files = dist.files
        if files is None:
            raise RuntimeError(f"Distribution has no RECORD/file manifest: {name}")
        files = list(files)
        # Conda's legacy egg-info SOURCES manifest may omit egg-info itself.
        # Preserve only this distribution's metadata, including PKG-INFO and
        # requires.txt, so resolvers continue to see its installed version.
        metadata_path = Path(dist._path)
        if not metadata_path.resolve().is_relative_to(source_root):
            raise RuntimeError(f"Metadata escapes its site-packages root: {metadata_path}")
        metadata_files = metadata_path.rglob("*") if metadata_path.is_dir() else [metadata_path]
        files.extend(path.relative_to(source_root) for path in metadata_files if path.is_file())
        entry = {"name": name, "version": dist.version, "source_site_packages": str(source_root),
                 "action": "already_in_venv" if local else "copy_distribution_files", "copied_files": 0,
                 "outside_site_packages_skipped": []}
        for recorded in dict.fromkeys(files):
            relative = PurePosixPath(str(recorded))
            # Console entry-point scripts are outside site-packages and are not
            # needed: build/test commands use python -m. Never follow ../ into
            # an installed interpreter's bin, share, or stdlib directories.
            if relative.is_absolute() or ".." in relative.parts:
                entry["outside_site_packages_skipped"].append(str(relative))
                continue
            if relative.suffix in {".pyc", ".pyo"}:
                continue
            source = Path(dist.locate_file(recorded))
            destination = target.joinpath(*relative.parts)
            if not destination.resolve().is_relative_to(target):
                raise RuntimeError(f"Destination escapes build venv: {destination}")
            if not source.exists():
                raise RuntimeError(f"Installed distribution file is missing: {name}: {source}")
            if source.is_dir():
                continue
            if not local:
                # A copy dereferences a package-owned file symlink. Directory
                # boundaries remain per-file, so namespace packages can merge
                # without overwriting sibling distributions.
                if destination in copies and digest(source) != digest(copies[destination]):
                    raise RuntimeError(f"Conflicting files from {owners[destination]} and {name}: {relative}")
                if destination.exists() and digest(source) != digest(destination):
                    raise RuntimeError(f"Refusing to overwrite a different venv file: {relative}")
                copies[destination] = source
                owners[destination] = name
                entry["copied_files"] += 1
        report.append(entry)
    return copies, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="copy the verified dependency closure and disable system site-packages")
    args = parser.parse_args()
    venv = ROOT / ".build-venv"
    if Path(sys.prefix).resolve() != venv.resolve() or sys.prefix == sys.base_prefix:
        raise SystemExit("Use this project's .build-venv/bin/python to run this script.")
    target = Path(sysconfig.get_path("purelib")).resolve()
    if not target.is_relative_to(venv):
        raise SystemExit("The target site-packages directory is outside the build venv.")
    source_site = Path(sys.base_prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    if not source_site.is_dir():
        raise SystemExit(f"Missing matching-ABI source site-packages: {source_site}")
    selected, extras = dependency_closure(distribution_index([target, source_site]))
    copies, distributions = file_plan(selected, target)
    report = {
        "python": platform.python_version(), "architecture": platform.machine(), "source_prefix": sys.base_prefix,
        "target_venv": str(venv), "root_requirements": ROOT_REQUIREMENTS,
        "selected_extras": {name: sorted(values) for name, values in extras.items() if values},
        "distributions": distributions, "copied_file_count": len(copies),
        "copied_bytes": sum(source.stat().st_size for source in copies.values()),
        "excluded_unrelated_backports": sorted(DISALLOWED),
        "native_libraries": "External native library references are collected and audited by the subsequent PyInstaller build.",
    }
    if args.apply:
        for destination, source in copies.items():
            if destination.exists():
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(destination.name + ".nfs-copy")
            shutil.copy2(source, temporary, follow_symlinks=True)
            os.replace(temporary, destination)
        config = venv / "pyvenv.cfg"
        content = config.read_text()
        lines = ["include-system-site-packages = false" if line.startswith("include-system-site-packages") else line
                 for line in content.splitlines()]
        config.write_text("\n".join(lines) + "\n")
        report["system_site_packages"] = False
        manifest = venv / "reuse-manifest.json"
        # Keep source provenance for already-copied packages on repeat runs.
        if manifest.exists():
            previous = json.loads(manifest.read_text())
            previous_items = {item["name"]: item for item in previous["distributions"]}
            for index, item in enumerate(report["distributions"]):
                old = previous_items.get(item["name"])
                if item["action"] == "already_in_venv" and old and old["version"] == item["version"]:
                    report["distributions"][index] = old
        report["last_run_copied_file_count"] = len(copies)
        report["copied_file_count"] = sum(item["copied_files"] for item in report["distributions"])
        manifest.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(f"Isolated {venv}: {len(selected)} required distributions, {len(copies)} copied files.")
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
