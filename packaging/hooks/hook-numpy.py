"""Collect the existing Conda NumPy from an isolated build venv.

PyInstaller's generic hook assumes conda-meta exists whenever NumPy's INSTALLER
is conda. This venv intentionally contains only reused distribution files. The
original OpenBLAS binary is supplied explicitly; PyInstaller follows its native
dependencies and rewrites their load paths. No installed metadata is changed.
"""
from pathlib import Path
import sys
from PyInstaller.utils.hooks import collect_dynamic_libs, get_installer

binaries = collect_dynamic_libs('numpy')
if get_installer('numpy') == 'conda':
    openblas = Path(sys.base_prefix) / 'lib/libopenblas.0.dylib'
    if not openblas.is_file():
        raise RuntimeError(f'Existing NumPy OpenBLAS library is missing: {openblas}')
    binaries.append((str(openblas), '.'))
hiddenimports = ['numpy._core._dtype_ctypes', 'numpy._core._multiarray_tests']
excludedimports = ['pytest', 'nose', 'numpy.distutils']
