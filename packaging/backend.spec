# Build with the selected native arm64 interpreter, never a copied virtualenv.
from pathlib import Path
from PyInstaller.utils.hooks import copy_metadata

root = Path(SPECPATH).parent
metadata = []
for distribution in ('torch', 'numpy', 'Pillow', 'scikit-learn', 'scipy', 'fastapi', 'uvicorn',
                     'python-multipart', 'pydantic', 'starlette', 'anyio', 'h11'):
    metadata += copy_metadata(distribution)

analysis = Analysis(
    [str(root / 'backend/neural_studio/desktop_entry.py')],
    pathex=[str(root / 'backend')],
    binaries=[], datas=metadata,
    hiddenimports=['uvicorn.logging', 'uvicorn.loops.asyncio', 'uvicorn.protocols.http.h11_impl',
                   'uvicorn.lifespan.on', 'python_multipart.multipart'],
    hookspath=[str(root / 'packaging/hooks')], hooksconfig={}, runtime_hooks=[],
    # Optional ecosystems present in Anaconda are not used by this application.
    excludes=['tensorflow', 'keras', 'jax', 'jaxlib', 'cupy', 'triton', 'matplotlib',
              'pandas', 'bokeh', 'IPython', 'notebook', 'jupyter', 'PyQt5', 'PyQt6',
              'PySide6', 'tkinter', 'pytest', 'numba', 'llvmlite', 'cv2', 'ultralytics',
              'torchvision', 'torchaudio', 'tensorboard', 'onnx', 'onnxruntime'],
    noarchive=False, optimize=1,
)
pyz = PYZ(analysis.pure)
exe = EXE(pyz, analysis.scripts, [], exclude_binaries=True, name='neural-studio-backend',
          debug=False, bootloader_ignore_signals=False, strip=False, upx=False,
          console=True, target_arch='arm64', codesign_identity=None, entitlements_file=None)
collect = COLLECT(exe, analysis.binaries, analysis.datas, strip=False, upx=False,
                  name='neural-studio-backend')
