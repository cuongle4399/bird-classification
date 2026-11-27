# -*- mode: python ; coding: utf-8 -*-
import os
import sys
from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, copy_metadata, collect_submodules

block_cipher = None

project_dir = Path(os.path.abspath('.')).resolve()

datas = [
    (str(project_dir / 'config'), 'config'),
    (str(project_dir / 'outputs'), 'outputs'),
    (str(project_dir / 'data' / 'samples'), 'data/samples'),
    (str(project_dir / 'web' / 'sample_images'), 'web/sample_images'),
]

# Thu thập dữ liệu và metadata của gradio và gradio_client
import gradio
datas += [(str(Path(gradio.__file__).parent), 'gradio')]
datas += collect_data_files('gradio')
datas += collect_data_files('gradio_client')
datas += collect_data_files('safehttpx')
datas += collect_data_files('groovy')
datas += copy_metadata('gradio')
datas += copy_metadata('gradio_client')
datas += copy_metadata('torch')
datas += copy_metadata('torchvision')
datas += copy_metadata('tqdm')
datas += copy_metadata('requests')
datas += copy_metadata('filelock')
datas += copy_metadata('packaging')
datas += copy_metadata('numpy')
datas += copy_metadata('pandas')
datas += copy_metadata('Pillow')
datas += copy_metadata('PyYAML')

hiddenimports = [
    'uvicorn',
    'uvicorn.logging',
    'uvicorn.loops',
    'uvicorn.loops.auto',
    'uvicorn.protocols',
    'uvicorn.protocols.http',
    'uvicorn.protocols.http.auto',
    'uvicorn.protocols.websockets',
    'uvicorn.protocols.websockets.auto',
    'uvicorn.lifespan',
    'uvicorn.lifespan.on',
    'fastapi',
    'starlette',
    'starlette.routing',
    'starlette.middleware',
    'starlette.middleware.cors',
    'starlette.staticfiles',
    'websockets',
    'multipart',
    'python_multipart',
    'torch',
    'torchvision',
    'torchvision.transforms',
    'torchvision.transforms.functional',
    'PIL',
    'PIL.Image',
    'yaml',
    'pandas',
    'numpy',
    'matplotlib',
    'scipy',
    'sklearn',
    'unittest',
    'bird_cnn',
    'bird_cnn.config',
    'bird_cnn.models',
    'bird_cnn.models.baseline_cnn',
    'bird_cnn.models.deeper_cnn',
    'bird_cnn.predictor',
    'web',
    'web.app',
    'web.model_loader',
    'web.predictor',
]
hiddenimports += collect_submodules('uvicorn')
hiddenimports += collect_submodules('fastapi')
hiddenimports += collect_submodules('starlette')
hiddenimports += collect_submodules('gradio')

a = Analysis(
    ['launch_exe.py'],
    pathex=[str(project_dir), str(project_dir / 'src')],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['tkinter', 'tensorflow', 'tensorboard'],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='App_Phan_Loai_Chim',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='App_Phan_Loai_Chim',
)
