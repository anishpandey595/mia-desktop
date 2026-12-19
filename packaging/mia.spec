# -*- mode: python ; coding: utf-8 -*-
"""Lightweight PyInstaller spec for Mia Desktop (.exe).

Run `python scripts/build_release.py --prepare-only` first to populate `build/assets_opt/yuki/`.
"""

from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

SPEC_DIR = Path(SPECPATH).resolve()
REPO_ROOT = SPEC_DIR.parent
SRC_DIR = REPO_ROOT / "src"
OPT_ASSETS = REPO_ROOT / "build" / "assets_opt" / "yuki"

EXCLUDES = [
    # Heavy unused Qt6 modules
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.Qt3DInput",
    "PySide6.Qt3DLogic",
    "PySide6.Qt3DExtras",
    "PySide6.Qt3DAnimation",
    "PySide6.QtQuick",
    "PySide6.QtQuickWidgets",
    "PySide6.QtQml",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtDesigner",
    "PySide6.QtHelp",
    "PySide6.QtSql",
    # Unused heavy Python / test libs
    "cv2",
    "live2d",
    "OpenGL",
    "pyautogui",
    "tkinter",
    "pytest",
    "unittest",
]

DATAS = [
    (str(SRC_DIR / "jimmy_desktop" / "voice" / "wake_yuki.ps1"), "jimmy_desktop/voice"),
    (str(SRC_DIR / "jimmy_desktop" / "voice" / "wake_phrases.json"), "jimmy_desktop/voice"),
    (str(SRC_DIR / "jimmy_desktop" / "vision" / "uia_worker.ps1"), "jimmy_desktop/vision"),
]
if OPT_ASSETS.is_dir():
    DATAS.append((str(OPT_ASSETS), "assets/yuki"))

BINARIES = []
for _pkg in ("qfluentwidgets",):
    try:
        DATAS += collect_data_files(_pkg)
    except Exception:
        pass
for _pkg in ("sounddevice", "aec_audio_processing", "pyaudiowpatch", "sherpa_onnx"):
    try:
        BINARIES += collect_dynamic_libs(_pkg)
    except Exception:
        pass

a = Analysis(
    [str(SRC_DIR / "jimmy_desktop" / "main.py")],
    pathex=[str(SRC_DIR)],
    binaries=BINARIES,
    datas=DATAS,
    hiddenimports=[
        "win32crypt",
        "win32api",
        "win32con",
        "win32gui",
        "aiohttp",
        "mss",
        "PIL.Image",
        "sounddevice",
        "aec_audio_processing",
        "pyaudiowpatch",
        "sherpa_onnx",
        "jimmy_desktop.voice.webrtc_aec",
        "jimmy_desktop.voice.media_audio_guard",
        "jimmy_desktop.voice.neural_wake",
        "jimmy_desktop.voice.gemini_live",
        "jimmy_desktop.brain.memory_triage",
        "jimmy_desktop.system.reminders",
        "jimmy_desktop.vision.task_files",
        "jimmy_desktop.vision.browser_tabs",
        "jimmy_desktop.ui.vision_overlay",
        "jimmy_desktop.ui.floating_bar",
        "jimmy_desktop.system.workflows",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=EXCLUDES,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="MiaDesktop",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    name="MiaDesktop",
)
