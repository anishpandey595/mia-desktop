"""Windows 10 Boot Auto-Start (HKCU Run) & Single-Instance Mutex."""

from __future__ import annotations

import ctypes
import os
import sys
import time
from pathlib import Path
from typing import Callable

RUN_KEY_PATH = r"Software\Microsoft\Windows\CurrentVersion\Run"
APP_VALUE_NAME = "JimmyDesktop"


class SingleInstanceGuard:
    """Win32 Named Mutex preventing duplicate Jimmy Desktop instances."""

    def __init__(self, mutex_name: str = "Local\\JimmyDesktopSingleInstanceMutex") -> None:
        self.mutex_name = mutex_name
        self._handle: int | None = None

    def acquire(self) -> bool:
        if sys.platform != "win32":
            return True
        handle = ctypes.windll.kernel32.CreateMutexW(None, False, self.mutex_name)
        if not handle:
            return False
        err = ctypes.windll.kernel32.GetLastError()
        # ERROR_ALREADY_EXISTS = 183
        if err == 183:
            ctypes.windll.kernel32.CloseHandle(handle)
            return False
        self._handle = int(handle)
        return True

    def release(self) -> None:
        if sys.platform == "win32" and self._handle:
            ctypes.windll.kernel32.CloseHandle(self._handle)
            self._handle = None

    def acquire_or_replace(
        self,
        appdata_root: Path,
        current_build_id: str,
        current_git_hash: str = "",
        *,
        quit_wait_sec: float = 2.5,
        signal_quit_fn: Callable[[int], bool] | None = None,
        signal_focus_fn: Callable[[], bool] | None = None,
    ) -> tuple[bool, str]:
        """Acquire single-instance mutex; if an older build holds it, ask it to quit and take over."""
        if self.acquire():
            return True, "acquired"

        from jimmy_desktop.platform.hotkeys import signal_existing_instance, signal_quit_existing_instance
        from jimmy_desktop.system.build_info import read_running_instance_meta

        quit_fn = signal_quit_fn or (lambda h: signal_quit_existing_instance(hwnd=h))
        focus_fn = signal_focus_fn or signal_existing_instance

        meta = read_running_instance_meta(appdata_root)
        old_build = str((meta or {}).get("build_id") or "")
        old_hash = str((meta or {}).get("git_hash") or "")
        old_pid = int((meta or {}).get("pid") or 0)
        old_hwnd = int((meta or {}).get("hwnd") or 0)

        # Same exact build already running -> focus it instead of replacing
        same_build = bool(old_build) and (old_build == current_build_id)
        same_git_running = bool(old_hash) and bool(current_git_hash) and (old_hash == current_git_hash) and (old_build == current_build_id)
        if same_build or same_git_running:
            focus_fn()
            return False, "focused_same_build"

        # Newer / different build (or legacy process without instance.json) -> ask old instance to quit
        quit_fn(old_hwnd)
        deadline = time.monotonic() + max(0.2, float(quit_wait_sec))
        while time.monotonic() < deadline:
            if self.acquire():
                return True, "replaced_stale"
            time.sleep(0.1)

        # Fallback: if the old Jimmy PID is still alive and didn't exit cleanly, terminate it safely
        if old_pid and old_pid != os.getpid():
            try:
                import psutil

                proc = psutil.Process(old_pid)
                cmdline = " ".join(proc.cmdline()).lower()
                if "run_mia" in cmdline or "jimmy" in cmdline or "run_jimmy" in cmdline:
                    proc.terminate()
                    proc.wait(timeout=1.5)
            except Exception:
                pass
            if self.acquire():
                return True, "replaced_stale"

        focus_fn()
        return False, "failed"


def build_startup_command(python_exe: Path | None = None, main_py: Path | None = None) -> str:
    py = python_exe or Path(sys.executable)
    if py.name.lower() == "python.exe":
        pw = py.with_name("pythonw.exe")
        if pw.exists():
            py = pw
    entry = main_py or (Path(__file__).resolve().parent.parent.parent / "main.py")
    return f'"{py}" "{entry}" --tray'


def is_autostart_enabled(value_name: str = APP_VALUE_NAME, reg_path: str = RUN_KEY_PATH) -> bool:
    if sys.platform != "win32":
        return False
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, reg_path, 0, winreg.KEY_READ) as key:
            val, _ = winreg.QueryValueEx(key, value_name)
            return bool(val)
    except OSError:
        return False


def enable_autostart(
    command: str | None = None,
    value_name: str = APP_VALUE_NAME,
    reg_path: str = RUN_KEY_PATH,
) -> str:
    if sys.platform != "win32":
        raise RuntimeError("Windows Registry auto-start requires Windows 10.")
    import winreg

    cmd = command or build_startup_command()
    with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, reg_path, 0, winreg.KEY_SET_VALUE) as key:
        winreg.SetValueEx(key, value_name, 0, winreg.REG_SZ, cmd)
    return cmd


def disable_autostart(value_name: str = APP_VALUE_NAME, reg_path: str = RUN_KEY_PATH) -> bool:
    if sys.platform != "win32":
        return False
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, reg_path, 0, winreg.KEY_SET_VALUE) as key:
            winreg.DeleteValue(key, value_name)
            return True
    except FileNotFoundError:
        return False
