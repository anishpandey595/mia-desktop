"""Windows 10 telemetry: idle timer, PID-cached process lookup, shell-aware fullscreen, & event-driven pycaw mute."""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import sys
from dataclasses import dataclass
from typing import Callable

import psutil

from jimmy_desktop.config import DEFAULT_BUSY_PROCESSES

SHELL_WINDOW_CLASSES = frozenset({"Progman", "WorkerW", "Shell_TrayWnd", "NotifyIconOverflowWindow"})
_PID_NAME_CACHE: dict[int, str] = {}


class _LASTINPUTINFO(ctypes.Structure):
    _fields_ = [("cbSize", ctypes.wintypes.UINT), ("dwTime", ctypes.wintypes.DWORD)]


QUNS_NOT_PRESENT = 1
QUNS_BUSY = 2
QUNS_RUNNING_D3D_FULL_SCREEN = 3
QUNS_PRESENTATION_MODE = 4
QUNS_ACCEPTS_NOTIFICATIONS = 5
QUNS_QUIET_TIME = 6
QUNS_APP = 7

_WIN32_SIGS_CONFIGURED = False


def _configure_win32_signatures() -> None:
    """Ensure 64-bit-safe argtypes/restype on all Win32 ctypes calls used by telemetry."""
    global _WIN32_SIGS_CONFIGURED
    if _WIN32_SIGS_CONFIGURED or sys.platform != "win32":
        return
    try:
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        shell32 = ctypes.windll.shell32

        user32.GetLastInputInfo.argtypes = [ctypes.POINTER(_LASTINPUTINFO)]
        user32.GetLastInputInfo.restype = ctypes.wintypes.BOOL
        kernel32.GetTickCount.argtypes = []
        kernel32.GetTickCount.restype = ctypes.wintypes.DWORD
        user32.GetDpiForWindow.argtypes = [ctypes.wintypes.HWND]
        user32.GetDpiForWindow.restype = ctypes.wintypes.UINT
        user32.GetDpiForSystem.argtypes = []
        user32.GetDpiForSystem.restype = ctypes.wintypes.UINT
        user32.GetSystemMetrics.argtypes = [ctypes.c_int]
        user32.GetSystemMetrics.restype = ctypes.c_int
        shell32.SHQueryUserNotificationState.argtypes = [ctypes.POINTER(ctypes.c_int)]
        shell32.SHQueryUserNotificationState.restype = ctypes.c_long
    except Exception:
        pass
    _WIN32_SIGS_CONFIGURED = True


@dataclass(frozen=True)
class DesktopTelemetry:
    idle_seconds: float
    foreground_hwnd: int
    foreground_title: str
    foreground_process: str
    foreground_rect: tuple[int, int, int, int]
    dpi_scale: float
    is_fullscreen: bool
    busy_dev_active: bool
    busy_process_name: str
    system_muted: bool
    ram_used_pct: float
    cpu_pct: float
    user_notification_state: int = QUNS_ACCEPTS_NOTIFICATIONS


def get_win32_idle_seconds() -> float:
    """Return seconds since last keyboard/mouse input via Win32 GetLastInputInfo."""
    if sys.platform != "win32":
        return 0.0
    _configure_win32_signatures()
    lii = _LASTINPUTINFO()
    lii.cbSize = ctypes.sizeof(_LASTINPUTINFO)
    if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(lii)):
        return 0.0
    tick_ms = ctypes.windll.kernel32.GetTickCount()
    elapsed_ms = (tick_ms - lii.dwTime) & 0xFFFFFFFF
    return max(0.0, elapsed_ms / 1000.0)


def get_user_notification_state() -> int:
    """Return Windows QUERY_USER_NOTIFICATION_STATE (5 = QUNS_ACCEPTS_NOTIFICATIONS)."""
    if sys.platform != "win32":
        return QUNS_ACCEPTS_NOTIFICATIONS
    _configure_win32_signatures()
    try:
        state = ctypes.c_int(QUNS_ACCEPTS_NOTIFICATIONS)
        hr = ctypes.windll.shell32.SHQueryUserNotificationState(ctypes.byref(state))
        if int(hr) == 0:
            return int(state.value)
    except Exception:
        pass
    return QUNS_ACCEPTS_NOTIFICATIONS


def is_notification_suppressed_state(quns: int) -> bool:
    """Return True when fullscreen/D3D/presentation/quiet-hours/locked suppresses proactive chatter."""
    return int(quns) in (
        QUNS_NOT_PRESENT,
        QUNS_BUSY,
        QUNS_RUNNING_D3D_FULL_SCREEN,
        QUNS_PRESENTATION_MODE,
        QUNS_QUIET_TIME,
    )


def get_dpi_scale(hwnd: int = 0) -> float:
    if sys.platform != "win32":
        return 1.0
    _configure_win32_signatures()
    try:
        if hwnd:
            dpi = ctypes.windll.user32.GetDpiForWindow(hwnd)
            if dpi > 0:
                return round(dpi / 96.0, 2)
        dpi = ctypes.windll.user32.GetDpiForSystem()
        return round(dpi / 96.0, 2) if dpi > 0 else 1.0
    except Exception:
        return 1.0


def _proc_name_for_pid(pid: int) -> str:
    if pid <= 0:
        return ""
    if pid in _PID_NAME_CACHE:
        return _PID_NAME_CACHE[pid]
    try:
        name = psutil.Process(pid).name().lower()
        if len(_PID_NAME_CACHE) > 512:
            _PID_NAME_CACHE.clear()
        _PID_NAME_CACHE[pid] = name
        return name
    except Exception:
        return ""


def get_foreground_window_info() -> tuple[int, str, str, tuple[int, int, int, int], str]:
    """Return (hwnd, title, process_name, (left, top, right, bottom), class_name)."""
    if sys.platform != "win32":
        return (0, "", "", (0, 0, 1366, 768), "")
    try:
        import win32gui
        import win32process

        hwnd = win32gui.GetForegroundWindow()
        if not hwnd:
            return (0, "", "", (0, 0, 0, 0), "")
        title = (win32gui.GetWindowText(hwnd) or "").strip()
        cls_name = (win32gui.GetClassName(hwnd) or "").strip()
        rect = win32gui.GetWindowRect(hwnd)
        _, pid = win32process.GetWindowThreadProcessId(hwnd)
        proc_name = _proc_name_for_pid(int(pid or 0))
        return (int(hwnd), title, proc_name, (int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3])), cls_name)
    except Exception:
        return (0, "", "", (0, 0, 0, 0), "")


def is_fullscreen_window(
    rect: tuple[int, int, int, int],
    class_name: str,
    title: str,
    monitor_rect: tuple[int, int, int, int],
) -> bool:
    if class_name in SHELL_WINDOW_CLASSES or not title:
        return False
    rl, rt, rr, rb = rect
    ml, mt, mr, mb = monitor_rect
    return rl <= ml and rt <= mt and rr >= mr and rb >= mb


def detect_busy_dev_process(
    busy_names: list[str] | tuple[str, ...] = DEFAULT_BUSY_PROCESSES,
    cpu_threshold: float = 1.5,
    fg_proc: str = "",
) -> tuple[bool, str]:
    """Check if Antigravity, agy, VS Code, PowerShell, Python, Node, FFmpeg, or Resolve is active."""
    targets = {n.strip().lower() for n in busy_names if n.strip()}
    if fg_proc and fg_proc.lower() in targets:
        return (True, fg_proc.lower())
    try:
        for proc in psutil.process_iter(["name", "cpu_percent"]):
            name = (proc.info.get("name") or "").lower()
            if name in targets:
                if any(k in name for k in ("antigravity", "agy", "ffmpeg", "resolve")):
                    return (True, name)
                cpu = float(proc.info.get("cpu_percent") or 0.0)
                if cpu >= cpu_threshold or name in targets:
                    return (True, name)
    except Exception:
        pass
    return (False, "")


class VolumeMuteMonitor:
    """Event-driven pycaw IAudioEndpointVolumeCallback listener (no polling) with sync fallback."""

    def __init__(self, on_mute_changed: Callable[[bool], None] | None = None) -> None:
        self.on_mute_changed = on_mute_changed
        self._volume = None
        self._callback = None
        self.muted: bool = False

    def start(self) -> bool:
        if sys.platform != "win32":
            return False
        try:
            from ctypes import POINTER, cast
            from comtypes import CLSCTX_ALL, COMObject
            from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume, IAudioEndpointVolumeCallback

            parent = self

            class _VolCB(COMObject):
                _com_interfaces_ = [IAudioEndpointVolumeCallback]

                def OnNotify(self, pNotify):
                    try:
                        muted = bool(pNotify.contents.bMuted)
                        parent.muted = muted
                        if parent.on_mute_changed:
                            parent.on_mute_changed(muted)
                    except Exception:
                        pass
                    return 0

            devices = AudioUtilities.GetSpeakers()
            interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
            self._volume = cast(interface, POINTER(IAudioEndpointVolume))
            self.muted = bool(self._volume.GetMute())
            self._callback = _VolCB()
            self._volume.RegisterControlChangeNotify(self._callback)
            return True
        except Exception:
            return False

    def stop(self) -> None:
        if self._volume is not None and self._callback is not None:
            try:
                self._volume.UnregisterControlChangeNotify(self._callback)
            except Exception:
                pass
        self._callback = None
        self._volume = None


def get_system_mute_state() -> bool:
    if sys.platform != "win32":
        return False
    try:
        from ctypes import POINTER, cast
        from comtypes import CLSCTX_ALL
        from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

        devices = AudioUtilities.GetSpeakers()
        interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
        volume = cast(interface, POINTER(IAudioEndpointVolume))
        return bool(volume.GetMute())
    except Exception:
        return False


def collect_telemetry(
    busy_processes: list[str] | None = None,
    *,
    muted_override: bool | None = None,
) -> DesktopTelemetry:
    """Collect a lightweight snapshot of Windows 10 desktop telemetry."""
    _configure_win32_signatures()
    hwnd, title, proc, rect, cls_name = get_foreground_window_info()
    dpi = get_dpi_scale(hwnd)
    sw = ctypes.windll.user32.GetSystemMetrics(0) if sys.platform == "win32" else 1366
    sh = ctypes.windll.user32.GetSystemMetrics(1) if sys.platform == "win32" else 768
    is_fs = is_fullscreen_window(rect, cls_name, title, (0, 0, sw, sh))
    quns = get_user_notification_state()

    busy, busy_name = detect_busy_dev_process(busy_processes or DEFAULT_BUSY_PROCESSES, fg_proc=proc)
    mem = psutil.virtual_memory()
    cpu = psutil.cpu_percent(interval=None)
    muted = muted_override if muted_override is not None else get_system_mute_state()

    return DesktopTelemetry(
        idle_seconds=get_win32_idle_seconds(),
        foreground_hwnd=hwnd,
        foreground_title=title,
        foreground_process=proc,
        foreground_rect=rect,
        dpi_scale=dpi,
        is_fullscreen=is_fs,
        busy_dev_active=busy,
        busy_process_name=busy_name,
        system_muted=muted,
        ram_used_pct=float(mem.percent),
        cpu_pct=float(cpu),
        user_notification_state=quns,
    )
