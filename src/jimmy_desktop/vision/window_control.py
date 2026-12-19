"""Safe Win32 window control using pure Python ctypes (user32.dll) — no PyAutoGUI, no process killing."""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import logging
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable

from jimmy_desktop.voice.hinglish_guard import enforce_hinglish_only

log = logging.getLogger(__name__)

# Win32 constants
WM_SYSCOMMAND = 0x0112
WM_NCHITTEST = 0x0084
HTCAPTION = 2
SC_CLOSE = 0xF060
SNAP_FIT_TOLERANCE_PX = 20
DRAG_TO_EDGE_STEPS = 12

SW_MAXIMIZE = 3
SW_MINIMIZE = 6
SW_RESTORE = 9

SWP_NOZORDER = 0x0004
SWP_NOACTIVATE = 0x0010
SWP_SNAP_FLAGS = SWP_NOZORDER | SWP_NOACTIVATE  # 0x0014

MONITOR_DEFAULTTONEAREST = 2
GWL_EXSTYLE = -20
WS_EX_TOOLWINDOW = 0x00000080
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000

SNAP_DURATION_MS = 160.0
SNAP_FRAME_INTERVAL_SEC = 0.016

# Canonical app alias -> (exe_stems, title_substrings, display_label)
CANONICAL_APP_ALIASES: dict[str, tuple[tuple[str, ...], tuple[str, ...], str]] = {
    "chrome": (("chrome",), ("google chrome", "chrome"), "Chrome"),
    "google chrome": (("chrome",), ("google chrome", "chrome"), "Chrome"),
    "edge": (("msedge",), ("microsoft edge", "edge"), "Edge"),
    "notepad": (("notepad",), ("notepad",), "Notepad"),
    "vscode": (("code", "code - insiders"), ("visual studio code", "vs code"), "VS Code"),
    "code": (("code", "code - insiders"), ("visual studio code", "vs code"), "VS Code"),
    "vs code": (("code", "code - insiders"), ("visual studio code", "vs code"), "VS Code"),
    "paint": (("mspaint",), ("paint",), "Paint"),
    "calc": (("calculatorapp", "calc", "win32calc"), ("calculator",), "Calculator"),
    "calculator": (("calculatorapp", "calc", "win32calc"), ("calculator",), "Calculator"),
    "explorer": (("explorer",), ("file explorer", "explorer"), "Explorer"),
    "terminal": (("windowsterminal", "wt", "powershell", "pwsh"), ("windows terminal", "terminal", "powershell"), "Terminal"),
    "cmd": (("cmd",), ("command prompt", "cmd.exe"), "Command Prompt"),
    "spotify": (("spotify",), ("spotify",), "Spotify"),
    "discord": (("discord",), ("discord",), "Discord"),
    "whatsapp": (("whatsapp",), ("whatsapp",), "WhatsApp"),
}


class _RECT(ctypes.Structure):
    _fields_ = [
        ("left", ctypes.c_long),
        ("top", ctypes.c_long),
        ("right", ctypes.c_long),
        ("bottom", ctypes.c_long),
    ]


class _MONITORINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", wt.DWORD),
        ("rcMonitor", _RECT),
        ("rcWork", _RECT),
        ("dwFlags", wt.DWORD),
    ]


@dataclass(frozen=True)
class WindowInfo:
    hwnd: int
    title: str
    pid: int
    exe_name: str = ""


@dataclass(frozen=True)
class WindowActionResult:
    ok: bool
    message: str
    matched_title: str = ""


def smoothstep(t: float) -> float:
    """Cubic Hermite smoothstep easing: t*t*(3 - 2*t) clamped to [0, 1]."""
    x = max(0.0, min(1.0, float(t)))
    return x * x * (3.0 - 2.0 * x)


def compute_snap_rect(side: str, work_area: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """Compute target (x, y, width, height) for snapping to left or right half of monitor rcWork."""
    left, top, right, bottom = (int(v) for v in work_area)
    w = max(1, right - left)
    h = max(1, bottom - top)
    half = max(1, w // 2)
    norm_side = (side or "left").strip().lower()
    if norm_side == "right":
        return (left + half, top, max(1, w - half), h)
    return (left, top, half, h)


def interpolate_rect(
    start: tuple[int, int, int, int],
    target: tuple[int, int, int, int],
    t: float,
) -> tuple[int, int, int, int]:
    """Interpolate (x, y, width, height) from start to target using smoothstep easing."""
    v = smoothstep(t)
    return (
        int(round(start[0] + (target[0] - start[0]) * v)),
        int(round(start[1] + (target[1] - start[1]) * v)),
        max(1, int(round(start[2] + (target[2] - start[2]) * v))),
        max(1, int(round(start[3] + (target[3] - start[3]) * v))),
    )


def fittedPlacement(
    actual_rect: tuple[int, int, int, int] | None,
    target_rect: tuple[int, int, int, int],
    *,
    tolerance_px: int = SNAP_FIT_TOLERANCE_PX,
) -> bool:
    """Return True iff `actual_rect` landed within `tolerance_px` (default 20px) of `target_rect`."""
    if actual_rect is None:
        return False
    tol = max(0, int(tolerance_px))
    return all(abs(int(a) - int(b)) <= tol for a, b in zip(actual_rect, target_rect))


def _get_exe_stem_for_pid(pid: int) -> str:
    """Resolve process executable stem (lowercase, no .exe) via kernel32 QueryFullProcessImageNameW."""
    if sys.platform != "win32" or pid <= 0:
        return ""
    try:
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return ""
        try:
            buf_len = wt.DWORD(512)
            buf = ctypes.create_unicode_buffer(buf_len.value)
            if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(buf_len)):
                path = buf.value
                base = os.path.basename(path).lower()
                return base[:-4] if base.endswith(".exe") else base
        finally:
            kernel32.CloseHandle(handle)
    except Exception:
        pass
    return ""


class Win32WindowBackend:
    """Thin ctypes wrapper around user32.dll so production calls and unit-test mocks share one interface."""

    def __init__(
        self,
        user32: Any | None = None,
        *,
        own_pid: int | None = None,
        exe_resolver: Callable[[int], str] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        clock_fn: Callable[[], float] | None = None,
    ) -> None:
        self._user32 = user32 if user32 is not None else (ctypes.windll.user32 if sys.platform == "win32" else None)
        self.own_pid = int(os.getpid() if own_pid is None else own_pid)
        self._exe_resolver = exe_resolver or _get_exe_stem_for_pid
        self._sleep = sleep_fn or time.sleep
        self._clock = clock_fn or time.perf_counter

    @property
    def available(self) -> bool:
        return self._user32 is not None

    def enumerate_windows(self) -> list[WindowInfo]:
        """Enumerate visible top-level windows in Z-order, strictly excluding Yuki's own PID."""
        if self._user32 is None:
            return []

        results: list[WindowInfo] = []
        u32 = self._user32

        # Support direct mock backends providing list_windows()
        if hasattr(u32, "list_windows") and callable(u32.list_windows):
            for item in u32.list_windows():
                if item.pid != self.own_pid and item.title:
                    results.append(item)
            return results

        enum_proc_type = ctypes.WINFUNCTYPE(ctypes.c_bool, wt.HWND, wt.LPARAM)

        def _cb(hwnd: int, _lparam: int) -> bool:
            try:
                if not u32.IsWindowVisible(hwnd):
                    return True
                length = int(u32.GetWindowTextLengthW(hwnd))
                if length <= 0:
                    return True
                ex_style = int(u32.GetWindowLongW(hwnd, GWL_EXSTYLE))
                if ex_style & WS_EX_TOOLWINDOW:
                    return True
                pid_val = wt.DWORD(0)
                u32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid_val))
                pid = int(pid_val.value)
                if pid <= 0 or pid == self.own_pid:
                    return True
                buf = ctypes.create_unicode_buffer(length + 1)
                u32.GetWindowTextW(hwnd, buf, length + 1)
                title = (buf.value or "").strip()
                if not title or title == "Program Manager":
                    return True
                exe_name = self._exe_resolver(pid)
                results.append(WindowInfo(hwnd=int(hwnd), title=title, pid=pid, exe_name=exe_name))
            except Exception:
                pass
            return True

        try:
            u32.EnumWindows(enum_proc_type(_cb), 0)
        except Exception as exc:
            log.debug("EnumWindows failed: %s", exc)
        return results

    def get_foreground_window(self) -> WindowInfo | None:
        if self._user32 is None:
            return None
        u32 = self._user32
        try:
            hwnd = int(u32.GetForegroundWindow() or 0)
            if hwnd:
                pid_val = wt.DWORD(0)
                u32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid_val))
                pid = int(pid_val.value)
                if pid > 0 and pid != self.own_pid and u32.IsWindowVisible(hwnd):
                    length = int(u32.GetWindowTextLengthW(hwnd))
                    if length > 0:
                        buf = ctypes.create_unicode_buffer(length + 1)
                        u32.GetWindowTextW(hwnd, buf, length + 1)
                        title = (buf.value or "").strip()
                        if title and title != "Program Manager":
                            return WindowInfo(hwnd=hwnd, title=title, pid=pid, exe_name=self._exe_resolver(pid))
        except Exception:
            pass
        # Fallback: topmost visible non-Yuki window in Z-order (handles clicks from Yuki's own dock/bubble)
        windows = self.enumerate_windows()
        return windows[0] if windows else None

    def post_close(self, hwnd: int) -> bool:
        if self._user32 is None:
            return False
        return bool(self._user32.PostMessageW(int(hwnd), WM_SYSCOMMAND, SC_CLOSE, 0))

    def show_window(self, hwnd: int, cmd: int) -> bool:
        if self._user32 is None:
            return False
        return bool(self._user32.ShowWindow(int(hwnd), int(cmd)) or True)

    def is_iconic(self, hwnd: int) -> bool:
        if self._user32 is None:
            return False
        return bool(self._user32.IsIconic(int(hwnd)))

    def is_zoomed(self, hwnd: int) -> bool:
        if self._user32 is None:
            return False
        return bool(self._user32.IsZoomed(int(hwnd)))

    def set_foreground(self, hwnd: int) -> bool:
        if self._user32 is None:
            return False
        return bool(self._user32.SetForegroundWindow(int(hwnd)))

    def get_window_rect(self, hwnd: int) -> tuple[int, int, int, int] | None:
        """Return (x, y, width, height) for hwnd."""
        if self._user32 is None:
            return None
        rect = _RECT()
        if not self._user32.GetWindowRect(int(hwnd), ctypes.byref(rect)):
            return None
        return (
            int(rect.left),
            int(rect.top),
            max(1, int(rect.right - rect.left)),
            max(1, int(rect.bottom - rect.top)),
        )

    def get_monitor_work_area(self, hwnd: int) -> tuple[int, int, int, int] | None:
        """Return monitor rcWork (left, top, right, bottom) respecting the Windows taskbar."""
        if self._user32 is None:
            return None
        hmon = self._user32.MonitorFromWindow(int(hwnd), MONITOR_DEFAULTTONEAREST)
        if not hmon:
            return None
        mi = _MONITORINFO()
        mi.cbSize = ctypes.sizeof(_MONITORINFO)
        if not self._user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
            return None
        w = mi.rcWork
        return (int(w.left), int(w.top), int(w.right), int(w.bottom))

    def set_window_pos(self, hwnd: int, x: int, y: int, width: int, height: int) -> bool:
        if self._user32 is None:
            return False
        return bool(
            self._user32.SetWindowPos(
                int(hwnd),
                0,
                int(x),
                int(y),
                max(1, int(width)),
                max(1, int(height)),
                SWP_SNAP_FLAGS,
            )
        )

    def nchittest(self, hwnd: int, x: int, y: int) -> int:
        """Send WM_NCHITTEST at screen (x, y) to verify draggable HTCAPTION (2) title bar."""
        if self._user32 is None:
            return 0
        if hasattr(self._user32, "nchittest") and callable(self._user32.nchittest):
            return int(self._user32.nchittest(int(hwnd), int(x), int(y)))
        lparam = ((int(y) & 0xFFFF) << 16) | (int(x) & 0xFFFF)
        return int(self._user32.SendMessageW(int(hwnd), WM_NCHITTEST, 0, lparam) or 0)


def find_caption_point(
    hwnd: int,
    rect: tuple[int, int, int, int],
    backend: Win32WindowBackend,
) -> tuple[int, int] | None:
    """Probe across the window's top bar for a point where WM_NCHITTEST == HTCAPTION."""
    rx, ry, rw, rh = rect
    if rw < 40 or rh < 40:
        return None
    py = ry + min(18, max(8, rh // 12))
    for frac in (0.5, 0.35, 0.65, 0.25, 0.75):
        px = rx + int(round(rw * frac))
        if backend.nchittest(hwnd, px, py) == HTCAPTION:
            return (px, py)
    return None


def drag_to_edge(
    hwnd: int,
    side: str,
    work_area: tuple[int, int, int, int],
    *,
    backend: Win32WindowBackend,
    driver: Any = None,
    input_guard: Any = None,
    steps: int = DRAG_TO_EDGE_STEPS,
) -> bool:
    """Fallback Aero-snap via 12-step HTCAPTION title-bar drag to screen edge with InputGuard check."""
    from jimmy_desktop.vision.win_input import (
        MOUSEEVENTF_LEFTDOWN,
        MOUSEEVENTF_LEFTUP,
        Win32InputDriver,
    )

    rect = backend.get_window_rect(hwnd)
    if rect is None:
        return False
    cap = find_caption_point(hwnd, rect, backend)
    if cap is None:
        return False

    drv = driver or Win32InputDriver(sleep_fn=backend._sleep)
    w_left, w_top, w_right, w_bottom = work_area
    norm_side = (side or "left").strip().lower()
    end_x = (w_right - 2) if norm_side == "right" else (w_left + 2)
    end_y = w_top + max(40, (w_bottom - w_top) // 2)

    n_steps = max(2, int(steps))
    sx, sy = cap
    drv.move(sx, sy)
    if input_guard is not None:
        input_guard.set_expected_cursor((sx, sy))
        input_guard.check((sx, sy))

    drv._mouse_event(MOUSEEVENTF_LEFTDOWN, 0)
    try:
        last = (sx, sy)
        for i in range(1, n_steps + 1):
            frac = smoothstep(float(i) / float(n_steps))
            nx = int(round(sx + (end_x - sx) * frac))
            ny = int(round(sy + (end_y - sy) * frac))
            if input_guard is not None:
                input_guard.check(last)
            drv.move(nx, ny)
            last = (nx, ny)
            if input_guard is not None:
                input_guard.set_expected_cursor(last)
            backend._sleep(0.012)
    finally:
        drv._mouse_event(MOUSEEVENTF_LEFTUP, 0)
    return True


def _match_window_in_list(target: str, windows: list[WindowInfo]) -> WindowInfo | None:
    norm = (target or "").strip().lower()
    if not norm:
        return None
    spec = CANONICAL_APP_ALIASES.get(norm)
    if spec is not None:
        exe_stems, title_hints, _label = spec
        # Pass 1: exact process executable match
        for win in windows:
            if win.exe_name and win.exe_name.lower() in exe_stems:
                # Special case for UWP Calculator hosted under ApplicationFrameHost
                if win.exe_name.lower() == "applicationframehost":
                    if any(h in win.title.lower() for h in title_hints):
                        return win
                else:
                    return win
        # Pass 2: title match (covers UWP apps like Calculator / WhatsApp hosted in ApplicationFrameHost)
        for win in windows:
            t_low = win.title.lower()
            if any(h in t_low for h in title_hints):
                return win
        return None

    # Generic fallback substring match on exe_name or window title
    for win in windows:
        if norm == win.exe_name.lower() or norm in win.title.lower():
            return win
    return None


def find_target_window(target: str = "active", *, backend: Win32WindowBackend | None = None) -> WindowInfo | None:
    """Resolve 'active' or a canonical app alias to a visible non-Yuki WindowInfo."""
    be = backend or Win32WindowBackend()
    if not be.available:
        return None
    norm = (target or "active").strip().lower()
    if norm in ("", "active", "current", "window", "this", "isko", "is window"):
        return be.get_foreground_window()
    windows = be.enumerate_windows()
    return _match_window_in_list(norm, windows)


def _friendly_label(target: str, win: WindowInfo | None) -> str:
    norm = (target or "").strip().lower()
    if norm in CANONICAL_APP_ALIASES:
        return CANONICAL_APP_ALIASES[norm][2]
    if win is not None and win.title:
        short = win.title.split(" - ")[-1].strip() or win.title
        return enforce_hinglish_only(short[:32], fallback="Window")
    return enforce_hinglish_only(target or "Window", fallback="Window")


def _ok_result(msg: str, win: WindowInfo) -> WindowActionResult:
    return WindowActionResult(True, enforce_hinglish_only(msg, fallback="Ho gaya!"), matched_title=win.title)


def _fail_result(msg: str, title: str = "") -> WindowActionResult:
    return WindowActionResult(False, enforce_hinglish_only(msg, fallback="Window nahi mili!"), matched_title=title)


def close_window(target: str = "active", *, backend: Win32WindowBackend | None = None) -> WindowActionResult:
    """Request graceful window close via WM_SYSCOMMAND/SC_CLOSE (preserves unsaved-work prompts)."""
    be = backend or Win32WindowBackend()
    if not be.available:
        return _fail_result("Window control sirf Windows par chalta hai.")
    win = find_target_window(target, backend=be)
    if win is None:
        return _fail_result(f"{_friendly_label(target, None)} khula nahi mila.")
    if not be.post_close(win.hwnd):
        return _fail_result(f"{_friendly_label(target, win)} ko close request nahi bhej paayi.", win.title)
    label = _friendly_label(target, win)
    return _ok_result(f"{label} band karne ki request bhej di!", win)


def minimize_window(target: str = "active", *, backend: Win32WindowBackend | None = None) -> WindowActionResult:
    """Minimize the target window (SW_MINIMIZE = 6)."""
    be = backend or Win32WindowBackend()
    if not be.available:
        return _fail_result("Window control sirf Windows par chalta hai.")
    win = find_target_window(target, backend=be)
    if win is None:
        return _fail_result(f"{_friendly_label(target, None)} khula nahi mila.")
    be.show_window(win.hwnd, SW_MINIMIZE)
    return _ok_result(f"{_friendly_label(target, win)} minimize kar diya!", win)


def maximize_window(target: str = "active", *, backend: Win32WindowBackend | None = None) -> WindowActionResult:
    """Maximize the target window (SW_MAXIMIZE = 3)."""
    be = backend or Win32WindowBackend()
    if not be.available:
        return _fail_result("Window control sirf Windows par chalta hai.")
    win = find_target_window(target, backend=be)
    if win is None:
        return _fail_result(f"{_friendly_label(target, None)} khula nahi mila.")
    be.show_window(win.hwnd, SW_MAXIMIZE)
    return _ok_result(f"{_friendly_label(target, win)} maximize kar diya!", win)


def restore_window(target: str = "active", *, backend: Win32WindowBackend | None = None) -> WindowActionResult:
    """Restore the target window (SW_RESTORE = 9)."""
    be = backend or Win32WindowBackend()
    if not be.available:
        return _fail_result("Window control sirf Windows par chalta hai.")
    win = find_target_window(target, backend=be)
    if win is None:
        return _fail_result(f"{_friendly_label(target, None)} khula nahi mila.")
    be.show_window(win.hwnd, SW_RESTORE)
    return _ok_result(f"{_friendly_label(target, win)} restore kar diya!", win)


def focus_window(target: str, *, backend: Win32WindowBackend | None = None) -> WindowActionResult:
    """Restore if minimized and bring target window cleanly to foreground."""
    be = backend or Win32WindowBackend()
    if not be.available:
        return _fail_result("Window control sirf Windows par chalta hai.")
    win = find_target_window(target, backend=be)
    if win is None:
        return _fail_result(f"{_friendly_label(target, None)} abhi khula nahi hai.")
    if be.is_iconic(win.hwnd):
        be.show_window(win.hwnd, SW_RESTORE)
    be.set_foreground(win.hwnd)
    return _ok_result(f"{_friendly_label(target, win)} samne laa diya!", win)


def _snap_window(
    side: str,
    target: str = "active",
    *,
    duration_ms: float = SNAP_DURATION_MS,
    backend: Win32WindowBackend | None = None,
) -> WindowActionResult:
    be = backend or Win32WindowBackend()
    if not be.available:
        return _fail_result("Window control sirf Windows par chalta hai.")
    win = find_target_window(target, backend=be)
    if win is None:
        return _fail_result(f"{_friendly_label(target, None)} khula nahi mila.")

    if be.is_iconic(win.hwnd) or be.is_zoomed(win.hwnd):
        be.show_window(win.hwnd, SW_RESTORE)
        if duration_ms > 0:
            be._sleep(0.05)

    work = be.get_monitor_work_area(win.hwnd)
    if work is None:
        return _fail_result("Monitor work area nahi mil paaya.", win.title)

    target_rect = compute_snap_rect(side, work)
    start_rect = be.get_window_rect(win.hwnd) or target_rect

    dur_sec = max(0.0, float(duration_ms) / 1000.0)
    if dur_sec <= 0.0:
        ok = be.set_window_pos(win.hwnd, *target_rect)
    else:
        t0 = be._clock()
        ok = True
        while True:
            elapsed = be._clock() - t0
            t = min(1.0, elapsed / dur_sec) if dur_sec > 0 else 1.0
            rx, ry, rw, rh = interpolate_rect(start_rect, target_rect, t)
            if not be.set_window_pos(win.hwnd, rx, ry, rw, rh):
                ok = False
                break
            if t >= 1.0:
                break
            be._sleep(SNAP_FRAME_INTERVAL_SEC)

    if ok:
        actual = be.get_window_rect(win.hwnd)
        if actual is not None and not fittedPlacement(actual, target_rect, tolerance_px=SNAP_FIT_TOLERANCE_PX):
            if drag_to_edge(win.hwnd, side, work, backend=be):
                ok = True
    if not ok:
        if not drag_to_edge(win.hwnd, side, work, backend=be):
            return _fail_result(f"{_friendly_label(target, win)} ko snap nahi kar paayi.", win.title)
    side_word = "right" if (side or "").strip().lower() == "right" else "left"
    return _ok_result(f"{_friendly_label(target, win)} ko {side_word} side mein laga diya!", win)


def snap_left(
    target: str = "active",
    *,
    duration_ms: float = SNAP_DURATION_MS,
    backend: Win32WindowBackend | None = None,
) -> WindowActionResult:
    """Snap target window smoothly to the left half of its monitor's work area."""
    return _snap_window("left", target=target, duration_ms=duration_ms, backend=backend)


def snap_right(
    target: str = "active",
    *,
    duration_ms: float = SNAP_DURATION_MS,
    backend: Win32WindowBackend | None = None,
) -> WindowActionResult:
    """Snap target window smoothly to the right half of its monitor's work area."""
    return _snap_window("right", target=target, duration_ms=duration_ms, backend=backend)


__all__ = [
    "CANONICAL_APP_ALIASES",
    "DRAG_TO_EDGE_STEPS",
    "HTCAPTION",
    "SC_CLOSE",
    "SNAP_DURATION_MS",
    "SNAP_FIT_TOLERANCE_PX",
    "SW_MAXIMIZE",
    "SW_MINIMIZE",
    "SW_RESTORE",
    "WM_NCHITTEST",
    "WM_SYSCOMMAND",
    "Win32WindowBackend",
    "WindowActionResult",
    "WindowInfo",
    "close_window",
    "compute_snap_rect",
    "drag_to_edge",
    "find_caption_point",
    "find_target_window",
    "fittedPlacement",
    "focus_window",
    "interpolate_rect",
    "maximize_window",
    "minimize_window",
    "restore_window",
    "smoothstep",
    "snap_left",
    "snap_right",
]
