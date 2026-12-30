"""Direct Win32 ctypes input driver (SetCursorPos, mouse_event, SendInput) & InputGuard takeover detection.

Zero PyAutoGUI usage; pure Python stdlib + ctypes (user32.dll, kernel32.dll).
"""

from __future__ import annotations

import ctypes
import math
import sys
import time
from typing import Any, Callable

from jimmy_desktop.vision.desktop_tool import normalize_shortcut

# Win32 SendInput constants
INPUT_MOUSE = 0
INPUT_KEYBOARD = 1

KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004

MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_WHEEL = 0x0800

# PageUp/PageDown/End/Home/Arrows/Delete share keypad scan codes; require EXTENDEDKEY
EXTENDED_VKS: frozenset[int] = frozenset({33, 34, 35, 36, 37, 38, 39, 40, 46})

# Latched media/gamepad VKs ignored during physical keyboard takeover detection
IGNORED_TAKEOVER_VKS: frozenset[int] = frozenset({0xB3, *range(0xC3, 0xDB)})

TAKEOVER_THRESHOLDS_PX: dict[str, int] = {
    "sensitive": 5,
    "standard": 10,
    "controller": 16,
}

VK_MAP: dict[str, int] = {
    "backspace": 0x08,
    "tab": 0x09,
    "enter": 0x0D,
    "shift": 0x10,
    "ctrl": 0x11,
    "primary": 0x11,
    "alt": 0x12,
    "escape": 0x1B,
    "space": 0x20,
    "pageup": 0x21,
    "pagedown": 0x22,
    "end": 0x23,
    "home": 0x24,
    "left": 0x25,
    "up": 0x26,
    "right": 0x27,
    "down": 0x28,
    "delete": 0x2E,
    "meta": 0x5B,
    "plus": 0xBB,
    "minus": 0xBD,
    **{str(d): 0x30 + d for d in range(10)},
    **{chr(ord("a") + i): 0x41 + i for i in range(26)},
    **{f"f{i}": 0x6F + i for i in range(1, 13)},
}


class UserTakeoverError(RuntimeError):
    """Raised immediately when the user moves the pointer or presses a physical key during automation."""

    def __init__(self, message: str = "Paused · You took control") -> None:
        super().__init__(message)


class WindowChangedError(RuntimeError):
    """Raised when the active foreground window unexpectedly changes mid-input."""

    changed = True


# Win32 ctypes structures (exact 40-byte INPUT on x64 Windows)
_ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32


class _POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


class _LASTINPUTINFO(ctypes.Structure):
    _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint32)]


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", ctypes.c_uint32),
        ("dwFlags", ctypes.c_uint32),
        ("time", ctypes.c_uint32),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", ctypes.c_uint16),
        ("wScan", ctypes.c_uint16),
        ("dwFlags", ctypes.c_uint32),
        ("time", ctypes.c_uint32),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", ctypes.c_uint32),
        ("wParamL", ctypes.c_uint16),
        ("wParamH", ctypes.c_uint16),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT), ("ki", _KEYBDINPUT), ("hi", _HARDWAREINPUT)]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", ctypes.c_uint32), ("union", _INPUT_UNION)]


def make_key_input(code: int, *, down: bool, unicode: bool = False) -> _INPUT:
    """Build a Win32 INPUT struct for a virtual key or Unicode code unit."""
    flags = 0
    if unicode:
        flags |= KEYEVENTF_UNICODE
    elif int(code) in EXTENDED_VKS:
        flags |= KEYEVENTF_EXTENDEDKEY
    if not down:
        flags |= KEYEVENTF_KEYUP

    ki = _KEYBDINPUT(
        wVk=0 if unicode else (int(code) & 0xFFFF),
        wScan=(int(code) & 0xFFFF) if unicode else 0,
        dwFlags=flags,
        time=0,
        dwExtraInfo=0,
    )
    return _INPUT(type=INPUT_KEYBOARD, union=_INPUT_UNION(ki=ki))


def ensure_process_dpi_aware() -> bool:
    """Ensure Per-Monitor V2 DPI awareness so mss, UIA BoundingRectangle, and Win32 SendInput share physical pixels."""
    if sys.platform != "win32":
        return False
    try:
        u32 = ctypes.windll.user32
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
        if hasattr(u32, "SetProcessDpiAwarenessContext"):
            if u32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
                return True
        if hasattr(u32, "SetProcessDPIAware"):
            return bool(u32.SetProcessDPIAware())
    except Exception:
        pass
    return False


def get_primary_monitor_physical_bounds() -> tuple[int, int, int, int]:
    """Return canonical physical (left, top, width, height) of the primary monitor across any Windows DPI scaling."""
    ensure_process_dpi_aware()
    if sys.platform == "win32":
        try:
            import mss  # Lazy import

            with mss.mss() as sct:
                mon = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
                return (
                    int(mon.get("left", 0)),
                    int(mon.get("top", 0)),
                    max(1, int(mon.get("width", 1920))),
                    max(1, int(mon.get("height", 1080))),
                )
        except Exception:
            pass
        try:
            u32 = ctypes.windll.user32
            w = int(u32.GetSystemMetrics(0) or 1920)
            h = int(u32.GetSystemMetrics(1) or 1080)
            return (0, 0, max(1, w), max(1, h))
        except Exception:
            pass
    return (0, 0, 1920, 1080)


def pointer_threshold_px(mode: str) -> int:
    return TAKEOVER_THRESHOLDS_PX.get((mode or "standard").strip().lower(), 10)


def norm_to_physical(
    x_norm: float,
    y_norm: float,
    monitor_rect: tuple[int, int, int, int],
    *,
    dpi_scale: float = 1.0,
) -> tuple[int, int]:
    """Map 0..1000 normalized coordinates cleanly to physical pixels for ANY monitor rect, origin, and DPI.

    `monitor_rect` is `(left, top, width, height)` in physical screen pixels (from mss / Per-Monitor V2 DPI).
    `dpi_scale` is accepted for callers passing logical rects (multiplies logical width/height when != 1.0 if
    already normalized; kept neutral on physical rects when dpi_scale == 1.0).
    """
    left, top, width, height = monitor_rect
    scale = max(0.5, float(dpi_scale))
    eff_w = max(1, int(round(float(width) * scale))) if scale != 1.0 else max(1, int(width))
    eff_h = max(1, int(round(float(height) * scale))) if scale != 1.0 else max(1, int(height))
    cx = max(0.0, min(1000.0, float(x_norm)))
    cy = max(0.0, min(1000.0, float(y_norm)))
    px = int(left) + min(eff_w - 1, max(0, int(round((cx / 1000.0) * eff_w))))
    py = int(top) + min(eff_h - 1, max(0, int(round((cy / 1000.0) * eff_h))))
    return (px, py)


def physical_to_norm(
    px: float,
    py: float,
    monitor_rect: tuple[int, int, int, int],
) -> tuple[float, float]:
    """Inverse of `norm_to_physical`: map physical pixels -> clamped 0..1000 normalized coordinates."""
    left, top, width, height = monitor_rect
    eff_w = max(1.0, float(width))
    eff_h = max(1.0, float(height))
    nx = max(0.0, min(1000.0, ((float(px) - float(left)) / eff_w) * 1000.0))
    ny = max(0.0, min(1000.0, ((float(py) - float(top)) / eff_h) * 1000.0))
    return (round(nx, 2), round(ny, 2))


class InputGuard:
    """Detects human pointer drift or physical key presses (filtering latched media/gamepad VKs & idle)."""

    def __init__(
        self,
        *,
        mode: str = "standard",
        cursor_pos_fn: Callable[[], tuple[int, int]] | None = None,
        key_state_fn: Callable[[int], int] | None = None,
        idle_ms_fn: Callable[[], int] | None = None,
        abort_check_fn: Callable[[], bool] | None = None,
    ) -> None:
        self.mode = (mode or "standard").strip().lower()
        self._cursor_pos_fn = cursor_pos_fn
        self._key_state_fn = key_state_fn
        self._idle_ms_fn = idle_ms_fn
        self._abort_check_fn = abort_check_fn
        self._expected_pos: tuple[int, int] | None = None

    @property
    def threshold_px(self) -> int:
        return pointer_threshold_px(self.mode)

    def _get_cursor_pos(self) -> tuple[int, int]:
        if self._cursor_pos_fn is not None:
            return self._cursor_pos_fn()
        if sys.platform != "win32":
            return (0, 0)
        pt = _POINT()
        if ctypes.windll.user32.GetCursorPos(ctypes.byref(pt)):
            return (int(pt.x), int(pt.y))
        return (0, 0)

    def _get_idle_ms(self) -> int:
        if self._idle_ms_fn is not None:
            return int(self._idle_ms_fn())
        if sys.platform != "win32":
            return 9999
        lii = _LASTINPUTINFO(cbSize=ctypes.sizeof(_LASTINPUTINFO), dwTime=0)
        if ctypes.windll.user32.GetLastInputInfo(ctypes.byref(lii)):
            tick = int(ctypes.windll.kernel32.GetTickCount())
            return (tick - int(lii.dwTime)) & 0xFFFFFFFF
        return 0

    def _raw_key_state(self, vk: int) -> int:
        if self._key_state_fn is not None:
            return int(self._key_state_fn(vk))
        if sys.platform != "win32":
            return 0
        return int(ctypes.windll.user32.GetAsyncKeyState(int(vk)))

    def is_key_actively_held(self, vk: int) -> bool:
        """Return True iff vk is physically held and NOT an ignored media/gamepad VK or stale idle latch."""
        if vk in IGNORED_TAKEOVER_VKS:
            return False
        state = self._raw_key_state(vk)
        if not (state & 0x8000):
            return False
        # Filter out stale latched key states when Windows reports prolonged user inactivity
        if self._get_idle_ms() > 1500:
            return False
        return True

    def any_physical_key_pressed(self) -> bool:
        # Check printable keys, space, enter, escape, modifiers, arrows
        for vk in (0x08, 0x09, 0x0D, 0x1B, 0x20, *range(0x25, 0x29), *range(0x30, 0x5B)):
            if self.is_key_actively_held(vk):
                return True
        return False

    def set_expected_cursor(self, pos: tuple[int, int]) -> None:
        self._expected_pos = (int(pos[0]), int(pos[1]))

    def check(self, expected_pos: tuple[int, int] | None = None) -> tuple[int, int]:
        """Verify user hasn't taken over mouse/keyboard or pressed Esc; returns current cursor pos."""
        if self._abort_check_fn is not None and self._abort_check_fn():
            raise UserTakeoverError("Paused · Aborted by Esc")
        cur = self._get_cursor_pos()
        ref = expected_pos if expected_pos is not None else self._expected_pos
        if ref is not None:
            dist = math.hypot(cur[0] - ref[0], cur[1] - ref[1])
            if dist > float(self.threshold_px):
                raise UserTakeoverError("Paused · You took control")
        if self.any_physical_key_pressed():
            raise UserTakeoverError("Paused · You took control")
        return cur


class Win32InputDriver:
    """Direct Win32 ctypes mouse & keyboard driver with injectable test hooks."""

    def __init__(
        self,
        *,
        set_cursor_fn: Callable[[int, int], bool] | None = None,
        get_cursor_fn: Callable[[], tuple[int, int]] | None = None,
        mouse_event_fn: Callable[[int, int], None] | None = None,
        send_input_fn: Callable[[_INPUT], int] | None = None,
        foreground_hwnd_fn: Callable[[], int] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self._set_cursor_fn = set_cursor_fn
        self._get_cursor_fn = get_cursor_fn
        self._mouse_event_fn = mouse_event_fn
        self._send_input_fn = send_input_fn
        self._foreground_hwnd_fn = foreground_hwnd_fn
        self._sleep = sleep_fn or time.sleep

    def get_foreground_hwnd(self) -> int:
        if self._foreground_hwnd_fn is not None:
            return int(self._foreground_hwnd_fn())
        if sys.platform != "win32":
            return 0
        return int(ctypes.windll.user32.GetForegroundWindow() or 0)

    def get_cursor_pos(self) -> tuple[int, int]:
        if self._get_cursor_fn is not None:
            return self._get_cursor_fn()
        if sys.platform != "win32":
            return (0, 0)
        pt = _POINT()
        if ctypes.windll.user32.GetCursorPos(ctypes.byref(pt)):
            return (int(pt.x), int(pt.y))
        return (0, 0)

    def move(self, x: int, y: int) -> None:
        ix, iy = int(round(x)), int(round(y))
        if self._set_cursor_fn is not None:
            ok = self._set_cursor_fn(ix, iy)
        elif sys.platform == "win32":
            ok = bool(ctypes.windll.user32.SetCursorPos(ix, iy))
        else:
            ok = True
        if not ok:
            raise RuntimeError("Windows could not move the pointer.")

    def _mouse_event(self, flags: int, data: int = 0) -> None:
        if self._mouse_event_fn is not None:
            self._mouse_event_fn(flags, data)
            return
        if sys.platform == "win32":
            ctypes.windll.user32.mouse_event(int(flags), 0, 0, int(data) & 0xFFFFFFFF, 0)

    def click(self, button: str = "left", count: int = 1) -> None:
        down_flag = MOUSEEVENTF_RIGHTDOWN if button == "right" else MOUSEEVENTF_LEFTDOWN
        up_flag = MOUSEEVENTF_RIGHTUP if button == "right" else MOUSEEVENTF_LEFTUP
        for _ in range(max(1, int(count))):
            self._mouse_event(down_flag, 0)
            self._mouse_event(up_flag, 0)

    def scroll(self, dy: int) -> None:
        # Positive dy = scroll down -> negative Win32 WHEEL_DELTA
        self._mouse_event(MOUSEEVENTF_WHEEL, (-int(dy)) & 0xFFFFFFFF)

    def _send_input(self, inp: _INPUT) -> None:
        if self._send_input_fn is not None:
            sent = self._send_input_fn(inp)
        elif sys.platform == "win32":
            sent = int(ctypes.windll.user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT)))
        else:
            sent = 1
        if not sent:
            raise RuntimeError("Windows blocked input to this window.")

    def key_event(self, code: int, *, down: bool, unicode: bool = False) -> None:
        self._send_input(make_key_input(code, down=down, unicode=unicode))

    def press_shortcut(self, raw_chord: str) -> str:
        """Press and release a validated shortcut chord with EXTENDEDKEY support."""
        norm = normalize_shortcut(raw_chord)
        tokens = norm.split("+")
        held_vks: list[int] = []
        try:
            for tok in tokens:
                vk = VK_MAP.get(tok)
                if vk is None:
                    raise ValueError(f"Unknown VK for shortcut token: {tok!r}")
                self.key_event(vk, down=True, unicode=False)
                held_vks.append(vk)
        finally:
            for vk in reversed(held_vks):
                try:
                    self.key_event(vk, down=False, unicode=False)
                except Exception:
                    pass
        return norm

    def type_unicode_text(
        self,
        text: str,
        *,
        char_delay_ms: int = 15,
        guard: InputGuard | None = None,
        expected_hwnd: int | None = None,
    ) -> int:
        """Type Unicode text via KEYEVENTF_UNICODE one code unit at a time (15ms/char) checking window & takeover."""
        if not text:
            return 0
        initial_hwnd = expected_hwnd if expected_hwnd is not None else self.get_foreground_hwnd()
        delay_sec = max(0.0, float(char_delay_ms) / 1000.0)
        typed_chars = 0

        for ch in text:
            if guard is not None:
                guard.check()
            if initial_hwnd and self.get_foreground_hwnd() != initial_hwnd:
                raise WindowChangedError("The active window changed while typing, so typing stopped.")
            if ch == "\n":
                self.key_event(VK_MAP["enter"], down=True, unicode=False)
                self.key_event(VK_MAP["enter"], down=False, unicode=False)
            else:
                # Encode UTF-16LE code units so BMP + surrogate pairs work with Win32 KEYEVENTF_UNICODE
                u16 = ch.encode("utf-16-le")
                for i in range(0, len(u16), 2):
                    unit = int.from_bytes(u16[i : i + 2], "little")
                    self.key_event(unit, down=True, unicode=True)
                    self.key_event(unit, down=False, unicode=True)
            typed_chars += 1
            if delay_sec > 0.0:
                self._sleep(delay_sec)
        return typed_chars

    @staticmethod
    def _get_clipboard_text() -> str | None:
        if sys.platform != "win32":
            return None
        try:
            u32 = ctypes.windll.user32
            k32 = ctypes.windll.kernel32
            if not u32.OpenClipboard(0):
                return None
            try:
                handle = u32.GetClipboardData(13)  # CF_UNICODETEXT
                if not handle:
                    return None
                ptr = k32.GlobalLock(handle)
                if not ptr:
                    return None
                try:
                    return ctypes.wstring_at(ptr)
                finally:
                    k32.GlobalUnlock(handle)
            finally:
                u32.CloseClipboard()
        except Exception:
            return None

    @staticmethod
    def _set_clipboard_text(text: str) -> bool:
        if sys.platform != "win32":
            return False
        try:
            u32 = ctypes.windll.user32
            k32 = ctypes.windll.kernel32
            data = (text + "\x00").encode("utf-16-le")
            hmem = k32.GlobalAlloc(0x0002, len(data))  # GMEM_MOVEABLE
            if not hmem:
                return False
            ptr = k32.GlobalLock(hmem)
            if not ptr:
                return False
            ctypes.memmove(ptr, data, len(data))
            k32.GlobalUnlock(hmem)
            if not u32.OpenClipboard(0):
                return False
            try:
                u32.EmptyClipboard()
                u32.SetClipboardData(13, hmem)  # CF_UNICODETEXT
                return True
            finally:
                u32.CloseClipboard()
        except Exception:
            return False

    def paste_text_preserving_clipboard(
        self,
        text: str,
        *,
        guard: InputGuard | None = None,
        clipboard_getter: Callable[[], str | None] | None = None,
        clipboard_setter: Callable[[str], bool] | None = None,
    ) -> int:
        """Paste text via Ctrl+V while strictly saving and restoring the user's prior clipboard text."""
        if not text:
            return 0
        if guard is not None:
            guard.check()
        get_cb = clipboard_getter or self._get_clipboard_text
        set_cb = clipboard_setter or self._set_clipboard_text
        prior_text = get_cb()
        try:
            if not set_cb(text):
                return 0
            self.press_shortcut("primary+v")
            self._sleep(0.08)
            return len(text)
        finally:
            if prior_text is not None:
                try:
                    set_cb(prior_text)
                except Exception:
                    pass

    def release_modifiers(self) -> None:
        """Release held modifier keys and mouse buttons safely on Esc abort."""
        for vk in (0x10, 0x11, 0x12, 0x5B, 0x5C, 0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5):
            try:
                self.key_event(vk, down=False, unicode=False)
            except Exception:
                pass
        for flag in (MOUSEEVENTF_LEFTUP, MOUSEEVENTF_RIGHTUP):
            try:
                self._mouse_event(flag, 0)
            except Exception:
                pass


__all__ = [
    "EXTENDED_VKS",
    "IGNORED_TAKEOVER_VKS",
    "INPUT_KEYBOARD",
    "INPUT_MOUSE",
    "InputGuard",
    "KEYEVENTF_EXTENDEDKEY",
    "KEYEVENTF_KEYUP",
    "KEYEVENTF_UNICODE",
    "MOUSEEVENTF_LEFTDOWN",
    "MOUSEEVENTF_LEFTUP",
    "MOUSEEVENTF_RIGHTDOWN",
    "MOUSEEVENTF_RIGHTUP",
    "MOUSEEVENTF_WHEEL",
    "TAKEOVER_THRESHOLDS_PX",
    "UserTakeoverError",
    "VK_MAP",
    "Win32InputDriver",
    "WindowChangedError",
    "make_key_input",
    "pointer_threshold_px",
]
