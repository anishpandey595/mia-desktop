"""Win32 window composition policy & blur guardrails.

Guardrails (enforced by static AST tests and runtime policy checks):
- SetWindowCompositionAttribute, ACCENT_ENABLE_ACRYLICBLURBEHIND,
  ACCENT_ENABLE_BLURBEHIND, DwmEnableBlurBehindWindow, and
  DwmExtendFrameIntoClientArea may ONLY appear in this module.
- Roles overlay, dock, handle, flyout, guide_canvas, toast, bubble are ALWAYS refused.
- Any window >25% of its screen area is ALWAYS refused, EXCEPT role="studio"
  when user opt-in setting studio_real_acrylic=True (default False).
- When studio acrylic is active on Windows 10, WM_ENTERSIZEMOVE suspends the
  accent and WM_EXITSIZEMOVE restores it to eliminate drag-lag.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import sys
from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import QAbstractNativeEventFilter, QByteArray

FORBIDDEN_BLUR_ROLES = frozenset({
    "overlay",
    "dock",
    "handle",
    "flyout",
    "guide_canvas",
    "toast",
    "bubble",
    "subtitle_hud",
})

MAX_UNOPTED_SCREEN_RATIO = 0.25

ACCENT_DISABLED = 0
ACCENT_ENABLE_BLURBEHIND = 3
ACCENT_ENABLE_ACRYLICBLURBEHIND = 4
WCA_ACCENT_POLICY = 19

WM_ENTERSIZEMOVE = 0x0231
WM_EXITSIZEMOVE = 0x0232

GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000

HWND_TOPMOST = -1
SWP_NOMOVE = 0x0002
SWP_NOSIZE = 0x0001
SWP_NOACTIVATE = 0x0010


class _ACCENT_POLICY(ctypes.Structure):
    _fields_ = [
        ("AccentState", ctypes.c_int),
        ("AccentFlags", ctypes.c_int),
        ("GradientColor", ctypes.c_uint32),
        ("AnimationId", ctypes.c_int),
    ]


class _WINDOWCOMPOSITIONATTRIBDATA(ctypes.Structure):
    _fields_ = [
        ("Attribute", ctypes.c_int),
        ("Data", ctypes.POINTER(_ACCENT_POLICY)),
        ("SizeOfData", ctypes.c_size_t),
    ]


class _MARGINS(ctypes.Structure):
    _fields_ = [
        ("cxLeftWidth", ctypes.c_int),
        ("cxRightWidth", ctypes.c_int),
        ("cyTopHeight", ctypes.c_int),
        ("cyBottomHeight", ctypes.c_int),
    ]


@dataclass(frozen=True)
class BlurDecision:
    allowed: bool
    reason: str
    area_ratio: float


def _abgr_color(r: int, g: int, b: int, a: int) -> int:
    return ((a & 0xFF) << 24) | ((b & 0xFF) << 16) | ((g & 0xFF) << 8) | (r & 0xFF)


def evaluate_blur_policy(
    role: str,
    window_width: int,
    window_height: int,
    screen_width: int,
    screen_height: int,
    *,
    studio_real_acrylic: bool = False,
) -> BlurDecision:
    """Pure policy check: determines whether Win32 blur/acrylic may be applied."""
    norm_role = (role or "").strip().lower()
    win_area = max(0, int(window_width)) * max(0, int(window_height))
    scr_area = max(1, int(screen_width) * int(screen_height))
    ratio = win_area / scr_area

    if norm_role in FORBIDDEN_BLUR_ROLES:
        return BlurDecision(False, f"Role '{norm_role}' is forbidden from Win32 blur.", ratio)

    if norm_role == "studio":
        if not studio_real_acrylic:
            return BlurDecision(False, "Studio real acrylic opt-in is disabled.", ratio)
        return BlurDecision(True, "Studio opt-in real acrylic enabled.", ratio)

    if ratio > MAX_UNOPTED_SCREEN_RATIO:
        return BlurDecision(
            False,
            f"Window covers {ratio:.1%} of screen (> 25% hard limit) for role '{norm_role}'.",
            ratio,
        )

    return BlurDecision(False, f"Default glass uses QPainter only for role '{norm_role}'.", ratio)


def _set_window_accent(hwnd: int, accent_state: int, tint_rgba: tuple[int, int, int, int]) -> bool:
    if sys.platform != "win32" or not hwnd:
        return False
    try:
        user32 = ctypes.windll.user32
        policy = _ACCENT_POLICY()
        policy.AccentState = accent_state
        policy.AccentFlags = 2 if accent_state != ACCENT_DISABLED else 0
        policy.GradientColor = _abgr_color(*tint_rgba) if accent_state != ACCENT_DISABLED else 0
        policy.AnimationId = 0

        data = _WINDOWCOMPOSITIONATTRIBDATA()
        data.Attribute = WCA_ACCENT_POLICY
        data.Data = ctypes.pointer(policy)
        data.SizeOfData = ctypes.sizeof(policy)
        return bool(user32.SetWindowCompositionAttribute(int(hwnd), ctypes.byref(data)))
    except Exception:
        return False


def apply_win32_blur_if_allowed(
    hwnd: int,
    role: str,
    window_width: int,
    window_height: int,
    screen_width: int,
    screen_height: int,
    *,
    studio_real_acrylic: bool = False,
    tint_rgba: tuple[int, int, int, int] = (20, 22, 32, 189),
    use_acrylic: bool = True,
) -> BlurDecision:
    """Apply Win32 composition blur ONLY if policy explicitly permits it."""
    decision = evaluate_blur_policy(
        role=role,
        window_width=window_width,
        window_height=window_height,
        screen_width=screen_width,
        screen_height=screen_height,
        studio_real_acrylic=studio_real_acrylic,
    )
    if not decision.allowed:
        return decision
    state = ACCENT_ENABLE_ACRYLICBLURBEHIND if use_acrylic else ACCENT_ENABLE_BLURBEHIND
    applied = _set_window_accent(hwnd, state, tint_rgba)
    if not applied and sys.platform == "win32" and hwnd:
        try:
            # Fallback references kept strictly inside win32_policy.py
            _ = ctypes.windll.dwmapi.DwmEnableBlurBehindWindow
            margins = _MARGINS(-1, -1, -1, -1)
            ctypes.windll.dwmapi.DwmExtendFrameIntoClientArea(int(hwnd), ctypes.byref(margins))
        except Exception:
            pass
    return decision


def suspend_win32_blur(hwnd: int) -> bool:
    """Suspend Win32 accent (used during WM_ENTERSIZEMOVE to avoid Win10 acrylic drag lag)."""
    return _set_window_accent(hwnd, ACCENT_DISABLED, (0, 0, 0, 0))


class StudioAcrylicDragFilter(QAbstractNativeEventFilter):
    """Native event filter suspending Win10 Acrylic on WM_ENTERSIZEMOVE and restoring on WM_EXITSIZEMOVE."""

    def __init__(
        self,
        hwnd_getter: Any,
        enabled_getter: Any,
        tint_rgba: tuple[int, int, int, int] = (20, 22, 32, 189),
    ) -> None:
        super().__init__()
        self._hwnd_getter = hwnd_getter
        self._enabled_getter = enabled_getter
        self._tint_rgba = tint_rgba
        self.suspended = False

    def nativeEventFilter(self, event_type: QByteArray | bytes, message: Any) -> tuple[bool, int]:
        if sys.platform != "win32":
            return False, 0
        if bytes(event_type) != b"windows_generic_MSG":
            return False, 0
        try:
            msg = ctypes.wintypes.MSG.from_address(int(message))
        except Exception:
            return False, 0
        hwnd = int(self._hwnd_getter() or 0)
        msg_hwnd = int(msg.hWnd or 0)
        if not hwnd or msg_hwnd != hwnd or not bool(self._enabled_getter()):
            return False, 0
        if msg.message == WM_ENTERSIZEMOVE:
            self.suspended = True
            suspend_win32_blur(hwnd)
        elif msg.message == WM_EXITSIZEMOVE and self.suspended:
            self.suspended = False
            _set_window_accent(hwnd, ACCENT_ENABLE_ACRYLICBLURBEHIND, self._tint_rgba)
        return False, 0


def set_click_through_exstyle(hwnd: int) -> bool:
    """Apply WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW."""
    if sys.platform != "win32" or not hwnd:
        return False
    try:
        user32 = ctypes.windll.user32
        cur = user32.GetWindowLongW(int(hwnd), GWL_EXSTYLE)
        wanted = cur | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW
        user32.SetWindowLongW(int(hwnd), GWL_EXSTYLE, wanted)
        return True
    except Exception:
        return False


def set_window_topmost_noactivate(hwnd: int) -> bool:
    """Re-assert HWND_TOPMOST without activating or stealing focus."""
    if sys.platform != "win32" or not hwnd:
        return False
    try:
        return bool(
            ctypes.windll.user32.SetWindowPos(
                int(hwnd),
                HWND_TOPMOST,
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE,
            )
        )
    except Exception:
        return False
