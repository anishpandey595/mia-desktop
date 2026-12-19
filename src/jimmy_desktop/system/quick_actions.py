"""Zero-token local desktop quick-action executor (open/focus apps, safe URL search, Win32 windows, volume)."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import webbrowser
from dataclasses import dataclass
from typing import Any, Callable
from urllib.parse import urlparse

from jimmy_desktop.vision import window_control
from jimmy_desktop.voice.hinglish_guard import enforce_hinglish_only

log = logging.getLogger(__name__)

DESKTOP_QUICK_INTENTS: frozenset[str] = frozenset(
    {
        "open_app",
        "web_search",
        "open_url",
        "window_snap",
        "window_close",
        "window_minimize",
        "window_maximize",
        "window_restore",
        "volume_up",
        "volume_down",
        "volume_mute",
        "multi_command",
    }
)

# Strict allowlist of launchable local apps (never executes arbitrary user shell strings)
ALLOWED_APP_LAUNCHERS: dict[str, tuple[str, str]] = {
    "chrome": ("chrome.exe", "Chrome"),
    "google chrome": ("chrome.exe", "Chrome"),
    "edge": ("msedge.exe", "Edge"),
    "notepad": ("notepad.exe", "Notepad"),
    "calculator": ("calc.exe", "Calculator"),
    "calc": ("calc.exe", "Calculator"),
    "explorer": ("explorer.exe", "Explorer"),
    "terminal": ("wt.exe", "Terminal"),
    "powershell": ("powershell.exe", "PowerShell"),
    "cmd": ("cmd.exe", "Command Prompt"),
    "vscode": ("code.exe", "VS Code"),
    "vs code": ("code.exe", "VS Code"),
    "code": ("code.exe", "VS Code"),
    "paint": ("mspaint.exe", "Paint"),
    "settings": ("ms-settings:", "Settings"),
    "windows settings": ("ms-settings:", "Settings"),
    "spotify": ("spotify.exe", "Spotify"),
    "discord": ("discord.exe", "Discord"),
    "whatsapp": ("whatsapp.exe", "WhatsApp"),
}

_WM_APPCOMMAND = 0x0319
_APPCOMMAND_VOLUME_MUTE = 8
_APPCOMMAND_VOLUME_DOWN = 9
_APPCOMMAND_VOLUME_UP = 10


@dataclass(frozen=True)
class QuickActionResult:
    ok: bool
    message: str
    intent: str = ""
    focused_existing: bool = False


def is_desktop_quick_intent(intent: str | None) -> bool:
    return (intent or "").strip().lower() in DESKTOP_QUICK_INTENTS


def open_or_focus_app(
    app: str,
    exe: str = "",
    *,
    backend: window_control.Win32WindowBackend | None = None,
    launcher: Callable[[str], None] | None = None,
) -> QuickActionResult:
    """Focus an already-open app window first; otherwise launch the allowlisted executable/URI."""
    key = (app or "").strip().lower()
    entry = ALLOWED_APP_LAUNCHERS.get(key)
    if entry is None:
        return QuickActionResult(False, enforce_hinglish_only("Yeh app allowlist mein nahi hai."), intent="open_app")

    target_exe, label = entry
    if exe and exe.lower() == target_exe.lower():
        target_exe = exe

    # Focus existing window first to avoid opening duplicate instances
    if key not in ("settings", "windows settings") and (sys.platform == "win32" or backend is not None):
        focus_res = window_control.focus_window(key, backend=backend)
        if focus_res.ok:
            return QuickActionResult(
                True,
                enforce_hinglish_only(f"{label} pehle se khula tha, samne laa diya!"),
                intent="open_app",
                focused_existing=True,
            )

    try:
        if launcher is not None:
            launcher(target_exe)
        elif target_exe.endswith(":"):
            if sys.platform == "win32" and hasattr(os, "startfile"):
                os.startfile(target_exe)  # type: ignore[attr-defined]
            else:
                return QuickActionResult(False, enforce_hinglish_only(f"{label} sirf Windows par khulta hai."), intent="open_app")
        else:
            _launch_windows_exe(target_exe)
        return QuickActionResult(True, enforce_hinglish_only(f"{label} khol diya!"), intent="open_app")
    except Exception as exc:
        log.debug("open_or_focus_app failed for %s: %s", key, type(exc).__name__)
        return QuickActionResult(False, enforce_hinglish_only(f"{label} kholne mein dikkat aayi."), intent="open_app")


def _launch_windows_exe(exe_name: str) -> None:
    if sys.platform == "win32":
        try:
            subprocess.Popen([exe_name], close_fds=True)
            return
        except FileNotFoundError:
            if hasattr(os, "startfile"):
                os.startfile(exe_name)  # type: ignore[attr-defined]
                return
            raise
    subprocess.Popen([exe_name], close_fds=True)


def _get_foreground_title_safe() -> str:
    if sys.platform != "win32":
        return ""
    try:
        import ctypes

        u32 = ctypes.windll.user32
        hwnd = u32.GetForegroundWindow()
        if not hwnd:
            return ""
        length = int(u32.GetWindowTextLengthW(hwnd) or 0)
        if length <= 0:
            return ""
        buf = ctypes.create_unicode_buffer(length + 1)
        u32.GetWindowTextW(hwnd, buf, length + 1)
        return str(buf.value or "").strip()
    except Exception:
        return ""


def is_youtube_foreground(title: str) -> bool:
    """Return True when the active foreground browser window already has YouTube open."""
    low = (title or "").strip().lower()
    return "youtube" in low


def search_youtube_in_current_tab(
    query: str,
    *,
    driver: Any = None,
    snapshot: Any = None,
    sleep_fn: Callable[[float], None] | None = None,
) -> bool:
    """Search inside an already-open YouTube tab (focus search box -> Ctrl+A -> BackSpace -> type -> Enter)."""
    clean_q = enforce_hinglish_only((query or "").strip(), fallback="").strip()
    if not clean_q:
        return False
    import time as _time

    _sleep = sleep_fn or _time.sleep
    drv = driver
    if drv is None:
        from jimmy_desktop.vision.win_input import Win32InputDriver

        drv = Win32InputDriver(sleep_fn=_sleep)

    focused_via_uia = False
    controls = getattr(snapshot, "controls", None) or []
    for ctrl in controls:
        role = str(getattr(ctrl, "role", "") or "").lower()
        name = str(getattr(ctrl, "name", "") or "").lower()
        if role == "field" and "search" in name:
            cx, cy = ctrl.center
            drv.move(int(round(cx)), int(round(cy)))
            drv.click("left", 1)
            focused_via_uia = True
            break

    if not focused_via_uia:
        # YouTube's built-in '/' shortcut focuses the top search bar from anywhere on the page
        drv.key_event(0xBF, down=True, unicode=False)  # VK_OEM_2 ('/')
        drv.key_event(0xBF, down=False, unicode=False)
    _sleep(0.12)
    drv.press_shortcut("primary+a")
    _sleep(0.04)
    drv.press_shortcut("backspace")
    _sleep(0.04)
    drv.type_unicode_text(clean_q, char_delay_ms=10)
    _sleep(0.05)
    drv.press_shortcut("enter")
    return True


def open_safe_url(
    url: str,
    *,
    site: str = "",
    query: str = "",
    opener: Callable[[str], Any] | None = None,
    foreground_title_fn: Callable[[], str] | None = None,
    in_tab_search_fn: Callable[[str], bool] | None = None,
) -> QuickActionResult:
    """Open strictly http/https URLs; for YouTube searches, reuse the active YouTube tab when already open."""
    raw = (url or "").strip()
    parsed = urlparse(raw)
    if parsed.scheme not in ("https", "http") or not parsed.netloc:
        return QuickActionResult(False, enforce_hinglish_only("Sirf safe web links hi khol sakti hoon."), intent="web_search")

    safe_q = enforce_hinglish_only(query or "", fallback="").strip()
    if site == "youtube" and safe_q:
        fg_title = (foreground_title_fn or _get_foreground_title_safe)()
        if is_youtube_foreground(fg_title):
            search_fn = in_tab_search_fn or search_youtube_in_current_tab
            try:
                if search_fn(safe_q):
                    return QuickActionResult(
                        True,
                        enforce_hinglish_only(f"YouTube par {safe_q} search kar diya!"),
                        intent="web_search",
                        focused_existing=True,
                    )
            except Exception as exc:
                log.debug("In-tab YouTube search fallback to URL open: %s", type(exc).__name__)

    try:
        fn = opener or webbrowser.open
        fn(raw)
        if site == "youtube" and safe_q:
            msg = f"YouTube par {safe_q} khol diya!"
        elif site == "google" and safe_q:
            msg = f"Google par {safe_q} search khol diya!"
        else:
            msg = "Browser mein link khol diya!"
        return QuickActionResult(True, enforce_hinglish_only(msg), intent="web_search")
    except Exception as exc:
        log.debug("open_safe_url failed: %s", type(exc).__name__)
        return QuickActionResult(False, enforce_hinglish_only("Browser kholne mein dikkat aayi."), intent="web_search")


def adjust_system_volume(intent: str, *, step: float = 0.10) -> QuickActionResult:
    """Adjust Windows master volume via lazy pycaw, falling back to Win32 WM_APPCOMMAND."""
    act = (intent or "").strip().lower()
    if act not in ("volume_up", "volume_down", "volume_mute"):
        return QuickActionResult(False, enforce_hinglish_only("Volume command samajh nahi aayi."), intent=act)

    # Primary: lazy pycaw (already installed in .venv)
    if sys.platform == "win32":
        try:
            from ctypes import POINTER, cast
            from comtypes import CLSCTX_ALL  # type: ignore[import-not-found]
            from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume  # type: ignore[import-not-found]

            devices = AudioUtilities.GetSpeakers()
            interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
            volume = cast(interface, POINTER(IAudioEndpointVolume))
            if act == "volume_mute":
                cur_mute = bool(volume.GetMute())
                volume.SetMute(0 if cur_mute else 1, None)
                msg = "Volume unmute kar diya!" if cur_mute else "Volume mute kar diya!"
                return QuickActionResult(True, enforce_hinglish_only(msg), intent=act)
            cur_scalar = float(volume.GetMasterVolumeLevelScalar())
            delta = abs(float(step)) if act == "volume_up" else -abs(float(step))
            nxt = max(0.0, min(1.0, cur_scalar + delta))
            volume.SetMasterVolumeLevelScalar(nxt, None)
            pct = int(round(nxt * 100))
            msg = f"Volume badha ke {pct}% kar diya!" if act == "volume_up" else f"Volume kam karke {pct}% kar diya!"
            return QuickActionResult(True, enforce_hinglish_only(msg), intent=act)
        except Exception as exc:
            log.debug("pycaw volume fallback to WM_APPCOMMAND: %s", type(exc).__name__)

        # Fallback: Win32 WM_APPCOMMAND
        try:
            import ctypes

            u32 = ctypes.windll.user32
            hwnd = int(u32.GetForegroundWindow() or 0xFFFF)
            app_cmd = {
                "volume_mute": _APPCOMMAND_VOLUME_MUTE,
                "volume_down": _APPCOMMAND_VOLUME_DOWN,
                "volume_up": _APPCOMMAND_VOLUME_UP,
            }[act]
            u32.SendMessageW(hwnd, _WM_APPCOMMAND, 0, app_cmd << 16)
            msg = {
                "volume_up": "Volume badha diya!",
                "volume_down": "Volume kam kar diya!",
                "volume_mute": "Volume mute toggle kar diya!",
            }[act]
            return QuickActionResult(True, enforce_hinglish_only(msg), intent=act)
        except Exception as exc:
            log.debug("WM_APPCOMMAND volume failed: %s", type(exc).__name__)
            return QuickActionResult(False, enforce_hinglish_only("Volume change nahi ho paaya."), intent=act)

    return QuickActionResult(False, enforce_hinglish_only("Volume control sirf Windows par chalta hai."), intent=act)


def execute_desktop_quick_action(
    intent: str,
    params: dict[str, Any] | None = None,
    *,
    backend: window_control.Win32WindowBackend | None = None,
    url_opener: Callable[[str], Any] | None = None,
    app_launcher: Callable[[str], None] | None = None,
    volume_handler: Callable[[str], QuickActionResult] | None = None,
) -> QuickActionResult:
    """Execute a local Hinglish/English desktop quick action without spending any LLM tokens."""
    act = (intent or "").strip().lower()
    p = dict(params or {})

    if act == "multi_command":
        steps = list(p.get("steps") or [])[:2]
        if not steps:
            return QuickActionResult(False, enforce_hinglish_only("Koi step nahi mila."), intent=act)
        msgs: list[str] = []
        any_ok = False
        for step in steps:
            s_intent = str(step.get("intent") or "")
            s_params = dict(step.get("params") or {})
            res = execute_desktop_quick_action(
                s_intent,
                s_params,
                backend=backend,
                url_opener=url_opener,
                app_launcher=app_launcher,
                volume_handler=volume_handler,
            )
            any_ok = any_ok or res.ok
            if res.message:
                msgs.append(res.message)
        joined = " ".join(msgs) if msgs else "Ho gaya!"
        return QuickActionResult(any_ok, enforce_hinglish_only(joined), intent=act)

    if act == "open_app":
        return open_or_focus_app(
            str(p.get("app") or ""),
            str(p.get("exe") or ""),
            backend=backend,
            launcher=app_launcher,
        )

    if act in ("web_search", "open_url"):
        return open_safe_url(
            str(p.get("url") or ""),
            site=str(p.get("site") or ""),
            query=str(p.get("query") or ""),
            opener=url_opener,
            foreground_title_fn=p.get("_foreground_title_fn"),
            in_tab_search_fn=p.get("_in_tab_search_fn"),
        )

    if act == "window_snap":
        side = str(p.get("side") or "left").strip().lower()
        target = str(p.get("target") or "active")
        res = (
            window_control.snap_right(target, backend=backend)
            if side == "right"
            else window_control.snap_left(target, backend=backend)
        )
        return QuickActionResult(res.ok, res.message, intent=act)

    if act == "window_close":
        res = window_control.close_window(str(p.get("target") or "active"), backend=backend)
        return QuickActionResult(res.ok, res.message, intent=act)

    if act == "window_minimize":
        res = window_control.minimize_window(str(p.get("target") or "active"), backend=backend)
        return QuickActionResult(res.ok, res.message, intent=act)

    if act == "window_maximize":
        res = window_control.maximize_window(str(p.get("target") or "active"), backend=backend)
        return QuickActionResult(res.ok, res.message, intent=act)

    if act == "window_restore":
        res = window_control.restore_window(str(p.get("target") or "active"), backend=backend)
        return QuickActionResult(res.ok, res.message, intent=act)

    if act in ("volume_up", "volume_down", "volume_mute"):
        fn = volume_handler or adjust_system_volume
        return fn(act)

    return QuickActionResult(False, enforce_hinglish_only("Yeh quick command supported nahi hai."), intent=act)


__all__ = [
    "ALLOWED_APP_LAUNCHERS",
    "DESKTOP_QUICK_INTENTS",
    "QuickActionResult",
    "adjust_system_volume",
    "execute_desktop_quick_action",
    "is_desktop_quick_intent",
    "open_or_focus_app",
    "open_safe_url",
]
