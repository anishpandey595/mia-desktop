"""Win32 RegisterHotKey + QAbstractNativeEventFilter on a hidden message-only HWND (zero polling)."""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import logging
import sys
from typing import Any, Callable

from PySide6.QtCore import QAbstractNativeEventFilter, QByteArray, QObject, Signal

log = logging.getLogger(__name__)

MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000

VK_J = 0x4A
WM_HOTKEY = 0x0312
WM_SETTINGCHANGE = 0x001A
SPI_SETWORKAREA = 0x002F
WM_FOCUS_EXISTING = 0x8001  # WM_APP + 1
WM_QUIT_INSTANCE = 0x8002  # WM_APP + 2
HWND_MESSAGE = -3


def register_taskbar_created_msg(user32: Any = None) -> int:
    """Return Win32 message ID for 'TaskbarCreated' (sent after Explorer.exe restart)."""
    api = user32 or _default_user32()
    if api is None:
        return 0
    try:
        return int(api.RegisterWindowMessageW("TaskbarCreated") or 0)
    except Exception:
        return 0

DEFAULT_HOTKEY_ID = 1001
DEFAULT_MODIFIERS = MOD_CONTROL | MOD_SHIFT | MOD_NOREPEAT
DEFAULT_VK = VK_J


def _default_user32() -> Any:
    return ctypes.windll.user32 if sys.platform == "win32" else None


def create_message_only_hwnd(user32: Any = None, window_name: str = "JimmyDesktopHotkeyHost") -> int:
    """Create a hidden message-only HWND (parent = HWND_MESSAGE) for receiving WM_HOTKEY."""
    if sys.platform != "win32" and user32 is None:
        return 0
    api = user32 or _default_user32()
    if api is None:
        return 0
    try:
        hwnd = api.CreateWindowExW(
            0,
            "Static",
            window_name,
            0,
            0,
            0,
            0,
            0,
            ctypes.wintypes.HWND(HWND_MESSAGE),
            None,
            None,
            None,
        )
        return int(hwnd or 0)
    except Exception as exc:
        log.warning("Failed to create message-only window: %s", exc)
        return 0


class HotkeyNativeFilter(QAbstractNativeEventFilter):
    """Receives WM_HOTKEY (0x0312) and focus IPC messages from Qt's native Windows event loop."""

    def __init__(
        self,
        hotkey_id: int,
        on_hotkey: Callable[[], None],
        hwnd: int = 0,
        on_focus_existing: Callable[[], None] | None = None,
        on_quit_instance: Callable[[], None] | None = None,
        taskbar_created_msg: int = 0,
        on_work_area_changed: Callable[[], None] | None = None,
        on_taskbar_created: Callable[[], None] | None = None,
    ) -> None:
        super().__init__()
        self.hotkey_id = int(hotkey_id)
        self.on_hotkey = on_hotkey
        self.hwnd = int(hwnd or 0)
        self.on_focus_existing = on_focus_existing
        self.on_quit_instance = on_quit_instance
        self.taskbar_created_msg = int(taskbar_created_msg or 0)
        self.on_work_area_changed = on_work_area_changed
        self.on_taskbar_created = on_taskbar_created

    def process_win_msg(self, hwnd: int, message: int, w_param: int) -> bool:
        if message == WM_HOTKEY and int(w_param) == self.hotkey_id:
            if self.hwnd == 0 or int(hwnd) == self.hwnd:
                self.on_hotkey()
                return True
        if message == WM_FOCUS_EXISTING and self.on_focus_existing is not None:
            if self.hwnd == 0 or int(hwnd) == self.hwnd:
                self.on_focus_existing()
                return True
        if message == WM_QUIT_INSTANCE and self.on_quit_instance is not None:
            if self.hwnd == 0 or int(hwnd) == self.hwnd:
                self.on_quit_instance()
                return True
        if message == WM_SETTINGCHANGE and int(w_param) == SPI_SETWORKAREA and self.on_work_area_changed is not None:
            self.on_work_area_changed()
            return False  # Do not consume so Qt also updates QScreen.availableGeometry
        if self.taskbar_created_msg and message == self.taskbar_created_msg and self.on_taskbar_created is not None:
            self.on_taskbar_created()
            return False
        return False

    def nativeEventFilter(self, event_type: QByteArray | bytes, message: Any) -> tuple[bool, int]:
        if sys.platform != "win32":
            return False, 0
        if bytes(event_type) != b"windows_generic_MSG":
            return False, 0
        try:
            msg = ctypes.wintypes.MSG.from_address(int(message))
            handled = self.process_win_msg(int(msg.hWnd or 0), int(msg.message), int(msg.wParam or 0))
            return handled, 0
        except Exception:
            return False, 0


class GlobalHotkeyManager(QObject):
    """Registers Ctrl+Shift+J via Win32 RegisterHotKey without any polling threads."""

    hotkey_triggered = Signal()
    focus_existing_requested = Signal()
    quit_instance_requested = Signal()
    work_area_changed = Signal()
    taskbar_created = Signal()
    registration_failed = Signal(str)

    def __init__(
        self,
        hotkey_id: int = DEFAULT_HOTKEY_ID,
        modifiers: int = DEFAULT_MODIFIERS,
        vk: int = DEFAULT_VK,
        user32: Any = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.hotkey_id = int(hotkey_id)
        self.modifiers = int(modifiers)
        self.vk = int(vk)
        self._user32 = user32
        self.hwnd: int = 0
        self.registered: bool = False
        self.native_filter: HotkeyNativeFilter | None = None
        self._installed_app: Any = None

    def _api(self) -> Any:
        return self._user32 if self._user32 is not None else _default_user32()

    def start(self, app: Any = None) -> bool:
        """Create hidden message-only window, call RegisterHotKey, and install native filter."""
        api = self._api()
        if api is None:
            return False

        if not self.hwnd:
            self.hwnd = create_message_only_hwnd(api)

        tb_msg = register_taskbar_created_msg(api)
        self.native_filter = HotkeyNativeFilter(
            hotkey_id=self.hotkey_id,
            on_hotkey=self.hotkey_triggered.emit,
            hwnd=self.hwnd,
            on_focus_existing=self.focus_existing_requested.emit,
            on_quit_instance=self.quit_instance_requested.emit,
            taskbar_created_msg=tb_msg,
            on_work_area_changed=self.work_area_changed.emit,
            on_taskbar_created=self.taskbar_created.emit,
        )
        if app is not None:
            app.installNativeEventFilter(self.native_filter)
            self._installed_app = app

        try:
            ok = bool(api.RegisterHotKey(int(self.hwnd), self.hotkey_id, self.modifiers, self.vk))
        except Exception as exc:
            ok = False
            msg = f"Ctrl+Shift+J registration exception: {exc}"
            log.warning(msg)
            self.registration_failed.emit(msg)
            return False

        self.registered = ok
        if not ok:
            msg = "Could not register Ctrl+Shift+J (already in use by another app)."
            log.warning(msg)
            self.registration_failed.emit(msg)
        return ok

    def stop(self) -> None:
        """UnregisterHotKey, remove native filter, and destroy hidden hwnd."""
        api = self._api()
        if api is not None and self.registered:
            try:
                api.UnregisterHotKey(int(self.hwnd), self.hotkey_id)
            except Exception as exc:
                log.debug("UnregisterHotKey error: %s", exc)
        self.registered = False

        if self._installed_app is not None and self.native_filter is not None:
            try:
                self._installed_app.removeNativeEventFilter(self.native_filter)
            except Exception:
                pass
        self._installed_app = None

        if api is not None and self.hwnd:
            try:
                api.DestroyWindow(int(self.hwnd))
            except Exception:
                pass
        self.hwnd = 0


def signal_existing_instance(window_name: str = "JimmyDesktopHotkeyHost", user32: Any = None) -> bool:
    """Find an existing instance's message-only window and post WM_FOCUS_EXISTING."""
    api = user32 or _default_user32()
    if api is None:
        return False
    try:
        hwnd = api.FindWindowExW(ctypes.wintypes.HWND(HWND_MESSAGE), None, "Static", window_name)
        if hwnd:
            api.PostMessageW(int(hwnd), WM_FOCUS_EXISTING, 0, 0)
            return True
    except Exception:
        pass
    return False


def signal_quit_existing_instance(
    hwnd: int = 0,
    window_name: str = "JimmyDesktopHotkeyHost",
    user32: Any = None,
) -> bool:
    """Ask a running older Jimmy Desktop instance to quit cleanly via WM_QUIT_INSTANCE."""
    api = user32 or _default_user32()
    if api is None:
        return False
    try:
        target = int(hwnd or 0)
        if not target:
            target = int(api.FindWindowExW(ctypes.wintypes.HWND(HWND_MESSAGE), None, "Static", window_name) or 0)
        if target:
            api.PostMessageW(target, WM_QUIT_INSTANCE, 0, 0)
            return True
    except Exception:
        pass
    return False
