"""Native Win32 #32770 Save/Open dialog automation, user-folder file tracking & Gmail compose.

Pure Python stdlib + ctypes (`user32.dll`, `kernel32.dll`). Zero new pip dependencies.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import io
import logging
import os
import re
import sys
import time
import webbrowser
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote

from jimmy_desktop.voice.hinglish_guard import enforce_hinglish_only

log = logging.getLogger(__name__)

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

WM_SETTEXT = 0x000C
WM_GETTEXT = 0x000D
WM_GETTEXTLENGTH = 0x000E
BM_CLICK = 0x00F5

IDOK = 1
FILENAME_EDIT_IDS: tuple[int, ...] = (1148, 1152)

KNOWN_BROWSER_EXES: frozenset[str] = frozenset(
    {
        "chrome.exe",
        "msedge.exe",
        "firefox.exe",
        "brave.exe",
        "opera.exe",
        "vivaldi.exe",
        "chrome",
        "msedge",
        "firefox",
        "brave",
        "opera",
        "vivaldi",
    }
)

_WINDOWS_RESERVED_NAMES: frozenset[str] = frozenset(
    {
        "con",
        "prn",
        "aux",
        "nul",
        *(f"com{i}" for i in range(1, 10)),
        *(f"lpt{i}" for i in range(1, 10)),
    }
)
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")
_BAD_FILENAME_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_OVERWRITE_HINT_RE = re.compile(r"\b(?:confirm\s+save\s+as|already\s+exists|replace|overwrite)\b", re.IGNORECASE)

# Official Windows KNOWNFOLDERID GUIDs (supports OneDrive redirection & non-C: profiles dynamically)
_KNOWN_FOLDER_GUIDS: dict[str, str] = {
    "desktop": "{B4BFCC3A-DB2C-424C-B029-7FE99A87C641}",
    "documents": "{FDD39AD0-238F-46AF-ADB4-6C85480369C7}",
    "downloads": "{374DE290-123F-4565-9164-39C4925E467B}",
    "pictures": "{33E28130-4E1E-4676-835A-98395C3BC3BB}",
    "music": "{4BD8D571-6D19-48D3-BE97-422220080E43}",
    "videos": "{18989B1D-99B5-455B-841C-AB7C74E4DDFC}",
}


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_uint32),
        ("Data2", ctypes.c_uint16),
        ("Data3", ctypes.c_uint16),
        ("Data4", ctypes.c_ubyte * 8),
    ]


def _guid_from_string(guid_str: str) -> _GUID:
    import uuid

    u = uuid.UUID(guid_str)
    data4 = (ctypes.c_ubyte * 8)(*u.bytes[8:])
    return _GUID(u.time_low, u.time_mid, u.time_hi_version, data4)


def _win32_sh_get_known_folder(guid_str: str) -> str | None:
    """Resolve a Windows KNOWNFOLDERID via shell32.SHGetKnownFolderPath (follows OneDrive redirects)."""
    if sys.platform != "win32":
        return None
    try:
        shell32 = ctypes.windll.shell32
        ole32 = ctypes.windll.ole32
        guid = _guid_from_string(guid_str)
        ptr = ctypes.c_wchar_p()
        hr = int(shell32.SHGetKnownFolderPath(ctypes.byref(guid), 0, None, ctypes.byref(ptr)))
        if hr == 0 and ptr.value:
            val = str(ptr.value)
            ole32.CoTaskMemFree(ptr)
            return val
        if ptr:
            ole32.CoTaskMemFree(ptr)
    except Exception:
        pass
    return None


def resolve_known_folder(
    folder_name: str = "desktop",
    *,
    sh_get_known_folder_fn: Callable[[str], str | None] | None = None,
    home: Path | None = None,
) -> Path:
    """Dynamically resolve a Windows user known folder for ANY user, drive, or OneDrive redirect."""
    key = (folder_name or "desktop").strip().lower()
    aliases = {
        "docs": "documents",
        "my documents": "documents",
        "pics": "pictures",
        "my pictures": "pictures",
        "profile": "home",
        "user": "home",
    }
    key = aliases.get(key, key)
    base_home = Path(home) if home is not None else Path.home()
    if key == "home":
        return base_home

    guid = _KNOWN_FOLDER_GUIDS.get(key)
    if guid:
        resolver = sh_get_known_folder_fn or _win32_sh_get_known_folder
        try:
            resolved = resolver(guid)
            if resolved and str(resolved).strip():
                return Path(str(resolved).strip())
        except Exception:
            pass
        fallback_names = {
            "desktop": "Desktop",
            "documents": "Documents",
            "downloads": "Downloads",
            "pictures": "Pictures",
            "music": "Music",
            "videos": "Videos",
        }
        return base_home / fallback_names[key]

    return base_home / "Desktop"


def sanitize_save_filename(raw: str) -> str:
    """Sanitize a Save As filename: reject path traversal/reserved names and strip illegal Windows chars."""
    txt = (raw or "").strip()
    if not txt:
        raise ValueError("Filename cannot be empty.")
    if ".." in txt or "/" in txt or "\\" in txt:
        raise ValueError("Path traversal or directory separators are not allowed in filename.")
    cleaned = _BAD_FILENAME_CHARS_RE.sub("", txt).strip().rstrip(". ")
    if not cleaned or cleaned in (".", ".."):
        raise ValueError("Filename contains no valid characters.")
    stem = cleaned.split(".", 1)[0].strip().lower()
    if stem in _WINDOWS_RESERVED_NAMES:
        raise ValueError(f"Reserved Windows filename not allowed: {cleaned}")
    if len(cleaned) > 180:
        cleaned = cleaned[:180].rstrip(". ")
    return cleaned


@dataclass(frozen=True)
class DialogInfo:
    hwnd: int
    class_name: str
    title: str
    owner_pid: int
    owner_exe: str


def file_identity_stamp(path: Path) -> str:
    """Return `dev:ino:size:mtime_ns:ctime_ns` identity stamp for an existing regular file."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"File not found: {p.name}")
    st = p.stat()
    return f"{st.st_dev}:{st.st_ino}:{st.st_size}:{st.st_mtime_ns}:{st.st_ctime_ns}"


def sanitize_basename(raw: str) -> str:
    """Validate and return a strict single-segment basename (no `..`, no paths, no reserved names)."""
    name = (raw or "").strip()
    if not name:
        raise ValueError("Filename cannot be empty.")
    if ".." in name or "/" in name or "\\" in name or ":" in name:
        raise ValueError("Filename must be a plain basename without paths or '..'.")
    if _BAD_FILENAME_CHARS_RE.search(name):
        raise ValueError("Filename contains invalid Windows characters.")
    if name in (".", "..") or name.endswith(".") or name.endswith(" "):
        raise ValueError("Invalid filename.")
    stem = name.split(".", 1)[0].strip().lower()
    if stem in _WINDOWS_RESERVED_NAMES:
        raise ValueError(f"Reserved Windows filename not allowed: {name}")
    if len(name) > 180:
        raise ValueError("Filename is too long.")
    return name


def validate_email(raw: str) -> str:
    """Validate a single recipient email address."""
    email = (raw or "").strip()
    if not email or len(email) > 254 or any(c in email for c in ("\r", "\n", "\t", " ")):
        raise ValueError("Invalid email address.")
    if not _EMAIL_RE.match(email):
        raise ValueError(f"Invalid email format: {email}")
    return email


def default_user_folders(home: Path | None = None) -> tuple[Path, ...]:
    base = Path(home) if home is not None else Path.home()
    return (
        base / "Desktop",
        base / "Documents",
        base / "Downloads",
        base / "Pictures" / "Mia",
        base / "Pictures",
    )


def is_within_user_folders(path: Path, roots: tuple[Path, ...]) -> bool:
    """Return True iff resolved `path` is strictly inside one of the allowed user folders."""
    try:
        resolved = Path(path).resolve()
    except Exception:
        return False
    low_str = str(resolved).lower()
    for forbidden in ("\\windows\\", "\\system32\\", "\\program files\\", "\\program files (x86)\\"):
        if forbidden in low_str:
            return False
    for root in roots:
        try:
            r = Path(root).resolve()
            if resolved == r or r in resolved.parents:
                return True
        except Exception:
            continue
    return False


def _get_exe_name_for_pid(pid: int) -> str:
    if sys.platform != "win32" or pid <= 0:
        return ""
    try:
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, int(pid))
        if not h:
            return ""
        try:
            n = wt.DWORD(512)
            buf = ctypes.create_unicode_buffer(n.value)
            if k32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(n)):
                return os.path.basename(buf.value).lower()
        finally:
            k32.CloseHandle(h)
    except Exception:
        pass
    return ""


class Win32DialogBackend:
    """Win32 ctypes (`user32.dll`) backend for `#32770` Save/Open dialogs with injectable test hooks."""

    def __init__(
        self,
        *,
        get_dialog_fn: Callable[[], DialogInfo | None] | None = None,
        find_edit_fn: Callable[[int], int] | None = None,
        set_text_fn: Callable[[int, str], bool] | None = None,
        get_text_fn: Callable[[int], str] | None = None,
        click_button_fn: Callable[[int, int], bool] | None = None,
        is_open_fn: Callable[[int], bool] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        clock_fn: Callable[[], float] | None = None,
    ) -> None:
        self._get_dialog_fn = get_dialog_fn
        self._find_edit_fn = find_edit_fn
        self._set_text_fn = set_text_fn
        self._get_text_fn = get_text_fn
        self._click_button_fn = click_button_fn
        self._is_open_fn = is_open_fn
        self._sleep = sleep_fn or time.sleep
        self._clock = clock_fn or time.monotonic

    def get_foreground_dialog(self) -> DialogInfo | None:
        if self._get_dialog_fn is not None:
            return self._get_dialog_fn()
        if sys.platform != "win32":
            return None
        u32 = ctypes.windll.user32
        hwnd = int(u32.GetForegroundWindow() or 0)
        if not hwnd:
            return None
        cls_buf = ctypes.create_unicode_buffer(128)
        u32.GetClassNameW(hwnd, cls_buf, 128)
        cls_name = cls_buf.value or ""
        tlen = int(u32.GetWindowTextLengthW(hwnd) or 0)
        tbuf = ctypes.create_unicode_buffer(max(1, tlen + 1))
        if tlen > 0:
            u32.GetWindowTextW(hwnd, tbuf, tlen + 1)
        pid_val = wt.DWORD(0)
        u32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid_val))
        pid = int(pid_val.value)
        return DialogInfo(
            hwnd=hwnd,
            class_name=cls_name,
            title=tbuf.value or "",
            owner_pid=pid,
            owner_exe=_get_exe_name_for_pid(pid),
        )

    def find_filename_edit(self, dialog_hwnd: int) -> int:
        if self._find_edit_fn is not None:
            return int(self._find_edit_fn(dialog_hwnd))
        if sys.platform != "win32" or not dialog_hwnd:
            return 0
        u32 = ctypes.windll.user32

        def _unwrap_to_edit(ctrl_hwnd: int) -> int:
            if not ctrl_hwnd:
                return 0
            cbuf = ctypes.create_unicode_buffer(64)
            u32.GetClassNameW(ctrl_hwnd, cbuf, 64)
            if cbuf.value.lower() == "edit":
                return ctrl_hwnd
            # ComboBoxEx32 -> ComboBox -> Edit
            child = int(u32.FindWindowExW(ctrl_hwnd, 0, "ComboBox", None) or 0)
            if child:
                ed = int(u32.FindWindowExW(child, 0, "Edit", None) or 0)
                if ed:
                    return ed
            ed2 = int(u32.FindWindowExW(ctrl_hwnd, 0, "Edit", None) or 0)
            return ed2 or ctrl_hwnd

        for ctrl_id in FILENAME_EDIT_IDS:
            h = int(u32.GetDlgItem(int(dialog_hwnd), int(ctrl_id)) or 0)
            if h:
                return _unwrap_to_edit(h)

        # Fallback: walk direct/nested children via EnumChildWindows for ID 1148 or 1152
        found = [0]
        cb_type = ctypes.WINFUNCTYPE(ctypes.c_bool, wt.HWND, wt.LPARAM)

        def _enum_cb(ch: int, _lp: int) -> bool:
            cid = int(u32.GetDlgCtrlID(ch) or 0)
            if cid in FILENAME_EDIT_IDS:
                found[0] = _unwrap_to_edit(int(ch))
                return False
            return True

        try:
            u32.EnumChildWindows(int(dialog_hwnd), cb_type(_enum_cb), 0)
        except Exception:
            pass
        return found[0]

    def set_text(self, edit_hwnd: int, text: str) -> bool:
        if self._set_text_fn is not None:
            return bool(self._set_text_fn(edit_hwnd, text))
        if sys.platform != "win32" or not edit_hwnd:
            return False
        u32 = ctypes.windll.user32
        buf = ctypes.create_unicode_buffer(text)
        return bool(u32.SendMessageW(int(edit_hwnd), WM_SETTEXT, 0, ctypes.addressof(buf)))

    def get_text(self, edit_hwnd: int) -> str:
        if self._get_text_fn is not None:
            return str(self._get_text_fn(edit_hwnd) or "")
        if sys.platform != "win32" or not edit_hwnd:
            return ""
        u32 = ctypes.windll.user32
        length = int(u32.SendMessageW(int(edit_hwnd), WM_GETTEXTLENGTH, 0, 0) or 0)
        if length <= 0:
            return ""
        buf = ctypes.create_unicode_buffer(length + 1)
        u32.SendMessageW(int(edit_hwnd), WM_GETTEXT, length + 1, ctypes.addressof(buf))
        return str(buf.value or "")

    def click_button(self, dialog_hwnd: int, btn_id: int = IDOK) -> bool:
        if self._click_button_fn is not None:
            return bool(self._click_button_fn(dialog_hwnd, btn_id))
        if sys.platform != "win32" or not dialog_hwnd:
            return False
        u32 = ctypes.windll.user32
        btn = int(u32.GetDlgItem(int(dialog_hwnd), int(btn_id)) or 0)
        if not btn:
            return False
        u32.SendMessageW(btn, BM_CLICK, 0, 0)
        return True

    def is_dialog_open(self, dialog_hwnd: int) -> bool:
        if self._is_open_fn is not None:
            return bool(self._is_open_fn(dialog_hwnd))
        if sys.platform != "win32" or not dialog_hwnd:
            return False
        u32 = ctypes.windll.user32
        return bool(u32.IsWindow(int(dialog_hwnd)) and u32.IsWindowVisible(int(dialog_hwnd)))


class TaskFiles:
    """Tracks `current_file` + identity stamp and automates user-folder file ops, Gmail & `#32770` dialogs."""

    def __init__(
        self,
        *,
        home_dir: Path | None = None,
        user_folders: tuple[Path, ...] | None = None,
        dialog_backend: Win32DialogBackend | None = None,
    ) -> None:
        self._home = Path(home_dir) if home_dir is not None else Path.home()
        self._user_folders = tuple(Path(p) for p in user_folders) if user_folders is not None else default_user_folders(self._home)
        self._dialog = dialog_backend or Win32DialogBackend()
        self.current_file: Path | None = None
        self.current_stamp: str = ""

    @property
    def current_filename(self) -> str:
        return self.current_file.name if self.current_file is not None else ""

    def set_current_file(self, path: Path) -> str:
        p = Path(path).resolve()
        if not is_within_user_folders(p, self._user_folders):
            raise PermissionError("Refused: file is outside allowed user folders.")
        stamp = file_identity_stamp(p)
        self.current_file = p
        self.current_stamp = stamp
        return stamp

    def verify_current_file(self) -> tuple[bool, str]:
        if self.current_file is None:
            return False, "No file selected yet."
        if not self.current_file.is_file():
            return False, f"Tracked file '{self.current_file.name}' no longer exists."
        cur_stamp = file_identity_stamp(self.current_file)
        if self.current_stamp and cur_stamp != self.current_stamp:
            return False, f"Tracked file '{self.current_file.name}' changed since selection."
        return True, cur_stamp

    def _resolve_folder_hint(self, folder: str | None) -> Path:
        hint = (folder or "").strip().lower()
        mapping = {
            "desktop": self._home / "Desktop",
            "documents": self._home / "Documents",
            "downloads": self._home / "Downloads",
            "pictures": self._home / "Pictures" / "Mia",
        }
        target = mapping.get(hint, self._home / "Pictures" / "Mia")
        if not is_within_user_folders(target, self._user_folders):
            target = self._user_folders[0]
        target.mkdir(parents=True, exist_ok=True)
        return target

    def save_screenshot(
        self,
        image_or_png_bytes: Any,
        *,
        folder: str | None = None,
        filename: str | None = None,
    ) -> Path:
        """Save a verified PNG screenshot into Pictures/Mia (or desktop/documents/downloads) and track it."""
        if isinstance(image_or_png_bytes, (bytes, bytearray)):
            png_bytes = bytes(image_or_png_bytes)
        elif hasattr(image_or_png_bytes, "save"):
            buf = io.BytesIO()
            image_or_png_bytes.save(buf, format="PNG")
            png_bytes = buf.getvalue()
        else:
            raise ValueError("Unsupported screenshot payload.")

        if not png_bytes.startswith(PNG_MAGIC):
            raise ValueError("Screenshot data failed PNG magic header verification.")

        target_dir = self._resolve_folder_hint(folder)
        fname = sanitize_basename(filename) if filename else f"mia_screenshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        if not fname.lower().endswith(".png"):
            fname += ".png"
        out_path = target_dir / fname
        out_path.write_bytes(png_bytes)
        self.set_current_file(out_path)
        return out_path

    def select_file(
        self,
        basename: str | None = None,
        *,
        qt_picker_fn: Callable[[], str | None] | None = None,
    ) -> Path:
        """Select a file by strict basename inside user folders (or via Qt picker) and stamp it."""
        if basename is None or not str(basename).strip():
            if qt_picker_fn is None:
                raise ValueError("Provide a filename or Qt file picker.")
            picked = qt_picker_fn()
            if not picked:
                raise FileNotFoundError("File selection cancelled.")
            p = Path(picked).resolve()
            if not p.is_file() or not is_within_user_folders(p, self._user_folders):
                raise PermissionError("Selected file must be inside allowed user folders.")
            self.set_current_file(p)
            return p

        clean_name = sanitize_basename(basename)
        low_target = clean_name.lower()
        matches: list[Path] = []
        for root in self._user_folders:
            if not root.is_dir():
                continue
            try:
                for entry in root.iterdir():
                    if entry.is_file() and entry.name.lower() == low_target:
                        matches.append(entry)
            except Exception:
                continue
        if not matches:
            raise FileNotFoundError(f"File '{clean_name}' not found in user folders.")
        matches.sort(key=lambda p: p.stat().st_mtime_ns, reverse=True)
        chosen = matches[0]
        self.set_current_file(chosen)
        return chosen

    def rename_file(self, target_name: str, source_name: str | None = None) -> Path:
        """Safely rename a file inside user folders only (refuses overwrites and system paths)."""
        new_base = sanitize_basename(target_name)
        if source_name is not None and str(source_name).strip():
            src = self.select_file(source_name)
        elif self.current_file is not None:
            src = self.current_file
        else:
            raise FileNotFoundError("No source file specified or tracked for rename.")

        src_resolved = src.resolve()
        if not src_resolved.is_file() or not is_within_user_folders(src_resolved, self._user_folders):
            raise PermissionError("Refused: source file is outside allowed user folders.")

        dst = (src_resolved.parent / new_base).resolve()
        if not is_within_user_folders(dst, self._user_folders):
            raise PermissionError("Refused: destination is outside allowed user folders.")
        if dst.exists():
            raise FileExistsError(f"Refused overwrite: '{new_base}' already exists.")

        src_resolved.rename(dst)
        self.set_current_file(dst)
        return dst

    @staticmethod
    def gmail_compose(
        email: str,
        *,
        subject: str | None = None,
        body: str | None = None,
        opener: Callable[[str], Any] | None = None,
    ) -> str:
        """Validate recipient email and open Gmail compose URL in default browser."""
        clean_email = validate_email(email)
        url = f"https://mail.google.com/mail/?view=cm&fs=1&to={quote(clean_email, safe='')}"
        if subject:
            url += f"&su={quote(str(subject), safe='')}"
        if body:
            url += f"&body={quote(str(body), safe='')}"
        fn = opener or webbrowser.open
        fn(url)
        return url

    def attach_file(
        self,
        *,
        dialog_backend: Win32DialogBackend | None = None,
        timeout_sec: float = 2.0,
    ) -> tuple[bool, str]:
        """Automate browser `#32770` Open dialog to attach `current_file` with readback verify & 2s dismiss poll."""
        be = dialog_backend or self._dialog
        dlg = be.get_foreground_dialog()
        if dlg is None or dlg.class_name != "#32770":
            return False, enforce_hinglish_only("File picker (#32770) dialog open nahi mila.")
        if (dlg.owner_exe or "").strip().lower() not in KNOWN_BROWSER_EXES:
            return False, enforce_hinglish_only("Refused: file dialog known browser ka nahi hai.")

        ok_file, stamp_or_err = self.verify_current_file()
        if not ok_file or self.current_file is None:
            return False, enforce_hinglish_only(stamp_or_err)

        edit_hwnd = be.find_filename_edit(dlg.hwnd)
        if not edit_hwnd:
            return False, enforce_hinglish_only("Dialog mein filename field nahi mila.")

        full_path = str(self.current_file)
        if not be.set_text(edit_hwnd, full_path):
            return False, enforce_hinglish_only("Filename field set nahi ho paaya.")
        readback = be.get_text(edit_hwnd)
        if readback != full_path:
            return False, enforce_hinglish_only("Filename readback mismatch; attach cancelled.")

        if not be.click_button(dlg.hwnd, IDOK):
            return False, enforce_hinglish_only("Open button click nahi ho paaya.")

        deadline = be._clock() + max(0.1, float(timeout_sec))
        while be._clock() < deadline:
            if not be.is_dialog_open(dlg.hwnd):
                return True, enforce_hinglish_only(f"Attached '{self.current_file.name}'!")
            be._sleep(0.05)

        return False, enforce_hinglish_only("Attach dialog 2s mein band nahi hua; please check prompt.")

    def save_dialog(
        self,
        filename: str,
        *,
        folder: str | None = None,
        dialog_backend: Win32DialogBackend | None = None,
        sh_get_known_folder_fn: Callable[[str], str | None] | None = None,
        timeout_sec: float = 1.5,
    ) -> tuple[bool, str]:
        """Automate `#32770` Save As dialog with dynamic known-folder path, readback verify & overwrite detection."""
        be = dialog_backend or self._dialog
        dlg = be.get_foreground_dialog()
        if dlg is None or dlg.class_name != "#32770":
            return False, enforce_hinglish_only("Save As (#32770) dialog open nahi mila.")

        clean_name = sanitize_save_filename(filename)
        if folder and str(folder).strip():
            target_dir = resolve_known_folder(
                str(folder).strip(),
                sh_get_known_folder_fn=sh_get_known_folder_fn,
                home=self._home,
            )
            payload_text = str(target_dir / clean_name)
        else:
            payload_text = clean_name

        edit_hwnd = be.find_filename_edit(dlg.hwnd)
        if not edit_hwnd:
            return False, enforce_hinglish_only("Save dialog mein filename box nahi mila.")

        if not be.set_text(edit_hwnd, payload_text):
            return False, enforce_hinglish_only("Save filename set nahi ho paaya.")
        readback = be.get_text(edit_hwnd)
        if readback != payload_text:
            return False, enforce_hinglish_only("Save filename readback mismatch; cancelled.")

        if not be.click_button(dlg.hwnd, IDOK):
            return False, enforce_hinglish_only("Save button click nahi ho paaya.")

        deadline = be._clock() + max(0.1, float(timeout_sec))
        while be._clock() < deadline:
            if not be.is_dialog_open(dlg.hwnd):
                # Best-effort update current_file if saved inside user folders
                try:
                    self.select_file(clean_name)
                except Exception:
                    pass
                return True, enforce_hinglish_only(f"Saved '{clean_name}'!")
            cur_dlg = be.get_foreground_dialog()
            if cur_dlg is not None and cur_dlg.hwnd != dlg.hwnd and _OVERWRITE_HINT_RE.search(cur_dlg.title or ""):
                return False, enforce_hinglish_only(
                    f"Overwrite confirmation dialog appeared for '{clean_name}'. Inspect screenshot before confirming."
                )
            be._sleep(0.05)

        return False, enforce_hinglish_only(
            f"Save dialog did not close for '{clean_name}' (possible overwrite prompt)."
        )


__all__ = [
    "BM_CLICK",
    "DialogInfo",
    "FILENAME_EDIT_IDS",
    "IDOK",
    "KNOWN_BROWSER_EXES",
    "PNG_MAGIC",
    "TaskFiles",
    "WM_GETTEXT",
    "WM_GETTEXTLENGTH",
    "WM_SETTEXT",
    "Win32DialogBackend",
    "default_user_folders",
    "file_identity_stamp",
    "is_within_user_folders",
    "resolve_known_folder",
    "sanitize_basename",
    "sanitize_save_filename",
    "validate_email",
]
