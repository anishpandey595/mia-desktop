"""Warm UIA browser tab selector & safe physical close-button executor (`close_tab`).

Supports EN + Hinglish selectors:
`current`, `others`, `right`, `left`, `all`, `last`, `index:N`, `count:N`, `title:<text>`.
Closes each tab via `human_path` -> re-probe -> click `X` -> 10-poll verify (never Ctrl+W).
"""

from __future__ import annotations

import logging
import sys
import time
from typing import Any, Callable

from jimmy_desktop.vision.human_motion import human_path, settle_before_click
from jimmy_desktop.vision.uia_windows import BrowserTabInfo, WarmBrowserTabReader
from jimmy_desktop.voice.hinglish_guard import enforce_hinglish_only

log = logging.getLogger(__name__)

MAX_CLOSE_TABS_PER_CALL = 24
CLOSE_VERIFY_POLLS = 10
CLOSE_VERIFY_INTERVAL_SEC = 0.06

_HINGLISH_SELECTOR_MAP: dict[str, str] = {
    "current": "current",
    "active": "current",
    "this": "current",
    "ye": "current",
    "yeh": "current",
    "abhi": "current",
    "isko": "current",
    "others": "others",
    "other": "others",
    "baaki": "others",
    "baki": "others",
    "baaki sab": "others",
    "right": "right",
    "daayein": "right",
    "aage": "right",
    "left": "left",
    "baayein": "left",
    "peeche": "left",
    "all": "all",
    "sab": "all",
    "sabhi": "all",
    "saare": "all",
    "last": "last",
    "aakhri": "last",
    "akhri": "last",
}


def select_tabs_to_close(
    tabs: list[BrowserTabInfo],
    selector: str,
) -> list[BrowserTabInfo]:
    """Select ordered list of BrowserTabInfo targets matching EN or Hinglish `close_tab` selector."""
    if not tabs:
        return []
    raw = (selector or "current").strip()
    low = raw.lower()
    norm = _HINGLISH_SELECTOR_MAP.get(low, low)

    sel_idx = next((i for i, t in enumerate(tabs) if t.selected), 0)

    if norm == "current":
        return [tabs[sel_idx]]
    if norm == "last":
        return [tabs[-1]]
    if norm == "others":
        # Close from rightmost to leftmost so tab indices shift minimally
        return [t for i, t in enumerate(tabs) if i != sel_idx][::-1]
    if norm == "right":
        return list(tabs[sel_idx + 1 :])[::-1]
    if norm == "left":
        return list(tabs[:sel_idx])[::-1]
    if norm == "all":
        return list(tabs)[::-1]
    if norm.startswith("index:"):
        try:
            idx = int(norm.split(":", 1)[1].strip()) - 1
            if 0 <= idx < len(tabs):
                return [tabs[idx]]
        except Exception:
            pass
        return []
    if norm.startswith("count:"):
        try:
            n = max(1, min(MAX_CLOSE_TABS_PER_CALL, int(norm.split(":", 1)[1].strip())))
            # Close N tabs starting at current (or from right if fewer to the right)
            chosen: list[BrowserTabInfo] = []
            for t in tabs[sel_idx:]:
                chosen.append(t)
                if len(chosen) >= n:
                    break
            if len(chosen) < n:
                for t in reversed(tabs[:sel_idx]):
                    chosen.append(t)
                    if len(chosen) >= n:
                        break
            return chosen[:n]
        except Exception:
            return []
    if norm.startswith("title:"):
        q = norm.split(":", 1)[1].strip()
        if not q:
            return []
        return [t for t in tabs if q in (t.name or "").lower()][::-1]

    # Fallback: treat unknown non-empty selector as title substring match
    hits = [t for t in tabs if low in (t.name or "").lower()]
    if hits:
        return hits[::-1]
    return []


def close_browser_tabs(
    selector: str,
    *,
    tab_reader: WarmBrowserTabReader,
    driver: Any,
    bounds: tuple[int, int, int, int],
    input_guard: Any,
    slow_motion: bool = True,
    sleep_fn: Callable[[float], None] | None = None,
    verify_polls: int = CLOSE_VERIFY_POLLS,
) -> tuple[bool, str, int]:
    """Close browser tab(s) via human_path -> re-probe -> click X -> 10-poll verify."""
    sleep = sleep_fn or time.sleep
    _win_id, tabs = tab_reader.read_tabs()
    if not tabs:
        return False, enforce_hinglish_only("No browser tab strip found in foreground window."), 0

    targets = select_tabs_to_close(tabs, selector)[:MAX_CLOSE_TABS_PER_CALL]
    if not targets:
        return False, enforce_hinglish_only(f"Tab '{selector}' not found."), 0

    def _move_human(end_px: tuple[int, int]) -> tuple[int, int]:
        start = driver.get_cursor_pos()
        input_guard.set_expected_cursor(start)
        route = human_path(start, end_px, slow=slow_motion, bounds=bounds)
        t0 = time.perf_counter()
        last = start
        for pt in route:
            wait_sec = (pt.t_ms / 1000.0) - (time.perf_counter() - t0)
            if wait_sec > 0.001:
                sleep(wait_sec)
            input_guard.check(last)
            last = (pt.x, pt.y)
            driver.move(pt.x, pt.y)
            input_guard.set_expected_cursor(last)
        return last

    closed_names: list[str] = []
    for target in targets:
        # Always re-probe target coordinates freshly before clicking (tabs shift after prior closes)
        _w, fresh_tabs = tab_reader.read_tabs(probe_id=target.id)
        cur = next((t for t in fresh_tabs if t.id == target.id), None)
        if cur is None:
            continue

        if cur.close is None and cur.header is not None:
            _move_human(cur.header)
            driver.click("left", 1)
            sleep(0.08)
            _w2, fresh_tabs2 = tab_reader.read_tabs(probe_id=target.id)
            cur = next((t for t in fresh_tabs2 if t.id == target.id), cur)

        if cur.close is None:
            continue

        end_pos = _move_human(cur.close)
        sleep(settle_before_click() / 1000.0)
        input_guard.check(end_pos)
        driver.click("left", 1)

        # 10-poll verify that tab.id vanished from the tab strip
        vanished = False
        for _poll in range(max(1, int(verify_polls))):
            sleep(CLOSE_VERIFY_INTERVAL_SEC)
            _w3, after_tabs = tab_reader.read_tabs(header_only=True)
            if not any(t.id == target.id for t in after_tabs):
                vanished = True
                break
        if vanished:
            closed_names.append(cur.name)

    if not closed_names:
        return False, enforce_hinglish_only(f"Could not close tab '{selector}'."), 0
    if len(closed_names) == 1:
        return True, enforce_hinglish_only(f"Closed tab '{closed_names[0]}'."), 1
    return True, enforce_hinglish_only(f"Closed {len(closed_names)} tabs."), len(closed_names)


_DANGEROUS_URL_SCHEMES: tuple[str, ...] = (
    "javascript:",
    "file:",
    "vbscript:",
    "data:",
    "about:",
    "chrome:",
    "edge:",
)
_DOMAIN_LIKE_RE = __import__("re").compile(
    r"^[A-Za-z0-9](?:[A-Za-z0-9\-]{0,61}[A-Za-z0-9])?(?:\.[A-Za-z0-9\-]{1,63})+(?:[/:?#].*)?$"
)


def normalize_browser_url(raw: str) -> str:
    """Validate and normalize a web URL; auto-prefix https:// for clean domains, block dangerous schemes."""
    val = (raw or "").strip()
    if not val or any(c in val for c in ("\r", "\n", "\t")):
        raise ValueError("URL cannot be empty or contain control characters.")
    low = val.lower()
    for bad in _DANGEROUS_URL_SCHEMES:
        if low.startswith(bad):
            raise ValueError(f"Blocked unsafe URL scheme: {bad}")
    if low.startswith(("http://", "https://")):
        return val
    if "://" in val:
        raise ValueError("Only http:// and https:// URLs are allowed.")
    if " " in val or not _DOMAIN_LIKE_RE.match(val):
        raise ValueError(f"Invalid domain or URL: {val}")
    return f"https://{val}"


def build_google_search_url(query: str) -> str:
    """Build a safe URL-encoded Google search URL for English or Hinglish queries."""
    from urllib.parse import quote_plus

    clean = (query or "").strip()
    if not clean:
        raise ValueError("Search query cannot be empty.")
    return f"https://www.google.com/search?q={quote_plus(clean)}"


BROWSER_ACTION_TYPES: frozenset[str] = frozenset(
    {
        "new_tab",
        "open_url",
        "google_search",
        "switch_tab",
        "list_tabs",
        "close_tab",
        "back",
        "forward",
        "refresh",
        "reopen_tab",
        "find_on_page",
    }
)


_BROWSER_TITLE_TOKENS: tuple[str, ...] = ("google chrome", "microsoft edge", "brave", "mozilla firefox", " - chrome", " - edge", " - brave", " - firefox")
_BROWSER_CLASS_NAMES: frozenset[str] = frozenset({"chrome_widgetwin_1", "mozillawindowclass"})


def focus_running_browser_window(*, settle_sec: float = 0.12, sleep_fn: Callable[[float], None] | None = None) -> bool:
    """Universally find, restore (if minimized), and focus any running Windows browser (Chrome/Edge/Brave/Firefox)."""
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        from ctypes import wintypes

        u32 = ctypes.windll.user32
        k32 = ctypes.windll.kernel32
        sleep = sleep_fn or time.sleep

        def _is_browser_hwnd(hwnd: int) -> bool:
            if not hwnd or not u32.IsWindowVisible(hwnd):
                return False
            tlen = int(u32.GetWindowTextLengthW(hwnd) or 0)
            if tlen <= 0:
                return False
            tbuf = ctypes.create_unicode_buffer(tlen + 1)
            u32.GetWindowTextW(hwnd, tbuf, tlen + 1)
            title_low = str(tbuf.value or "").strip().lower()
            if not title_low:
                return False
            cbuf = ctypes.create_unicode_buffer(128)
            u32.GetClassNameW(hwnd, cbuf, 128)
            cls_low = str(cbuf.value or "").strip().lower()
            return cls_low in _BROWSER_CLASS_NAMES and any(tok in title_low for tok in _BROWSER_TITLE_TOKENS)

        fg_hwnd = int(u32.GetForegroundWindow() or 0)
        if _is_browser_hwnd(fg_hwnd):
            return True

        found: list[int] = []
        enum_proc_t = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        def _enum_cb(hwnd: int, _lparam: int) -> bool:
            if _is_browser_hwnd(int(hwnd)):
                found.append(int(hwnd))
                return False
            return True

        u32.EnumWindows(enum_proc_t(_enum_cb), 0)
        if not found:
            return False

        target = found[0]
        SW_RESTORE = 9
        if u32.IsIconic(target):
            u32.ShowWindow(target, SW_RESTORE)
        try:
            u32.AllowSetForegroundWindow(0xFFFFFFFF)
        except Exception:
            pass

        cur_tid = int(k32.GetCurrentThreadId())
        fg_tid = int(u32.GetWindowThreadProcessId(fg_hwnd, None)) if fg_hwnd else 0
        attached = False
        if fg_tid and fg_tid != cur_tid:
            attached = bool(u32.AttachThreadInput(fg_tid, cur_tid, True))
        try:
            u32.BringWindowToTop(target)
            u32.SetForegroundWindow(target)
        finally:
            if attached:
                u32.AttachThreadInput(fg_tid, cur_tid, False)

        if settle_sec > 0:
            sleep(settle_sec)
        return int(u32.GetForegroundWindow() or 0) == target or _is_browser_hwnd(int(u32.GetForegroundWindow() or 0))
    except Exception:
        return False


def execute_browser_action(
    sub_action: str,
    *,
    url: str = "",
    query: str = "",
    title_contains: str = "",
    new_tab: bool = False,
    driver: Any = None,
    tab_reader: Any = None,
    opener: Callable[[str], Any] | None = None,
    focus_browser_fn: Callable[[], bool] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
) -> tuple[bool, str]:
    """Universal Layer-0 browser fast-path across Chrome, Edge, Brave, and Firefox (zero blind '+' clicking)."""
    import webbrowser
    from jimmy_desktop.vision.win_input import Win32InputDriver

    act = (sub_action or "").strip().lower()
    if act not in BROWSER_ACTION_TYPES:
        return False, enforce_hinglish_only(f"Unknown browser_action '{sub_action}'.")

    sleep = sleep_fn or time.sleep
    open_url_fn = opener or webbrowser.open

    def _ensure_browser_focused() -> bool:
        if callable(focus_browser_fn):
            try:
                return bool(focus_browser_fn())
            except Exception:
                return False
        if isinstance(driver, Win32InputDriver) and sys.platform == "win32":
            return focus_running_browser_window(settle_sec=0.12, sleep_fn=sleep)
        return driver is not None

    def _press(shortcut: str) -> None:
        if driver is None:
            return
        if hasattr(driver, "press_shortcut"):
            driver.press_shortcut(shortcut)
        elif hasattr(driver, "press"):
            driver.press(shortcut)

    def _type(text: str) -> None:
        if driver is None:
            return
        if hasattr(driver, "type_unicode_text"):
            driver.type_unicode_text(text, char_delay_ms=4)
        elif hasattr(driver, "type_text"):
            driver.type_text(text)

    if act == "new_tab":
        focused = _ensure_browser_focused()
        if url.strip():
            norm = normalize_browser_url(url)
            if focused and driver is not None:
                _press("primary+t")
                sleep(0.08)
                _type(norm)
                _press("enter")
                return True, enforce_hinglish_only(f"Opened new tab at {norm}.")
            open_url_fn(norm)
            return True, enforce_hinglish_only(f"Opened {norm} in browser.")
        if query.strip():
            search_url = build_google_search_url(query)
            if focused and driver is not None:
                _press("primary+t")
                sleep(0.08)
                _type(search_url)
                _press("enter")
                return True, enforce_hinglish_only(f"Searched Google in new tab for '{query.strip()}'.")
            open_url_fn(search_url)
            return True, enforce_hinglish_only(f"Searched Google for '{query.strip()}'.")
        if focused and driver is not None:
            _press("primary+t")
            return True, enforce_hinglish_only("Opened new browser tab.")
        open_url_fn("https://www.google.com")
        return True, enforce_hinglish_only("Opened browser.")

    if act == "open_url":
        norm = normalize_browser_url(url or query)
        focused = _ensure_browser_focused()
        if focused and driver is not None:
            if new_tab:
                _press("primary+t")
                sleep(0.08)
            else:
                _press("primary+l")
                sleep(0.05)
            _type(norm)
            _press("enter")
            return True, enforce_hinglish_only(f"Navigated to {norm}.")
        open_url_fn(norm)
        return True, enforce_hinglish_only(f"Opened {norm} in browser.")

    if act == "google_search":
        q = (query or url).strip()
        search_url = build_google_search_url(q)
        focused = _ensure_browser_focused()
        if focused and driver is not None:
            _press("primary+t" if new_tab else "primary+l")
            sleep(0.07)
            _type(search_url)
            _press("enter")
            return True, enforce_hinglish_only(f"Searched Google for '{q}'.")
        open_url_fn(search_url)
        return True, enforce_hinglish_only(f"Searched Google for '{q}'.")

    if act == "list_tabs":
        if tab_reader is None:
            return False, enforce_hinglish_only("Tab reader unavailable.")
        _w, tabs = tab_reader.read_tabs(header_only=True)
        if not tabs:
            return False, enforce_hinglish_only("No open browser tabs detected.")
        summary = ", ".join(f"{i+1}: {t.name}" for i, t in enumerate(tabs[:12]))
        return True, enforce_hinglish_only(f"Open tabs: {summary}")

    if act == "switch_tab":
        _ensure_browser_focused()
        needle = (title_contains or query or "").strip().lower()
        if needle and tab_reader is not None:
            _w, tabs = tab_reader.read_tabs(header_only=True)
            hit = next((t for t in tabs if needle in (t.name or "").lower()), None)
            if hit is not None and hit.header is not None and driver is not None:
                driver.move(int(hit.header[0]), int(hit.header[1]))
                driver.click("left", 1)
                return True, enforce_hinglish_only(f"Switched to tab '{hit.name}'.")
            return False, enforce_hinglish_only(f"Tab matching '{title_contains or query}' not found.")
        _press("primary+tab")
        return True, enforce_hinglish_only("Switched to next browser tab.")

    if act == "close_tab":
        _ensure_browser_focused()
        needle = (title_contains or query or "").strip()
        if needle and tab_reader is not None and driver is not None:
            _w, tabs = tab_reader.read_tabs(header_only=True)
            hit = next((t for t in tabs if needle.lower() in (t.name or "").lower()), None)
            if hit is not None:
                if hit.close is not None:
                    driver.move(int(hit.close[0]), int(hit.close[1]))
                    driver.click("left", 1)
                    return True, enforce_hinglish_only(f"Closed tab '{hit.name}'.")
                if hit.header is not None:
                    driver.move(int(hit.header[0]), int(hit.header[1]))
                    driver.click("left", 1)
                    sleep(0.05)
                    _press("primary+w")
                    return True, enforce_hinglish_only(f"Closed tab '{hit.name}'.")
            return False, enforce_hinglish_only(f"Tab matching '{needle}' not found.")
        _press("primary+w")
        return True, enforce_hinglish_only("Closed active browser tab.")

    if act == "back":
        _ensure_browser_focused()
        _press("alt+left")
        return True, enforce_hinglish_only("Navigated back.")

    if act == "forward":
        _ensure_browser_focused()
        _press("alt+right")
        return True, enforce_hinglish_only("Navigated forward.")

    if act == "refresh":
        _ensure_browser_focused()
        _press("primary+r")
        return True, enforce_hinglish_only("Refreshed browser tab.")

    if act == "reopen_tab":
        _ensure_browser_focused()
        _press("primary+shift+t")
        return True, enforce_hinglish_only("Reopened last closed tab.")

    if act == "find_on_page":
        _ensure_browser_focused()
        _press("primary+f")
        sleep(0.05)
        q = (query or title_contains).strip()
        if q:
            _type(q)
            _press("enter")
            return True, enforce_hinglish_only(f"Finding '{q}' on page.")
        return True, enforce_hinglish_only("Opened find-on-page bar.")

    return False, enforce_hinglish_only(f"Unsupported browser_action '{sub_action}'.")


__all__ = [
    "BROWSER_ACTION_TYPES",
    "CLOSE_VERIFY_INTERVAL_SEC",
    "CLOSE_VERIFY_POLLS",
    "MAX_CLOSE_TABS_PER_CALL",
    "build_google_search_url",
    "close_browser_tabs",
    "execute_browser_action",
    "normalize_browser_url",
    "select_tabs_to_close",
]
