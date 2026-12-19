"""Warm UIA browser tab selector & safe physical close-button executor (`close_tab`).

Supports EN + Hinglish selectors:
`current`, `others`, `right`, `left`, `all`, `last`, `index:N`, `count:N`, `title:<text>`.
Closes each tab via `human_path` -> re-probe -> click `X` -> 10-poll verify (never Ctrl+W).
"""

from __future__ import annotations

import logging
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


__all__ = [
    "CLOSE_VERIFY_INTERVAL_SEC",
    "CLOSE_VERIFY_POLLS",
    "MAX_CLOSE_TABS_PER_CALL",
    "close_browser_tabs",
    "select_tabs_to_close",
]
