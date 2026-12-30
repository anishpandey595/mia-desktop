"""Hardware-safe unit tests for VisionOverlay, drag_to_edge() fallback & warm browser tabs."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jimmy_desktop.ui.vision_overlay import (
    CLICK_PULSE_DURATION_MS,
    VisionOverlayController,
)
from jimmy_desktop.vision.browser_tabs import close_browser_tabs, select_tabs_to_close
from jimmy_desktop.vision.uia_windows import BrowserTabInfo, UIAControl, UIASnapshot
from jimmy_desktop.vision.win_input import InputGuard, Win32InputDriver
from jimmy_desktop.vision.window_control import (
    HTCAPTION,
    Win32WindowBackend,
    WindowInfo,
    drag_to_edge,
    fittedPlacement,
)


def test_vision_overlay_click_pulse_and_annotations() -> None:
    assert CLICK_PULSE_DURATION_MS == 240

    overlay = VisionOverlayController(bounds_fn=lambda: (0, 0, 1920, 1080))
    overlay.show_click_pulse(500, 300)
    assert overlay.last_pulse == (500, 300, 240)
    overlay.add_box(100, 100, 200, 50, text="Search")
    overlay.add_line(100, 100, 300, 300)
    overlay.add_label(500, 500, "Here")
    assert len(overlay.annotations) == 3
    overlay.clear_overlay()
    assert len(overlay.annotations) == 0


def test_window_fitted_placement_and_drag_to_edge_fallback() -> None:
    assert fittedPlacement((0, 0, 960, 1040), (0, 0, 960, 1040), tolerance_px=20) is True
    assert fittedPlacement((15, 10, 955, 1030), (0, 0, 960, 1040), tolerance_px=20) is True
    assert fittedPlacement((120, 0, 960, 1040), (0, 0, 960, 1040), tolerance_px=20) is False

    moves: list[tuple[int, int]] = []
    mouse_ev: list[int] = []
    cur_pos = [300, 100]

    def _set_cur(x: int, y: int) -> bool:
        cur_pos[0], cur_pos[1] = x, y
        moves.append((x, y))
        return True

    drv = Win32InputDriver(
        set_cursor_fn=_set_cur,
        get_cursor_fn=lambda: (cur_pos[0], cur_pos[1]),
        mouse_event_fn=lambda fl, _d: mouse_ev.append(fl),
        sleep_fn=lambda _s: None,
    )
    guard = InputGuard(
        cursor_pos_fn=lambda: (cur_pos[0], cur_pos[1]),
        key_state_fn=lambda _vk: 0,
        idle_ms_fn=lambda: 0,
    )

    class _MockU32:
        def GetWindowRect(self, _hwnd: int, rect_ref: Any) -> bool:
            r = rect_ref._obj
            r.left, r.top, r.right, r.bottom = 200, 100, 1000, 700
            return True

        def nchittest(self, _hwnd: int, _x: int, _y: int) -> int:
            return HTCAPTION

    be = Win32WindowBackend(user32=_MockU32(), sleep_fn=lambda _s: None)
    ok = drag_to_edge(1234, "left", (0, 0, 1920, 1040), backend=be, driver=drv, input_guard=guard, steps=12)
    assert ok is True
    assert len(moves) == 13  # 1 initial caption move + 12 drag steps
    assert moves[-1][0] == 2  # landed at left work edge + 2px
    assert len(mouse_ev) == 2  # LEFTDOWN then LEFTUP


def test_browser_tabs_selectors_and_10_poll_close_verify() -> None:
    tabs = [
        BrowserTabInfo(id="t1", name="Google", selected=False, header=(100, 20), close=(180, 20)),
        BrowserTabInfo(id="t2", name="YouTube - Lofi", selected=True, header=(300, 20), close=(380, 20)),
        BrowserTabInfo(id="t3", name="GitHub", selected=False, header=(500, 20), close=(580, 20)),
        BrowserTabInfo(id="t4", name="Gmail", selected=False, header=(700, 20), close=(780, 20)),
    ]
    assert [t.id for t in select_tabs_to_close(tabs, "current")] == ["t2"]
    assert [t.id for t in select_tabs_to_close(tabs, "last")] == ["t4"]
    assert [t.id for t in select_tabs_to_close(tabs, "others")] == ["t4", "t3", "t1"]
    assert [t.id for t in select_tabs_to_close(tabs, "baaki")] == ["t4", "t3", "t1"]
    assert [t.id for t in select_tabs_to_close(tabs, "right")] == ["t4", "t3"]
    assert [t.id for t in select_tabs_to_close(tabs, "left")] == ["t1"]
    assert [t.id for t in select_tabs_to_close(tabs, "all")] == ["t4", "t3", "t2", "t1"]
    assert [t.id for t in select_tabs_to_close(tabs, "index:3")] == ["t3"]
    assert [t.id for t in select_tabs_to_close(tabs, "count:2")] == ["t2", "t3"]
    assert [t.id for t in select_tabs_to_close(tabs, "title:youtube")] == ["t2"]

    # Verify close_browser_tabs moves, clicks X, and polls until tab vanishes
    live_tabs = list(tabs)
    clicks: list[tuple[int, int]] = []
    cur_pos = [50, 50]

    class _FakeReader:
        def read_tabs(self, *, probe_id: str = "", header_only: bool = False):
            return "w_chrome", list(live_tabs)

    def _on_click(_fl: int, _d: int) -> None:
        # Remove whichever tab's close X is under cur_pos
        for t in list(live_tabs):
            if t.close and abs(t.close[0] - cur_pos[0]) <= 4 and abs(t.close[1] - cur_pos[1]) <= 4:
                clicks.append(t.close)
                live_tabs.remove(t)
                break

    drv = Win32InputDriver(
        set_cursor_fn=lambda x, y: (cur_pos.__setitem__(0, x), cur_pos.__setitem__(1, y), True)[2],
        get_cursor_fn=lambda: (cur_pos[0], cur_pos[1]),
        mouse_event_fn=_on_click,
        sleep_fn=lambda _s: None,
    )
    guard = InputGuard(
        cursor_pos_fn=lambda: (cur_pos[0], cur_pos[1]),
        key_state_fn=lambda _vk: 0,
        idle_ms_fn=lambda: 0,
    )
    ok, msg, count = close_browser_tabs(
        "title:youtube",
        tab_reader=_FakeReader(),  # type: ignore[arg-type]
        driver=drv,
        bounds=(0, 0, 1920, 1080),
        input_guard=guard,
        slow_motion=False,
        sleep_fn=lambda _s: None,
    )
    assert ok is True
    assert count == 1
    assert "YouTube - Lofi" in msg
    assert all(t.id != "t2" for t in live_tabs)


def test_browser_action_new_tab_uses_press_shortcut_and_launches_when_no_browser() -> None:
    """execute_browser_action('new_tab') must call Win32InputDriver.press_shortcut('primary+t') when focused,
    and fall back to opening the default browser when no browser window is running."""
    from jimmy_desktop.vision.browser_tabs import execute_browser_action

    pressed: list[str] = []
    typed: list[str] = []

    class _Win32LikeDriver:
        def press_shortcut(self, chord: str) -> str:
            pressed.append(chord)
            return chord

        def type_unicode_text(self, text: str, **_kw) -> int:
            typed.append(text)
            return len(text)

    # Case 1: browser is running and focused -> sends Ctrl+T via press_shortcut
    ok1, msg1 = execute_browser_action(
        "new_tab",
        driver=_Win32LikeDriver(),
        focus_browser_fn=lambda: True,
        sleep_fn=lambda _s: None,
    )
    assert ok1 is True
    assert pressed == ["primary+t"]
    assert "new browser tab" in msg1.lower()

    # Case 2: no browser running -> launches default browser via opener instead of silently doing nothing
    opened_urls: list[str] = []
    ok2, _msg2 = execute_browser_action(
        "new_tab",
        driver=_Win32LikeDriver(),
        focus_browser_fn=lambda: False,
        opener=opened_urls.append,
        sleep_fn=lambda _s: None,
    )
    assert ok2 is True
    assert opened_urls == ["https://www.google.com"]


def test_desktop_tool_accepts_new_tab_action_alias() -> None:
    from jimmy_desktop.vision.desktop_tool import validate_steps

    steps = validate_steps([{"action": "new_tab", "effect": "none"}])
    assert steps[0]["action"] == "browser_action"
    assert steps[0]["sub_action"] == "new_tab"
