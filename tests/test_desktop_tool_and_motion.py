"""Phase 3 tests: unified desktop tool schema/validator, human mouse physics, and Win32InputDriver + InputGuard (hardware-safe)."""

from __future__ import annotations

import math
import random

import pytest

from jimmy_desktop.vision.desktop_tool import (
    DESKTOP_ACTIONS,
    DESKTOP_EFFECTS,
    DESKTOP_TOOL_DEFINITION,
    DesktopToolValidationError,
    MAX_DESKTOP_STEPS,
    desktop_as_text,
    normalize_shortcut,
    validate_steps,
)
from jimmy_desktop.vision.human_motion import (
    duration_ms,
    human_path,
    minimum_jerk,
    settle_before_click,
    wheel_path,
)
from jimmy_desktop.vision.win_input import (
    IGNORED_TAKEOVER_VKS,
    InputGuard,
    KEYEVENTF_EXTENDEDKEY,
    KEYEVENTF_KEYUP,
    KEYEVENTF_UNICODE,
    UserTakeoverError,
    Win32InputDriver,
    WindowChangedError,
    pointer_threshold_px,
)


def test_desktop_tool_schema_and_actions() -> None:
    assert DESKTOP_TOOL_DEFINITION["name"] == "desktop"
    for act in (
        "open",
        "focus",
        "close_window",
        "minimize_window",
        "maximize_window",
        "restore_window",
        "snap_left",
        "snap_right",
        "close_tab",
        "move",
        "click",
        "double_click",
        "right_click",
        "scroll",
        "press",
        "type",
        "save_screenshot",
        "wait",
        "youtube_search",
        "google_search",
    ):
        assert act in DESKTOP_ACTIONS
    assert set(DESKTOP_EFFECTS) == {"none", "pay", "delete", "run", "send", "move", "agree"}


def test_validate_steps_bounds_step_cap_and_required_effect() -> None:
    with pytest.raises(DesktopToolValidationError):
        validate_steps([])

    # > 8 steps rejected
    too_many = [{"action": "wait", "ms": 100, "effect": "none"} for _ in range(MAX_DESKTOP_STEPS + 1)]
    with pytest.raises(DesktopToolValidationError):
        validate_steps(too_many)

    # Missing effect rejected
    with pytest.raises(DesktopToolValidationError):
        validate_steps([{"action": "click", "x": 100, "y": 200}])

    # Out-of-bounds coordinates (outside 0..1000) rejected
    with pytest.raises(DesktopToolValidationError):
        validate_steps([{"action": "click", "x": 1001, "y": 500, "effect": "none"}])
    with pytest.raises(DesktopToolValidationError):
        validate_steps([{"action": "click", "x": -1, "y": 500, "effect": "none"}])

    # Valid normalized click passes
    steps = validate_steps([{"action": "click", "x": 500, "y": 250, "target": "Connect", "effect": "none"}])
    assert len(steps) == 1
    assert steps[0]["x"] == 500.0
    assert steps[0]["y"] == 250.0
    assert steps[0]["target"] == "Connect"


def test_validate_steps_shortcuts_and_browser_ctrl_w_conversion() -> None:
    assert normalize_shortcut("Ctrl+L") == "primary+l"
    assert normalize_shortcut("Win+D") == "meta+d"
    assert normalize_shortcut("Esc") == "escape"

    # Browser ctrl+w / primary+w is converted safely into close_tab
    converted = validate_steps(
        [{"action": "press", "text": "ctrl+w", "effect": "none"}],
        foreground_app="chrome.exe",
    )
    assert len(converted) == 1
    assert converted[0]["action"] == "close_tab"

    # close_tab must run alone (not mixed into a multi-step batch)
    with pytest.raises(DesktopToolValidationError):
        validate_steps(
            [
                {"action": "close_tab", "effect": "none"},
                {"action": "wait", "ms": 100, "effect": "none"},
            ]
        )

    # Disallowed shortcut rejected
    with pytest.raises(DesktopToolValidationError):
        validate_steps([{"action": "press", "text": "ctrl+alt+del", "effect": "run"}])


def test_desktop_as_text_detector() -> None:
    assert desktop_as_text('{"steps": [{"action": "click", "x": 100, "y": 200, "effect": "none"}]}') is True
    assert desktop_as_text('<tool_call>desktop({"action": "open"})</tool_call>') is True
    assert desktop_as_text("```json\n{\"action\": \"click\", \"x\": 10}\n```") is True
    assert desktop_as_text("Haan bilkul, main Chrome khol deti hoon!") is False
    assert desktop_as_text("") is False


def test_human_motion_minimum_jerk_fitts_bezier_overshoot_and_wheel() -> None:
    assert minimum_jerk(0.0) == 0.0
    assert minimum_jerk(1.0) == 1.0
    assert abs(minimum_jerk(0.5) - 0.5) < 1e-6

    # Fitts's law clamps
    assert 170 <= duration_ms(50, slow=True) <= 900
    assert 120 <= duration_ms(50, slow=False) <= 700
    assert duration_ms(800, slow=True) > duration_ms(50, slow=True)

    # Long move (> 240px) produces smooth curved trajectory ending at exact target within bounds
    rng = random.Random(42)
    bounds = (0, 0, 1920, 1080)
    pts = human_path((100, 100), (900, 600), slow=True, bounds=bounds, rng=rng)
    assert len(pts) > 10
    assert (pts[-1].x, pts[-1].y) == (900, 600)
    assert all(0 <= p.x < 1920 and 0 <= p.y < 1080 for p in pts)
    # Curve should not be a collinear straight line
    max_perp = 0.0
    dx, dy = 800.0, 500.0
    norm = math.hypot(dx, dy)
    for p in pts:
        perp = abs((p.x - 100.0) * dy - (p.y - 100.0) * dx) / norm
        max_perp = max(max_perp, perp)
    assert max_perp > 2.0

    # Pre-click settle in [45, 100] ms
    for seed in range(20):
        ms = settle_before_click(random.Random(seed))
        assert 45 <= ms <= 100

    # Wheel path preserves integer 120-unit detents, max 16 steps
    w_small = wheel_path(360)
    assert sum(s.dy for s in w_small) == 360
    assert all(abs(s.dy) % 120 == 0 for s in w_small)
    w_huge = wheel_path(-10000)
    assert len(w_huge) <= 16
    assert all(s.dy < 0 and abs(s.dy) % 120 == 0 for s in w_huge)


def test_input_guard_takeover_thresholds_and_ignored_vks() -> None:
    assert pointer_threshold_px("sensitive") == 5
    assert pointer_threshold_px("standard") == 10
    assert pointer_threshold_px("controller") == 16

    # Latched media/gamepad VK (0xB3, 0xC3..0xDA) MUST be ignored
    assert 0xB3 in IGNORED_TAKEOVER_VKS
    assert 0xC3 in IGNORED_TAKEOVER_VKS
    assert 0xDA in IGNORED_TAKEOVER_VKS

    guard_media = InputGuard(
        mode="standard",
        cursor_pos_fn=lambda: (100, 100),
        key_state_fn=lambda vk: 0x8000 if vk in (0xB3, 0xC5) else 0,
        idle_ms_fn=lambda: 10,
    )
    assert guard_media.check((100, 100)) == (100, 100)

    # Cursor drift past sensitive threshold (5px) triggers UserTakeoverError
    guard_drift = InputGuard(
        mode="sensitive",
        cursor_pos_fn=lambda: (108, 100),
        key_state_fn=lambda _vk: 0,
        idle_ms_fn=lambda: 10,
    )
    with pytest.raises(UserTakeoverError, match="Paused"):
        guard_drift.check((100, 100))

    # Physical key press while active triggers UserTakeoverError
    guard_key = InputGuard(
        mode="standard",
        cursor_pos_fn=lambda: (100, 100),
        key_state_fn=lambda vk: 0x8000 if vk == 0x41 else 0,
        idle_ms_fn=lambda: 50,
    )
    with pytest.raises(UserTakeoverError, match="Paused"):
        guard_key.check((100, 100))

    # Stale latched key with >1500ms idle does NOT falsely trigger takeover
    guard_idle = InputGuard(
        mode="standard",
        cursor_pos_fn=lambda: (100, 100),
        key_state_fn=lambda vk: 0x8000 if vk == 0x41 else 0,
        idle_ms_fn=lambda: 2500,
    )
    assert guard_idle.check((100, 100)) == (100, 100)


def test_win32_driver_extendedkey_and_unicode_15ms_without_real_input() -> None:
    sent_inputs: list[tuple[int, int, int]] = []
    sleeps: list[float] = []

    def _fake_send(inp) -> int:
        ki = inp.union.ki
        sent_inputs.append((int(ki.wVk), int(ki.wScan), int(ki.dwFlags)))
        return 1

    hwnd_box = [4242]
    driver = Win32InputDriver(
        set_cursor_fn=lambda _x, _y: True,
        get_cursor_fn=lambda: (10, 10),
        mouse_event_fn=lambda _f, _d: None,
        send_input_fn=_fake_send,
        foreground_hwnd_fn=lambda: hwnd_box[0],
        sleep_fn=lambda sec: sleeps.append(sec),
    )

    # Extended key (PageDown / Right arrow) MUST carry KEYEVENTF_EXTENDEDKEY
    driver.press_shortcut("pagedown")
    assert len(sent_inputs) == 2
    assert sent_inputs[0][2] & KEYEVENTF_EXTENDEDKEY
    assert sent_inputs[1][2] & (KEYEVENTF_EXTENDEDKEY | KEYEVENTF_KEYUP)

    # Unicode typing sends KEYEVENTF_UNICODE one codepoint at a time with 15ms/char delay
    sent_inputs.clear()
    sleeps.clear()
    guard = InputGuard(cursor_pos_fn=lambda: (10, 10), key_state_fn=lambda _v: 0, idle_ms_fn=lambda: 0)
    driver.type_unicode_text("Hi!", guard=guard)
    assert len(sent_inputs) == 6  # 3 chars x (down + up)
    assert all(flags & KEYEVENTF_UNICODE for _, _, flags in sent_inputs)
    assert len(sleeps) == 3
    assert all(abs(s - 0.015) < 1e-6 for s in sleeps)

    # Foreground window switch mid-typing raises WindowChangedError immediately
    def _switch_hwnd(_sec: float) -> None:
        hwnd_box[0] = 9999

    driver_switch = Win32InputDriver(
        set_cursor_fn=lambda _x, _y: True,
        get_cursor_fn=lambda: (10, 10),
        mouse_event_fn=lambda _f, _d: None,
        send_input_fn=_fake_send,
        foreground_hwnd_fn=lambda: hwnd_box[0],
        sleep_fn=_switch_hwnd,
    )
    hwnd_box[0] = 4242
    with pytest.raises(WindowChangedError):
        driver_switch.type_unicode_text("hello", guard=guard)
