"""Tests for Win32 window_control.py, Hinglish quick-command router, multi-clause splitter & quick actions."""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jimmy_desktop.brain.local_replies import is_action_intent
from jimmy_desktop.brain.router import (
    LocalIntentRouter,
    build_safe_search_url,
    split_multi_clause,
)
from jimmy_desktop.system.quick_actions import (
    QuickActionResult,
    execute_desktop_quick_action,
    open_or_focus_app,
    open_safe_url,
)
from jimmy_desktop.vision.window_control import (
    SC_CLOSE,
    SW_MAXIMIZE,
    SW_MINIMIZE,
    SW_RESTORE,
    WM_SYSCOMMAND,
    Win32WindowBackend,
    WindowInfo,
    close_window,
    compute_snap_rect,
    focus_window,
    interpolate_rect,
    maximize_window,
    minimize_window,
    restore_window,
    smoothstep,
    snap_left,
    snap_right,
)
from jimmy_desktop.voice.hinglish_guard import contains_devanagari


# ==============================================================================
# 1. Pure Math: Smoothstep & Snap Placement
# ==============================================================================
def test_smoothstep_and_snap_placement_math() -> None:
    assert smoothstep(-0.5) == 0.0
    assert smoothstep(0.0) == 0.0
    assert smoothstep(0.5) == pytest.approx(0.5)
    assert smoothstep(1.0) == 1.0
    assert smoothstep(1.5) == 1.0
    vals = [smoothstep(i / 10.0) for i in range(11)]
    assert vals == sorted(vals)

    # Taskbar-adjusted rcWork (e.g., 1920x1040 work area above 40px taskbar)
    work = (0, 0, 1920, 1040)
    assert compute_snap_rect("left", work) == (0, 0, 960, 1040)
    assert compute_snap_rect("right", work) == (960, 0, 960, 1040)

    # Secondary monitor offset work area
    work2 = (1920, 40, 3200, 1080)
    assert compute_snap_rect("left", work2) == (1920, 40, 640, 1040)
    assert compute_snap_rect("right", work2) == (2560, 40, 640, 1040)

    start = (100, 120, 800, 600)
    target = (0, 0, 960, 1040)
    assert interpolate_rect(start, target, 0.0) == start
    assert interpolate_rect(start, target, 1.0) == target
    mid = interpolate_rect(start, target, 0.5)
    assert mid == (50, 60, 880, 820)


# ==============================================================================
# 2. Mocked Win32 user32 Dispatch Tests
# ==============================================================================
class _MockUser32:
    def __init__(self, windows: list[WindowInfo], foreground_hwnd: int = 0) -> None:
        self._windows = list(windows)
        self._by_hwnd = {w.hwnd: w for w in windows}
        self._fg = foreground_hwnd
        self.posted: list[tuple[int, int, int, int]] = []
        self.shown: list[tuple[int, int]] = []
        self.focused: list[int] = []
        self.pos_calls: list[tuple[int, int, int, int, int, int]] = []
        self.iconic_set: set[int] = set()
        self.zoomed_set: set[int] = set()
        self.rects: dict[int, tuple[int, int, int, int]] = {
            w.hwnd: (100, 100, 900, 700) for w in windows
        }
        self.work_area: tuple[int, int, int, int] = (0, 0, 1920, 1040)

    def list_windows(self) -> list[WindowInfo]:
        return list(self._windows)

    def GetForegroundWindow(self) -> int:
        return self._fg

    def GetWindowThreadProcessId(self, hwnd: int, pid_ptr: Any) -> int:
        w = self._by_hwnd.get(hwnd)
        if w is not None:
            pid_ptr._obj.value = w.pid
        return 1

    def IsWindowVisible(self, hwnd: int) -> bool:
        return hwnd in self._by_hwnd

    def GetWindowTextLengthW(self, hwnd: int) -> int:
        w = self._by_hwnd.get(hwnd)
        return len(w.title) if w else 0

    def GetWindowTextW(self, hwnd: int, buf: Any, _n: int) -> int:
        w = self._by_hwnd.get(hwnd)
        if w:
            buf.value = w.title
            return len(w.title)
        return 0

    def PostMessageW(self, hwnd: int, msg: int, wparam: int, lparam: int) -> int:
        self.posted.append((hwnd, msg, wparam, lparam))
        return 1

    def ShowWindow(self, hwnd: int, cmd: int) -> int:
        self.shown.append((hwnd, cmd))
        if cmd == SW_RESTORE:
            self.iconic_set.discard(hwnd)
            self.zoomed_set.discard(hwnd)
        elif cmd == SW_MINIMIZE:
            self.iconic_set.add(hwnd)
        elif cmd == SW_MAXIMIZE:
            self.zoomed_set.add(hwnd)
        return 1

    def IsIconic(self, hwnd: int) -> bool:
        return hwnd in self.iconic_set

    def IsZoomed(self, hwnd: int) -> bool:
        return hwnd in self.zoomed_set

    def SetForegroundWindow(self, hwnd: int) -> int:
        self.focused.append(hwnd)
        self._fg = hwnd
        return 1

    def GetWindowRect(self, hwnd: int, rect_ptr: Any) -> int:
        r = self.rects.get(hwnd)
        if not r:
            return 0
        rect_ptr._obj.left, rect_ptr._obj.top, rect_ptr._obj.right, rect_ptr._obj.bottom = r
        return 1

    def MonitorFromWindow(self, _hwnd: int, _flags: int) -> int:
        return 77

    def GetMonitorInfoW(self, _hmon: int, mi_ptr: Any) -> int:
        l, t, r, b = self.work_area
        mi_ptr._obj.rcWork.left = l
        mi_ptr._obj.rcWork.top = t
        mi_ptr._obj.rcWork.right = r
        mi_ptr._obj.rcWork.bottom = b
        return 1

    def SetWindowPos(self, hwnd: int, _after: int, x: int, y: int, w: int, h: int, flags: int) -> int:
        self.pos_calls.append((hwnd, x, y, w, h, flags))
        self.rects[hwnd] = (x, y, x + w, y + h)
        return 1


def _make_mock_backend() -> tuple[Win32WindowBackend, _MockUser32]:
    own_pid = 9999
    wins = [
        WindowInfo(hwnd=10, title="Yuki Desktop Overlay", pid=own_pid, exe_name="python"),
        WindowInfo(hwnd=101, title="YouTube - Google Chrome", pid=2001, exe_name="chrome"),
        WindowInfo(hwnd=102, title="notes.txt - Notepad", pid=2002, exe_name="notepad"),
        WindowInfo(hwnd=103, title="jimmy-desktop - Visual Studio Code", pid=2003, exe_name="code"),
    ]
    u32 = _MockUser32(wins, foreground_hwnd=101)
    now = [0.0]

    def _sleep(sec: float) -> None:
        now[0] += sec

    be = Win32WindowBackend(
        user32=u32,
        own_pid=own_pid,
        exe_resolver=lambda pid: {2001: "chrome", 2002: "notepad", 2003: "code"}.get(pid, ""),
        sleep_fn=_sleep,
        clock_fn=lambda: now[0],
    )
    return be, u32


def test_window_control_close_dispatches_sc_close_and_skips_own_pid() -> None:
    be, u32 = _make_mock_backend()
    # Yuki's own window must never be enumerated
    listed = be.enumerate_windows()
    assert all(w.pid != 9999 for w in listed)

    res = close_window("chrome", backend=be)
    assert res.ok is True
    assert res.matched_title == "YouTube - Google Chrome"
    assert not contains_devanagari(res.message)
    assert u32.posted == [(101, WM_SYSCOMMAND, SC_CLOSE, 0)]


def test_window_control_min_max_restore_focus_and_animated_snap() -> None:
    be, u32 = _make_mock_backend()

    r_min = minimize_window("notepad", backend=be)
    assert r_min.ok and (102, SW_MINIMIZE) in u32.shown

    # Focus restores iconic window then brings to foreground
    r_foc = focus_window("notepad", backend=be)
    assert r_foc.ok
    assert (102, SW_RESTORE) in u32.shown
    assert 102 in u32.focused

    r_max = maximize_window("chrome", backend=be)
    assert r_max.ok and (101, SW_MAXIMIZE) in u32.shown

    # Snap left restores maximized Chrome and smoothly animates SetWindowPos over 160ms
    r_left = snap_left("chrome", duration_ms=160, backend=be)
    assert r_left.ok
    assert not contains_devanagari(r_left.message)
    assert len(u32.pos_calls) >= 5, "Expected multi-frame smoothstep animation"
    assert u32.pos_calls[-1][:5] == (101, 0, 0, 960, 1040)

    u32.pos_calls.clear()
    # Notepad (102) was brought to foreground above, so 'active' targets 102
    r_right = snap_right("active", duration_ms=160, backend=be)
    assert r_right.ok
    assert u32.pos_calls[-1][:5] == (102, 960, 0, 960, 1040)

    r_res = restore_window("vscode", backend=be)
    assert r_res.ok and (103, SW_RESTORE) in u32.shown


# ==============================================================================
# 3. Hinglish Quick-Command & Multi-Clause Router
# ==============================================================================
@pytest.mark.parametrize(
    "phrase,expected_intent,expected_subset",
    [
        ("Chrome band kar de", "window_close", {"target": "chrome"}),
        ("Notepad close karo", "window_close", {"target": "notepad"}),
        ("close window", "window_close", {"target": "active"}),
        ("Is window ko left side mein laga do", "window_snap", {"side": "left", "target": "active"}),
        ("Is window ko right side mein laga do", "window_snap", {"side": "right", "target": "active"}),
        ("isko left mein snap karo", "window_snap", {"side": "left", "target": "active"}),
        ("Chrome ko right side mein laga do", "window_snap", {"side": "right", "target": "chrome"}),
        ("Window minimize karo", "window_minimize", {"target": "active"}),
        ("Window maximize karo", "window_maximize", {"target": "active"}),
        ("Chrome kholo", "open_app", {"app": "chrome", "exe": "chrome.exe"}),
        ("Notepad kholo", "open_app", {"app": "notepad", "exe": "notepad.exe"}),
        ("Calculator kholo", "open_app", {"app": "calculator", "exe": "calc.exe"}),
        ("VS Code kholo", "open_app", {"app": "vs code", "exe": "code.exe"}),
        ("Settings kholo", "open_app", {"app": "settings", "exe": "ms-settings:"}),
        ("YouTube par lofi chalao", "web_search", {"site": "youtube", "query": "lofi"}),
        ("Google par Python tutorial search karo", "web_search", {"site": "google", "query": "Python tutorial"}),
        ("YouTube kholo aur Arijit Singh chalao", "web_search", {"site": "youtube", "query": "Arijit Singh"}),
        ("volume badhao", "volume_up", {}),
        ("volume kam karo", "volume_down", {}),
        ("volume mute karo", "volume_mute", {}),
    ],
)
def test_hinglish_quick_command_router(phrase: str, expected_intent: str, expected_subset: dict[str, Any]) -> None:
    router = LocalIntentRouter()
    dec = router.route(phrase)
    assert dec.intent == expected_intent
    assert dec.source == "local_rules"
    assert dec.latency_ms < 5.0
    assert is_action_intent(dec.intent)
    for k, v in expected_subset.items():
        assert dec.params.get(k) == v


def test_multi_clause_chaining_and_conversational_non_hijack() -> None:
    assert split_multi_clause("Notepad kholo aur isko left side mein laga do") == [
        "Notepad kholo",
        "isko left side mein laga do",
    ]
    assert build_safe_search_url("youtube", "lofi beats") == "https://www.youtube.com/results?search_query=lofi+beats"
    assert build_safe_search_url("google", "delhi weather") == "https://www.google.com/search?q=delhi+weather"

    router = LocalIntentRouter()
    dec = router.route("Notepad kholo aur isko left side mein laga do")
    assert dec.intent == "multi_command"
    steps = dec.params["steps"]
    assert len(steps) == 2
    assert steps[0]["intent"] == "open_app"
    assert steps[1]["intent"] == "window_snap"
    assert steps[1]["params"]["side"] == "left"

    # Complex / conversational queries MUST NOT be hijacked by multi-clause or quick rules
    for chat_q in (
        "tum aur main ache dost hain",
        "tell me a story about space",
        "kuch naya batao",
        "explain quantum physics and relativity",
    ):
        chat_dec = router.route(chat_q)
        assert chat_dec.intent == "cloud_chat", f"Should not hijack conversational query: {chat_q!r}"


def test_quick_actions_focus_existing_and_url_safety() -> None:
    be, u32 = _make_mock_backend()
    launched: list[str] = []

    # Notepad is already open -> focuses existing window without launching duplicate
    res_focus = open_or_focus_app("notepad", backend=be, launcher=launched.append)
    assert res_focus.ok is True
    assert res_focus.focused_existing is True
    assert launched == []
    assert 102 in u32.focused

    # Paint is not open -> launches allowlisted binary
    res_launch = open_or_focus_app("paint", backend=be, launcher=launched.append)
    assert res_launch.ok is True
    assert res_launch.focused_existing is False
    assert launched == ["mspaint.exe"]

    # Unlisted binary blocked
    res_bad = open_or_focus_app("evil_malware", backend=be, launcher=launched.append)
    assert res_bad.ok is False

    # URL safety guard
    opened_urls: list[str] = []
    ok_url = open_safe_url(
        "https://www.youtube.com/results?search_query=lofi",
        site="youtube",
        query="lofi",
        opener=opened_urls.append,
    )
    assert ok_url.ok is True
    assert opened_urls == ["https://www.youtube.com/results?search_query=lofi"]
    assert not contains_devanagari(ok_url.message)

    bad_url = open_safe_url("javascript:alert(1)", opener=opened_urls.append)
    assert bad_url.ok is False
    assert len(opened_urls) == 1

    # Multi-command end-to-end execution
    vol_calls: list[str] = []
    mc_res = execute_desktop_quick_action(
        "multi_command",
        {
            "steps": [
                {"intent": "open_app", "params": {"app": "notepad", "exe": "notepad.exe"}},
                {"intent": "volume_down", "params": {}},
            ]
        },
        backend=be,
        volume_handler=lambda act: (vol_calls.append(act), QuickActionResult(True, "Volume kam kar diya!", intent=act))[1],
    )
    assert mc_res.ok is True
    assert vol_calls == ["volume_down"]
    assert not contains_devanagari(mc_res.message)


# ==============================================================================
# 4. Live Voice Test Regression Tests (Bugs 1–4)
# ==============================================================================
@pytest.mark.parametrize(
    "phrase,expected_intent,expected_subset",
    [
        ("YouTube per lofi music chalao", "web_search", {"site": "youtube", "query": "lofi music"}),
        ("YouTube pe arijit singh bajao", "web_search", {"site": "youtube", "query": "arijit singh"}),
        ("YouTube pay chill beats play karo", "web_search", {"site": "youtube", "query": "chill beats"}),
        ("YouTube pr coding music lagao", "web_search", {"site": "youtube", "query": "coding music"}),
        ("YouTube lofi girl chalao", "web_search", {"site": "youtube", "query": "lofi girl"}),
        ("Google per weather search karo", "web_search", {"site": "google", "query": "weather"}),
        ("Google main python tutorial dhundo", "web_search", {"site": "google", "query": "python tutorial"}),
        ("Chrome band kar de", "window_close", {"target": "chrome"}),
        ("iss window ko left side me laga do", "window_snap", {"side": "left", "target": "active"}),
        ("is ko right side per rakh do", "window_snap", {"side": "right", "target": "active"}),
        ("Notepad launch", "open_app", {"app": "notepad", "exe": "notepad.exe"}),
        ("Chrome chalu karo", "open_app", {"app": "chrome", "exe": "chrome.exe"}),
        ("YouTube kholo aur use per lofi music chalao", "web_search", {"site": "youtube", "query": "lofi music"}),
        ("YouTube kholo aur us par arijit singh bajao", "web_search", {"site": "youtube", "query": "arijit singh"}),
        ("Google kholo aur usme weather search karo", "web_search", {"site": "google", "query": "weather"}),
        ("YouTube kholo aur wahan coding music play karo", "web_search", {"site": "youtube", "query": "coding music"}),
        ("YouTube kholo aur on it chill beats chalao", "web_search", {"site": "youtube", "query": "chill beats"}),
    ],
)
def test_stt_phonetic_variants_route_locally(
    phrase: str, expected_intent: str, expected_subset: dict[str, Any]
) -> None:
    router = LocalIntentRouter()
    dec = router.route(phrase)
    assert dec.intent == expected_intent
    assert dec.source == "local_rules"
    assert dec.latency_ms < 5.0
    for k, v in expected_subset.items():
        assert dec.params.get(k) == v


def test_voice_turn_intercepts_youtube_per_before_llm_and_replies_warmly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np
    from jimmy_desktop.security.vault import SecretVault
    from jimmy_desktop.voice.stt_tts import ContinuousVoiceController, VoiceEngine

    monkeypatch.setenv("APPDATA", str(tmp_path))
    vault = SecretVault(secrets_path=tmp_path / "secrets.bin")
    eng = VoiceEngine(vault=vault, tts_player=lambda _t, _v: None)
    eng.transcribe_wav_detailed = lambda _wav: ("YouTube per lofi music chalao", "")  # type: ignore[method-assign]

    llm_calls: list[str] = []

    class _FailIfCalledLlm:
        def stream_chat(self, prompt: str, **_kw):
            llm_calls.append(prompt)
            raise AssertionError("LLM must NOT be called for local quick actions!")

        def chat(self, prompt: str, **_kw):
            llm_calls.append(prompt)
            raise AssertionError("LLM must NOT be called for local quick actions!")

    commands: list[tuple[str, dict[str, Any]]] = []
    replies: list[str] = []
    traces: list[Any] = []
    ctrl = ContinuousVoiceController(
        voice_engine=eng,
        router=LocalIntentRouter(training_log_path=tmp_path / "router.jsonl"),
        llm_client=_FailIfCalledLlm(),
        voice_mode="always_listening",
        on_command=lambda intent, params: commands.append((intent, params)),
        on_reply=replies.append,
        on_latency_trace=traces.append,
        latency_log_path=tmp_path / "voice_latency.jsonl",
    )

    ctrl._handle_utterance(np.full(1600, 0.15, dtype=np.float32))

    assert llm_calls == [], "Quick command must intercept BEFORE LLM"
    assert len(commands) == 1
    assert commands[0][0] == "web_search"
    assert commands[0][1]["url"] == "https://www.youtube.com/results?search_query=lofi+music"
    assert len(replies) == 1
    assert "youtube par lofi music khol diya" in replies[0].lower()
    assert traces and traces[0].source == "router"


def test_bubble_hud_sync_proactive_suppression_and_emoji_sanitization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")

    from PySide6.QtCore import QRect
    from PySide6.QtWidgets import QApplication
    from jimmy_desktop.characters.manager import CharacterManager
    from jimmy_desktop.config import AppSettings
    from jimmy_desktop.core.state_bus import CompanionStateBus
    from jimmy_desktop.ui.glass import UI_FONT_FAMILIES, make_ui_font, sanitize_display_text
    from jimmy_desktop.ui.overlay_window import OverlayWindow, SpeechBubbleWindow
    from jimmy_desktop.ui.voice_subtitle_hud import VoiceSubtitleHUD

    app = QApplication.instance() or QApplication([])

    # Emoji fallback font & tofu glyph sanitizer
    f = make_ui_font(9)
    fams = f.families()
    for needed in UI_FONT_FAMILIES:
        assert needed in fams
    assert "\ufffd" not in sanitize_display_text("Hello \ufffd\u25a1 Mia!")
    assert "\u25a1" not in sanitize_display_text("Done \u25a1\u25af")
    assert "Mia" in sanitize_display_text("Hello \U0001f3b5 Mia")

    bubble = SpeechBubbleWindow()
    bubble.set_text_and_anchor("YouTube khol diya \u25a1\ufffd", QRect(100, 300, 120, 160), [QRect(0, 0, 1366, 728)])
    assert "\u25a1" not in bubble.full_text
    assert "\ufffd" not in bubble.full_text
    bubble.close()

    bus = CompanionStateBus(active_character="cutiepie", behavior="FREE_ROAM")
    hud = VoiceSubtitleHUD(state_bus=bus)
    cm = CharacterManager(
        custom_sprites_dir=tmp_path / "custom_sprites",
        active_id="cutiepie",
    )
    ov = OverlayWindow(
        AppSettings(active_character="cutiepie", proactive_enabled=True),
        cm,
        None,
        LocalIntentRouter(training_log_path=tmp_path / "r.jsonl"),
        None,
        state_bus=bus,
        enable_win_events=False,
    )
    ov.show()
    app.processEvents()
    try:
        # Stale bubble cleared cleanly on new voice turn
        ov.show_bubble("Old proactive remark")
        assert ov.bubble_window.isVisible()
        ov.clear_bubble()
        assert not ov.bubble_window.isVisible()

        # Both SpeechBubbleWindow & VoiceSubtitleHUD hold exact same reply text
        shared_reply = "YouTube par lofi music khol diya!"
        bus.set_voice_on(True)
        bus.set_voice_activity("speaking")
        bus.set_user_transcript("YouTube per lofi music chalao")
        bus.set_assistant_reply(shared_reply)
        hud.set_reply(shared_reply)
        ov.show_bubble(shared_reply)
        app.processEvents()
        assert hud.assistant_text == shared_reply
        assert ov.bubble_window.full_text == shared_reply

        # Empty user_text in command_feedback must NOT wipe existing transcript in HUD
        hud.show_command_feedback("", shared_reply)
        assert hud.user_text == "YouTube per lofi music chalao"

        # Entering thinking clears stale assistant text from HUD (while returning to listening keeps the just-spoken reply visible)
        bus.set_voice_activity("listening")
        app.processEvents()
        assert hud.assistant_text == shared_reply
        bus.set_voice_activity("thinking")
        app.processEvents()
        assert hud.assistant_text == ""

        # handle_user_text(..., dispatch_quick_actions=False) skips desktop quick action double-dispatch
        assert ov.handle_user_text("YouTube per lofi music chalao", dispatch_quick_actions=False) is None

        # Autonomous idle micro-behaviors (including random idle wave) MUST remain visual-only (zero bubbles)
        ov.clear_bubble()
        if ov.cutiepie_motion is not None:
            ov.cutiepie_motion.trigger_wave()
            ov.cutiepie_snapshot = ov.cutiepie_motion.step(0.016)
        assert not ov.bubble_window.isVisible()

        # proactive_popups_enabled defaults False and suppresses brain proactive/greeting popups
        assert ov.settings.proactive_popups_enabled is False
        from types import SimpleNamespace

        ov._on_brain_outcome(
            SimpleNamespace(
                speech_text="Bore ho rahi hoon!",
                speech_kind="proactive",
                mood_changed=False,
                motion_mood="idle",
                pose_action="",
                named_wake_only=False,
                micro_weights={},
            )
        )
        assert not ov.bubble_window.isVisible()
    finally:
        hud.close()
        ov.close()
