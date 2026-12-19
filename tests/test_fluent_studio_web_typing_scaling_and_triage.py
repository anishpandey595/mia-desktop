"""Comprehensive hardware-safe tests for Option 1:
1. Native PySide6-Fluent-Widgets 3-tab Studio (Mia, Voice, Settings) + zero icon/text overlap + Light/Dark theme.
2. Modern Web Typing (Group+TextPattern composer, deferred click-diff before type, Ctrl+V clipboard fallback) & in-tab YouTube search.
3. True 60%–150% Mia Scaling (height_at_150 > height_at_100 * 1.4, sprite render scales > 100%, wheel lock).
4. Companion-only click animations (zero Side Bar duplicates: Studio, Ask Mia, Hide).
5. Async Background Memory Triage & System-Clock Reminders (preserves prior memories, fires due reminders).
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import QPoint, QPointF, QRectF, Qt
from PySide6.QtGui import QImage, QPainter, QWheelEvent
from PySide6.QtWidgets import QApplication
from qfluentwidgets import FluentWindow, isDarkTheme

from jimmy_desktop.brain.llm_client import MultiProviderLLMClient
from jimmy_desktop.brain.memory import LongTermMemory
from jimmy_desktop.brain.memory_triage import MemoryTriageWorker, classify_turn
from jimmy_desktop.brain.router import LocalIntentRouter
from jimmy_desktop.characters.manager import CharacterManager
from jimmy_desktop.config import AppSettings
from jimmy_desktop.core.motion_engine import YukiMotionEngine
from jimmy_desktop.core.state_bus import CompanionStateBus
from jimmy_desktop.security.vault import SecretVault
from jimmy_desktop.system.quick_actions import (
    is_youtube_foreground,
    open_safe_url,
    search_youtube_in_current_tab,
)
from jimmy_desktop.system.reminders import ReminderManager, parse_reminder_text
from jimmy_desktop.ui.overlay_window import OverlayWindow
from jimmy_desktop.ui.studio_pages import MiaHubPage, SettingsHubPage
from jimmy_desktop.ui.studio_window import MiaStudioWindow
from jimmy_desktop.ui.yuki_companion import DEFAULT_ASSETS_DIR, YukiHybridRenderer, get_shared_yuki_bank
from jimmy_desktop.vision.desktop_executor import DesktopExecutor
from jimmy_desktop.vision.desktop_guard import DesktopGuard
from jimmy_desktop.vision.uia_windows import UIAControl, UIASnapshot
from jimmy_desktop.vision.win_input import Win32InputDriver
from jimmy_desktop.voice.gemini_live import GeminiLiveWire, execute_desktop_tool_call

_APP = QApplication.instance() or QApplication([])
REPO_ROOT = Path(__file__).resolve().parents[1]


# ==============================================================================
# 1. Modern Web Typing (Group+TextPattern, Deferred Click-Diff, In-Tab YouTube)
# ==============================================================================
def test_uia_worker_detects_group_document_textpattern_composers() -> None:
    ps1_src = (REPO_ROOT / "src" / "jimmy_desktop" / "vision" / "uia_worker.ps1").read_text(encoding="utf-8")
    assert "IsKeyboardFocusableProperty" in ps1_src
    assert "IsTextPatternAvailableProperty" in ps1_src
    assert "ControlType.Group" in ps1_src and "ControlType.Document" in ps1_src
    assert 'if (IsWebComposerCached(element)) return "field";' in ps1_src


def test_desktop_guard_defers_blank_field_click_and_executes_type_batch() -> None:
    guard = DesktopGuard(sleep_fn=lambda _s: None)
    assert guard.should_defer_click_diff({"action": "click", "_control_role": "field"}, None) is True
    assert guard.should_defer_click_diff({"action": "click"}, {"action": "type", "text": "hello"}) is True
    assert guard.should_defer_click_diff({"action": "click", "_control_role": "button"}, {"action": "wait"}) is False

    # End-to-end [click -> type] on blank white input box must NOT abort before typing!
    blank_img = Image.new("RGB", (640, 480), color=(255, 255, 255))
    typed_img = Image.new("RGB", (640, 480), color=(255, 255, 255))
    # Draw visible dark text region after typing
    arr = np.asarray(typed_img).copy()
    arr[200:260, 120:420, :] = 20
    typed_img = Image.fromarray(arr)

    typed_seen: list[str] = []
    clicks_seen: list[tuple[str, int]] = []
    has_typed = [False]

    def _cap():
        return typed_img if has_typed[0] else blank_img

    class _FakeDriver:
        def __init__(self):
            self._pos = (100, 100)

        def get_cursor_pos(self):
            return self._pos

        def move(self, x, y):
            self._pos = (x, y)

        def click(self, btn="left", cnt=1):
            clicks_seen.append((btn, cnt))

        def type_unicode_text(self, txt, **_kw):
            typed_seen.append(txt)
            has_typed[0] = True
            return len(txt)

        def release_modifiers(self):
            pass

    field_ctrl = UIAControl(id="f1", role="field", name="Ask anything", x=100, y=200, width=300, height=40)
    snap = UIASnapshot(window="w1", app="chrome.exe", controls=[field_ctrl])
    exe = DesktopExecutor(
        driver=_FakeDriver(),
        approval_mode_getter=lambda: "hands_free",
        capture_fn=_cap,
        snapshot_fn=lambda: snap,
        probe_fn=lambda _w, _x, _y: field_ctrl,
        bounds_fn=lambda: (0, 0, 640, 480),
        slow_motion=False,
        sleep_fn=lambda _s: None,
        enable_esc_hook=False,
    )
    res = exe.execute_steps(
        [
            {"action": "click", "target": "Ask anything", "x": 390, "y": 460, "effect": "none"},
            {"action": "type", "text": "Hello from Mia!", "effect": "none"},
        ],
        include_fresh_jpeg=False,
    )
    assert res.ok is True
    assert len(clicks_seen) == 1
    assert typed_seen == ["Hello from Mia!"]


def test_clipboard_paste_fallback_preserves_prior_clipboard() -> None:
    cb_state = {"text": "user_original_clipboard"}
    shortcuts: list[str] = []

    drv = Win32InputDriver(send_input_fn=lambda _inp: 1, sleep_fn=lambda _s: None)
    orig_press = drv.press_shortcut
    drv.press_shortcut = lambda ch: (shortcuts.append(ch), orig_press(ch))[1]  # type: ignore[method-assign]

    n = drv.paste_text_preserving_clipboard(
        "A" * 140,
        clipboard_getter=lambda: cb_state["text"],
        clipboard_setter=lambda t: (cb_state.__setitem__("text", t), True)[1],
    )
    assert n == 140
    assert shortcuts == ["primary+v"]
    assert cb_state["text"] == "user_original_clipboard"


def test_in_tab_youtube_search_reuses_active_tab_instead_of_opening_new_tab() -> None:
    assert is_youtube_foreground("Lo-fi Beats - YouTube - Google Chrome") is True
    assert is_youtube_foreground("Untitled - Notepad") is False

    opened_urls: list[str] = []
    in_tab_queries: list[str] = []

    # When YouTube is already in foreground -> searches in current tab, NEVER opens duplicate URL
    res_reuse = open_safe_url(
        "https://www.youtube.com/results?search_query=lofi",
        site="youtube",
        query="lofi",
        opener=opened_urls.append,
        foreground_title_fn=lambda: "YouTube - Google Chrome",
        in_tab_search_fn=lambda q: (in_tab_queries.append(q), True)[1],
    )
    assert res_reuse.ok is True
    assert res_reuse.focused_existing is True
    assert in_tab_queries == ["lofi"]
    assert opened_urls == []

    # When YouTube is NOT in foreground -> opens URL cleanly
    res_new = open_safe_url(
        "https://www.youtube.com/results?search_query=lofi",
        site="youtube",
        query="lofi",
        opener=opened_urls.append,
        foreground_title_fn=lambda: "Untitled - Notepad",
        in_tab_search_fn=lambda q: (in_tab_queries.append(q), True)[1],
    )
    assert res_new.ok is True
    assert len(opened_urls) == 1

    # Verify search_youtube_in_current_tab sends '/' -> Ctrl+A -> BackSpace -> type -> Enter
    events: list[str] = []

    class _FakeYtDriver:
        def move(self, x, y):
            events.append(f"move:{x},{y}")

        def click(self, btn="left", cnt=1):
            events.append(f"click:{btn}")

        def key_event(self, code, *, down, unicode=False):
            if down:
                events.append(f"key:{hex(code)}")

        def press_shortcut(self, ch):
            events.append(f"press:{ch}")

        def type_unicode_text(self, txt, **_kw):
            events.append(f"type:{txt}")
            return len(txt)

    assert search_youtube_in_current_tab("coding music", driver=_FakeYtDriver(), sleep_fn=lambda _s: None) is True
    assert events == ["key:0xbf", "press:primary+a", "press:backspace", "type:coding music", "press:enter"]


# ==============================================================================
# 2. True 60%–150% Mia Scaling (No 100% Ceiling) & Wheel Lock
# ==============================================================================
def test_mia_true_60_to_150_scaling_renders_larger_sprite_and_locks_wheel(tmp_path: Path) -> None:
    bus = CompanionStateBus(mia_scale=1.0)
    vault = SecretVault(tmp_path / "sec.bin")
    cm = CharacterManager(custom_sprites_dir=tmp_path / "custom", active_id="cutiepie")
    ov = OverlayWindow(
        AppSettings(mia_scale=1.0),
        cm,
        None,
        LocalIntentRouter(training_log_path=tmp_path / "r.jsonl"),
        MultiProviderLLMClient(vault),
        state_bus=bus,
    )
    try:
        h_100 = ov.height()
        bus.set_mia_scale(1.50)
        h_150 = ov.height()
        assert h_150 > h_100 * 1.4

        # Verify YukiHybridRenderer actually renders taller opaque sprite pixels at 150% vs 100%
        if (DEFAULT_ASSETS_DIR / "manifest.json").exists():
            bank = get_shared_yuki_bank(DEFAULT_ASSETS_DIR, display_height=300, dpr=1.0)
            renderer = YukiHybridRenderer(bank)
            eng = YukiMotionEngine(seed=7, auto_idle=False)
            eng.set_pose("stand")
            snap = eng.step(0.016)

            def _opaque_span_h(w: int, h: int) -> int:
                im = QImage(w, h, QImage.Format.Format_RGBA8888)
                im.fill(0)
                p = QPainter(im)
                renderer.render(p, QRectF(4.0, 4.0, float(w - 8), float(h - 8)), snap, clip_bottom_px=0)
                p.end()
                arr = np.frombuffer(im.constBits(), dtype=np.uint8).reshape((h, w, 4))
                ys = np.where(arr[:, :, 3] > 120)[0]
                return int(ys.max() - ys.min()) if len(ys) else 0

            span_100 = _opaque_span_h(240, 320)
            span_150 = _opaque_span_h(360, 480)
            assert span_150 > span_100 * 1.4

        # External wheel event remains strictly locked
        sz_before = ov.size()
        ev = QWheelEvent(
            QPointF(40, 40),
            QPointF(240, 240),
            QPoint(0, 0),
            QPoint(0, 120),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        )
        ov.wheelEvent(ev)
        assert ev.isAccepted() is False
        assert ov.size() == sz_before
    finally:
        ov.close()


# ==============================================================================
# 3. Companion-Only Click Animations (Zero Side Bar Duplicates)
# ==============================================================================
def test_click_on_mia_contains_companion_animations_and_zero_sidebar_duplicates(tmp_path: Path) -> None:
    vault = SecretVault(tmp_path / "sec.bin")
    cm = CharacterManager(custom_sprites_dir=tmp_path / "custom", active_id="cutiepie")
    ov = OverlayWindow(
        AppSettings(),
        cm,
        None,
        LocalIntentRouter(training_log_path=tmp_path / "r.jsonl"),
        MultiProviderLLMClient(vault),
    )
    try:
        expected = ["Play", "Move", "Pose"]
        pill_tips = [b.toolTip() for b in ov.quick_pill.buttons]
        menu = ov.build_context_menu()
        menu_labels = [menu.view.item(i).text().strip() for i in range(menu.view.count())]
        assert pill_tips == expected
        assert menu_labels == expected
        for forbidden in ("Studio", "Ask Mia", "Hide", "Quit"):
            assert forbidden not in pill_tips
            assert forbidden not in menu_labels
    finally:
        ov.close()


# ==============================================================================
# 4. Native FluentWindow 3-Tab Studio + Reminders + Untouched Memories + Theme
# ==============================================================================
def test_native_fluent_window_3_tabs_no_overlap_reminders_and_theme(tmp_path: Path) -> None:
    vault = SecretVault(tmp_path / "sec.bin")
    cm = CharacterManager(custom_sprites_dir=tmp_path / "custom", active_id="cutiepie")
    llm = MultiProviderLLMClient(vault)
    ltm = LongTermMemory(tmp_path / "m.sqlite", memory_dir=tmp_path / "mem", use_thread_pool=False)
    rem_mgr = ReminderManager(tmp_path / "reminders.json")
    studio = MiaStudioWindow(
        AppSettings(),
        vault,
        cm,
        llm,
        LocalIntentRouter(training_log_path=tmp_path / "r.jsonl"),
        long_term_memory=ltm,
        reminder_manager=rem_mgr,
    )
    try:
        assert isinstance(studio, FluentWindow)
        assert list(studio.module_interfaces.keys()) == ["miaInterface", "voiceInterface", "settingsInterface"]
        studio.resize(1280, 720)
        studio.show()
        _APP.processEvents()

        # Verify nav items exist with non-empty distinct vertical rects (no icon/text collision)
        nav_rects = []
        for key in MiaStudioWindow.MODULE_ORDER:
            w = studio.navigationInterface.widget(key)
            assert w is not None
            assert w.width() >= 36 and w.height() >= 32
            nav_rects.append(w.geometry())
        for i in range(len(nav_rects)):
            for j in range(i + 1, len(nav_rects)):
                assert not nav_rects[i].intersects(nav_rects[j])

        # Mia Hub has Chat | Memories | Reminders Pivot
        mia_page = studio.module_interfaces["miaInterface"].inner_page().widget()
        assert isinstance(mia_page, MiaHubPage)
        mia_page._on_workspace_tab("reminders")
        mia_page.rem_add_in.setText("in 10 minutes check build")
        mia_page._add_reminder_from_input()
        assert mia_page.rem_table.rowCount() == 1
        assert "check build" in mia_page.rem_table.item(0, 0).text().lower()

        # Settings has AI & Keys | Desktop & Workflows | System Pivot
        studio.switchTo(studio.module_interfaces["settingsInterface"])
        studio.module_interfaces["settingsInterface"].ensure_built()
        set_page = studio.module_interfaces["settingsInterface"].inner_page().widget()
        assert isinstance(set_page, SettingsHubPage)

        # Light / Dark theme switch
        studio.apply_studio_theme("light", persist=False)
        assert isDarkTheme() is False
        studio.apply_studio_theme("dark", persist=False)
        assert isDarkTheme() is True
    finally:
        studio.shutdown()
        ltm.close()


# ==============================================================================
# 5. Async Memory Triage & System-Clock Reminders (Preserves Prior Memories)
# ==============================================================================
def test_memory_triage_and_system_clock_reminders_preserve_existing_memories(tmp_path: Path) -> None:
    ltm = LongTermMemory(tmp_path / "m.sqlite", memory_dir=tmp_path / "mem", use_thread_pool=False)
    try:
        # Seed existing Core Memory fact (MUST NEVER be wiped!)
        ltm.handle_explicit_command("cutiepie", "remember mera naam Anish hai")
        before_txt = ltm.read_core_memory_text("cutiepie")
        assert "Anish" in before_txt

        now = [datetime(2026, 12, 19, 16, 0, 0)]
        rem_mgr = ReminderManager(tmp_path / "reminders.json", clock_fn=lambda: now[0])
        worker = MemoryTriageWorker(
            long_term_memory=ltm,
            reminder_manager=rem_mgr,
            clock_fn=lambda: now[0],
        )

        # 1. Ephemeral task -> discarded (never pollutes Core Memory)
        d_eph = worker.process_turn("open notepad", character="cutiepie")
        assert d_eph.kind == "ephemeral"
        d_poem = worker.process_turn("write a poem about a dog", character="cutiepie")
        assert d_poem.kind == "ephemeral"
        assert "notepad" not in ltm.read_core_memory_text("cutiepie").lower()

        # 2. Durable personal fact -> auto-saved WITHOUT wiping prior 'Anish' entry
        d_fact = worker.process_turn("Mera birthday 15 August 1998 hai", character="cutiepie")
        assert d_fact.kind == "fact"
        after_txt = ltm.read_core_memory_text("cutiepie")
        assert "Anish" in after_txt
        assert "15 August 1998" in after_txt

        # 3. Hinglish & English timed reminders -> scheduled & fired at due_iso
        d_rem1 = worker.process_turn("5 baje medicine yaad dila dena", character="cutiepie")
        assert d_rem1.kind == "reminder"
        assert d_rem1.due_dt == datetime(2026, 12, 19, 17, 0, 0)

        d_rem2 = worker.process_turn("in 5 minutes remind me to check build", character="cutiepie")
        assert d_rem2.kind == "reminder"
        assert d_rem2.due_dt == datetime(2026, 12, 19, 16, 5, 0)

        # Not due yet at 16:04
        now[0] = datetime(2026, 12, 19, 16, 4, 0)
        assert rem_mgr.pop_due_reminders() == []

        # Fires at 16:05
        now[0] = datetime(2026, 12, 19, 16, 5, 0)
        due_1 = rem_mgr.pop_due_reminders()
        assert len(due_1) == 1
        assert "check build" in due_1[0].title.lower()
        assert due_1[0].status == "delivered"

        # Fires medicine reminder at 17:00
        now[0] = datetime(2026, 12, 19, 17, 0, 0)
        due_2 = rem_mgr.pop_due_reminders()
        assert len(due_2) == 1
        assert "medicine" in due_2[0].title.lower()

        # Verify Gemini Live exposes & handles set_reminder / list_reminders tools
        wire = GeminiLiveWire(model="gemini-4-live", system_instruction="test")
        decls = wire.build_setup_payload()["setup"]["tools"][0]["functionDeclarations"]
        decl_names = {d["name"] for d in decls}
        assert {"desktop", "set_reminder", "list_reminders"} <= decl_names

        out_set, _jpg = execute_desktop_tool_call(
            {"id": "r1", "name": "set_reminder", "args": {"title": "Drink water", "when": "in 15 minutes"}},
            reminder_manager=rem_mgr,
        )
        assert "Drink water" in out_set["result"]
        out_list, _jpg2 = execute_desktop_tool_call(
            {"id": "r2", "name": "list_reminders", "args": {}},
            reminder_manager=rem_mgr,
        )
        assert "Drink water" in out_list["result"]

        worker.stop()
    finally:
        ltm.close()
