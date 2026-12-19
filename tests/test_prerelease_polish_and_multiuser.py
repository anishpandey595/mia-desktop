"""Targeted tests for Pre-Release Polish & Multi-User Clean-PC Readiness:
1. Direct Quit on right-edge dock (zero 'Hide to Tray' prompt).
2. Categorized 3-category Click-on-Mia Companion Menu (Play, Move, Pose) + side sub-strip + silent 2D physics toys.
3. Multi-User Clean-PC isolation (zero hardcoded personal data in src/, clean fresh APPDATA init, first-run onboarding banner).
"""

from __future__ import annotations

import re
from pathlib import Path

from PySide6.QtWidgets import QApplication

from jimmy_desktop.brain.llm_client import MultiProviderLLMClient
from jimmy_desktop.brain.memory import LongTermMemory
from jimmy_desktop.brain.router import LocalIntentRouter
from jimmy_desktop.characters.manager import CharacterManager
from jimmy_desktop.config import AppPaths, AppSettings
from jimmy_desktop.core.state_bus import CompanionStateBus
from jimmy_desktop.security.vault import SecretVault
from jimmy_desktop.system.reminders import ReminderManager
from jimmy_desktop.ui.edge_dock import EdgeDockWindow
from jimmy_desktop.ui.overlay_window import OverlayWindow
from jimmy_desktop.ui.studio_pages import MiaHubPage
from jimmy_desktop.ui.studio_window import MiaStudioWindow

_APP = QApplication.instance() or QApplication([])
REPO_ROOT = Path(__file__).resolve().parents[1]


# ==============================================================================
# 1. Direct Quit (No 'Hide to Tray')
# ==============================================================================
def test_edge_dock_quit_button_directly_emits_quit_with_no_hide_to_tray() -> None:
    bus = CompanionStateBus()
    dock = EdgeDockWindow(state_bus=bus, enable_global_mouse_listener=False)
    try:
        quit_hits: list[bool] = []
        hide_hits: list[bool] = []
        dock.quit_requested.connect(lambda: quit_hits.append(True))
        dock.hide_requested.connect(lambda: hide_hits.append(True))

        assert dock.btn_power.toolTip() == "Quit Mia"
        menu_labels = [a.text() for a in dock.build_power_menu().actions() if not a.isSeparator()]
        assert "Hide to Tray" not in menu_labels

        # Clicking the Quit button directly invokes quit_requested (zero popup menu / zero hide)
        dock.btn_power.click()
        assert quit_hits == [True]
        assert hide_hits == []
    finally:
        dock.close()


# ==============================================================================
# 2. Categorized 3-Category Click-on-Mia Menu + Silent 2D Physics Toys
# ==============================================================================
def test_click_on_mia_3_category_menu_substrip_and_silent_toys(tmp_path: Path) -> None:
    bus = CompanionStateBus()
    vault = SecretVault(tmp_path / "sec.bin")
    cm = CharacterManager(custom_sprites_dir=tmp_path / "custom", active_id="cutiepie")
    ov = OverlayWindow(
        AppSettings(),
        cm,
        None,
        LocalIntentRouter(training_log_path=tmp_path / "r.jsonl"),
        MultiProviderLLMClient(vault),
        state_bus=bus,
    )
    tts_calls: list[str] = []
    hud_transcripts: list[str] = []
    hud_replies: list[str] = []
    ov.actions.set_tts_callback(lambda txt, **_kw: tts_calls.append(txt))
    bus.user_transcript_changed.connect(hud_transcripts.append)
    bus.assistant_reply_changed.connect(hud_replies.append)

    try:
        pill = ov.quick_pill
        assert pill.categories == ("Play", "Move", "Pose")
        assert [b.toolTip() for b in pill.buttons] == ["Play", "Move", "Pose"]

        # Opening each category reveals exact streamlined side sub-strip options
        pill.open_category("Play")
        assert pill.sub_strip.labels() == ["Throw Ball", "Magic Wand"]
        assert pill.sub_strip.isHidden() is False

        pill.open_category("Move")
        assert pill.sub_strip.labels() == ["Walk", "Free Roam", "Sit", "Stay"]

        pill.open_category("Pose")
        assert pill.sub_strip.labels() == ["Wave", "Tail Wag", "Sleep / Wake"]

        # Trigger Throw Ball & advance 2D physics cleanly (100% silent)
        pill.open_category("Play")
        pill.sub_strip.action_buttons["Throw Ball"].click()
        assert ov.toy_fx.ball_active is True
        x0, y0 = ov.toy_fx.ball_x, ov.toy_fx.ball_y
        for _ in range(12):
            ov.toy_fx.step(0.033, float(ov.width()), float(ov.height()))
        assert (ov.toy_fx.ball_x, ov.toy_fx.ball_y) != (x0, y0)

        # Trigger Magic Wand & verify wand advances cleanly
        pill.open_category("Play")
        pill.sub_strip.action_buttons["Magic Wand"].click()
        assert ov.toy_fx.wand_active is True
        ov.toy_fx.step(0.05, float(ov.width()), float(ov.height()))
        assert ov.toy_fx.wand_t > 0.0

        # Trigger Move & Pose items -> ALL 100% silent
        pill.open_category("Move")
        pill.sub_strip.action_buttons["Walk"].click()
        pill.open_category("Pose")
        pill.sub_strip.action_buttons["Tail Wag"].click()
        _APP.processEvents()

        assert tts_calls == []
        assert hud_transcripts == []
        assert hud_replies == []
    finally:
        ov.close()


# ==============================================================================
# 3. Multi-User Privacy Scan + Fresh APPDATA Init + First-Run Onboarding Banner
# ==============================================================================
def test_source_tree_has_zero_hardcoded_personal_data_or_secrets() -> None:
    src_root = REPO_ROOT / "src" / "jimmy_desktop"
    forbidden_re = re.compile(
        r"(C:\\Users\\demo|15 August 1998|\bAnish\b|\bAnishPandey\b|Aneesh\.txt|"
        r"AIza[0-9A-Za-z_-]{15,}|gsk_[0-9A-Za-z]{15,}|nvapi-[0-9A-Za-z_-]{15,}|AQ\.[0-9A-Za-z_-]{15,})",
        re.IGNORECASE,
    )
    hits: list[str] = []
    for py_file in src_root.rglob("*.py"):
        txt = py_file.read_text(encoding="utf-8", errors="ignore")
        m = forbidden_re.search(txt)
        if m:
            hits.append(f"{py_file.relative_to(REPO_ROOT)}:{m.group(0)}")
    assert hits == [], f"Personal data or secret found in src/: {hits}"


def test_fresh_appdata_startup_and_first_run_onboarding_banner(tmp_path: Path) -> None:
    fresh_root = tmp_path / "fresh_user_appdata"
    paths = AppPaths.from_root(fresh_root)
    paths.ensure_dirs()

    vault = SecretVault(paths.secrets_bin)
    assert vault.has_key("gemini") is False
    assert vault.has_key("groq") is False
    assert vault.has_key("nvidia") is False

    ltm = LongTermMemory(paths.memory_db, memory_dir=paths.memory_dir, use_thread_pool=False)
    rem_mgr = ReminderManager(paths.root / "reminders.json")
    cm = CharacterManager(custom_sprites_dir=paths.custom_sprites_dir, active_id="cutiepie")
    llm = MultiProviderLLMClient(vault)
    studio = MiaStudioWindow(
        AppSettings(),
        vault,
        cm,
        llm,
        LocalIntentRouter(training_log_path=paths.router_training_log),
        long_term_memory=ltm,
        reminder_manager=rem_mgr,
    )
    try:
        # Clean generic blank user_profile.md & empty reminders
        prof_path = paths.memory_dir / "user_profile.md"
        assert prof_path.is_file()
        assert prof_path.read_text(encoding="utf-8").strip() == "# User Profile"
        assert rem_mgr.list_reminders() == []

        # First-run onboarding banner is visible when no API key is saved
        studio.module_interfaces["miaInterface"].ensure_built()
        mia_page = studio.module_interfaces["miaInterface"].inner_page().widget()
        assert isinstance(mia_page, MiaHubPage)
        assert mia_page.onboarding_card.isHidden() is False
        assert "Welcome to Mia!" in mia_page.onboarding_lbl.text()
        assert mia_page.btn_open_api_vault.text() == "Open API Vault"

        # Clicking 'Open API Vault' switches to Settings -> AI & Keys
        mia_page.btn_open_api_vault.click()
        _APP.processEvents()
        assert studio.module_interfaces["settingsInterface"].is_built is True

        # Saving a key into DPAPI Vault automatically hides the onboarding banner
        vault.set_key("gemini", "AIza" + "TestUserKeyForOnboardingCheck123")
        assert mia_page.refresh_onboarding_banner() is False
        assert mia_page.onboarding_card.isHidden() is True
    finally:
        studio.shutdown()
        ltm.close()


def test_memories_never_saves_raw_chat_and_cleans_session_on_end(tmp_path: Path) -> None:
    db_path = tmp_path / "m.sqlite"
    mem_dir = tmp_path / "mem"
    ltm = LongTermMemory(db_path, memory_dir=mem_dir, use_thread_pool=False)
    try:
        # Raw user/assistant chatter stays ONLY in bounded 12-turn in-memory session buffer (0 SQLite rows)
        for i in range(15):
            ltm.record_turn("cutiepie", "user", f"search lofi music {i}", extract_facts=False)
            ltm.record_turn("cutiepie", "assistant", f"ok playing {i}", extract_facts=False)
        assert len(ltm.session_buffer("cutiepie")) == 12
        assert ltm.recent_turns("cutiepie") == []

        # Saved durable fact persists in BOTH user_profile.md and SQLite Memories tab
        ok, _ = ltm.save_memory_fact("cutiepie", "City", "Pune")
        assert ok is True
        rows = ltm.recent_turns("cutiepie")
        assert len(rows) == 1
        assert rows[0]["role"] == "memory"
        assert "Pune" in rows[0]["content"]

        # Session-end cleanup wipes in-memory buffer immediately while keeping durable facts
        assert ltm.end_session() == 12
        assert ltm.session_buffer("cutiepie") == []
        assert len(ltm.recent_turns("cutiepie")) == 1

        # Seed legacy raw user/assistant chatter directly into SQLite -> startup hygiene prunes ONLY raw chatter
        conn = ltm._ensure_conn()
        with conn:
            conn.execute("INSERT INTO turns(ts, character, role, text) VALUES (1.0, 'cutiepie', 'user', 'aur batao kaise ho')")
            conn.execute("INSERT INTO turns(ts, character, role, text) VALUES (2.0, 'cutiepie', 'assistant', 'badhiya hoon')")
    finally:
        ltm.close()

    ltm2 = LongTermMemory(db_path, memory_dir=mem_dir, use_thread_pool=False)
    try:
        rows2 = ltm2.recent_turns("cutiepie")
        assert len(rows2) == 1
        assert "Pune" in rows2[0]["content"]
        assert ltm2.turn_count("cutiepie") == 1
    finally:
        ltm2.close()


def test_throw_ball_and_magic_wand_render_visible_pixels(tmp_path: Path) -> None:
    from PySide6.QtGui import QImage, QPainter
    from PySide6.QtCore import Qt

    bus = CompanionStateBus()
    vault = SecretVault(tmp_path / "sec.bin")
    cm = CharacterManager(custom_sprites_dir=tmp_path / "custom", active_id="cutiepie")
    ov = OverlayWindow(
        AppSettings(),
        cm,
        None,
        LocalIntentRouter(training_log_path=tmp_path / "r.jsonl"),
        MultiProviderLLMClient(vault),
        state_bus=bus,
    )
    try:
        w, h = ov.width(), ov.height()

        def _render_bytes() -> bytes:
            img = QImage(w, h, QImage.Format.Format_ARGB32)
            img.fill(Qt.GlobalColor.transparent)
            p = QPainter(img)
            ov.toy_fx.render(p, float(w), float(h))
            p.end()
            return bytes(img.constBits())

        idle_bytes = _render_bytes()
        assert any(idle_bytes) is False

        ov.trigger_throw_ball()
        ov.toy_fx.step(0.15, float(w), float(h))
        ball_bytes = _render_bytes()
        assert ball_bytes != idle_bytes
        assert any(ball_bytes) is True

        ov.toy_fx.ball_active = False
        ov.trigger_magic_wand()
        ov.toy_fx.step(0.35, float(w), float(h))
        wand_bytes = _render_bytes()
        assert wand_bytes != idle_bytes
        assert wand_bytes != ball_bytes
    finally:
        ov.close()
