"""Regression tests for Yuki Desktop cosmetic rebrand, AppData migration, companion identity split, and HUD listening label."""

from __future__ import annotations

import logging
import shutil
import socket
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication

from jimmy_desktop.brain.llm_client import MultiProviderLLMClient
from jimmy_desktop.brain.local_replies import LocalReplyEngine, resolve_chat_reply
from jimmy_desktop.brain.memory import LongTermMemory
from jimmy_desktop.brain.router import LocalIntentRouter
from jimmy_desktop.characters.manager import CharacterManager
from jimmy_desktop.config import AppPaths, AppSettings, get_app_data_dir, load_settings, save_settings
from jimmy_desktop.core.state_bus import CompanionStateBus
from jimmy_desktop.security.vault import SecretVault
from jimmy_desktop.system.build_info import format_version_banner
from jimmy_desktop.system.runtime_ops import build_diagnostics_bundle
from jimmy_desktop.ui.dock_flyouts import QuickChatCard
from jimmy_desktop.ui.edge_dock import EdgeDockWindow
from jimmy_desktop.ui.glass import PALETTE
from jimmy_desktop.ui.studio_window import MiaStudioWindow
from jimmy_desktop.ui.voice_subtitle_hud import VoiceSubtitleHUD

_APP = QApplication.instance() or QApplication([])


# ==============================================================================
# 1. Cosmetic Rebrand Surfaces & Dynamic Chat Title
# ==============================================================================
def test_yuki_desktop_rebrand_strings_and_dynamic_chat_title(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APPDATA", str(tmp_path))

    banner = format_version_banner()
    assert banner.startswith("Yuki Desktop v")

    bundle = build_diagnostics_bundle(AppSettings(), logs_dir=tmp_path / "logs")
    assert "=== Yuki Desktop Diagnostics Bundle ===" in bundle

    bus = CompanionStateBus(active_character="cutiepie")
    dock = EdgeDockWindow(state_bus=bus, enable_global_mouse_listener=False)
    try:
        assert "Mia" in dock.handle_window.toolTip()
        assert dock.btn_quit.toolTip() == "Quit Mia"
        assert dock.chat_card.windowTitle() == "Mia Chat"
        assert dock.chat_card.title_lbl.text() == "Mia Chat"

        bus.set_active_character("hiyori")
        assert dock.chat_card.windowTitle() == "Hiyori Chat"
        assert dock.chat_card.title_lbl.text() == "Hiyori Chat"
    finally:
        dock.close()

    card = QuickChatCard(auto_phase1_note=False, speaker_name="Mia")
    try:
        assert card.windowTitle() == "Mia Chat"
        assert card.title_lbl.text() == "Mia Chat"
        card.set_character_name("Custom Buddy")
        assert card.windowTitle() == "Custom Buddy Chat"
        assert card.title_lbl.text() == "Custom Buddy Chat"
    finally:
        card.close()

    vault = SecretVault(tmp_path / "secrets.bin")
    cm = CharacterManager(custom_sprites_dir=tmp_path / "sprites")
    llm = MultiProviderLLMClient(vault=vault)
    studio = MiaStudioWindow(AppSettings(), vault, cm, llm, LocalIntentRouter(training_log_path=tmp_path / "r.jsonl"))
    try:
        assert studio.windowTitle().startswith("Mia Desktop")
    finally:
        studio.shutdown()


# ==============================================================================
# 2. AppData Migration: Copy Legacy JimmyDesktop -> YukiDesktop & Fallback
# ==============================================================================
def test_appdata_migration_copies_legacy_data_and_uses_new_path_exclusively(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("APPDATA", str(tmp_path))

    old_dir = tmp_path / "JimmyDesktop"
    new_dir = tmp_path / "YukiDesktop"
    (old_dir / "memory").mkdir(parents=True)
    (old_dir / "diagnostics").mkdir(parents=True)

    (old_dir / "settings.json").write_text('{"schema_version": 3, "active_character": "cutiepie"}', encoding="utf-8")
    (old_dir / "brain_state.json").write_text('{"mood": "happy", "energy": 0.9}', encoding="utf-8")
    (old_dir / "memory.sqlite").write_bytes(b"SQLITE_MAIN_SENTINEL")
    (old_dir / "memory.sqlite-wal").write_bytes(b"SQLITE_WAL_SENTINEL")
    (old_dir / "memory.sqlite-shm").write_bytes(b"SQLITE_SHM_SENTINEL")
    (old_dir / "memory" / "user_profile.md").write_text("# User Profile\n- User name: Anish\n", encoding="utf-8")
    (old_dir / "memory" / "yuki.md").write_text("# Character Notes (Yuki)\n- Note: likes chai\n", encoding="utf-8")
    (old_dir / "diagnostics" / "probe.txt").write_text("diag-ok", encoding="utf-8")

    assert not new_dir.exists()

    resolved = get_app_data_dir()
    assert resolved == new_dir
    assert new_dir.is_dir()

    # Copied (not moved): both old and new hold the migrated artifacts
    for rel in (
        "settings.json",
        "brain_state.json",
        "memory.sqlite",
        "memory.sqlite-wal",
        "memory.sqlite-shm",
        "memory/user_profile.md",
        "memory/yuki.md",
        "diagnostics/probe.txt",
    ):
        assert (new_dir / rel).exists(), f"Missing migrated artifact: {rel}"
        assert (old_dir / rel).exists(), f"Legacy artifact should be copied, not moved: {rel}"

    assert (new_dir / "memory" / "user_profile.md").read_text(encoding="utf-8") == (
        old_dir / "memory" / "user_profile.md"
    ).read_text(encoding="utf-8")

    # Subsequent reads/writes go exclusively to YukiDesktop, leaving JimmyDesktop untouched
    paths = AppPaths.from_root()
    assert paths.root == new_dir
    cfg = load_settings(paths.settings_json)
    assert cfg.active_character == "cutiepie"
    cfg.active_character = "hiyori"
    save_settings(cfg, paths.settings_json)

    assert load_settings(new_dir / "settings.json").active_character == "hiyori"
    assert '"active_character": "cutiepie"' in (old_dir / "settings.json").read_text(encoding="utf-8")


def test_appdata_migration_falls_back_to_old_path_with_warning_on_copy_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("APPDATA", str(tmp_path))

    old_dir = tmp_path / "JimmyDesktop"
    new_dir = tmp_path / "YukiDesktop"
    (old_dir / "memory").mkdir(parents=True)
    (old_dir / "settings.json").write_text('{"schema_version": 3, "active_character": "yuki"}', encoding="utf-8")
    (old_dir / "memory" / "user_profile.md").write_text("# User Profile\n- User name: Anish\n", encoding="utf-8")

    def _boom(*_args, **_kwargs):
        raise PermissionError("Simulated disk/permission failure")

    monkeypatch.setattr(shutil, "copy2", _boom)

    with caplog.at_level(logging.WARNING, logger="jimmy_desktop.config"):
        resolved = get_app_data_dir()

    assert resolved == old_dir
    assert not new_dir.exists()
    assert any("falling back" in rec.message.lower() for rec in caplog.records)

    # Reads & writes continue to work cleanly on the old path
    paths = AppPaths.from_root()
    assert paths.root == old_dir
    cfg = load_settings(paths.settings_json)
    assert cfg.active_character == "cutiepie"


# ==============================================================================
# 3. Identity Bug Regression: My-Name vs Your-Name Split Across Characters
# ==============================================================================
def test_identity_bug_regression_my_name_vs_your_name_across_characters(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("APPDATA", str(tmp_path))

    def _fail_net(*_a, **_kw):
        raise AssertionError("Offline identity/memory test must not touch network")

    monkeypatch.setattr(socket.socket, "connect", _fail_net)

    ltm = LongTermMemory(tmp_path / "memory.sqlite", memory_dir=tmp_path / "memory", use_thread_pool=False)
    try:
        eng = LocalReplyEngine(seed=42, long_term_memory=ltm)
        router = LocalIntentRouter(training_log_path=tmp_path / "router.jsonl")

        # Reproduce exact live sequence: user saves their own name first
        kind_save, rep_save, _ = resolve_chat_reply(
            "mera naam Anish hai",
            router=router,
            local_engine=eng,
            char_name="Yuki",
            char_id="yuki",
            smart_replies_online=False,
            long_term_memory=ltm,
        )
        assert kind_save == "local_chat"
        assert "Anish" in rep_save

        for cid, disp in (("cutiepie", "Mia"), ("hiyori", "Hiyori")):
            # "Your name" intents MUST answer with the active character's display name and NEVER echo "Anish"
            for q_your in (
                "tumhara naam kya hai",
                "tumhara naam kya hai?",
                "tera naam kya hai",
                "what's your name",
                "what is your name",
                "who are you",
                "apna naam bata",
            ):
                ans_local = eng.match_chat(q_your, char_name=disp, long_term_memory=ltm, char_id=cid)
                assert ans_local is not None, f"Expected local reply for {q_your!r}"
                assert disp in ans_local, f"Expected {disp!r} in {ans_local!r} for {q_your!r}"
                assert "anish" not in ans_local.lower(), f"Leaked user name into {q_your!r}: {ans_local!r}"

                kind, ans_resolved, _ = resolve_chat_reply(
                    q_your,
                    router=router,
                    local_engine=eng,
                    char_name=disp,
                    char_id=cid,
                    smart_replies_online=False,
                    long_term_memory=ltm,
                )
                assert kind == "local_chat"
                assert disp in ans_resolved
                assert "anish" not in ans_resolved.lower()

            # "My name" intents MUST answer from user_profile.md with "Anish"
            for q_my in ("mera naam kya hai", "what's my name", "what is my name"):
                ans_my = eng.match_chat(q_my, char_name=disp, long_term_memory=ltm, char_id=cid)
                assert ans_my is not None and "Anish" in ans_my, f"Expected 'Anish' for {q_my!r}, got {ans_my!r}"
                assert disp.lower() not in ans_my.lower()

        # Even without LTM, "mera naam kya hai" must NOT fall into companion identity
        no_ltm_eng = LocalReplyEngine(seed=7, long_term_memory=None)
        no_ltm_my = no_ltm_eng.match_chat("mera naam kya hai", char_name="Yuki", long_term_memory=None, char_id="yuki")
        assert no_ltm_my is not None and "yuki" not in no_ltm_my.lower()

        # LLM prompt context labels user's name distinctly (never "tumhara naam Anish hai")
        prompt_ctx = ltm.build_prompt_context("cutiepie", query="name")
        assert "tumhara naam" not in prompt_ctx.lower()
        assert "Anish" in prompt_ctx
    finally:
        ltm.close()


# ==============================================================================
# 4. Listening Label Includes Active Character Display Name (With Fallback)
# ==============================================================================
def test_voice_subtitle_hud_listening_label_uses_active_character_with_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("APPDATA", str(tmp_path))

    bus = CompanionStateBus(voice_on=True, active_character="cutiepie")
    hud = VoiceSubtitleHUD(state_bus=bus)
    try:
        bus.set_voice_activity("listening")
        badge, color = hud._status_badge_spec()
        assert badge == "Mia is listening..."
        assert color == PALETTE["cyan"]

        bus.set_active_character("hiyori")
        badge_hi, _ = hud._status_badge_spec()
        assert badge_hi == "Hiyori is listening..."

        # Fallback to Mia or generic Listening when active_character is empty
        bus._active_character = ""
        badge_fb, _ = hud._status_badge_spec()
        assert badge_fb in ("Mia is listening...", "Listening...")

        # Paint sanity check with Mia listening label
        bus.set_active_character("cutiepie")
        hud.expand(animate=False)
        _APP.processEvents()
        img = hud.grab().toImage()
        assert not img.isNull()
    finally:
        hud.close()
