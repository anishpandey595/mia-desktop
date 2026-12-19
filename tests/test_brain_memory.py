"""Unit tests for Phase 1B/1B.1 Offline SQLite FTS5, Shared User Profile, Durability & Labels."""

from __future__ import annotations

import json
import os
import socket
import time
from pathlib import Path
from typing import Any

import pytest
from PySide6.QtWidgets import QApplication

from jimmy_desktop.brain.llm_client import MultiProviderLLMClient
from jimmy_desktop.brain.local_replies import LocalReplyEngine, resolve_chat_reply
from jimmy_desktop.brain.memory import (
    MAX_CHARACTER_MEMORY_CHARS,
    MAX_USER_PROFILE_CHARS,
    PROMPT_SNIPPETS_MAX_CHARS,
    CharacterNotesData,
    CoreMemoryData,
    LongTermMemory,
    format_hinglish_list,
)
from jimmy_desktop.brain.router import LocalIntentRouter
from jimmy_desktop.characters.manager import CharacterManager
from jimmy_desktop.config import AppPaths, AppSettings
from jimmy_desktop.core.state_bus import CompanionStateBus
from jimmy_desktop.security.vault import SecretVault
from jimmy_desktop.ui.dock_flyouts import QuickChatCard
from jimmy_desktop.ui.studio_pages import MiaVoicePage
from jimmy_desktop.ui.voice_subtitle_hud import VoiceSubtitleHUD

_APP = QApplication.instance() or QApplication([])


def _isolated_mem(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    now_box: list[float] | None = None,
    llm_client: Any = None,
    smart_memory_online: bool = False,
    use_thread_pool: bool = False,
    sqlite_version_override: tuple[int, int, int] | None = None,
) -> LongTermMemory:
    monkeypatch.setenv("APPDATA", str(tmp_path))
    tb = now_box if now_box is not None else [1_760_000_000.0]
    return LongTermMemory(
        tmp_path / "memory.sqlite",
        memory_dir=tmp_path / "memory",
        enabled=True,
        smart_memory_online=smart_memory_online,
        llm_client=llm_client,
        clock_fn=lambda: tb[0],
        use_thread_pool=use_thread_pool,
        sqlite_version_override=sqlite_version_override,
    )


def _fail_network(*_args, **_kwargs):
    raise AssertionError("Network HTTP/socket call must NOT happen in offline/default mode!")


def test_shared_user_profile_across_characters_and_cache_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(socket.socket, "connect", _fail_network)
    ltm = _isolated_mem(tmp_path, monkeypatch)
    try:
        eng = LocalReplyEngine(seed=1, long_term_memory=ltm)
        router = LocalIntentRouter(training_log_path=tmp_path / "r.jsonl")

        for msg in (
            "mera naam Anish hai",
            "mujhe anime pasand hai",
            "I like chai",
            "mujhe traffic pasand nahi",
            "main Delhi mein rehta hoon",
            "mera birthday 14 May ko hai",
            "main coding karta hoon",
            "mere dost ka naam Rohit hai",
            "mere bhai ka naam Aman hai",
            "yaad rakhna dark theme favourite hai",
        ):
            kind, reply, _ = resolve_chat_reply(
                msg,
                router=router,
                local_engine=eng,
                char_name="CutiePie",
                char_id="cutiepie",
                smart_replies_online=False,
                long_term_memory=ltm,
            )
            assert kind == "local_chat"
            assert reply

        # Stored in shared user_profile.md (not only cutiepie.md)
        prof_path = ltm.user_profile_path()
        assert prof_path.exists() and prof_path.name == "user_profile.md"

        # Every character reads the SAME shared profile seamlessly
        for cid, disp in (
            ("cutiepie", "Mia"),
            ("hiyori", "Hiyori"),
            ("yuki", "Yuki"),
            ("vivian", "Vivian"),
            ("cosmic_slime", "Cosmic Slime"),
        ):
            q_name = eng.match_chat("mera naam kya hai", char_name=disp, char_id=cid)
            assert q_name and "Anish" in q_name
            q_like = eng.match_chat("mujhe kya pasand hai", char_name=disp, char_id=cid)
            assert q_like and "anime" in q_like
            summary = eng.match_chat("mere baare mein kya yaad hai", char_name=disp, char_id=cid)
            assert summary and "Anish" in summary and "anime" in summary
            greet = eng.match_chat("hii", char_name=disp, char_id=cid)
            assert greet and "Anish" in greet
            assert disp in greet or "ready" in greet.lower() or "sun" in greet.lower() or "batao" in greet.lower()
            if cid != "cutiepie":
                assert "CutiePie" not in (greet or "")

        # Overwrite on one character + cache invalidation reflects immediately on another
        eng.match_chat("mera naam Kabir hai", char_name="Vivian", char_id="vivian")
        ltm.invalidate_cache()
        assert "Kabir" in (eng.match_chat("mera naam kya hai", char_name="Hiyori", char_id="hiyori") or "")
        # Relationship notes stored separately from user_profile.md and capped <= 800
        ltm.save_character_notes(
            "vivian",
            CharacterNotesData(notes=[f"shared inside joke number {i:03d}" for i in range(40)]),
            char_display="Vivian",
        )
        notes_p = ltm.core_memory_path("vivian")
        assert notes_p.exists()
        assert len(notes_p.read_text(encoding="utf-8")) <= MAX_CHARACTER_MEMORY_CHARS
    finally:
        ltm.close()


def test_legacy_migration_idempotent_with_backup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APPDATA", str(tmp_path))
    mem_dir = tmp_path / "memory"
    mem_dir.mkdir(parents=True, exist_ok=True)
    legacy_cp = mem_dir / "cutiepie.md"
    legacy_yk = mem_dir / "yuki.md"
    legacy_cp.write_text("# Core Memory (CutiePie)\n- User name: Anish\n- Likes: anime\n", encoding="utf-8")
    legacy_yk.write_text("# Core Memory (Yuki)\n- User name: Anish\n- Likes: anime, ramen\n- Location: Pune\n", encoding="utf-8")

    ltm = LongTermMemory(tmp_path / "memory.sqlite", memory_dir=mem_dir, use_thread_pool=False)
    try:
        prof = ltm.load_user_profile()
        assert prof.user_name == "Anish"
        assert prof.likes == ["anime", "ramen"]
        assert prof.location == "Pune"
        assert (mem_dir / "cutiepie.md.bak").exists()
        assert (mem_dir / "yuki.md.bak").exists()
        assert "# Character Notes" in legacy_cp.read_text(encoding="utf-8")
        assert ltm.user_profile_path().exists()

        # Re-running migration stays 100% idempotent (no duplicate likes or errors)
        migrated_again = ltm.migrate_legacy_character_memories()
        assert migrated_again == 0
        assert ltm.load_user_profile().likes == ["anime", "ramen"]
    finally:
        ltm.close()


def test_durable_restart_pending_worker_and_wal_checkpoint_truncate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(socket.socket, "connect", _fail_network)
    db_path = tmp_path / "memory.sqlite"
    mem_dir = tmp_path / "memory"

    # Simulate live session with real QThreadPool queue + immediate quit
    ltm1 = LongTermMemory(db_path, memory_dir=mem_dir, use_thread_pool=True)
    for i in range(15):
        ltm1.record_turn_async("cutiepie", "fact", f"fact filler text {i} to grow WAL frames", extract_facts=False)
    ltm1.record_turn_async("cutiepie", "user", "mera naam Anish hai", extract_facts=True)
    ltm1.record_turn_async("cutiepie", "user", "mujhe anime pasand hai", extract_facts=True)
    wal_path = db_path.with_name(db_path.name + "-wal")
    # Immediate shutdown drains worker queue, runs PRAGMA wal_checkpoint(TRUNCATE), and closes DB
    ltm1.close()

    assert not wal_path.exists() or wal_path.stat().st_size == 0

    # Relaunch fresh store on same tmp_path & switch to hiyori / vivian -> facts and persisted memories both present!
    ltm2 = LongTermMemory(db_path, memory_dir=mem_dir, use_thread_pool=False)
    try:
        assert ltm2.turn_count("cutiepie") == 15
        eng = LocalReplyEngine(long_term_memory=ltm2)
        assert "Anish" in (eng.match_chat("mera naam kya hai", char_name="Hiyori", char_id="hiyori") or "")
        assert "anime" in (eng.match_chat("mujhe kya pasand hai", char_name="Vivian", char_id="vivian") or "")
    finally:
        ltm2.close()


def test_extraction_safety_negations_questions_stopwords_and_speech_polish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ltm = _isolated_mem(tmp_path, monkeypatch)
    try:
        c = CoreMemoryData()
        assert c.apply_local_rules("mera naam Anish hai yaar")[0] is True
        assert c.user_name == "Anish"

        # Negations & questions must NOT mutate
        assert c.apply_local_rules("mera naam Rahul nahi hai")[0] is False
        assert c.user_name == "Anish"
        assert c.apply_local_rules("my name is not Bob")[0] is False
        assert c.apply_local_rules("mera naam kya hai")[0] is False
        assert c.apply_local_rules("mera naam kya hai?")[0] is False
        assert c.apply_local_rules("main kaam nahi karta")[0] is False
        assert c.occupation == ""

        # Dislikes stored cleanly, never as likes
        assert c.apply_local_rules("mujhe coding pasand nahi hai")[0] is True
        assert "coding" in c.dislikes and "coding" not in c.likes

        # Stopwords / question words rejected
        for bad in ("kya", "kaun", "nahi", "kuch", "ye", "wo"):
            c.apply_local_rules(f"mera naam {bad} hai")
            c.apply_local_rules(f"mujhe {bad} pasand hai")
        assert c.user_name == "Anish"
        assert not any(bad in c.likes for bad in ("kya", "kaun", "nahi", "kuch", "ye", "wo"))

        # Values > 40 chars rejected
        long_val = "A" * 45
        c.apply_local_rules(f"mera naam {long_val} hai")
        assert c.user_name == "Anish"

        # Speech polish: commas + final aur, max 3 facts then 'aur bhi kuch baatein'
        assert format_hinglish_list(["fact A", "fact B"]) == "fact A aur fact B"
        assert format_hinglish_list(["fact A", "fact B", "fact C"]) == "fact A, fact B aur fact C"
        assert format_hinglish_list(["f1", "f2", "f3", "f4"]) == "f1, f2, f3 aur bhi kuch baatein"
    finally:
        ltm.close()


def test_active_character_identity_across_chat_ui_and_subtitle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(socket.socket, "connect", _fail_network)
    monkeypatch.setenv("APPDATA", str(tmp_path))
    cm = CharacterManager(
        custom_sprites_dir=tmp_path / "cs",
        active_id="cutiepie",
    )
    assert cm.get_speaker_name("vivian") == "Vivian"
    assert cm.get_speaker_name("hiyori") == "Hiyori"
    assert cm.get_speaker_name("cutiepie") == "Mia"

    card = QuickChatCard(auto_phase1_note=False, speaker_name="Vivian")
    assert "Vivian Chat" in card.title_lbl.text()
    assert "Vivian" in card.input.placeholderText()
    card.set_reply("Haan bhai!")
    assert "<b>Vivian:</b>" in card._bubble_widgets[-1].lbl.text()
    card.set_character_name("Hiyori")
    assert "Hiyori Chat" in card.title_lbl.text()
    card.set_reply("Ready hoon!")
    assert "<b>Hiyori:</b>" in card._bubble_widgets[-1].lbl.text()
    card.close()

    bus = CompanionStateBus(active_character="vivian")
    sub = VoiceSubtitleHUD(state_bus=bus)
    assert sub._active_speaker_name() == "Vivian"
    bus.set_active_character("hiyori")
    assert sub._active_speaker_name() == "Hiyori"
    sub.close()


def test_trigram_unicode61_fallback_and_hinglish_devanagari_fts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ltm_tri = _isolated_mem(tmp_path / "tri", monkeypatch)
    try:
        assert ltm_tri.fts_tokenizer == "trigram"
        assert ltm_tri.schema_version() == "1"
        ltm_tri.record_turn("cutiepie", "fact", "Haan mujhe One Piece anime bahut pasand hai")
        ltm_tri.record_turn("cutiepie", "fact", "नमस्ते दोस्त, चाय पीते हैं शाम को")
        ltm_tri.record_turn("cutiepie", "memory", "Chalo chai aur anime discuss karte hain")

        t0 = time.perf_counter()
        hits_hing = ltm_tri.fts_search("cutiepie", "anime", limit=3)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert hits_hing and any("anime" in txt.lower() for _r, txt in hits_hing)
        assert elapsed_ms < 50.0

        hits_deva = ltm_tri.fts_search("cutiepie", "नमस्ते", limit=3)
        assert hits_deva and any("नमस्ते" in txt for _r, txt in hits_deva)
    finally:
        ltm_tri.close()

    ltm_uni = _isolated_mem(tmp_path / "uni", monkeypatch, sqlite_version_override=(3, 30, 0))
    try:
        assert ltm_uni.fts_tokenizer == "unicode61"
        ltm_uni.record_turn("yuki", "fact", "Haan bhai biryani aur chai ready hai")
        ltm_uni.record_turn("yuki", "fact", "आज मौसम बढ़िया है")
        assert ltm_uni.fts_search("yuki", "biryani", limit=3)
        assert ltm_uni.fts_search("yuki", "मौसम", limit=3)
    finally:
        ltm_uni.close()


def test_redaction_reasoning_filter_cap_and_prompt_injection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ltm = _isolated_mem(tmp_path, monkeypatch)
    try:
        secret_tok = "nvapi-" + "AbCdEfGhIjKlMnOpQrStUvWx"
        ltm.record_turn(
            "cutiepie",
            "assistant",
            f"<think>internal chain of thought</think>\nKey is Bearer supersecret999 and {secret_tok}",
            extract_facts=False,
        )
        hits = ltm.fts_search("cutiepie", "Key", limit=3)
        stored_all = " ".join(txt for _r, txt in hits)
        assert "internal chain" not in stored_all
        assert "<think" not in stored_all.lower()
        assert secret_tok not in stored_all
        assert "supersecret999" not in stored_all

        for i in range(60):
            ltm.record_turn("cutiepie", "user", f"yaad rakhna custom item {i:03d}")
        prof_path = ltm.user_profile_path()
        assert prof_path.exists()
        assert len(prof_path.read_text(encoding="utf-8")) <= MAX_USER_PROFILE_CHARS

        ctx = ltm.build_prompt_context("cutiepie", query="custom", max_chars=PROMPT_SNIPPETS_MAX_CHARS)
        assert len(ctx) <= PROMPT_SNIPPETS_MAX_CHARS

        captured_sys: list[str] = []

        class _OkResp:
            status_code = 200

            def json(self) -> dict[str, Any]:
                return {"choices": [{"message": {"content": "Haan ji!"}}]}

        vault = SecretVault(tmp_path / "sec.bin")
        vault.set_key("groq", "test-groq-prompt-001")
        llm = MultiProviderLLMClient(
            vault=vault,
            provider_priority=["groq"],
            http_post=lambda url, headers=None, json=None, timeout=None: (
                captured_sys.append(json["messages"][0]["content"]),
                _OkResp(),
            )[1],
            long_term_memory=ltm,
            active_character_provider=lambda: "hiyori",
        )
        llm.chat("custom batao")
        assert captured_sys and "Long-term memory:" in captured_sys[0]
    finally:
        ltm.close()


def test_online_smart_memory_debounce_json_validation_and_skip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    now_box = [1_760_000_000.0]
    llm_calls: list[str] = []
    mode_resp = ["valid"]

    class _MockLLM:
        vault = None

        def chat(self, prompt: str):
            llm_calls.append(prompt)
            if mode_resp[0] == "valid":
                txt = '<think>skip</think>{"add": ["likes espresso", "my name is Dev"], "remove": []}'
                return type("R", (), {"text": txt})()
            if mode_resp[0] == "bad_json":
                return type("R", (), {"text": "not valid json {"})()
            if mode_resp[0] == "wrong_schema":
                return type("R", (), {"text": '{"add": 123, "remove": "oops"}'})()
            raise RuntimeError("network timeout")

    vault = SecretVault(tmp_path / "sv.bin")
    vault.set_key("groq", "test-groq-online-mem")
    mock_llm = _MockLLM()
    mock_llm.vault = vault

    ltm = _isolated_mem(
        tmp_path,
        monkeypatch,
        now_box=now_box,
        llm_client=mock_llm,
        smart_memory_online=True,
        use_thread_pool=False,
    )
    try:
        ltm.record_turn("cutiepie", "user", "hello there")
        ltm.record_turn("cutiepie", "user", "nice weather")
        assert len(llm_calls) == 0

        ltm.record_turn("cutiepie", "user", "going for coffee")
        assert len(llm_calls) == 1
        prof = ltm.load_user_profile()
        assert prof.user_name == "Dev"
        assert any("espresso" in f for f in prof.facts)

        now_box[0] += 60.0
        for _ in range(3):
            ltm.record_turn("cutiepie", "user", "still busy coding")
        assert len(llm_calls) == 1

        now_box[0] += 70.0
        mode_resp[0] = "bad_json"
        ltm.record_turn("cutiepie", "user", "still at work")
        assert len(llm_calls) == 2

        now_box[0] += 130.0
        mode_resp[0] = "wrong_schema"
        for _ in range(3):
            ltm.record_turn("cutiepie", "user", "another turn")
        assert ltm.load_user_profile().user_name == "Dev"

        now_box[0] += 130.0
        mode_resp[0] = "err"
        for _ in range(3):
            ltm.record_turn("cutiepie", "user", "failing turn")
        assert ltm.load_user_profile().user_name == "Dev"
    finally:
        ltm.close()


def test_pruning_90d_monthly_vacuum_and_studio_ui_fts_info(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    now_box = [1_760_000_000.0]
    ltm = _isolated_mem(tmp_path, monkeypatch, now_box=now_box, use_thread_pool=True)
    try:
        ltm.record_turn_async("cutiepie", "fact", "mera naam Aarav hai", ts=now_box[0] - (100 * 86400))
        ltm.record_turn_async("cutiepie", "fact", "recent fact yesterday", ts=now_box[0] - 86400)
        assert ltm.wait_idle(2.0) is True
        assert ltm.turn_count("cutiepie") == 2

        deleted, vacuumed = ltm.prune_old_turns(max_age_days=90, now_ts=now_box[0], allow_vacuum=True)
        assert deleted == 1
        assert vacuumed is True
        assert ltm.turn_count("cutiepie") == 1

        deleted2, vacuumed2 = ltm.prune_old_turns(max_age_days=90, now_ts=now_box[0] + 5 * 86400, allow_vacuum=True)
        assert deleted2 == 0
        assert vacuumed2 is False

        paths = AppPaths.from_root(tmp_path / "app")
        paths.ensure_dirs()
        monkeypatch.setattr("jimmy_desktop.config.get_appdata_dir", lambda override=None: override or paths.root)
        settings = AppSettings(memory_enabled=True, smart_memory_online=False)
        bus = CompanionStateBus(active_character="cutiepie")
        cm = CharacterManager(
            custom_sprites_dir=paths.custom_sprites_dir,
            active_id="cutiepie",
        )
        vp = MiaVoicePage(
            settings,
            bus,
            cm,
            MultiProviderLLMClient(SecretVault(tmp_path / "v_vp.bin")),
            long_term_memory=ltm,
        )
        assert cm.get_speaker_name(bus.active_character) == "Mia"
        vp.release_resources()
    finally:
        ltm.close()
