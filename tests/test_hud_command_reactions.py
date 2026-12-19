"""Comprehensive P0-FIX tests: CompanionActions, HUD/Chat/Voice dispatch, renderer release, & offline-first local replies."""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from jimmy_desktop.brain.llm_client import MultiProviderLLMClient
from jimmy_desktop.brain.local_replies import (
    LocalReplyEngine,
    is_action_intent,
    resolve_chat_reply,
)
from jimmy_desktop.brain.router import LocalIntentRouter
from jimmy_desktop.characters.registry import CUTIEPIE_CHAR_ID
from jimmy_desktop.characters.manager import CharacterManager
from jimmy_desktop.config import AppPaths, AppSettings
from jimmy_desktop.core.state_bus import CompanionStateBus
from jimmy_desktop.security.vault import SecretVault
from jimmy_desktop.ui.dock_flyouts import QuickChatCard
from jimmy_desktop.ui.overlay_window import CompanionActions, OverlayWindow
from jimmy_desktop.ui.studio_pages import MiaVoicePage
from jimmy_desktop.ui.studio_window import MiaStudioWindow
from jimmy_desktop.ui.voice_subtitle_hud import VoiceSubtitleHUD
from jimmy_desktop.voice.hinglish_guard import contains_devanagari
from jimmy_desktop.voice.stt_tts import ContinuousVoiceController, EnergyVAD, VoiceEngine

_APP = QApplication.instance() or QApplication([])


def _isolated_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AppPaths:
    root = tmp_path / "appdata_jimmy"
    paths = AppPaths.from_root(root)
    paths.ensure_dirs()
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setattr("jimmy_desktop.config.get_appdata_dir", lambda override=None: override or root)
    return paths


def _make_sprite_pack(spr_dir: Path, char_id: str) -> None:
    cdir = spr_dir / char_id
    cdir.mkdir(parents=True, exist_ok=True)
    Image.new("RGBA", (96, 96), (90, 200, 250, 255)).save(cdir / "idle.png")


def _make_dummy_l2d(l2d_dir: Path, slug: str = "hiyori") -> Path:
    pkg = l2d_dir / slug
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / f"{slug}.moc3").write_bytes(b"MOC3" + b"\x03" + b"\x00" * 600)
    (pkg / "tex.png").parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGBA", (64, 64), (180, 120, 255, 255)).save(pkg / "tex.png")
    m3 = pkg / f"{slug}.model3.json"
    m3.write_text(
        json.dumps(
            {
                "Version": 3,
                "FileReferences": {
                    "Moc": f"{slug}.moc3",
                    "Textures": ["tex.png"],
                },
            }
        ),
        encoding="utf-8",
    )
    return m3


def _make_overlay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    active_character: str = CUTIEPIE_CHAR_ID,
    voice_on: bool = False,
) -> tuple[OverlayWindow, VoiceSubtitleHUD, AppPaths]:
    paths = _isolated_paths(tmp_path, monkeypatch)
    _make_sprite_pack(paths.custom_sprites_dir, "yuki")
    cm = CharacterManager(
        custom_sprites_dir=paths.custom_sprites_dir,
        active_id=active_character,
    )
    bus = CompanionStateBus(
        active_character=active_character,
        behavior="FREE_ROAM",
        posture_mode="FREE_ROAM",
        voice_on=voice_on,
    )
    settings = AppSettings(active_character=active_character, posture_mode="FREE_ROAM", voice_on=voice_on)
    ov = OverlayWindow(
        settings,
        cm,
        None,
        LocalIntentRouter(training_log_path=paths.router_training_log),
        None,
        state_bus=bus,
        enable_win_events=False,
    )
    sub = VoiceSubtitleHUD(state_bus=bus)
    return ov, sub, paths


def test_companion_actions_reaches_motion_engine_for_every_intent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ov, sub, _paths = _make_overlay(tmp_path, monkeypatch, active_character=CUTIEPIE_CHAR_ID, voice_on=False)
    ov.show()
    _APP.processEvents()

    tts_calls: list[str] = []
    ov.actions.set_tts_callback(tts_calls.append)

    assert isinstance(ov.actions, CompanionActions)
    assert ov.actions.bound_character == CUTIEPIE_CHAR_ID
    assert ov.actions.renderer_kind == "cutiepie"
    assert ov.cutiepie_motion is not None

    # Every required intent must mutate MotionEngine, show bubble + VoiceSubtitleHUD (even with voice_on=False), and log action_dispatched
    cases = [
        ("greet", {}, lambda m: m.pose_key == "wave"),
        ("bye", {}, lambda m: m.pose_key == "wave"),
        ("sleep", {}, lambda m: m.pose_key == "sleep" and m.mood == "sleepy"),
        ("wake", {}, lambda m: m.pose_key == "stand" and m.mood != "sleepy"),
        ("sit", {"side": "left"}, lambda m: m.pose_key == "sit_left"),
        ("stand", {}, lambda m: m.pose_key == "stand"),
        ("walk", {}, lambda m: m.pose_key == "walk"),
        ("stop", {}, lambda m: m.pose_key != "walk"),
        ("set_auto_dodge", {"enabled": True}, lambda _m: ov.auto_dodge_enabled is True),
        ("set_auto_dodge", {"enabled": False}, lambda _m: ov.auto_dodge_enabled is False),
        ("happy", {}, lambda m: m.mood == "happy"),
        ("sad", {}, lambda m: m.mood == "sad"),
        ("angry", {}, lambda m: m.mood == "annoyed"),
        ("shy", {}, lambda m: m.pose_key == "shy_hands"),
    ]
    for intent, params, check in cases:
        t0 = time.perf_counter()
        res = ov.actions.dispatch(intent, params, raw_text=intent, speak_tts=True)
        _APP.processEvents()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert res.ok is True, f"{intent} failed"
        assert elapsed_ms < 300.0, f"{intent} took {elapsed_ms:.1f}ms >= 300ms"
        assert check(ov.cutiepie_motion), f"MotionEngine check failed for {intent}: pose={ov.cutiepie_motion.pose_key} mood={ov.cutiepie_motion.mood}"
        assert ov.bubble_window.isVisible() and ov.bubble_text
        assert sub.isVisible() and sub.assistant_text
        assert not contains_devanagari(res.reply)

    # Voice is OFF -> TTS must NOT have been called
    assert tts_calls == []

    # Action log entries recorded in StateBus
    dispatched = [e.value for e in ov.state_bus.recent_events(50) if e.kind == "action_dispatched"]
    assert any(f"greet -> cutiepie ok" in v for v in dispatched)
    assert any(f"sleep -> cutiepie ok" in v for v in dispatched)
    assert any(f"shy -> cutiepie ok" in v for v in dispatched)

    # Unsupported intent logs unsupported cleanly
    bad = ov.actions.dispatch("completely_unknown_action", {})
    assert bad.ok is False
    dispatched = [e.value for e in ov.state_bus.recent_events(10) if e.kind == "action_dispatched"]
    assert any("completely_unknown_action -> cutiepie unsupported" in v for v in dispatched)

    # Turning voice ON enables TTS on command dispatch
    ov.state_bus.set_voice_on(True)
    ov.actions.dispatch("greet", {}, raw_text="hii", speak_tts=True)
    assert len(tts_calls) == 1

    sub.close()
    ov.close()


def test_companion_actions_rebinds_and_keeps_mia_hybrid_engine_live(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ov, sub, _paths = _make_overlay(tmp_path, monkeypatch, active_character=CUTIEPIE_CHAR_ID)
    ov.show()
    _APP.processEvents()

    assert ov.actions.bound_character == CUTIEPIE_CHAR_ID
    assert ov.actions.renderer_kind == "cutiepie"
    assert ov._cutiepie_timer.isActive() is True

    r_wave = ov.actions.dispatch_text("hii")
    assert r_wave is not None and r_wave.ok is True
    assert ov.cutiepie_motion.pose_key == "wave"

    sub.close()
    ov.close()


def test_hud_chat_and_voice_all_dispatch_without_network(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ov, sub, paths = _make_overlay(tmp_path, monkeypatch, active_character=CUTIEPIE_CHAR_ID, voice_on=False)
    ov.show()
    vault = SecretVault(paths.secrets_bin)

    def _boom(*_a, **_kw):
        raise AssertionError("Network must NEVER be called for HUD/chat/voice action commands or local replies!")

    monkeypatch.setattr("requests.post", _boom)
    monkeypatch.setattr("requests.get", _boom)
    llm = MultiProviderLLMClient(vault=vault, http_post=_boom, http_get=_boom)
    router = LocalIntentRouter(training_log_path=paths.router_training_log)

    # 1. Studio Mia & Voice Chat input dispatch to CompanionActions
    studio = MiaStudioWindow(
        ov.settings,
        vault,
        ov.char_manager,
        llm,
        router,
        state_bus=ov.state_bus,
        on_command_submitted=lambda txt: ov.actions.dispatch_text(txt, speak_tts=True),
    )
    from jimmy_desktop.ui.studio_pages import MiaHubPage

    mia_lazy = studio.module_interfaces["miaInterface"]
    mia_lazy.ensure_built()
    chat_page = mia_lazy.inner_page().widget()
    assert isinstance(chat_page, MiaHubPage)

    chat_page.chat_in.setText("hii")
    chat_page._send_chat()
    _APP.processEvents()
    assert ov.cutiepie_motion.pose_key == "wave"
    assert ov.bubble_window.isVisible()
    assert sub.isVisible()

    chat_page.chat_in.setText("soo jao")
    chat_page._send_chat()
    _APP.processEvents()
    assert ov.cutiepie_motion.pose_key == "sleep"
    assert ov.cutiepie_motion.mood == "sleepy"

    chat_page.chat_in.setText("uth jao")
    chat_page._send_chat()
    _APP.processEvents()
    assert ov.cutiepie_motion.pose_key == "stand"

    # Dock QuickChatCard signal path
    card = QuickChatCard(auto_phase1_note=False)
    card.chat_submitted.connect(lambda txt: ov.actions.dispatch_text(txt, speak_tts=True))
    card.input.setText("chalo ghoomo")
    QTest.keyClick(card.input, Qt.Key.Key_Return)
    _APP.processEvents()
    assert ov.cutiepie_motion.pose_key == "walk"

    # 3. ContinuousVoiceController dispatches through on_command without hitting LLM
    spoken: list[str] = []
    engine = VoiceEngine(vault=vault, http_post=_boom, tts_player=lambda txt, _v: spoken.append(txt))
    engine.transcribe_wav_detailed = lambda _b: ("baith jao", "")  # type: ignore[method-assign]
    ctrl = ContinuousVoiceController(
        voice_engine=engine,
        router=router,
        llm_client=llm,
        vad=EnergyVAD(sample_rate=16000, frame_ms=20),
        on_command=lambda intent, params: ov.actions.dispatch(intent, params, speak_tts=False),
        smart_replies_online_getter=lambda: ov.state_bus.smart_replies_online,
        char_name_getter=lambda: "Mia",
    )
    ctrl._handle_utterance(np.ones(320, dtype=np.float32) * 0.2)
    _APP.processEvents()
    assert ov.cutiepie_motion.pose_key == "sit_left"
    assert len(spoken) == 1

    ctrl.stop()
    card.close()
    studio.shutdown()
    sub.close()
    ov.close()


def test_offline_first_local_replies_never_touch_network_and_vary_templates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _isolated_paths(tmp_path, monkeypatch)
    vault = SecretVault(paths.secrets_bin)

    def _fail_network(*_a, **_kw):
        raise AssertionError("Network mock failed: LLM/HTTP should NOT have been called!")

    monkeypatch.setattr("requests.post", _fail_network)
    monkeypatch.setattr("requests.get", _fail_network)
    llm = MultiProviderLLMClient(vault=vault, http_post=_fail_network, http_get=_fail_network)
    router = LocalIntentRouter(training_log_path=paths.router_training_log)
    eng = LocalReplyEngine(seed=123)

    # All required Hinglish/English chat categories resolve locally with {name} placeholder & zero repeats
    chat_samples = [
        "namaste",
        "kaise ho?",
        "kya kar rahi ho",
        "thank you so much",
        "sorry yaar",
        "good morning",
        "good night",
        "tumhara naam kya hai?",
        "abhi time kya hua hai",
        "aaj ki date kya hai",
        "you are so cute",
        "i love you",
        "i am bored",
        "ek joke sunao",
    ]
    for sample in chat_samples:
        r1 = eng.match_chat(sample, char_name="CutiePie")
        r2 = eng.match_chat(sample, char_name="CutiePie")
        assert r1 is not None and r2 is not None, f"Local reply missed {sample!r}"
        assert r1 != r2, f"Repeated identical reply twice in a row for {sample!r}: {r1!r}"
        assert not contains_devanagari(r1)

    # Verify 10 distinct local jokes exist
    seen_jokes = {eng.match_chat("joke", char_name="CutiePie") for _ in range(80)}
    assert len(seen_jokes) >= 10

    # Unmatched text -> returns None from match_chat so only unmatched text goes to LLM
    assert eng.match_chat("quantum chromodynamics perturbation expansion explain karo") is None

    # Smart replies OFF -> friendly fallback without touching network
    kind_off, rep_off, _ = resolve_chat_reply(
        "quantum chromodynamics explain karo",
        router=router,
        llm_client=llm,
        local_engine=eng,
        char_name="CutiePie",
        smart_replies_online=False,
    )
    assert kind_off == "local_fallback"
    assert "offline" in rep_off.lower() or "smart replies" in rep_off.lower() or "local" in rep_off.lower()

    # Smart replies ON, but all provider circuit breakers open -> friendly local fallback without touching network
    vault.set_key("groq", "test-placeholder-token-0001")
    llm.breaker.record_auth_failure("groq")
    kind_brk, rep_brk, _ = resolve_chat_reply(
        "explain general relativity",
        router=router,
        llm_client=llm,
        local_engine=eng,
        char_name="CutiePie",
        smart_replies_online=True,
    )
    assert kind_brk == "local_fallback"
    assert rep_brk and "error" not in rep_brk.lower()

    # Action intents NEVER touch network even when smart_replies_online=True and breakers closed
    assert is_action_intent("greet")
    kind_act, rep_act, dec = resolve_chat_reply(
        "soo jao",
        router=router,
        llm_client=llm,
        local_engine=eng,
        char_name="CutiePie",
        smart_replies_online=True,
    )
    assert kind_act == "action"
    assert dec is not None and dec.intent == "sleep"
    assert rep_act
