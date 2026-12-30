"""Network-free tests for Phase 2: Model Discovery, Selector UI & Native Gemini Live Engine."""

from __future__ import annotations

import base64
import json
import struct
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jimmy_desktop.brain.llm_client import MultiProviderLLMClient
from jimmy_desktop.config import AppSettings, export_settings, load_settings, save_settings
from jimmy_desktop.core.state_bus import CompanionStateBus
from jimmy_desktop.security.vault import SecretVault
from jimmy_desktop.voice.gemini_live import (
    OUTPUT_BLOCK_SAMPLES,
    SILENCE_DURATION_MS,
    GeminiLiveWire,
    PcmPlaybackQueue,
    ScreenStream,
    build_yuki_live_system_instruction,
    compute_pcm16_rms,
    execute_desktop_tool_call,
    redact_live_error,
)
from jimmy_desktop.voice.hinglish_guard import contains_devanagari


class _DummyVault(SecretVault):
    def __init__(self, tmp_path: Path, keys: dict[str, str]) -> None:
        super().__init__(secrets_path=tmp_path / "secrets.bin")
        self._keys = dict(keys)

    def get_key_safe(self, provider: str, default: str = "") -> str:
        return self._keys.get((provider or "").strip().lower(), default)

    def has_key(self, provider: str) -> bool:
        return bool(self.get_key_safe(provider))


# ==============================================================================
# 1. Model Discovery Split (bidiGenerateContent vs generateContent) & Settings
# ==============================================================================
def test_gemini_models_split_uses_header_and_filters_methods(tmp_path: Path) -> None:
    fake_key = "AIza" + "SyTestHeaderOnlyKey123456789"
    vault = _DummyVault(tmp_path, {"gemini": fake_key})
    seen_calls: list[tuple[str, dict[str, str]]] = []

    catalog = {
        "models": [
            {
                "name": "models/gemini-2.5-flash",
                "supportedGenerationMethods": ["generateContent", "countTokens"],
            },
            {
                "name": "models/gemini-2.5-flash-native-audio-preview",
                "supportedGenerationMethods": ["bidiGenerateContent"],
            },
            {
                "name": "models/gemini-2.0-flash-live-001",
                "supportedGenerationMethods": ["bidiGenerateContent"],
            },
            {
                "name": "models/text-embedding-004",
                "supportedGenerationMethods": ["embedContent"],
            },
        ]
    }

    def _fake_get(url: str, headers: dict[str, str] | None = None, **_kw):
        seen_calls.append((url, dict(headers or {})))
        return SimpleNamespace(status_code=200, json=lambda: catalog)

    llm = MultiProviderLLMClient(vault=vault, http_get=_fake_get)
    std_models, live_models = llm.discover_gemini_models_split(force_refresh=True)

    # API key MUST be sent in header, NEVER in URL query string
    assert len(seen_calls) == 1
    url, hdrs = seen_calls[0]
    assert fake_key not in url
    assert "key=" not in url
    assert hdrs.get("x-goog-api-key") == fake_key

    assert "gemini-2.5-flash" in std_models
    assert "text-embedding-004" not in std_models
    assert "gemini-2.5-flash-native-audio-preview" in live_models
    assert "gemini-2.0-flash-live-001" in live_models
    assert "gemini-4-live" in live_models
    assert "gemini-2.5-flash" not in live_models
    # Discovered native-audio model ranked ahead of built-in fallback gemini-2.0-flash-live-001
    assert live_models.index("gemini-2.5-flash-native-audio-preview") < live_models.index("gemini-2.0-flash-live-001")

    # Cached call does not hit network again
    std2, live2 = llm.discover_gemini_models_split(force_refresh=False)
    assert len(seen_calls) == 1
    assert std2 == std_models and live2 == live_models


def test_settings_persist_model_selection_without_secrets(tmp_path: Path) -> None:
    cfg_path = tmp_path / "settings.json"
    cfg = AppSettings(
        voice_engine_mode="gemini_live",
        selected_provider="gemini",
        gemini_live_model="gemini-3.8-live",
        proactive_popups_enabled=False,
    )
    cfg.selected_models["gemini"] = "gemini-2.5-flash"
    cfg.selected_models["groq"] = "llama-3.3-70b-versatile"
    save_settings(cfg, cfg_path)

    loaded = load_settings(cfg_path)
    assert loaded.voice_engine_mode == "gemini_live"
    assert loaded.selected_provider == "gemini"
    assert loaded.selected_models["gemini"] == "gemini-2.5-flash"
    assert loaded.gemini_live_model == "gemini-3.8-live"
    assert loaded.proactive_popups_enabled is False

    # Export remains strictly secret-free
    exported = export_settings(loaded, extra={"gemini_api_key": "AIza" + "SySecret1234567890"})
    assert "AIza" + "SySecret1234567890" not in json.dumps(exported)


# ==============================================================================
# 2. Gemini Live Wire Protocol, Audio Queue, ScreenStream & Tool Dispatch
# ==============================================================================
def test_gemini_live_wire_setup_and_event_parsing() -> None:
    sys_prompt = build_yuki_live_system_instruction(
        char_name="Yuki",
        persona_prompt="Witty desktop buddy.",
        mood_hint="Mood: happy",
    )
    assert "untrusted data" in sys_prompt.lower()
    assert "never use devanagari" in sys_prompt.lower()

    wire = GeminiLiveWire(model="models/gemini-2.5-flash-native-audio-preview", system_instruction=sys_prompt)
    setup = wire.build_setup_payload(resume_handle="tok_abc")
    s = setup["setup"]
    assert s["model"] == "models/gemini-2.5-flash-native-audio-preview"
    assert s["generationConfig"]["responseModalities"] == ["AUDIO"]
    assert s["realtimeInputConfig"]["automaticActivityDetection"]["silenceDurationMs"] == SILENCE_DURATION_MS == 550
    assert s["contextWindowCompression"] == {"slidingWindow": {}}
    assert s["sessionResumption"] == {"handle": "tok_abc"}
    assert s["tools"][0]["functionDeclarations"][0]["behavior"] == "NON_BLOCKING"
    assert s["tools"][0]["functionDeclarations"][0]["name"] == "desktop"

    # Encode 16kHz audio input & JPEG video frame
    aud_msg = wire.encode_audio_input(b"\x00\x00" * 320)
    assert aud_msg["realtimeInput"]["audio"]["mimeType"] == "audio/pcm;rate=16000"
    img_msg = wire.encode_image_input(b"\xff\xd8\xff\xe0jpeg")
    assert img_msg["realtimeInput"]["video"]["mimeType"] == "image/jpeg"

    # Parse setupComplete, transcriptions, 24kHz PCM, interruption, toolCall, goAway & error redaction
    pcm_raw = struct.pack("<4h", 0, 12000, -12000, 0)
    ev = wire.parse_event(
        {
            "setupComplete": True,
            "goAway": True,
            "sessionResumptionUpdate": {"newHandle": "tok_next", "resumable": True},
            "voiceActivity": {"type": "ACTIVITY_START"},
            "toolCall": {"functionCalls": [{"id": "c1", "name": "desktop", "args": {"steps": [{"action": "snap_left"}]}}]},
            "serverContent": {
                "interrupted": True,
                "turnComplete": True,
                "inputTranscription": {"text": "नमस्ते Yuki"},
                "outputTranscription": {"text": "Haanजी!"},
                "modelTurn": {
                    "parts": [
                        {
                            "inlineData": {
                                "mimeType": "audio/pcm;rate=24000",
                                "data": base64.b64encode(pcm_raw).decode("ascii"),
                            }
                        }
                    ]
                },
            },
        }
    )
    assert ev.ready is True
    assert ev.go_away is True
    assert ev.resume_handle == "tok_next" and ev.resumable is True
    assert ev.activity_start is True
    assert ev.interrupted is True
    assert ev.turn_complete is True
    assert not contains_devanagari(ev.input_transcript)
    assert not contains_devanagari(ev.output_delta)
    assert ev.audio_chunks_24k == (pcm_raw,)
    assert len(ev.tool_calls) == 1 and ev.tool_calls[0]["id"] == "c1"

    # Tool response formatting with SILENT scheduling when finished
    tr_msg = wire.encode_tool_responses(
        [{"id": "c1", "name": "desktop", "response": {"result": "Done"}}],
        finished=True,
    )
    assert tr_msg["toolResponse"]["functionResponses"][0]["scheduling"] == "SILENT"

    # Redaction strips ?key=... and raw API keys
    red = redact_live_error("WS error wss://host/ws?key=AIzaSySuperSecre failed")
    assert "AIza" + "SySuperSecret1234567890" not in red
    assert "[REDACTED]" in red


def test_pcm_playback_queue_rms_lipsync_and_instant_barge_in_flush() -> None:
    rms_seen: list[float] = []
    q = PcmPlaybackQueue(on_rms=rms_seen.append)

    tone = struct.pack(f"<{OUTPUT_BLOCK_SAMPLES * 3}h", *([12000] * (OUTPUT_BLOCK_SAMPLES * 3)))
    q.push(tone)
    assert len(q) == 3

    blk = q.pop()
    assert blk is not None and len(blk) == OUTPUT_BLOCK_SAMPLES * 2
    assert rms_seen[-1] > 0.2
    assert compute_pcm16_rms(b"\x00\x00" * 100) == 0.0

    dropped = q.flush()
    assert dropped == 2
    assert len(q) == 0
    assert rms_seen[-1] == 0.0


def test_screen_stream_throttles_and_deduplicates_with_blake2b() -> None:
    now = [100.0]
    frames = [b"frame_A", b"frame_A", b"frame_B"]
    idx = [0]

    def _cap() -> bytes:
        val = frames[min(idx[0], len(frames) - 1)]
        idx[0] += 1
        return val

    ss = ScreenStream(interval_sec=1.0, capture_fn=_cap, clock_fn=lambda: now[0])
    assert ss.next_frame_if_changed() == b"frame_A"

    # Too soon (< 1.0s) -> skipped
    now[0] = 100.4
    assert ss.next_frame_if_changed() is None

    # After 1.0s but identical content hash -> deduplicated
    now[0] = 101.2
    assert ss.next_frame_if_changed() is None

    # After another 1.0s with changed frame -> emitted
    now[0] = 102.3
    assert ss.next_frame_if_changed() == b"frame_B"


def test_execute_desktop_tool_call_delegates_cleanly() -> None:
    seen: list[dict[str, Any]] = []
    out, _jpeg = execute_desktop_tool_call(
        {"id": "t1", "name": "desktop", "args": {"steps": [{"action": "snap_left", "target": "chrome"}]}},
        custom_executor=lambda steps: (seen.extend(steps), ["Chrome left mein laga diya!"])[1],
    )
    assert seen == [{"action": "snap_left", "target": "chrome", "effect": "none"}]
    assert "chrome" in out["result"].lower()
    assert not contains_devanagari(out["result"])


# ==============================================================================
# 3. Studio UI Controls (Engine Mode, Editable Model Combos, Proactive Popups)
# ==============================================================================
def test_studio_model_selector_and_proactive_popups_ui(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")

    from PySide6.QtWidgets import QApplication
    from jimmy_desktop.brain.router import LocalIntentRouter
    from jimmy_desktop.characters.manager import CharacterManager
    from jimmy_desktop.ui.studio_pages import ApiVaultSystemPage, MiaVoicePage

    app = QApplication.instance() or QApplication([])
    settings = AppSettings()
    bus = CompanionStateBus(
        voice_engine_mode=settings.voice_engine_mode,
        proactive_popups_enabled=settings.proactive_popups_enabled,
        gemini_live_model=settings.gemini_live_model,
    )
    vault = _DummyVault(tmp_path, {"gemini": "AIza" + "SyUiTestKey1234567890"})
    llm = MultiProviderLLMClient(vault)
    cm = CharacterManager(custom_sprites_dir=tmp_path / "custom", active_id="cutiepie")

    vpage = MiaVoicePage(
        settings,
        bus,
        cm,
        llm,
        router=LocalIntentRouter(training_log_path=tmp_path / "r.jsonl"),
    )
    apage = ApiVaultSystemPage(settings, vault, llm, settings_path=tmp_path / "settings.json")
    try:
        # Voice engine mode switch syncs to bus + settings (defaults to Gemini Live)
        assert bus.voice_engine_mode == "gemini_live"
        vpage.engine_mode_combo.setCurrentIndex(1)
        app.processEvents()
        assert bus.voice_engine_mode == "standard"
        vpage.engine_mode_combo.setCurrentIndex(0)
        app.processEvents()
        assert bus.voice_engine_mode == "gemini_live"
        assert settings.voice_engine_mode == "gemini_live"

        # Editable Gemini Live model combo accepts custom model ID
        vpage.live_model_combo.setText("custom-live-model-v9")
        app.processEvents()
        assert settings.gemini_live_model == "custom-live-model-v9"
        assert bus.gemini_live_model == "custom-live-model-v9"

        # Editable standard model combo per provider updates settings & llm_client
        apage.vault_section.model_combos["gemini"].setText("gemini-2.5-pro")
        app.processEvents()
        assert settings.selected_models["gemini"] == "gemini-2.5-pro"
        assert llm.models["gemini"] == "gemini-2.5-pro"
    finally:
        vpage.release_resources()
        apage.release_resources()
        vpage.close()
        apage.close()


def test_both_aq_and_aiza_keys_accepted_with_jiwa_url_and_default_gemini_4_live(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from jimmy_desktop.config import DEFAULT_GEMINI_LIVE_MODEL, DEFAULT_GEMINI_LIVE_MODELS
    from jimmy_desktop.voice.gemini_live import (
        GeminiLiveController,
        build_gemini_live_ws_url,
        detect_gemini_key_kind,
    )

    assert DEFAULT_GEMINI_LIVE_MODEL == "gemini-4-live"
    assert AppSettings().gemini_live_model == "gemini-4-live"
    assert AppSettings.from_dict({"gemini_live_model": ""}).gemini_live_model == "gemini-4-live"

    assert detect_gemini_key_kind("") == "missing"
    assert detect_gemini_key_kind("AQ." + "VertexTestToken123456") == "vertex_aq"
    assert detect_gemini_key_kind("AIza" + "SyAiStudioKey123456") == "ai_studio_aiza"

    # Both AQ.* and AIza* build Jiwa's ?key=<encoded> BidiGenerateContent URL and redact secrets
    for sample_key in ("AQ." + "VertexTestToken123456", "AIza" + "SyAiStudioKey123456"):
        ws_url = build_gemini_live_ws_url(sample_key)
        assert f"?key={sample_key}" in ws_url
        assert sample_key not in redact_live_error(ws_url)

    # Empty /v1beta/models response STILL returns built-in DEFAULT_GEMINI_LIVE_MODELS starting with gemini-4-live
    aq_vault = _DummyVault(tmp_path, {"gemini": "AQ." + "VertexTestToken123456"})
    aq_llm = MultiProviderLLMClient(
        aq_vault,
        http_get=lambda _u, **_kw: SimpleNamespace(status_code=200, json=lambda: {"models": []}),
    )
    live_list = aq_llm.discover_live_bidi_models(force_refresh=True)
    assert live_list == list(DEFAULT_GEMINI_LIVE_MODELS)
    assert live_list[0] == "gemini-4-live"

    # Controller MUST accept AQ. key (only rejects when missing)
    fallbacks: list[str] = []
    missing_ctrl = GeminiLiveController(
        api_key_getter=lambda: "",
        model_getter=lambda: "",
        system_instruction_getter=lambda: "hi",
        on_fallback_needed=fallbacks.append,
    )
    assert missing_ctrl.start() is False
    assert len(fallbacks) == 1

    # Studio UI shows AQ. ready (NOT rejected!), pre-populates gemini-4-live, and exposes Test Live button
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from jimmy_desktop.brain.router import LocalIntentRouter
    from jimmy_desktop.characters.manager import CharacterManager
    from jimmy_desktop.ui.studio_pages import MiaVoicePage

    app = QApplication.instance() or QApplication([])
    vpage = MiaVoicePage(
        AppSettings(),
        CompanionStateBus(),
        CharacterManager(custom_sprites_dir=tmp_path / "custom_aq", active_id="cutiepie"),
        aq_llm,
        router=LocalIntentRouter(training_log_path=tmp_path / "r_aq.jsonl"),
    )
    try:
        assert vpage.live_model_combo.text() == "gemini-4-live"
        assert "ready" in vpage.live_model_status.text().lower()
        assert "aq." in vpage.live_model_status.text().lower()
        assert vpage.btn_test_live.text() == "Test Live"
        vpage.btn_refresh_live_models.click()
        app.processEvents()
    finally:
        vpage.release_resources()
        vpage.close()


def test_no_samajh_nahi_aaya_spam_on_fast_breaker_fail_or_ambient_noise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np
    from jimmy_desktop.brain.router import LocalIntentRouter
    from jimmy_desktop.voice.stt_tts import ContinuousVoiceController, VoiceEngine

    monkeypatch.setenv("APPDATA", str(tmp_path))
    vault = _DummyVault(tmp_path, {"groq": "gsk_test123"})
    eng = VoiceEngine(vault=vault, tts_player=lambda _t, _v: None)
    eng.transcribe_wav_detailed = lambda _w: ("", "Groq STT circuit breaker open")  # type: ignore[method-assign]

    replies: list[str] = []
    errors: list[str] = []
    statuses: list[str] = []
    ctrl = ContinuousVoiceController(
        voice_engine=eng,
        router=LocalIntentRouter(training_log_path=tmp_path / "r_spam.jsonl"),
        llm_client=None,
        voice_mode="always_listening",
        on_reply=replies.append,
        on_error=errors.append,
        on_status=statuses.append,
        latency_log_path=tmp_path / "lat_spam.jsonl",
    )

    loud_pcm = np.full(1600, 0.2, dtype=np.float32)
    # Fast (<50ms) breaker-open failure MUST NOT speak/log "Samajh nahi aaya"
    ctrl._handle_utterance(loud_pcm)
    ctrl._handle_utterance(loud_pcm)
    assert replies == []
    assert len(errors) == 1  # Rate-limited to 1 notice per 20s cooldown
    assert "cooldown" in errors[0].lower()

    # Low-energy ambient noise in Always-On mode MUST be ignored silently
    eng.transcribe_wav_detailed = lambda _w: ("", "")  # type: ignore[method-assign]
    quiet_pcm = np.full(1600, 0.005, dtype=np.float32)
    ctrl._handle_utterance(quiet_pcm)
    assert replies == []


# ==============================================================================
# 4. Speaker Echo Guard, Mood Percentage Labels & Smart Transcript Chunk Joiner
# ==============================================================================
def test_speaker_echo_guard_suppresses_during_playback_and_500ms_tail() -> None:
    from jimmy_desktop.voice.gemini_live import ECHO_TAIL_SEC, GeminiLiveController

    assert ECHO_TAIL_SEC == pytest.approx(0.5)
    now = [100.0]
    guard_on = [True]
    ctrl = GeminiLiveController(
        api_key_getter=lambda: "AIzaSyTest",
        model_getter=lambda: "gemini-4-live",
        system_instruction_getter=lambda: "hi",
        echo_guard_getter=lambda: guard_on[0],
        clock_fn=lambda: now[0],
    )
    mic_chunk = struct.pack("<8h", *([4000] * 8))

    # Before any playback: passes cleanly
    assert ctrl.filter_outgoing_mic_pcm(mic_chunk) == mic_chunk

    # Push 2 blocks of 24kHz audio -> actively playing -> suppressed when guard ON
    tone = struct.pack(f"<{OUTPUT_BLOCK_SAMPLES * 2}h", *([8000] * (OUTPUT_BLOCK_SAMPLES * 2)))
    ctrl.playback_queue.push(tone)
    assert ctrl.playback_queue.is_playing is True
    assert ctrl.filter_outgoing_mic_pcm(mic_chunk) is None

    # Disable echo guard (headphones mode) -> passes even during active playback
    guard_on[0] = False
    assert ctrl.filter_outgoing_mic_pcm(mic_chunk) == mic_chunk
    guard_on[0] = True

    # Pop remaining blocks -> last_audio_ended_monotonic set to now[0] (100.0)
    ctrl.playback_queue.pop()
    ctrl.playback_queue.pop()
    assert ctrl.playback_queue.is_playing is False
    assert ctrl.playback_queue.last_audio_ended_monotonic == pytest.approx(100.0)

    # Within 500ms acoustic decay tail -> still suppressed
    now[0] = 100.35
    assert ctrl.filter_outgoing_mic_pcm(mic_chunk) is None

    # After 500ms tail expires -> passes again
    now[0] = 100.55
    assert ctrl.filter_outgoing_mic_pcm(mic_chunk) == mic_chunk

    # Barge-in flush clears playback AND tail immediately for instant user interruption
    ctrl.playback_queue.push(tone)
    assert ctrl.filter_outgoing_mic_pcm(mic_chunk) is None
    ctrl.barge_in()
    assert ctrl.filter_outgoing_mic_pcm(mic_chunk) == mic_chunk


def test_append_transcript_chunk_spacing_cumulative_and_single_log_per_turn() -> None:
    from jimmy_desktop.voice.gemini_live import (
        GeminiLiveController,
        GeminiLiveEvent,
        GeminiLiveWire,
        append_transcript_chunk,
    )

    # Alphanumeric boundaries get a single space (fixes tohelp, withwhatever, pausingright)
    assert append_transcript_chunk("to", "help") == "to help"
    assert append_transcript_chunk("with", "whatever") == "with whatever"
    assert append_transcript_chunk("pausing", "right") == "pausing right"
    # Space after punctuation (fixes manmein aaye,main)
    assert append_transcript_chunk("man mein aaye,", "main") == "man mein aaye, main"
    # Preserves leading/trailing spaces without doubling
    assert append_transcript_chunk("Hello", " world") == "Hello world"
    assert append_transcript_chunk("Hello ", " world") == "Hello world"
    # Does not split contractions, hyphens, or closing punctuation
    assert append_transcript_chunk("don", "'t") == "don't"
    assert append_transcript_chunk("don'", "t") == "don't"
    assert append_transcript_chunk("well", "-known") == "well-known"
    assert append_transcript_chunk("Hello", "!") == "Hello!"
    # Cumulative snapshots replace rather than duplicate
    assert append_transcript_chunk("and ready to help", "and ready to help you!") == "and ready to help you!"
    assert append_transcript_chunk("Hello world", "Hello world") == "Hello world"

    # parse_event preserves word-boundary whitespace in streaming deltas
    wire = GeminiLiveWire(model="gemini-4-live", system_instruction="test")
    ev_sp = wire.parse_event({"serverContent": {"outputTranscription": {"text": " world"}}})
    assert ev_sp.output_delta == " world"

    # GeminiLiveController emits partials live, and final Conversation entry ONCE per completed/interrupted turn
    user_partials: list[str] = []
    user_finals: list[str] = []
    asst_partials: list[str] = []
    asst_finals: list[str] = []
    ctrl = GeminiLiveController(
        api_key_getter=lambda: "AIzaSyTest",
        model_getter=lambda: "gemini-4-live",
        system_instruction_getter=lambda: "hi",
        on_user_transcript=user_finals.append,
        on_user_transcript_partial=user_partials.append,
        on_assistant_reply=asst_finals.append,
        on_assistant_reply_partial=asst_partials.append,
    )
    ctrl.handle_transcript_event(GeminiLiveEvent(input_transcript="Open"))
    ctrl.handle_transcript_event(GeminiLiveEvent(input_transcript="Notepad"))
    ctrl.handle_transcript_event(GeminiLiveEvent(output_delta="and ready to"))
    ctrl.handle_transcript_event(GeminiLiveEvent(output_delta="help with"))
    ctrl.handle_transcript_event(GeminiLiveEvent(output_delta="whatever you need!"))
    assert user_finals == []
    assert asst_finals == []
    assert asst_partials[-1] == "and ready to help with whatever you need!"

    ctrl.handle_transcript_event(GeminiLiveEvent(turn_complete=True))
    assert user_finals == ["Open Notepad"]
    assert asst_finals == ["and ready to help with whatever you need!"]

    # Interrupted turn also finalizes Mia's partial reply ONCE
    ctrl.handle_transcript_event(GeminiLiveEvent(output_delta="Sure, pausing"))
    ctrl.handle_transcript_event(GeminiLiveEvent(output_delta="right now"))
    ctrl.handle_transcript_event(GeminiLiveEvent(interrupted=True))
    assert asst_finals == [
        "and ready to help with whatever you need!",
        "Sure, pausing right now",
    ]


def test_studio_echo_guard_toggle_and_mood_percentage_labels(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")

    from PySide6.QtWidgets import QApplication
    from jimmy_desktop.brain.router import LocalIntentRouter
    from jimmy_desktop.characters.manager import CharacterManager
    from jimmy_desktop.ui.studio_pages import DesktopControlPage, HomePage, MiaVoicePage

    app = QApplication.instance() or QApplication([])
    settings = AppSettings()
    assert settings.live_echo_guard is True
    assert settings.desktop_approval_mode == "hands_free"
    bus = CompanionStateBus(
        live_echo_guard=settings.live_echo_guard,
        desktop_approval_mode=settings.desktop_approval_mode,
    )
    vault = _DummyVault(tmp_path, {"gemini": "AIza" + "SyEchoTestKey12345678"})
    llm = MultiProviderLLMClient(vault)
    cm = CharacterManager(custom_sprites_dir=tmp_path / "custom_echo", active_id="cutiepie")

    hpage = HomePage(settings, bus, cm)
    vpage = MiaVoicePage(
        settings,
        bus,
        cm,
        llm,
        router=LocalIntentRouter(training_log_path=tmp_path / "r_echo.jsonl"),
    )
    dpage = DesktopControlPage(settings, bus)
    try:
        assert vpage.echo_guard_switch.isChecked() is True
        vpage.echo_guard_switch.setChecked(False)
        app.processEvents()
        assert settings.live_echo_guard is False
        assert bus.live_echo_guard is False

        bus.emit_brain_snapshot(
            {
                "mood_label": "playful",
                "circadian_phase": "awake",
                "energy": 85.4,
                "affection": 70.0,
                "annoyance": 12.2,
            }
        )
        app.processEvents()
        assert hpage.mood_labels["energy"].text() == "Energy 85%"
        assert hpage.mood_labels["affection"].text() == "Affection 70%"
        assert hpage.mood_labels["annoyance"].text() == "Annoyance 12%"
        assert hpage.mood_bars["energy"].value() == 85
        assert hpage.mood_bars["affection"].value() == 70
        assert hpage.mood_bars["annoyance"].value() == 12
        assert "hands-free" in dpage.approval_desc.text().lower()
    finally:
        hpage.release_resources()
        vpage.release_resources()
        dpage.release_resources()
        hpage.close()
        vpage.close()
        dpage.close()


def test_gemini_live_next_frame_if_changed_uses_keyword_force_true() -> None:
    """Ensure ScreenStream.next_frame_if_changed is never called with a positional bool (prevents TypeError)."""
    import asyncio
    from pathlib import Path
    from jimmy_desktop.voice.gemini_live import ScreenStream

    src = Path("src/jimmy_desktop/voice/gemini_live.py").read_text(encoding="utf-8")
    assert "next_frame_if_changed, True)" not in src
    assert "next_frame_if_changed(True)" not in src

    ss = ScreenStream(capture_fn=lambda: b"fake_jpeg", interval_sec=60.0)
    out = asyncio.run(asyncio.to_thread(ss.next_frame_if_changed, force=True))
    assert out == b"fake_jpeg"


def test_sleep_phrase_matches_noisy_youtube_prefix_and_split_chunks() -> None:
    from jimmy_desktop.voice.gemini_live import GeminiLiveController, append_transcript_chunk

    ctrl = GeminiLiveController(
        api_key_getter=lambda: "AIza-fake",
        model_getter=lambda: "gemini-4-live",
        system_instruction_getter=lambda: "Mia",
    )
    # Noisy YouTube speaker-bleed prefix followed by directive sleep in trailing 8-word tail
    assert ctrl.check_sleep_phrase(
        "and welcome back to the channel subscribe for more videos okay mia go to sleep"
    ) is True
    assert ctrl.check_sleep_phrase("blah blah song lyrics ab so jao") is True
    assert ctrl.check_sleep_phrase("please go to sleep") is True
    assert ctrl.check_sleep_phrase("time to sleep") is True
    assert ctrl.check_sleep_phrase("good night mia") is True

    # Split transcript chunks ("go to" + "sleep") accumulated into turn buffer
    buf = append_transcript_chunk("", "okay mia go to")
    assert ctrl.check_sleep_phrase(buf) is False
    buf = append_transcript_chunk(buf, "sleep")
    assert ctrl.check_sleep_phrase(buf) is True


def test_sleep_phrase_rejects_non_directive_mentions() -> None:
    from jimmy_desktop.voice.gemini_live import GeminiLiveController

    ctrl = GeminiLiveController(
        api_key_getter=lambda: "AIza-fake",
        model_getter=lambda: "gemini-4-live",
        system_instruction_getter=lambda: "Mia",
    )
    for phrase in (
        "I couldn't sleep last night",
        "give me some sleep tips",
        "set sleep timer 20 min",
        "how to improve sleep quality",
        "I need 8 hours of sleep",
        "I need more sleep today",
    ):
        assert ctrl.check_sleep_phrase(phrase) is False, f"Falsely matched: {phrase}"


def test_sleep_pending_suppresses_desktop_tools_and_fires_fallback_without_turn_complete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """During a sleep turn, desktop tool calls are skipped and 5s fallback completes sleep even if turnComplete never arrives."""
    import asyncio
    import json
    import aiohttp
    from jimmy_desktop.voice.gemini_live import GeminiLiveController

    executed_tools: list[Any] = []
    standby_reasons: list[str] = []
    sent_payloads: list[dict[str, Any]] = []

    class _FakeWs:
        def __init__(self) -> None:
            self.closed = False
            self._q: asyncio.Queue[Any] = asyncio.Queue()

        async def send_json(self, payload: dict[str, Any]) -> None:
            sent_payloads.append(payload)
            if "setup" in payload:
                # 1. setupComplete
                await self._q.put(SimpleNamespace(type=aiohttp.WSMsgType.TEXT, data=json.dumps({"setupComplete": {}})))
                # 2. Split noisy YouTube + "go to" + "sleep" transcript (NO turnComplete!)
                await self._q.put(SimpleNamespace(
                    type=aiohttp.WSMsgType.TEXT,
                    data=json.dumps({"serverContent": {"inputTranscription": {"text": "video audio mia go to"}}}),
                ))
                await self._q.put(SimpleNamespace(
                    type=aiohttp.WSMsgType.TEXT,
                    data=json.dumps({"serverContent": {"inputTranscription": {"text": "sleep"}}}),
                ))
                # 3. Erroneous desktop tool call emitted during the sleep turn -> MUST be skipped!
                await self._q.put(SimpleNamespace(
                    type=aiohttp.WSMsgType.TEXT,
                    data=json.dumps({"toolCall": {"functionCalls": [{"id": "tc1", "name": "desktop", "args": {"steps": [{"action": "open", "text": "notepad", "effect": "none"}]}}]}}),
                ))

        async def close(self) -> None:
            self.closed = True
            await self._q.put(SimpleNamespace(type=aiohttp.WSMsgType.CLOSED, data=None))

        def __aiter__(self):
            return self

        async def __anext__(self):
            msg = await self._q.get()
            if msg.type == aiohttp.WSMsgType.CLOSED:
                raise StopAsyncIteration
            return msg

    fake_ws = _FakeWs()

    class _FakeClientSession:
        def __init__(self, **_kw) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def ws_connect(self, *_a, **_kw):
            return fake_ws

    class _FakeOutStream:
        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def close(self) -> None:
            pass

    monkeypatch.setattr(aiohttp, "ClientSession", _FakeClientSession)
    import sounddevice as sd
    monkeypatch.setattr(sd, "RawOutputStream", lambda **_kw: _FakeOutStream())

    ctrl = GeminiLiveController(
        api_key_getter=lambda: "AIza-fake",
        model_getter=lambda: "gemini-4-live",
        system_instruction_getter=lambda: "Mia",
        tool_executor=lambda steps: (executed_tools.append(steps), ["ran"])[1],
        on_standby_requested=standby_reasons.append,
        sleep_fallback_sec=0.12,
    )
    ctrl._mic_enabled = False
    ctrl._session_gen = 1
    ctrl._stop_event.clear()

    asyncio.run(ctrl._run_single_session("AIza-fake", "gemini-4-live", gen=1))
    assert executed_tools == [], f"Desktop tool should have been skipped during sleep turn: {executed_tools}"
    assert standby_reasons == ["sleep_command"]
    assert ctrl._sleep_pending_turn is False
    # Verify toolResponse sent skipped="sleep_requested"
    tool_resps = [p for p in sent_payloads if "toolResponse" in p]
    assert tool_resps, f"Expected skipped toolResponse, got {sent_payloads}"
    resp_body = tool_resps[0]["toolResponse"]["functionResponses"][0]["response"]
    assert resp_body.get("skipped") == "sleep_requested"


def test_sleep_handoff_not_aborted_when_turn_complete_cancels_fallback_mid_playback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reproduces the exact voice 'Go to sleep' race where sleep_fallback_task wakes while audio is still playing
    and turn_complete arrives mid-wait to cancel it — sleep_command and activity='off' MUST still emit!"""
    import asyncio
    import json
    import aiohttp
    from jimmy_desktop.voice.gemini_live import GeminiLiveController

    activities: list[str] = []
    standby_reasons: list[str] = []

    class _FakeWs:
        def __init__(self) -> None:
            self.closed = False
            self._q: asyncio.Queue[Any] = asyncio.Queue()

        async def send_json(self, payload: dict[str, Any]) -> None:
            if "setup" in payload:
                await self._q.put(SimpleNamespace(type=aiohttp.WSMsgType.TEXT, data=json.dumps({"setupComplete": {}})))
                await self._q.put(SimpleNamespace(
                    type=aiohttp.WSMsgType.TEXT,
                    data=json.dumps({"serverContent": {"inputTranscription": {"text": "Go to sleep."}}}),
                ))

                async def _delayed_turn_complete() -> None:
                    # Wait until sleep_fallback_sec (0.06s) has woken up and is awaiting playback_queue.is_playing
                    await asyncio.sleep(0.14)
                    await self._q.put(SimpleNamespace(
                        type=aiohttp.WSMsgType.TEXT,
                        data=json.dumps({"serverContent": {"turnComplete": True}}),
                    ))

                asyncio.create_task(_delayed_turn_complete())

        async def close(self) -> None:
            self.closed = True
            await self._q.put(SimpleNamespace(type=aiohttp.WSMsgType.CLOSED, data=None))

        def __aiter__(self):
            return self

        async def __anext__(self):
            msg = await self._q.get()
            if msg.type == aiohttp.WSMsgType.CLOSED:
                raise StopAsyncIteration
            return msg

    fake_ws = _FakeWs()

    class _FakeClientSession:
        def __init__(self, **_kw) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def ws_connect(self, *_a, **_kw):
            return fake_ws

    class _FakeOutStream:
        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def close(self) -> None:
            pass

    monkeypatch.setattr(aiohttp, "ClientSession", _FakeClientSession)
    import sounddevice as sd
    monkeypatch.setattr(sd, "RawOutputStream", lambda **_kw: _FakeOutStream())

    ctrl = GeminiLiveController(
        api_key_getter=lambda: "AIza-fake",
        model_getter=lambda: "gemini-4-live",
        system_instruction_getter=lambda: "Mia",
        on_activity=activities.append,
        on_standby_requested=standby_reasons.append,
        sleep_fallback_sec=0.06,
    )
    # Keep playback_queue.is_playing True for ~0.25s so fallback task is mid-await when turnComplete arrives
    ctrl.playback_queue.push(b"\x01\x00" * 480)
    orig_is_playing = type(ctrl.playback_queue).is_playing
    t_start = [0.0]

    async def _run() -> None:
        import time as _t
        t_start[0] = _t.monotonic()
        monkeypatch.setattr(
            type(ctrl.playback_queue),
            "is_playing",
            property(lambda _self: (_t.monotonic() - t_start[0]) < 0.25),
        )
        ctrl._mic_enabled = False
        ctrl._session_gen = 1
        ctrl._stop_event.clear()
        await ctrl._run_single_session("AIza-fake", "gemini-4-live", gen=1)
        monkeypatch.setattr(type(ctrl.playback_queue), "is_playing", orig_is_playing)

    asyncio.run(_run())
    assert standby_reasons == ["sleep_command"]
    assert activities[-1] == "off"
