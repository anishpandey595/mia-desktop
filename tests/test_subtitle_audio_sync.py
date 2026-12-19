"""Tests for subtitle/bubble <-> TTS audio playback synchronization and Voice OFF parity."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jimmy_desktop.brain.router import LocalIntentRouter
from jimmy_desktop.characters.registry import CUTIEPIE_CHAR_ID
from jimmy_desktop.characters.manager import CharacterManager
from jimmy_desktop.config import AppSettings
from jimmy_desktop.core.state_bus import CompanionStateBus
from jimmy_desktop.security.vault import SecretVault
from jimmy_desktop.ui.overlay_window import OverlayWindow
from jimmy_desktop.voice.live_pipeline import TurnLatencyTrace
from jimmy_desktop.voice.stt_tts import ContinuousVoiceController, VoiceEngine


class _FakeOutputStream:
    def __init__(self, open_delay_s: float = 0.03) -> None:
        self._open_delay_s = open_delay_s
        self.chunks: list[np.ndarray] = []

    def __enter__(self):
        if self._open_delay_s > 0:
            time.sleep(self._open_delay_s)
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:  # noqa: ARG002
        return False

    def start(self) -> None:
        pass

    def write(self, data: np.ndarray) -> None:
        self.chunks.append(data.copy())

    def stop(self) -> None:
        pass

    def close(self) -> None:
        pass


class _FakeDelayedTtsEngine(VoiceEngine):
    """Fake TTS backend that simulates synthesis + audio output start latency."""

    def __init__(
        self,
        vault: SecretVault,
        *,
        synth_delay_s: float = 0.22,
        stream_open_s: float = 0.03,
        reply_transcript: str = "Yuki, hello",
    ) -> None:
        super().__init__(vault=vault, voice_id="en-IN-NeerjaNeural")
        self.synth_delay_s = synth_delay_s
        self.stream_open_s = stream_open_s
        self.reply_transcript = reply_transcript
        self.synth_calls = 0

    def transcribe_wav_detailed(self, wav_bytes: bytes) -> tuple[str, str]:  # noqa: ARG002
        return self.reply_transcript, ""

    def synthesize_to_pcm(
        self,
        text: str,
        voice_id: str | None = None,
        *,
        on_synth_start=None,
        on_first_byte=None,
        use_cache: bool = True,
    ):
        vid = voice_id or self.voice_id
        if on_synth_start is not None:
            on_synth_start()
        if use_cache:
            cached = self._reply_cache.get(vid, text)
            if cached is not None:
                if on_first_byte is not None:
                    on_first_byte()
                return cached
        self.synth_calls += 1
        time.sleep(self.synth_delay_s * 0.4)
        if on_first_byte is not None:
            on_first_byte()
        time.sleep(self.synth_delay_s * 0.6)
        pcm = np.zeros(2400, dtype=np.float32)  # 100ms @ 24kHz
        if use_cache:
            self._reply_cache.put(vid, text, pcm, 24000)
        return pcm, 24000

    def play_pcm_sync(self, pcm: np.ndarray, sr: int, *, on_first_audio=None, stream_factory=None) -> bool:
        return super().play_pcm_sync(
            pcm,
            sr,
            on_first_audio=on_first_audio,
            stream_factory=lambda **_kw: _FakeOutputStream(open_delay_s=self.stream_open_s),
        )


def test_local_reply_subtitle_gated_on_playback_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APPDATA", str(tmp_path))
    vault = SecretVault(secrets_path=tmp_path / "secrets.bin")
    eng = _FakeDelayedTtsEngine(vault, synth_delay_s=0.22, stream_open_s=0.03, reply_transcript="Yuki, kaise ho")

    events: list[tuple[str, float, str]] = []
    traces: list[TurnLatencyTrace] = []
    orig_play = eng.play_pcm_sync

    def _tracked_play(pcm, sr, *, on_first_audio=None, stream_factory=None):
        def _wrapped_first():
            events.append(("playback_started", time.perf_counter(), ""))
            if on_first_audio is not None:
                on_first_audio()

        return orig_play(pcm, sr, on_first_audio=_wrapped_first, stream_factory=stream_factory)

    eng.play_pcm_sync = _tracked_play  # type: ignore[method-assign]

    log_path = tmp_path / "voice_latency.jsonl"
    ctrl = ContinuousVoiceController(
        voice_engine=eng,
        router=LocalIntentRouter(training_log_path=tmp_path / "router.jsonl"),
        llm_client=None,
        voice_mode="always_listening",
        on_reply=lambda r: events.append(("subtitle_shown", time.perf_counter(), r)),
        on_latency_trace=traces.append,
        latency_log_path=log_path,
    )

    speech = np.full(1600, 0.1, dtype=np.float32)
    ctrl._handle_utterance(speech, speech_end_ts=time.perf_counter())

    assert len(traces) == 1
    tr = traces[0]
    assert tr.source == "local_replies"
    assert tr.reply_text_ready_ts > 0.0
    assert tr.tts_synth_start_ts >= tr.reply_text_ready_ts
    assert tr.tts_first_byte_ts >= tr.tts_synth_start_ts
    assert tr.playback_started_ts >= tr.tts_first_byte_ts
    assert tr.subtitle_shown_ts > 0.0
    # Previously text_to_audio_gap was ~250ms; now gated within <= 30ms of actual playback start!
    assert abs(tr.text_to_audio_gap_ms) <= 30.0
    assert tr.playback_start_delay_ms >= 200.0

    names = [e[0] for e in events]
    assert names == ["playback_started", "subtitle_shown"]

    # Privacy check: latency JSONL must contain strictly timing fields and ZERO reply/user text
    rec = json.loads(log_path.read_text(encoding="utf-8").splitlines()[-1])
    assert "text_to_audio_gap_ms" in rec
    assert "playback_started_ts" in rec
    assert "kaise" not in json.dumps(rec).lower()


def test_online_stream_reply_subtitle_gated_on_playback_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APPDATA", str(tmp_path))
    vault = SecretVault(secrets_path=tmp_path / "secrets.bin")
    eng = _FakeDelayedTtsEngine(
        vault,
        synth_delay_s=0.18,
        stream_open_s=0.03,
        reply_transcript="Yuki, aaj kuch acha quote sunao",
    )

    class _FakeStreamingLlm:
        def is_available(self, *_args, **_kwargs) -> bool:
            return True

        def stream_chat(self, prompt: str, *, cancel_check=None):  # noqa: ARG002
            time.sleep(0.05)
            for tok in ("Haanji! ", "Har ", "subah ", "nayi ", "umeed ", "laati ", "hai."):
                if cancel_check and cancel_check():
                    return
                yield tok
                time.sleep(0.01)

    replies: list[str] = []
    traces: list[TurnLatencyTrace] = []
    ctrl = ContinuousVoiceController(
        voice_engine=eng,
        router=LocalIntentRouter(training_log_path=tmp_path / "router_online.jsonl"),
        llm_client=_FakeStreamingLlm(),
        voice_mode="always_listening",
        on_reply=replies.append,
        on_latency_trace=traces.append,
        smart_replies_online_getter=lambda: True,
        latency_log_path=tmp_path / "online_latency.jsonl",
    )

    ctrl._handle_utterance(np.full(1600, 0.1, dtype=np.float32), speech_end_ts=time.perf_counter())

    assert len(replies) == 1
    assert len(traces) == 1
    tr = traces[0]
    assert tr.source == "llm_stream"
    assert abs(tr.text_to_audio_gap_ms) <= 30.0
    assert tr.playback_start_delay_ms >= 150.0


def test_local_reply_audio_cache_hits_on_repeat_and_warmup_throttles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("APPDATA", str(tmp_path))
    vault = SecretVault(secrets_path=tmp_path / "secrets.bin")
    eng = _FakeDelayedTtsEngine(vault, synth_delay_s=0.16, stream_open_s=0.01)

    t0 = time.perf_counter()
    first = eng.synthesize_to_pcm("Hello CutiePie!")
    first_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    second = eng.synthesize_to_pcm("Hello CutiePie!")
    second_ms = (time.perf_counter() - t1) * 1000.0

    assert first is not None and second is not None
    assert eng.synth_calls == 1
    assert first_ms >= 120.0
    assert second_ms < 25.0

    # Fallback reveal if synthesis returns None (no silent drop of reply)
    class _FailingTts(VoiceEngine):
        def transcribe_wav_detailed(self, wav_bytes: bytes) -> tuple[str, str]:  # noqa: ARG002
            return "Yuki, hello", ""

        def synthesize_to_pcm(self, text: str, voice_id: str | None = None, **_kw):  # noqa: ARG002
            return None

        def _default_tts_player(self, text: str, voice_id: str) -> None:  # noqa: ARG002
            return None

    fail_replies: list[str] = []
    fail_eng = _FailingTts(vault=vault)
    fail_ctrl = ContinuousVoiceController(
        voice_engine=fail_eng,
        router=LocalIntentRouter(training_log_path=tmp_path / "router_fail.jsonl"),
        llm_client=None,
        voice_mode="always_listening",
        on_reply=fail_replies.append,
        latency_log_path=tmp_path / "fail_latency.jsonl",
    )
    fail_ctrl._handle_utterance(np.full(1600, 0.1, dtype=np.float32), speech_end_ts=time.perf_counter())
    assert len(fail_replies) == 1

    # Warmup fails cleanly with closed/invalid network or throttling without raising
    assert eng.warm_connection(force=False, timeout=0.01) in (True, False)
    assert eng.warm_connection(force=False, timeout=0.01) is False


def test_overlay_actions_defers_bubble_in_voice_on_and_immediate_in_voice_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")

    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    cm = CharacterManager(
        custom_sprites_dir=tmp_path / "custom_sprites",
        active_id=CUTIEPIE_CHAR_ID,
    )
    settings = AppSettings(active_character=CUTIEPIE_CHAR_ID, posture_mode="FREE_ROAM")
    bus = CompanionStateBus(active_character=CUTIEPIE_CHAR_ID, behavior="FREE_ROAM")
    ov = OverlayWindow(
        settings,
        cm,
        None,
        LocalIntentRouter(training_log_path=tmp_path / "router_ui.jsonl"),
        None,
        state_bus=bus,
        enable_win_events=False,
    )
    ov.show()
    app.processEvents()
    try:
        # 1) Voice ON with deferred reveal callback mimicking _speak_if_voice_on in main.py
        bus.set_voice_on(True)
        pending_reveal: list = []

        def _deferred_tts(text: str, reveal_fn) -> None:  # noqa: ARG001
            pending_reveal.append(reveal_fn)

        _deferred_tts.supports_deferred_reveal = True  # type: ignore[attr-defined]
        ov.actions.set_tts_callback(_deferred_tts)

        ov.actions.dispatch("wave", {}, raw_text="wave", speak_tts=True, show_feedback=True)
        app.processEvents()
        assert len(pending_reveal) == 1
        assert not ov.bubble_window.isVisible(), "Bubble must wait until TTS playback starts when Voice is ON"

        # Simulate TTS first audio block firing reveal_fn
        pending_reveal[0]()
        app.processEvents()
        assert ov.bubble_window.isVisible(), "Bubble must appear when TTS playback starts"

        # 2) Voice OFF must show bubble immediately without calling TTS
        ov.bubble_window.hide()
        app.processEvents()
        bus.set_voice_on(False)
        ov.actions.dispatch("greet", {}, raw_text="hello", speak_tts=True, show_feedback=True)
        app.processEvents()
        assert len(pending_reveal) == 1, "TTS callback must not be called when Voice is OFF"
        assert ov.bubble_window.isVisible(), "Voice OFF mode must show bubble immediately"
    finally:
        ov.close()


def test_barge_in_stop_playback_remains_under_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APPDATA", str(tmp_path))
    vault = SecretVault(secrets_path=tmp_path / "secrets.bin")
    eng = VoiceEngine(vault=vault)

    class _SlowStream:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb) -> bool:  # noqa: ARG002
            return False

        def write(self, _chunk) -> None:
            time.sleep(0.015)

    pcm = np.zeros(24000, dtype=np.float32)  # 1s audio
    done = threading.Event()
    result = [True]

    def _play() -> None:
        result[0] = eng.play_pcm_sync(pcm, 24000, stream_factory=lambda **_kw: _SlowStream())
        done.set()

    t = threading.Thread(target=_play, daemon=True)
    t.start()
    time.sleep(0.04)
    t_cancel = time.perf_counter()
    eng.stop_playback()
    assert done.wait(timeout=0.5)
    cancel_ms = (time.perf_counter() - t_cancel) * 1000.0
    assert result[0] is False
    assert cancel_ms < 100.0
