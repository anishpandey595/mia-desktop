"""Tests for free Google Web Speech fallback STT, circuit breaker, <2.5s budget & UI toggle."""

from __future__ import annotations

import logging
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jimmy_desktop.brain.router import LocalIntentRouter
from jimmy_desktop.config import AppSettings
from jimmy_desktop.core.state_bus import CompanionStateBus
from jimmy_desktop.security.vault import SecretVault
from jimmy_desktop.voice.stt_tts import ContinuousVoiceController, VoiceEngine, encode_wav_bytes


@pytest.fixture(autouse=True)
def _block_real_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail immediately if any test attempts a real network connection or HTTP call."""

    def _deny(*_args, **_kwargs):
        raise AssertionError("Real network call attempted in offline unit test!")

    monkeypatch.setattr(socket, "create_connection", _deny)
    monkeypatch.setattr(socket.socket, "connect", _deny)
    monkeypatch.setattr(urllib.request, "urlopen", _deny)
    monkeypatch.setattr(requests, "post", _deny)
    monkeypatch.setattr(requests.Session, "request", _deny)


class _DummyVault(SecretVault):
    def __init__(self, tmp_path: Path, keys: dict[str, str]) -> None:
        super().__init__(secrets_path=tmp_path / "secrets.bin")
        self._test_keys = dict(keys)

    def get_key_safe(self, provider: str, default: str = "") -> str:
        return self._test_keys.get((provider or "").strip().lower(), default)


def _sample_wav() -> bytes:
    pcm = np.full(1600, 0.15, dtype=np.float32)
    return encode_wav_bytes(pcm, 16000)


def test_lazy_import_keeps_speech_recognition_off_cold_start() -> None:
    """Importing jimmy_desktop.main or stt_providers must NOT eagerly load speech_recognition."""
    code = (
        "import sys, time; "
        "t0 = time.perf_counter(); "
        "import jimmy_desktop.main; "
        "import jimmy_desktop.voice.stt_providers; "
        "import jimmy_desktop.voice.stt_providers.google_free; "
        "dt = (time.perf_counter() - t0) * 1000.0; "
        "assert 'speech_recognition' not in sys.modules, 'speech_recognition imported eagerly!'; "
        "print(f'LAZY_OK {dt:.1f}ms')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert "LAZY_OK" in proc.stdout


def test_groq_success_never_calls_google_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APPDATA", str(tmp_path))
    vault = _DummyVault(tmp_path, {"groq": "test-groq-token-001"})
    google_calls = [0]
    groq_calls = [0]

    def _fake_post(url: str, **_kwargs):
        groq_calls[0] += 1
        assert "groq.com" in url
        return SimpleNamespace(status_code=200, json=lambda: {"text": "namaste yuki kaise ho"})

    class _FakeRecognizer:
        operation_timeout = 2.0

        def recognize_google(self, _audio, language: str = "en-IN"):  # noqa: ARG002
            google_calls[0] += 1
            return "google should not run"

    eng = VoiceEngine(
        vault=vault,
        http_post=_fake_post,
        google_recognizer_factory=_FakeRecognizer,
    )
    text, err = eng.transcribe_wav_detailed(_sample_wav())
    assert err == ""
    assert text == "namaste yuki kaise ho"
    assert eng.last_stt_provider == "groq"
    assert groq_calls[0] == 1
    assert google_calls[0] == 0


def test_google_success_after_groq_failure_and_debug_log_redacted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("APPDATA", str(tmp_path))
    vault = _DummyVault(tmp_path, {"groq": "test-groq-token-002"})
    google_calls = [0]
    groq_calls = [0]

    def _failing_post(_url: str, **_kwargs):
        groq_calls[0] += 1
        return SimpleNamespace(status_code=503, json=lambda: {})

    class _MockRecognizer:
        operation_timeout = None

        def recognize_google(self, _audio, language: str = "en-IN"):
            google_calls[0] += 1
            assert language == "en-IN"
            assert self.operation_timeout <= 2.0
            return "haanji private secret text"

    eng = VoiceEngine(
        vault=vault,
        http_post=_failing_post,
        google_recognizer_factory=_MockRecognizer,
    )
    with caplog.at_level(logging.DEBUG, logger="jimmy_desktop.voice.stt_tts"):
        text, err = eng.transcribe_wav_detailed(_sample_wav())

    assert err == ""
    assert text == "haanji private secret text"
    assert eng.last_stt_provider == "google_free"
    assert groq_calls[0] == 1
    assert google_calls[0] == 1
    assert eng.stt_breaker.is_open("groq")

    # Verify DEBUG log records fallback metadata while never logging transcript text
    debug_msgs = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG]
    info_msgs = [r.getMessage() for r in caplog.records if r.levelno >= logging.INFO]
    assert any("provider=google_free" in m and "outcome=success" in m and "latency_ms=" in m for m in debug_msgs)
    assert all("private secret text" not in m for m in debug_msgs + info_msgs)

    # Next call skips Groq while its breaker is open and still recovers via Google
    text2, err2 = eng.transcribe_wav_detailed(_sample_wav())
    assert err2 == ""
    assert text2 == "haanji private secret text"
    assert groq_calls[0] == 1
    assert google_calls[0] == 2


def test_google_free_strict_timeout_path(monkeypatch: pytest.MonkeyPatch) -> None:
    import speech_recognition as sr
    from jimmy_desktop.voice.stt_providers.google_free import GoogleFreeSttProvider

    class _SlowRecognizer:
        operation_timeout = 2.0

        def recognize_google(self, _audio, language: str = "en-IN"):  # noqa: ARG002
            time.sleep(3.5)
            return "late reply"

    prov = GoogleFreeSttProvider(timeout_sec=0.4, recognizer_factory=_SlowRecognizer)
    t0 = time.perf_counter()
    res = prov.transcribe_wav_result(_sample_wav(), timeout_sec=0.4)
    elapsed = time.perf_counter() - t0

    assert res.text == ""
    assert res.timed_out is True
    assert "timeout" in res.error.lower()
    assert elapsed < 1.0

    # Also verify default sr.Recognizer.recognize_google monkeypatch + <=2.0s strict cap
    seen_timeouts: list[float | None] = []

    def _patched_rec(self, _audio, language: str = "en-IN"):  # noqa: ARG001
        seen_timeouts.append(getattr(self, "operation_timeout", None))
        return "ok"

    monkeypatch.setattr(sr.Recognizer, "recognize_google", _patched_rec)
    cap_prov = GoogleFreeSttProvider(timeout_sec=9.0)
    txt, err = cap_prov.transcribe_wav_detailed(_sample_wav(), timeout_sec=9.0)
    assert err == ""
    assert txt == "ok"
    assert seen_timeouts == [2.0]


def test_breaker_open_skips_google_and_auto_recovers_after_cooldown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import speech_recognition as sr

    monkeypatch.setenv("APPDATA", str(tmp_path))
    vault = _DummyVault(tmp_path, {"groq": "test-groq-token-003"})
    now = [1000.0]
    google_calls = [0]
    google_mode = ["fail"]

    def _groq_down(_url: str, **_kwargs):
        return SimpleNamespace(status_code=500, json=lambda: {})

    class _FlakyRecognizer:
        operation_timeout = 2.0

        def recognize_google(self, _audio, language: str = "en-IN"):  # noqa: ARG002
            google_calls[0] += 1
            if google_mode[0] == "fail":
                raise sr.RequestError("rate limited 429")
            return "ab sab theek hai"

    eng = VoiceEngine(
        vault=vault,
        http_post=_groq_down,
        clock_fn=lambda: now[0],
        google_recognizer_factory=_FlakyRecognizer,
        google_breaker_failure_threshold=2,
    )

    # First two failures trip Google breaker (after Groq also failed/opened)
    t1, e1 = eng.transcribe_wav_detailed(_sample_wav())
    assert t1 == "" and "rate limited" in e1
    assert not eng.stt_breaker.is_open("google_free")

    now[0] += 1.0
    t2, _e2 = eng.transcribe_wav_detailed(_sample_wav())
    assert t2 == ""
    assert eng.stt_breaker.is_open("google_free")
    assert google_calls[0] == 2

    # While breaker is open, Google recognize_google MUST NOT be called
    google_mode[0] = "ok"
    t3, e3 = eng.transcribe_wav_detailed(_sample_wav())
    assert t3 == "" and "breaker open" in e3.lower()
    assert google_calls[0] == 2

    # Advance clock past cooldown -> breaker auto-recovers for both Groq/Google
    now[0] += 40.0
    assert not eng.stt_breaker.is_open("google_free")
    t4, e4 = eng.transcribe_wav_detailed(_sample_wav())
    assert e4 == ""
    assert t4 == "ab sab theek hai"
    assert google_calls[0] == 3


def test_total_stt_budget_under_2_5s_and_local_fallback_reply_when_both_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import speech_recognition as sr

    monkeypatch.setenv("APPDATA", str(tmp_path))
    vault = _DummyVault(tmp_path, {"groq": "test-groq-token-004"})

    def _hung_groq(_url: str, **_kwargs):
        time.sleep(3.0)
        return SimpleNamespace(status_code=200, json=lambda: {"text": "too late"})

    class _SlowFailRecognizer:
        operation_timeout = 2.0

        def recognize_google(self, _audio, language: str = "en-IN"):  # noqa: ARG002
            time.sleep(3.0)
            raise sr.RequestError("timeout")

    replies: list[str] = []
    errors: list[str] = []
    traces: list = []

    eng = VoiceEngine(
        vault=vault,
        http_post=_hung_groq,
        tts_player=lambda _t, _v: None,
        google_recognizer_factory=_SlowFailRecognizer,
        stt_total_budget_sec=2.5,
    )
    ctrl = ContinuousVoiceController(
        voice_engine=eng,
        router=LocalIntentRouter(training_log_path=tmp_path / "router.jsonl"),
        llm_client=None,
        voice_mode="always_listening",
        on_reply=replies.append,
        on_error=errors.append,
        on_latency_trace=traces.append,
        latency_log_path=tmp_path / "latency.jsonl",
    )

    t0 = time.perf_counter()
    ctrl._handle_utterance(np.full(1600, 0.1, dtype=np.float32), speech_end_ts=t0)
    elapsed = time.perf_counter() - t0

    assert elapsed < 2.8, f"Voice loop blocked too long: {elapsed:.2f}s"
    assert len(traces) == 1
    assert traces[0].source == "error"
    assert errors
    # Zero "Samajh nahi aaya" spam into chat/spoken replies on STT timeout
    assert not replies


def test_studio_google_stt_toggle_default_on_and_disables_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")

    settings = AppSettings()
    assert settings.google_stt_fallback is True
    bus = CompanionStateBus(google_stt_fallback=settings.google_stt_fallback)

    vault = _DummyVault(tmp_path, {"groq": "test-groq-token-005"})
    google_calls = [0]

    class _MockRec:
        operation_timeout = 2.0

        def recognize_google(self, _audio, language: str = "en-IN"):  # noqa: ARG002
            google_calls[0] += 1
            return "google active"

    eng = VoiceEngine(
        vault=vault,
        http_post=lambda _u, **_kw: SimpleNamespace(status_code=500, json=lambda: {}),
        google_stt_fallback=settings.google_stt_fallback,
        google_stt_getter=lambda: bus.google_stt_fallback,
        google_recognizer_factory=_MockRec,
    )

    # Toggle OFF via StateBus -> Google STT fallback must not be called
    bus.set_google_stt_fallback(False)
    assert bus.google_stt_fallback is False

    txt, err = eng.transcribe_wav_detailed(_sample_wav())
    assert txt == ""
    assert err != ""
    assert google_calls[0] == 0
