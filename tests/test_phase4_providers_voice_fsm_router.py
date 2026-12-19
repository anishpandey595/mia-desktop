"""Phase 4 comprehensive tests: providers, AQ/AIza routing, circuit breaker, redaction, zero-Devanagari, VAD, RMS, FSM, >=80-phrase router p99<5ms."""

from __future__ import annotations

import json
import logging
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from jimmy_desktop.brain.llm_client import (
    GEMINI_MODELS_URL,
    GEMINI_VERTEX_EXPRESS_URL,
    GROQ_MODELS_URL,
    NVIDIA_MODELS_URL,
    MultiProviderLLMClient,
    ProviderCircuitBreaker,
    SecretRedactionFilter,
    check_key_provider_mismatch,
    select_best_groq_model,
)
from jimmy_desktop.brain.router import MAX_LOG_BYTES, LocalIntentRouter, OnnxIntentRouter, anonymize_text
from jimmy_desktop.brain.telemetry import DesktopTelemetry, is_fullscreen_window
from jimmy_desktop.security.vault import SecretVault
from jimmy_desktop.voice.hinglish_guard import contains_devanagari, enforce_hinglish_only
from jimmy_desktop.voice.stt_tts import EnergyVAD, compute_rms, iter_rms_blocks


class _FakeResp:
    def __init__(self, code: int, payload: dict[str, Any], headers: dict[str, str] | None = None) -> None:
        self.status_code = code
        self._payload = payload
        self.text = ""
        self.headers = headers or {}

    def json(self) -> dict[str, Any]:
        return self._payload


def test_aq_key_never_hits_generativelanguage_and_tries_next_on_404(tmp_path: Path) -> None:
    vault = SecretVault(tmp_path / "sec.bin")
    vault.set_key("gemini", "AQ." + "VertexExpressDemo123")
    seen_urls: list[str] = []

    def fake_post(url: str, headers: dict, json: dict, timeout: Any) -> _FakeResp:
        seen_urls.append(url)
        if "gemini-2.5-flash" in url:
            return _FakeResp(404, {"error": {"message": "not found"}})
        return _FakeResp(200, {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]})

    def fake_get(*args, **kwargs):
        raise AssertionError("AQ. key MUST NOT hit generativelanguage GET!")

    client = MultiProviderLLMClient(vault=vault, http_post=fake_post, http_get=fake_get)
    res = client.validate_key_detailed("gemini")
    assert res.ok is True
    assert res.selected_model == "gemini-2.5-pro"
    assert all("generativelanguage.googleapis.com" not in u for u in seen_urls)
    assert all(u.startswith("https://aiplatform.googleapis.com/v1/publishers/google/models/") for u in seen_urls)


def test_groq_auto_selects_available_chat_model_when_preferred_missing(tmp_path: Path) -> None:
    assert select_best_groq_model(["whisper-large-v3-turbo", "mixtral-8x7b-32768"]) == "mixtral-8x7b-32768"

    vault = SecretVault(tmp_path / "sec.bin")
    vault.set_key("groq", "gsk_" + "AutoModelKey1234")
    client = MultiProviderLLMClient(
        vault=vault,
        http_get=lambda url, headers, timeout: _FakeResp(
            200, {"data": [{"id": "whisper-large-v3-turbo"}, {"id": "gemma2-9b-it"}]}
        ),
    )
    res = client.validate_key_detailed("groq")
    assert res.ok is True
    assert res.selected_model == "gemma2-9b-it"


@pytest.mark.parametrize("code", [400, 401, 403, 404, 429, 500, 0])
def test_provider_error_parsing_and_fix_hints(tmp_path: Path, code: int) -> None:
    vault = SecretVault(tmp_path / "sec.bin")
    vault.set_key("groq", "gsk_TestErrKey1234")

    def fake_get(url: str, headers: dict, timeout: Any) -> _FakeResp:
        if code == 0:
            raise TimeoutError("timed out")
        return _FakeResp(code, {"error": {"message": f"err {code}"}}, headers={"Retry-After": "12"} if code == 429 else {})

    client = MultiProviderLLMClient(vault=vault, http_get=fake_get)
    res = client.validate_key_detailed("groq")
    assert res.ok is False
    assert bool(res.fix_hint) is True
    if code == 429:
        assert "12" in res.fix_hint


def test_circuit_breaker_exponential_cooldown_and_failover(tmp_path: Path) -> None:
    now = [100.0]
    cb = ProviderCircuitBreaker(clock_fn=lambda: now[0])
    assert cb.record_failure("gemini") == 30.0
    assert cb.is_open("gemini") is True
    now[0] += 31.0
    assert cb.is_open("gemini") is False
    assert cb.record_failure("gemini") == 60.0
    for _ in range(5):
        cd = cb.record_failure("gemini")
    assert cd == 300.0  # Capped at 5 min

    vault = SecretVault(tmp_path / "sec.bin")
    vault.set_key("gemini", "AIzaKey12345678")
    vault.set_key("groq", "gsk_Key12345678")

    now2 = [0.0]
    calls: list[str] = []

    def fake_post(url: str, headers: dict, json: dict, timeout: Any) -> _FakeResp:
        calls.append(url)
        if "googleapis" in url:
            return _FakeResp(429, {})
        return _FakeResp(200, {"choices": [{"message": {"content": "Groq fallback ok"}}]})

    client = MultiProviderLLMClient(vault=vault, http_post=fake_post, clock_fn=lambda: now2[0])
    r1 = client.chat("hello")
    assert r1.provider == "groq" and r1.used_failover is True
    assert client.breaker.is_open("gemini") is True

    # Next call skips gemini completely while circuit breaker open
    calls.clear()
    r2 = client.chat("hello 2")
    assert r2.provider == "groq"
    assert all("googleapis" not in c for c in calls)


def test_logging_redaction_filter_and_wrong_field_prefix_detection(tmp_path: Path) -> None:
    flt = SecretRedactionFilter()
    rec = logging.LogRecord("test", logging.ERROR, "", 0, "Failed with AIzaRealSecret12345 and gsk_AbCdEf123456", None, None)
    flt.filter(rec)
    assert "AIza" + "RealSecret12345" not in rec.msg
    assert "gsk_AbCdEf123456" not in rec.msg
    assert "[REDACTED_KEY]" in rec.msg

    assert check_key_provider_mismatch("gemini", "gsk_12345678") is not None
    assert check_key_provider_mismatch("groq", "AIza12345678") is not None
    assert check_key_provider_mismatch("nvidia", "AQ.12345678") is not None
    assert check_key_provider_mismatch("gemini", "AQ.12345678") is None


@pytest.mark.parametrize(
    "sample",
    [
        "नमस्ते दोस्त",
        "Hello भाई कैसे हो 🎉",
        "क्षत्रिय ज्ञान त्रिशूल श्रम",
        "क़लम ज़मीन फ़ोन",
        "साल २०२६ में १२ बजे",
        "Extended \uA8E0\uA8F1 and Vedic \u1CD0\u1CEF mix",
    ],
)
def test_devanagari_guard_exhaustive_and_idempotent(sample: str) -> None:
    out1 = enforce_hinglish_only(sample)
    out2 = enforce_hinglish_only(out1)
    assert not contains_devanagari(out1)
    assert out1 == out2
    if "🎉" in sample:
        assert "🎉" in out1


def test_devanagari_guard_all_unicode_codepoints_zero_leak() -> None:
    rng = random.Random(2026)
    all_cps = list(range(0x0900, 0x0980)) + list(range(0xA8E0, 0xA900)) + list(range(0x1CD0, 0x1D00))
    for i in range(0, len(all_cps), 8):
        chunk = "".join(chr(cp) for cp in all_cps[i : i + 8])
        guarded = enforce_hinglish_only(f"hi {chunk} ok")
        assert not contains_devanagari(guarded)
    # Random mixes
    for _ in range(50):
        chunk = "".join(chr(rng.choice(all_cps)) for _ in range(12))
        assert not contains_devanagari(enforce_hinglish_only(chunk))


def test_energy_vad_silence_burst_hangover_and_rms_sine() -> None:
    sr = 16000
    n_per_frame = 320  # 20ms
    vad = EnergyVAD(sample_rate=sr, frame_ms=20, hangover_ms=600, min_utterance_ms=300, max_utterance_ms=5000)

    silence = np.zeros(n_per_frame, dtype=np.float32)
    noise = np.random.default_rng(1).normal(0.0, 0.002, n_per_frame).astype(np.float32)
    speech = (np.sin(2 * np.pi * 300 * np.arange(n_per_frame) / sr) * 0.25).astype(np.float32)

    for _ in range(10):
        assert vad.process_frame(silence).utterance_ready is False
        assert vad.process_frame(noise).utterance_ready is False

    # 20 frames (400ms >= 300ms) speech
    for _ in range(20):
        assert vad.process_frame(speech).utterance_ready is False

    # 29 silence frames (<600ms hangover) -> not ready yet
    for _ in range(29):
        assert vad.process_frame(silence).utterance_ready is False
    # 30th silence frame completes 600ms hangover -> ready!
    res = vad.process_frame(silence)
    assert res.utterance_ready is True
    assert res.samples is not None

    # Exact RMS on known sine wave: A / sqrt(2)
    amp = 0.5
    t = np.arange(1600) / 16000.0
    sine = (amp * np.sin(2 * np.pi * 400 * t)).astype(np.float32)
    assert compute_rms(sine) == pytest.approx(amp / np.sqrt(2.0), abs=0.01)
    blocks = iter_rms_blocks(sine, 16000, block_ms=20)
    assert len(blocks) == 5


def test_shell_fullscreen_filter() -> None:
    assert is_fullscreen_window((0, 0, 1366, 768), "Progman", "Program Manager", (0, 0, 1366, 768)) is False
    assert is_fullscreen_window((0, 0, 1366, 768), "Chrome_WidgetWin_1", "YouTube", (0, 0, 1366, 768)) is True


ROUTER_80_FIXTURE: list[tuple[str, str]] = [
    ("volume up", "volume_up"), ("volume badha de", "volume_up"), ("awaz badha", "volume_up"), ("awaaz badha", "volume_up"),
    ("volume down", "volume_down"), ("volume kam kar", "volume_down"), ("awaz kam karo", "volume_down"), ("awaaz kam", "volume_down"),
    ("mute kar", "volume_mute"), ("awaz band", "volume_mute"), ("mute", "volume_mute"), ("chup", "sleep"),
    ("open notepad", "open_app"), ("notepad khol de", "open_app"), ("open chrome", "open_app"), ("chrome khol", "open_app"),
    ("open calculator", "open_app"), ("calc khol", "open_app"), ("open powershell", "open_app"), ("open terminal", "open_app"),
    ("open explorer", "open_app"), ("vscode khol", "open_app"),
    ("https://gemini.google.com", "open_url"), ("http://example.com/docs", "open_url"),
    ("lock screen", "lock_screen"), ("pc lock", "lock_screen"), ("screen lock", "lock_screen"),
    ("screenshot", "screenshot"), ("screen capture", "screenshot"),
    ("timer 25 min", "focus_timer"), ("timer 5 minutes", "focus_timer"), ("pomodoro 30 min", "focus_timer"), ("start pomodoro", "focus_timer"),
    ("soo jao", "sleep"), ("sojao", "sleep"), ("neend", "sleep"),
    ("dodge band karo", "set_auto_dodge"), ("dodge chalu karo", "set_auto_dodge"), ("auto dodge off", "set_auto_dodge"),
    ("mic band karo", "set_mic"), ("mic chalu karo", "set_mic"), ("chat bada karo", "expand_chat"),
    ("heelo", "greet"), ("namaste", "greet"), ("upar baitho", "posture_top_perch"),
    ("Gemini logo pe baith ja", "perch_target"), ("YouTube pe baith", "perch_target"), ("sit on Chrome logo", "perch_target"),
    ("tab pe baith", "perch_tab"), ("kisi tab pe baith", "perch_tab"), ("sit on tab", "perch_tab"), ("perch tab", "perch_tab"),
    ("neeche baith", "perch_taskbar"), ("taskbar pe baith", "perch_taskbar"), ("sit on taskbar", "perch_taskbar"),
    ("screen pe ghoom", "locomotion_free_roam"), ("free ghoom", "locomotion_free_roam"), ("walk around", "walk"),
    ("side hat ja", "locomotion_dodge"), ("move aside", "locomotion_dodge"), ("hat ja", "locomotion_dodge"),
    ("so ja", "sleep"), ("go to sleep", "sleep"), ("sleep mode", "sleep"), ("hide kar", "sleep"),
    ("switch to yuki", "switch_character"), ("yuki mini", "switch_character"), ("aqua slime", "switch_character"), ("cosmic slime", "switch_character"),
    ("guide mode", "set_vision_mode"), ("act mode", "set_vision_mode"), ("vision off", "set_vision_mode"),
    ("screen pe ye kya hai", "screen_describe"), ("what is on screen", "screen_describe"), ("analyze screen", "screen_describe"),
    ("snap left", "window_snap"), ("snap right", "window_snap"), ("left snap", "window_snap"), ("right snap", "window_snap"),
    ("notepad gag suna", "notepad_gag"), ("notepad joke", "notepad_gag"),
    ("tell me a story about space", "cloud_chat"), ("explain quantum physics", "cloud_chat"),
]


def test_router_80_plus_phrases_accuracy_and_p99_under_5ms() -> None:
    assert len(ROUTER_80_FIXTURE) >= 80
    router = LocalIntentRouter()
    latencies: list[float] = []
    correct = 0
    for phrase, expected in ROUTER_80_FIXTURE:
        dec = router.route(phrase)
        if dec.intent == expected:
            correct += 1
    assert correct == len(ROUTER_80_FIXTURE)

    # 1000-phrase p99 benchmark
    for i in range(1000):
        phrase, _ = ROUTER_80_FIXTURE[i % len(ROUTER_80_FIXTURE)]
        t0 = time.perf_counter()
        router.route(phrase)
        latencies.append((time.perf_counter() - t0) * 1000.0)
    latencies.sort()
    p99 = latencies[int(0.99 * len(latencies))]
    assert p99 < 5.0


def test_pii_scrubber_log_rotation_and_onnx_absent_fallback(tmp_path: Path) -> None:
    scrubbed = anonymize_text(r"Call 9876543210 mail a@example.com https://secret.org/tok?k=1 C:\Users\demo\x AIzaSecretKey1234")
    for leak in ("9876543210", "a@example.com", "secret.org", "anish", "AIzaSecretKey1234"):
        assert leak not in scrubbed

    log_file = tmp_path / "router.jsonl"
    log_file.write_bytes(b"x" * (MAX_LOG_BYTES + 10))
    router = LocalIntentRouter(onnx_router=OnnxIntentRouter(model_dir=tmp_path / "missing_onnx"), training_log_path=log_file)
    dec = router.route("volume up", log_sample=True)
    assert dec.intent == "volume_up" and dec.source == "local_rules"
    assert log_file.with_suffix(".jsonl.1").exists()
    assert router.onnx_router.predict("hello") is None
