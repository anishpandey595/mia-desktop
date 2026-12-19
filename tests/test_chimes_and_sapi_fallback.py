"""Tests for soft in-memory chimes and offline Windows SAPI5 TTS fallback."""

from __future__ import annotations

import base64
import io
import json
import logging
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jimmy_desktop.brain.router import LocalIntentRouter
from jimmy_desktop.config import AppSettings
from jimmy_desktop.security.vault import SecretVault
from jimmy_desktop.voice.chimes import (
    CHIME_SAMPLE_RATE,
    VALID_CHIMES,
    get_chime_pcm_bytes,
    play_chime,
)
from jimmy_desktop.voice.hinglish_guard import contains_devanagari
from jimmy_desktop.voice.live_pipeline import TurnLatencyTrace
from jimmy_desktop.voice.sapi_tts import (
    MAX_SAPI_CHARS,
    decode_wav_bytes_to_pcm,
    sanitize_sapi_text,
    synthesize_to_pcm,
    synthesize_to_wav_bytes,
)
from jimmy_desktop.voice.stt_tts import ContinuousVoiceController, VoiceEngine
from jimmy_desktop.voice.wake_word import POWERSHELL_ENV_ALLOWLIST


def _make_test_wav_bytes(sample_rate: int = 22050, duration_sec: float = 0.12) -> bytes:
    n = int(sample_rate * duration_sec)
    t = np.linspace(0.0, duration_sec, n, endpoint=False, dtype=np.float32)
    samples = (0.25 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())
    return buf.getvalue()


def test_chimes_generate_cached_soft_24khz_int16_pcm() -> None:
    assert CHIME_SAMPLE_RATE == 24000
    for kind in VALID_CHIMES:
        pcm1 = get_chime_pcm_bytes(kind)
        pcm2 = get_chime_pcm_bytes(kind)
        assert pcm1 is pcm2, "Chime PCM must be cached in memory on first use"
        assert len(pcm1) > 1000
        assert len(pcm1) % 2 == 0
        arr = np.frombuffer(pcm1, dtype=np.int16).astype(np.float32) / 32768.0
        # Gentle non-harsh amplitude envelope
        assert 0.02 < float(np.max(np.abs(arr))) < 0.45

    with pytest.raises(ValueError):
        get_chime_pcm_bytes("unknown_chime")


def test_play_chime_respects_enabled_and_handles_missing_audio() -> None:
    assert play_chime("wake", enabled=False, blocking=True) is False

    written: list[np.ndarray] = []

    class _FakeSD:
        class OutputStream:
            def __init__(self, **_kw) -> None:
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args) -> bool:
                return False

            def write(self, data: np.ndarray) -> None:
                written.append(data.copy())

    assert play_chime("wake", enabled=True, blocking=True, sd_module=_FakeSD) is True
    assert len(written) == 1 and written[0].size > 500

    class _BrokenSD:
        class OutputStream:
            def __init__(self, **_kw) -> None:
                raise RuntimeError("No audio output device")

    assert play_chime("stop", enabled=True, blocking=True, sd_module=_BrokenSD) is False


def test_sapi_text_sanitization_and_subprocess_hardening() -> None:
    # Zero Devanagari & max 450 chars enforced
    dev_text = "नमस्ते दोस्त! " + ("Yuki ready hai " * 50)
    clean = sanitize_sapi_text(dev_text)
    assert not contains_devanagari(clean)
    assert len(clean) <= MAX_SAPI_CHARS

    wav_bytes = _make_test_wav_bytes(sample_rate=22050, duration_sec=0.1)
    captured: dict[str, object] = {}

    def _fake_runner(cmd, **kw):
        captured["cmd"] = cmd
        captured["kw"] = kw
        return SimpleNamespace(returncode=0, stdout=base64.b64encode(wav_bytes).decode("ascii"), stderr="")

    out_wav = synthesize_to_wav_bytes("Hello Yuki!", timeout_sec=9.0, runner=_fake_runner)
    assert out_wav == wav_bytes
    kw = captured["kw"]
    assert isinstance(kw, dict)
    assert kw["timeout"] <= 4.0
    assert set(kw["env"].keys()).issubset(set(POWERSHELL_ENV_ALLOWLIST))
    if sys.platform == "win32":
        assert kw["creationflags"] == subprocess.CREATE_NO_WINDOW

    decoded = decode_wav_bytes_to_pcm(out_wav)
    assert decoded is not None
    pcm, sr = decoded
    assert sr == 22050
    assert pcm.dtype == np.float32
    assert pcm.ndim == 1
    assert pcm.size > 1000


def test_edge_tts_failure_falls_back_to_sapi5_with_lipsync_barge_in_and_subtitle_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("APPDATA", str(tmp_path))
    vault = SecretVault(secrets_path=tmp_path / "secrets.bin")

    # Force edge_tts to fail as if network is offline
    class _BrokenEdgeTts:
        class Communicate:
            def __init__(self, *_a, **_kw) -> None:
                pass

            async def stream(self):
                raise ConnectionError("offline network")
                yield  # pragma: no cover

    monkeypatch.setitem(sys.modules, "edge_tts", _BrokenEdgeTts)

    # Inject deterministic offline SAPI5 synthesizer returning 100ms 22.05kHz PCM
    wav_bytes = _make_test_wav_bytes(sample_rate=22050, duration_sec=0.10)
    sapi_pcm, sapi_sr = decode_wav_bytes_to_pcm(wav_bytes)  # type: ignore[misc]
    sapi_calls = [0]

    def _mock_sapi(text: str):
        sapi_calls[0] += 1
        assert not contains_devanagari(text)
        return sapi_pcm, sapi_sr

    rms_values: list[float] = []
    events: list[str] = []
    traces: list[TurnLatencyTrace] = []

    class _FakeStream:
        def __enter__(self):
            return self

        def __exit__(self, *args) -> bool:
            return False

        def write(self, _chunk: np.ndarray) -> None:
            time.sleep(0.01)

    eng = VoiceEngine(
        vault=vault,
        on_rms=rms_values.append,
        offline_tts_fallback=True,
        sapi_synthesizer=_mock_sapi,
    )
    eng.transcribe_wav_detailed = lambda _w: ("Yuki, kaise ho", "")  # type: ignore[method-assign]
    orig_play = eng.play_pcm_sync

    def _play_with_fake_stream(pcm, sr, *, on_first_audio=None, stream_factory=None):
        def _on_first():
            events.append("first_audio")
            if on_first_audio is not None:
                on_first_audio()

        return orig_play(pcm, sr, on_first_audio=_on_first, stream_factory=lambda **_kw: _FakeStream())

    eng.play_pcm_sync = _play_with_fake_stream  # type: ignore[method-assign]

    log_path = tmp_path / "sapi_latency.jsonl"
    ctrl = ContinuousVoiceController(
        voice_engine=eng,
        router=LocalIntentRouter(training_log_path=tmp_path / "router.jsonl"),
        llm_client=None,
        voice_mode="always_listening",
        on_reply=lambda _r: events.append("subtitle_shown"),
        on_latency_trace=traces.append,
        latency_log_path=log_path,
    )

    with caplog.at_level(logging.DEBUG, logger="jimmy_desktop.voice.stt_tts"):
        ctrl._handle_utterance(np.full(1600, 0.15, dtype=np.float32), speech_end_ts=time.perf_counter())

    assert sapi_calls[0] == 1
    assert eng.last_tts_provider == "sapi5_offline"
    assert events == ["first_audio", "subtitle_shown"]
    assert any(r > 0.05 for r in rms_values), "Lip-sync RMS callback must fire during SAPI5 playback"
    assert rms_values[-1] == 0.0

    # Verify privacy-safe trace records tts_provider='sapi5_offline' with zero reply text
    assert len(traces) == 1
    assert traces[0].tts_provider == "sapi5_offline"
    rec = json.loads(log_path.read_text(encoding="utf-8").splitlines()[-1])
    assert rec["tts_provider"] == "sapi5_offline"
    assert "kaise" not in json.dumps(rec).lower()

    debug_msgs = [r.getMessage() for r in caplog.records]
    assert any("provider=sapi5_offline" in m for m in debug_msgs)
    assert all("mast hoon" not in m.lower() for m in debug_msgs)

    # Verify disabling offline_tts_fallback skips SAPI5
    eng.offline_tts_fallback = False
    assert eng.synthesize_to_pcm("Offline disabled check", use_cache=False) is None
    assert sapi_calls[0] == 1

    # Verify barge-in abort stops SAPI5 chunked playback in < 40ms
    long_pcm = np.full(22050, 0.2, dtype=np.float32)  # 1s
    done = threading.Event()
    ok_holder = [True]

    def _run_long() -> None:
        ok_holder[0] = orig_play(long_pcm, 22050, stream_factory=lambda **_kw: _FakeStream())
        done.set()

    eng._abort_event.clear()
    t = threading.Thread(target=_run_long, daemon=True)
    t.start()
    time.sleep(0.03)
    t_cancel = time.perf_counter()
    eng.stop_playback()
    assert done.wait(timeout=0.4)
    assert ok_holder[0] is False
    assert (time.perf_counter() - t_cancel) * 1000.0 < 40.0


def test_app_settings_offline_tts_fallback_default_false_and_offline_only_gating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = AppSettings()
    assert cfg.offline_tts_fallback is False
    assert AppSettings.from_dict({"offline_tts_fallback": True}).offline_tts_fallback is True

    # Even when opted in, SAPI5 MUST NOT run if internet is reachable (transient edge-tts glitch)
    monkeypatch.setenv("APPDATA", str(tmp_path))
    vault = SecretVault(secrets_path=tmp_path / "secrets.bin")

    class _BrokenEdgeTts:
        class Communicate:
            def __init__(self, *_a, **_kw) -> None:
                pass

            async def stream(self):
                raise TimeoutError("transient slow edge-tts")
                yield  # pragma: no cover

    monkeypatch.setitem(sys.modules, "edge_tts", _BrokenEdgeTts)
    sapi_called = [0]

    def _fake_sapi_pcm(_text: str):
        sapi_called[0] += 1
        return None

    import jimmy_desktop.voice.sapi_tts as sapi_mod

    monkeypatch.setattr(sapi_mod, "synthesize_to_pcm", _fake_sapi_pcm)
    eng = VoiceEngine(
        vault=vault,
        offline_tts_fallback=True,
        network_check_fn=lambda: True,
    )
    assert eng.synthesize_to_pcm("Hello Yuki!", use_cache=False) is None
    assert sapi_called[0] == 0

    # When truly offline (network_check_fn -> False), SAPI5 fallback is allowed
    eng_off = VoiceEngine(
        vault=vault,
        offline_tts_fallback=True,
        network_check_fn=lambda: False,
    )
    eng_off.synthesize_to_pcm("Hello Yuki!", use_cache=False)
    assert sapi_called[0] == 1
