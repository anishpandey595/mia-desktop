"""Stage C comprehensive tests: Live VAD, Half-Duplex Echo Gate, <100ms Barge-In, Hallucinations, Name Gate, Streaming & Latency Trace."""

from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from jimmy_desktop.brain.llm_client import MultiProviderLLMClient
from jimmy_desktop.characters.manager import CharacterManager
from jimmy_desktop.brain.router import LocalIntentRouter
from jimmy_desktop.config import AppSettings
from jimmy_desktop.core.state_bus import CompanionStateBus
from jimmy_desktop.security.vault import SecretVault
from jimmy_desktop.ui.studio_pages import MiaVoicePage
from jimmy_desktop.voice.live_pipeline import (
    PRE_SYNTH_ACKS,
    EchoCalibrationStore,
    HalfDuplexEchoGate,
    HinglishNameGate,
    SentenceStreamSplitter,
    TurnLatencyTrace,
    VoiceAckCache,
    compute_coupling_gain,
    generate_calibration_tone,
    is_whisper_hallucination,
    log_turn_latency,
)
from jimmy_desktop.voice.stt_tts import ContinuousVoiceController, EnergyVAD, VoiceEngine, is_headset_device_name

_APP = QApplication.instance() or QApplication([])


def _tone_frame(amp: float, n: int = 320, freq: float = 380.0, sr: int = 16000) -> np.ndarray:
    t = np.arange(n, dtype=np.float32) / float(sr)
    return (amp * np.sin(2.0 * math.pi * freq * t)).astype(np.float32)


# ==============================================================================
# 1. VAD: 300ms Pre-Roll, Adaptive 400-700ms Hangover, <300ms & Low-SNR Reject
# ==============================================================================
def test_c_vad_preroll_adaptive_hangover_short_and_low_snr_rejection() -> None:
    vad = EnergyVAD(
        sample_rate=16000,
        frame_ms=20,
        pre_roll_ms=300,
        adaptive_hangover=True,
        min_hangover_ms=400,
        max_hangover_ms=700,
        min_utterance_ms=300,
        base_threshold=0.01,
        min_snr=2.0,
    )
    silence = np.zeros(320, dtype=np.float32)
    speech = _tone_frame(0.25)

    # Feed 20 frames (400ms) of silence so 300ms (15 frames) pre-roll fills
    for _ in range(20):
        assert vad.process_frame(silence).utterance_ready is False

    # Short 200ms burst (10 frames < 300ms min_utterance_ms) -> MUST be rejected as too_short
    for _ in range(10):
        vad.process_frame(speech)
    res_short = None
    for _ in range(25):
        r = vad.process_frame(silence)
        if r.reason:
            res_short = r
            break
    assert res_short is not None and res_short.utterance_ready is False and res_short.reason == "too_short"

    # Crisp 600ms command (30 frames) -> uses 400ms (20 frames) adaptive hangover + 300ms pre-roll
    for _ in range(15):
        vad.process_frame(silence)
    for _ in range(30):
        assert vad.process_frame(speech).utterance_ready is False
    # 19 silence frames -> not done yet; 20th silence frame (400ms) completes!
    for _ in range(19):
        assert vad.process_frame(silence).utterance_ready is False
    r_cmd = vad.process_frame(silence)
    assert r_cmd.utterance_ready is True and r_cmd.samples is not None
    # Total samples = 15 pre-roll + 30 speech + 20 hangover = 65 frames = 20800 samples
    assert len(r_cmd.samples) >= (15 + 30 + 20) * 320

    # Long 3.0s speech (150 frames) -> uses 700ms (35 frames) adaptive hangover
    for _ in range(150):
        assert vad.process_frame(speech).utterance_ready is False
    for _ in range(34):
        assert vad.process_frame(silence).utterance_ready is False
    r_long = vad.process_frame(silence)
    assert r_long.utterance_ready is True

    # Low-SNR rejection: high noise floor ~0.04, borderline signal ~0.05 -> SNR 1.25 < min_snr 2.0
    vad_snr = EnergyVAD(sample_rate=16000, frame_ms=20, hangover_ms=100, min_utterance_ms=100, base_threshold=0.01, min_snr=3.5)
    vad_snr.noise_floor = 0.03
    borderline = _tone_frame(0.13)  # RMS ~0.092 >= 3*0.03=0.09, but SNR ~3.06 < 3.5
    for _ in range(8):
        vad_snr.process_frame(borderline)
    low_res = None
    for _ in range(8):
        rr = vad_snr.process_frame(silence)
        if rr.reason:
            low_res = rr
            break
    assert low_res is not None and low_res.utterance_ready is False and low_res.reason == "low_snr"


# ==============================================================================
# 2. Half-Duplex Echo Gate (Speaker vs Headset, Coupling Gain, 250ms Sustain)
# ==============================================================================
def test_c_echo_gate_speaker_vs_headset_and_calibration(tmp_path: Path) -> None:
    tone = generate_calibration_tone(16000, 1.0, amplitude=0.25)
    assert len(tone) == 16000
    # Simulated speaker->mic recording at 0.55 acoustic coupling + tiny ambient noise
    recorded = tone * 0.55 + 0.002
    gain = compute_coupling_gain(tone, recorded, ambient_floor=0.002)
    assert 0.45 <= gain <= 0.65

    store = EchoCalibrationStore(tmp_path / "echo_cal.json")
    store.set_gain("Realtek Speakers", gain)
    assert EchoCalibrationStore(tmp_path / "echo_cal.json").get_gain("Realtek Speakers") == gain

    # Speaker mode with coupling gain: echo at played_rms * gain MUST be ignored
    spk_gate = HalfDuplexEchoGate(is_headset=False, coupling_gain=gain, margin_mult=1.8, margin_abs=0.015, sustain_ms=250.0)
    for _ in range(20):
        allow, barge = spk_gate.should_allow_frame(mic_rms=0.10 * gain, played_rms=0.10, tts_playing=True, frame_ms=20.0)
        assert allow is False and barge is False

    # Brief 100ms loud spike -> does NOT trigger barge-in yet
    for _ in range(5):
        allow, barge = spk_gate.should_allow_frame(mic_rms=0.45, played_rms=0.10, tts_playing=True, frame_ms=20.0)
        assert barge is False
    # Drop back to echo -> resets sustain counter
    spk_gate.should_allow_frame(mic_rms=0.05, played_rms=0.10, tts_playing=True, frame_ms=20.0)

    # Sustained 260ms loud human voice (13 * 20ms) -> triggers barge-in!
    triggered = False
    for _ in range(13):
        allow, barge = spk_gate.should_allow_frame(mic_rms=0.45, played_rms=0.10, tts_playing=True, frame_ms=20.0)
        if barge:
            triggered = True
            assert allow is True
    assert triggered is True

    # Headset mode (detected by name): full-duplex passes VAD and barges in cleanly
    assert is_headset_device_name("HyperX Cloud II Headset") is True
    assert is_headset_device_name("Microphone (Realtek High Definition Audio)") is False
    hs_gate = HalfDuplexEchoGate(is_headset=True, coupling_gain=0.65)
    allow_hs, _ = hs_gate.should_allow_frame(mic_rms=0.03, played_rms=0.20, tts_playing=True, frame_ms=20.0)
    assert allow_hs is True


# ==============================================================================
# 3. <100ms Barge-In Cancel Timing (Ctrl+Space / Esc)
# ==============================================================================
def test_c_barge_in_cancels_playback_under_100ms(tmp_path: Path) -> None:
    eng = VoiceEngine(vault=SecretVault(tmp_path / "s.bin"))
    pcm = _tone_frame(0.2, n=32000, sr=16000)  # 2.0s audio

    class _SlowOutStream:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def write(self, _chunk):
            time.sleep(0.015)

    started = threading.Event()
    finished = threading.Event()

    def _run_play():
        eng.play_pcm_sync(pcm, 16000, on_first_audio=started.set, stream_factory=lambda **_kw: _SlowOutStream())
        finished.set()

    th = threading.Thread(target=_run_play, daemon=True)
    th.start()
    assert started.wait(timeout=1.0) is True
    t_cancel = time.perf_counter()
    eng.stop_playback()
    assert finished.wait(timeout=0.5) is True
    elapsed_ms = (time.perf_counter() - t_cancel) * 1000.0
    assert elapsed_ms < 100.0, f"Cancel took {elapsed_ms:.1f}ms (budget <100ms)"


# ==============================================================================
# 4. Whisper Hallucination Filter Table
# ==============================================================================
@pytest.mark.parametrize(
    "text,expected_drop",
    [
        ("", True),
        ("   ", True),
        ("you", True),
        ("You.", True),
        ("Thank you", True),
        ("Thank you.", True),
        ("Thanks for watching!", True),
        ("Thank you for watching.", True),
        ("Subtitles by Amara.org", True),
        ("Please subscribe", True),
        ("Bye bye", True),
        ("...", True),
        ("you you you", True),
        ("haan haan haan", True),
        ("oh oh", True),
        ("a", True),
        # Real valid user speech MUST pass!
        ("Jimmy volume up", False),
        ("soo jao", False),
        ("Hey Jimmy aaj kya plan hai", False),
        ("Auto dodge band karo", False),
        ("Tell me a joke", False),
    ],
)
def test_c_whisper_hallucination_filter_table(text: str, expected_drop: bool) -> None:
    assert is_whisper_hallucination(text) is expected_drop


# ==============================================================================
# 5. Hinglish Name Gating ('jimmy' / 'jimi' in first 3 words + 10s follow-up)
# ==============================================================================
@pytest.mark.parametrize(
    "phrase,exp_accept,exp_query",
    [
        ("Jimmy volume up", True, "volume up"),
        ("Hey jimi soo jao", True, "soo jao"),
        ("Oye bhai jimmy status batao", True, "status batao"),
        ("Jimi", True, "Jimi"),
        ("Random tv background chatter", False, ""),
        ("Ek do teen jimmy fourth word", False, ""),
    ],
)
def test_c_hinglish_name_gate_first_3_words_and_10s_followup(
    phrase: str, exp_accept: bool, exp_query: str
) -> None:
    now = [100.0]
    gate = HinglishNameGate(follow_up_sec=10.0, clock_fn=lambda: now[0])
    ok, q = gate.check(phrase, mode="hands_free_named")
    assert ok is exp_accept
    if exp_accept:
        assert q.lower() == exp_query.lower()

    # Follow-up window: within 10s after assistant finishes, no wake word required!
    gate.mark_assistant_finished()
    now[0] += 6.0
    ok_fu, q_fu = gate.check("aur kuch batao", mode="hands_free_named")
    assert ok_fu is True and q_fu == "aur kuch batao"
    # After 10s window expires, wake word required again
    now[0] += 5.0
    ok_exp, _ = gate.check("aur kuch batao", mode="hands_free_named")
    assert ok_exp is False


# ==============================================================================
# 6. Sentence Splitter + Groq SSE Stream + Pre-Synthesized Ack Cache
# ==============================================================================
def test_c_sentence_splitter_groq_sse_stream_and_ack_cache(tmp_path: Path) -> None:
    sp = SentenceStreamSplitter(min_chars=10)
    out: list[str] = []
    for tok in ["Haan ", "bhai! ", "Sab set hai, ", "kaam shuru ", "kar diya. ", "Kuch aur?"]:
        out.extend(sp.feed(tok))
    rem = sp.flush()
    if rem:
        out.append(rem)
    assert len(out) >= 2
    assert out[0].startswith("Haan bhai!")

    # Mocked Groq SSE streaming response
    class _FakeSSEResp:
        status_code = 200

        def iter_lines(self, decode_unicode=True):
            chunks = ["Haan bhai! ", "Streaming chal rahi hai."]
            for c in chunks:
                yield f'data: {json.dumps({"choices": [{"delta": {"content": c}}]})}'
            yield "data: [DONE]"

    vault = SecretVault(tmp_path / "s.bin")
    vault.set_key("groq", "gsk_" + "StreamDemoKey12345")
    client = MultiProviderLLMClient(
        vault=vault,
        memory=None,
        provider_priority=["groq"],
        http_post=lambda *a, **kw: _FakeSSEResp(),
    )
    streamed = list(client.stream_chat("hello"))
    assert "".join(streamed) == "Haan bhai! Streaming chal rahi hai."

    # Pre-synthesized acknowledgements cache
    cache = VoiceAckCache(tmp_path / "voice_cache")
    created = cache.warm_all(lambda _p, _v: (_tone_frame(0.1, 1200, sr=24000), 24000), "en-IN-NeerjaNeural")
    assert created == len(PRE_SYNTH_ACKS)
    # Second warm_all skips existing files
    assert cache.warm_all(lambda _p, _v: (_tone_frame(0.1, 1200, sr=24000), 24000), "en-IN-NeerjaNeural") == 0
    loaded = cache.load_pcm("haan", "en-IN-NeerjaNeural")
    assert loaded is not None and loaded[0].size == 1200 and loaded[1] == 24000


# ==============================================================================
# 7. State Machine: Router Zero-LLM, Streaming Pipeline, Privacy-Safe Trace, Error & Cancel
# ==============================================================================
def test_c_controller_router_no_llm_streaming_privacy_log_error_and_modes(tmp_path: Path) -> None:
    vault = SecretVault(tmp_path / "s.bin")
    eng = VoiceEngine(vault=vault, tts_player=lambda _t, _v: None)
    router = LocalIntentRouter(training_log_path=tmp_path / "r.jsonl")

    llm_calls = [0]

    class _MockLLM:
        def stream_chat(self, prompt: str):
            llm_calls[0] += 1
            for tok in ["Haan bhai! ", "Yeh streamed reply hai. ", "Sab mast chal raha hai."]:
                time.sleep(0.01)
                yield tok

        def chat(self, prompt: str):
            llm_calls[0] += 1
            return type("R", (), {"text": "Fallback"})()

    activities: list[str] = []
    traces: list[TurnLatencyTrace] = []
    replies: list[str] = []
    errors: list[str] = []
    log_file = tmp_path / "voice_latency.jsonl"

    ctrl = ContinuousVoiceController(
        voice_engine=eng,
        router=router,
        llm_client=_MockLLM(),
        voice_mode="hands_free_named",
        on_activity=activities.append,
        on_reply=replies.append,
        on_error=errors.append,
        on_latency_trace=traces.append,
        latency_log_path=log_file,
        ack_cache_dir=tmp_path / "acks",
    )

    pcm = _tone_frame(0.25, n=8000)

    # Path A: Router command with wake word -> NO LLM call, p50 < 1.8s
    eng.transcribe_wav_detailed = lambda _w: ("Jimmy soo jao", "")  # type: ignore[method-assign]
    ctrl._handle_utterance(pcm)
    assert llm_calls[0] == 0
    assert traces[-1].source == "router"
    assert traces[-1].total_to_first_audio_ms < 1800.0

    # Path B: Hallucination dropped cleanly without calling LLM
    eng.transcribe_wav_detailed = lambda _w: ("Thanks for watching!", "")  # type: ignore[method-assign]
    ctrl._handle_utterance(pcm)
    assert llm_calls[0] == 0
    assert traces[-1].source == "filtered_hallucination"

    # Path C: Streaming LLM path inside 10s follow-up window (no wake word needed!)
    eng.transcribe_wav_detailed = lambda _w: ("aaj ka secret topic kya hai", "")  # type: ignore[method-assign]
    ctrl._handle_utterance(pcm)
    assert llm_calls[0] == 1
    assert traces[-1].source == "llm_stream"
    assert traces[-1].stt_done_ts >= traces[-1].speech_end_ts
    assert traces[-1].llm_first_token_ts >= traces[-1].stt_done_ts
    assert traces[-1].tts_first_audio_ts >= traces[-1].llm_first_token_ts

    # Verify privacy: latency log MUST contain ZERO transcript or reply text!
    raw_log = log_file.read_text(encoding="utf-8")
    assert "secret topic" not in raw_log
    assert "streamed reply" not in raw_log
    assert "soo jao" not in raw_log

    # Path D: STT error path surfaces error visibly and resets activity
    eng.transcribe_wav_detailed = lambda _w: ("", "Groq STT HTTP 401: Invalid key")  # type: ignore[method-assign]
    ctrl._handle_utterance(pcm)
    assert errors and "401" in errors[-1]
    assert traces[-1].source == "error"

    # Path E: Voice page latency & engine UI sync
    bus = CompanionStateBus()
    vp = MiaVoicePage(
        AppSettings(),
        bus,
        CharacterManager(custom_sprites_dir=tmp_path / "custom", active_id="cutiepie"),
        MultiProviderLLMClient(vault),
        router=router,
        voice_engine=eng,
        voice_controller=ctrl,
    )
    bus.emit_latency_trace(traces[-2])
    assert vp.btn_listen_toggle is not None
    vp.release_resources()
    ctrl.stop()
