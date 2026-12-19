"""Targeted tests for Part A1: WebRTC AEC3, WASAPI Loopback, MediaAudioGuard, Neural Wake Word & Live Vision Loop."""

from __future__ import annotations

import base64
import math
import struct
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jimmy_desktop.vision.desktop_executor import (
    DesktopExecutor,
    _pil_to_jpeg,
    extract_current_file_from_title,
)
from jimmy_desktop.vision.desktop_tool import normalize_shortcut, validate_steps
from jimmy_desktop.vision.win_input import VK_MAP, Win32InputDriver
from jimmy_desktop.voice.gemini_live import (
    DEFAULT_SCREEN_JPEG_QUALITY,
    DEFAULT_SCREEN_MAX_DIM,
    MAX_TOOL_CALLS_PER_TURN,
    GeminiLiveController,
    GeminiLiveEvent,
    GeminiLiveWire,
    LiveTurnGuard,
    build_mia_live_system_instruction,
    execute_desktop_tool_call,
    read_user_exact_name,
)
from jimmy_desktop.voice.media_audio_guard import MediaAudioGuard
from jimmy_desktop.voice.neural_wake import (
    NeuralWakeEngine,
    build_keywords_file,
    get_kws_status,
    map_keyword_to_action,
)
from jimmy_desktop.voice.wake_word import WakeWordController
from jimmy_desktop.voice.webrtc_aec import (
    BLOCK_20MS_BYTES,
    BLOCK_20MS_SAMPLES,
    TARGET_SAMPLE_RATE,
    SystemAecMicPipeline,
    downmix_and_resample_to_16k_mono,
)


def _sine_pcm16(freq_hz: float, n_samples: int, amp: float = 0.5, phase_offset: int = 0) -> bytes:
    vals = [
        max(-32768, min(32767, int(round(amp * 32767.0 * math.sin(2.0 * math.pi * freq_hz * (i + phase_offset) / TARGET_SAMPLE_RATE)))))
        for i in range(n_samples)
    ]
    return struct.pack(f"<{n_samples}h", *vals)


def _mix_pcm16(a: bytes, b: bytes) -> bytes:
    n = min(len(a), len(b)) // 2
    sa = struct.unpack(f"<{n}h", a[: n * 2])
    sb = struct.unpack(f"<{n}h", b[: n * 2])
    mixed = [max(-32768, min(32767, x + y)) for x, y in zip(sa, sb)]
    return struct.pack(f"<{n}h", *mixed)


def _rms(pcm: bytes) -> float:
    n = len(pcm) // 2
    if n <= 0:
        return 0.0
    samples = struct.unpack(f"<{n}h", pcm[: n * 2])
    return math.sqrt(sum((s / 32768.0) ** 2 for s in samples) / n)


# ==============================================================================
# 1. Real Installed WebRTC AEC3 + Loopback Silent-Fill + Headphone Bypass
# ==============================================================================
def test_real_webrtc_aec_processes_synthetic_echo_and_speech() -> None:
    pipe = SystemAecMicPipeline(echo_guard_getter=lambda: True)
    assert pipe.aec_active is True

    # Feed 40 blocks (800 ms) of 440 Hz speaker echo (far-end) + 1200 Hz near-end speech
    last_out = b""
    echo_only_rms_tail: list[float] = []
    for block_idx in range(40):
        offset = block_idx * BLOCK_20MS_SAMPLES
        far_echo = _sine_pcm16(440.0, BLOCK_20MS_SAMPLES, amp=0.45, phase_offset=offset)
        # Simulate 48 kHz stereo loopback downmix/resample -> 16 kHz mono
        stereo_16k = b"".join(
            far_echo[i : i + 2] + far_echo[i : i + 2] for i in range(0, len(far_echo), 2)
        )
        added = pipe.feed_loopback_pcm(stereo_16k, src_rate=TARGET_SAMPLE_RATE, src_channels=2)
        assert added == 2  # 2 x 10 ms subframes

        if block_idx < 25:
            mic_in = far_echo  # pure echo during convergence
        else:
            # Modulated multi-harmonic speech-like near-end signal (non-stationary so WebRTC NS preserves it)
            env = 0.5 + 0.5 * math.sin(2.0 * math.pi * 6.0 * (offset / TARGET_SAMPLE_RATE))
            s1 = _sine_pcm16(220.0, BLOCK_20MS_SAMPLES, amp=0.28 * env, phase_offset=offset)
            s2 = _sine_pcm16(580.0, BLOCK_20MS_SAMPLES, amp=0.22 * env, phase_offset=offset)
            speech = _mix_pcm16(s1, s2)
            mic_in = _mix_pcm16(far_echo, speech)

        cleaned = pipe.process_mic_block_20ms(mic_in)
        assert len(cleaned) == BLOCK_20MS_BYTES
        last_out = cleaned
        if 15 <= block_idx < 25:
            echo_only_rms_tail.append(_rms(cleaned))

    assert pipe.processed_blocks == 40
    assert pipe.loopback_reverse_frames_fed == 80
    assert pipe.silent_reverse_frames_fed == 0
    # AEC3 should attenuate pure echo compared to raw 0.45-amp sine (~0.318 RMS)
    echo_rms = sum(echo_only_rms_tail) / len(echo_only_rms_tail)
    assert echo_rms < 0.25
    # Near-end speech + echo output has higher energy than cancelled pure-echo tail
    assert _rms(last_out) > echo_rms


def test_aec_loopback_silent_fill_and_headphone_bypass() -> None:
    echo_on = [True]
    pipe = SystemAecMicPipeline(echo_guard_getter=lambda: echo_on[0])

    # Speakers silent -> no feed_loopback_pcm called -> zeroed 10 ms reverse frames fed automatically
    mic = _sine_pcm16(600.0, BLOCK_20MS_SAMPLES, amp=0.25)
    out = pipe.process_mic_block_20ms(mic)
    assert len(out) == BLOCK_20MS_BYTES
    assert pipe.silent_reverse_frames_fed == 2
    assert pipe.loopback_reverse_frames_fed == 0

    # Headphone mode (live_echo_guard=False) bypasses APM cleanly and returns exact input bytes
    echo_on[0] = False
    raw_out = pipe.process_mic_block_20ms(mic)
    assert raw_out == mic
    assert pipe.bypassed_blocks == 1

    # Verify 48kHz stereo -> 16kHz mono downmix/resample produces expected byte length
    pcm_48k_stereo = b"\x00\x10\x00\x10" * 480  # 10 ms @ 48 kHz stereo
    res = downmix_and_resample_to_16k_mono(pcm_48k_stereo, src_rate=48000, src_channels=2)
    assert len(res) == 320  # 10 ms @ 16 kHz mono


# ==============================================================================
# 2. MediaAudioGuard Duck (25%) & Guaranteed Exact Restore
# ==============================================================================
class _FakeVol:
    def __init__(self, initial: float) -> None:
        self.vol = initial

    def GetMasterVolume(self) -> float:
        return self.vol

    def SetMasterVolume(self, val: float, _ctx: Any) -> None:
        self.vol = float(val)


def test_media_audio_guard_ducks_external_media_and_restores_on_error() -> None:
    chrome_vol = _FakeVol(0.82)
    spotify_vol = _FakeVol(0.65)
    quiet_vlc_vol = _FakeVol(0.15)  # Already below 25%, should stay untouched
    own_vol = _FakeVol(0.90)

    sessions = [
        SimpleNamespace(Process=SimpleNamespace(name=lambda: "chrome.exe", pid=1111), SimpleAudioVolume=chrome_vol),
        SimpleNamespace(Process=SimpleNamespace(name=lambda: "spotify.exe", pid=2222), SimpleAudioVolume=spotify_vol),
        SimpleNamespace(Process=SimpleNamespace(name=lambda: "vlc.exe", pid=3333), SimpleAudioVolume=quiet_vlc_vol),
        SimpleNamespace(Process=SimpleNamespace(name=lambda: "python.exe", pid=9999), SimpleAudioVolume=own_vol),
    ]
    guard = MediaAudioGuard(
        media_auto_duck=True,
        duck_level=0.25,
        session_provider=lambda: sessions,
        self_pid=9999,
    )

    with pytest.raises(RuntimeError, match="boom"):
        with guard:
            assert guard.is_ducked is True
            assert chrome_vol.vol == pytest.approx(0.25)
            assert spotify_vol.vol == pytest.approx(0.25)
            assert quiet_vlc_vol.vol == pytest.approx(0.15)
            assert own_vol.vol == pytest.approx(0.90)
            raise RuntimeError("boom")

    # Even after exception, exact original volumes are restored
    assert guard.is_ducked is False
    assert chrome_vol.vol == pytest.approx(0.82)
    assert spotify_vol.vol == pytest.approx(0.65)
    assert quiet_vlc_vol.vol == pytest.approx(0.15)
    assert own_vol.vol == pytest.approx(0.90)


# ==============================================================================
# 3. NeuralWakeEngine + Keywords + Fallback to wake_yuki.ps1
# ==============================================================================
class _FakeKwsSpotter:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self._ready = False
        self.reset_count = 0

    def create_stream(self) -> Any:
        return SimpleNamespace(accept_waveform=self._accept)

    def _accept(self, _sr: int, _samples: list[float]) -> None:
        self._ready = True

    def is_ready(self, _stream: Any) -> bool:
        return self._ready

    def decode_stream(self, _stream: Any) -> None:
        self._ready = False

    def get_result(self, _stream: Any) -> str:
        return self._responses.pop(0) if self._responses else ""

    def reset_stream(self, _stream: Any) -> None:
        self.reset_count += 1


def test_neural_wake_engine_keywords_bpe_and_fallback(tmp_path: Path) -> None:
    assert map_keyword_to_action("hey mia") == "wake"
    assert map_keyword_to_action("hello mia") == "wake"
    assert map_keyword_to_action("okay mia") == "wake"
    assert map_keyword_to_action("mia stop") == "stop"
    assert map_keyword_to_action("stop listening") == "stop"
    assert map_keyword_to_action("random chatter") is None

    # BPE keywords file generation
    toks = tmp_path / "tokens.txt"
    toks.write_text("\u2581HEY 1\n\u2581M 2\nIA 3\n\u2581STOP 4\n", encoding="utf-8")
    kw_out = build_keywords_file(toks, tmp_path / "keywords_mia.txt")
    kw_txt = kw_out.read_text(encoding="utf-8")
    assert "@hey_mia" in kw_txt
    assert "@mia_stop" in kw_txt
    assert map_keyword_to_action("hey_mia") == "wake"
    assert map_keyword_to_action("mia_stop") == "stop"

    # Studio status when model not downloaded -> fallback_active=True
    empty_dir = tmp_path / "empty_kws"
    st = get_kws_status(empty_dir)
    assert st["installed"] is False
    assert st["fallback_active"] is True
    assert st["engine"] == "windows_speech_ps1"

    # NeuralWakeEngine triggers wake + stop with debounce
    now = [10.0]
    events: list[str] = []
    spotter = _FakeKwsSpotter(["hey mia", "hey mia", "mia stop"])
    eng = NeuralWakeEngine(
        on_wake=lambda: events.append("wake"),
        on_stop=lambda: events.append("stop"),
        spotter_factory=lambda: spotter,
        clock_fn=lambda: now[0],
        debounce_sec=1.0,
    )
    pcm = _sine_pcm16(500.0, BLOCK_20MS_SAMPLES)
    assert eng.feed_pcm16(pcm) == "wake"
    # Within debounce window -> suppressed
    now[0] = 10.2
    assert eng.feed_pcm16(pcm) is None
    # After debounce window -> stop fires
    now[0] = 12.0
    assert eng.feed_pcm16(pcm) == "stop"
    assert events == ["wake", "stop"]

    # WakeWordController falls back to PowerShell when KWS model dir is empty
    spawned: list[list[str]] = []

    class _FakeProc:
        stdout = iter(["READY\n"])
        stderr = iter([])

        def poll(self):
            return 0

        def terminate(self):
            pass

        def wait(self, timeout=None):
            return 0

        def kill(self):
            pass

    ctrl = WakeWordController(
        kws_model_dir=empty_dir,
        prefer_neural=True,
        popen_factory=lambda cmd, **_kw: (spawned.append(cmd), _FakeProc())[1],
        max_retries=0,
    )
    assert ctrl.start() is True
    assert ctrl.active_backend == "windows_speech_ps1"
    ctrl.stop()


# ==============================================================================
# 4. Anish Spelling Lock, Save-As Rules, LiveTurnGuard & Fresh JPEG toolResponse
# ==============================================================================
def test_user_exact_name_spelling_lock_and_save_as_prompt(tmp_path: Path) -> None:
    prof = tmp_path / "user_profile.md"
    prof.write_text("# User Profile\n- User Name: Anish\n- Likes: coding\n", encoding="utf-8")

    name = read_user_exact_name(prof)
    assert name == "Anish"

    prompt = build_mia_live_system_instruction(char_name="Mia", user_exact_name=name)
    assert "User's exact name spelling is Anish." in prompt
    assert "ALWAYS use this exact spelling when typing, naming files, or composing emails." in prompt
    assert "primary+shift+s" in prompt
    assert "Save As" in prompt

    # GeminiLiveWire also pins exact spelling if passed directly
    wire = GeminiLiveWire(model="gemini-4-live", system_instruction="Base prompt", user_exact_name="Anish")
    setup = wire.build_setup_payload()
    sys_txt = setup["setup"]["systemInstruction"]["parts"][0]["text"]
    assert "User's exact name spelling is Anish." in sys_txt


def test_live_turn_guard_reminded_duplicate_and_40_call_cap() -> None:
    guard = LiveTurnGuard(max_calls_per_turn=MAX_TOOL_CALLS_PER_TURN)
    assert MAX_TOOL_CALLS_PER_TURN == 40

    # 1. expect() intent lock + reminded verbal-promise catcher
    assert guard.expect("Notepad kholo aur Anish likh ke save karo") is True
    assert guard.should_remind_verbal_promise("Maine Notepad khol diya aur save kar diya!") is True
    # Only reminds ONCE per turn
    assert guard.should_remind_verbal_promise("Haan maine save kar diya!") is False

    # 2. If a tool call was actually executed, verbal-promise catcher does NOT fire
    guard.reset_turn()
    guard.expect("Chrome kholo")
    ok, reason = guard.check_tool_call({"args": {"steps": [{"action": "open", "text": "chrome", "effect": "none"}]}})
    assert ok is True and reason == ""
    assert guard.should_remind_verbal_promise("Chrome khol diya!") is False

    # 3. Consecutive duplicate batch suppression
    ok_dup, reason_dup = guard.check_tool_call({"args": {"steps": [{"action": "open", "text": "chrome", "effect": "none"}]}})
    assert ok_dup is False
    assert "duplicate" in reason_dup.lower()

    # 4. 40-call turn cap
    guard.reset_turn()
    for i in range(40):
        ok_i, _ = guard.check_tool_call({"args": {"steps": [{"action": "wait", "seconds": 0.1 + i * 0.01, "effect": "none"}]}})
        assert ok_i is True
    ok_41, reason_41 = guard.check_tool_call({"args": {"steps": [{"action": "wait", "seconds": 9.0, "effect": "none"}]}})
    assert ok_41 is False
    assert "40" in reason_41

    # Also verify GeminiLiveController.handle_transcript_event triggers reminder
    ctrl = GeminiLiveController(
        api_key_getter=lambda: "AIzaSyDummy",
        model_getter=lambda: "gemini-4-live",
        system_instruction_getter=lambda: "test",
    )
    ctrl.handle_transcript_event(GeminiLiveEvent(input_transcript="Notepad mein Anish likh do"))
    remind = ctrl.handle_transcript_event(GeminiLiveEvent(output_delta="Maine likh diya!", turn_complete=True))
    assert remind is True
    assert ctrl.turn_guard.reminded is True


def test_tool_response_always_attaches_fresh_jpeg_and_window_metadata() -> None:
    from PIL import Image

    assert DEFAULT_SCREEN_MAX_DIM <= 1440
    assert DEFAULT_SCREEN_JPEG_QUALITY == 78

    # Verify _pil_to_jpeg caps max_dim <= 1440 and quality 78
    big_img = Image.new("RGB", (2560, 1440), color=(24, 48, 96))
    jpg = _pil_to_jpeg(big_img, max_dim=1440, quality=78)
    assert jpg is not None and jpg[:2] == b"\xff\xd8"

    # Extract current_file from editor title bars
    assert extract_current_file_from_title("*Aneesh.txt - Notepad") == "Aneesh.txt"
    assert extract_current_file_from_title("Untitled - Notepad") == ""

    # Execute via DesktopExecutor with mocked snapshot & capture -> returns fresh_jpeg + title + current_file
    snap = SimpleNamespace(app="notepad.exe", window="hwnd1", title="*Aneesh.txt - Notepad", controls=[])
    exe = DesktopExecutor(
        capture_fn=lambda: big_img,
        snapshot_fn=lambda: snap,
        sleep_fn=lambda _s: None,
        enable_esc_hook=False,
    )
    out, fresh_jpg = execute_desktop_tool_call(
        {"id": "tc1", "name": "desktop", "args": {"steps": [{"action": "wait", "seconds": 0.05, "effect": "none"}]}},
        desktop_executor=exe,
    )
    assert fresh_jpg is not None and fresh_jpg[:2] == b"\xff\xd8"
    assert out["active_window_title"] == "*Aneesh.txt - Notepad"
    assert out["current_file"] == "Aneesh.txt"

    # Wire attaches fresh JPEG + metadata on EVERY toolResponse; SILENT only when finished=True
    wire = GeminiLiveWire(model="gemini-4-live", system_instruction="test")
    msg_continue = wire.encode_tool_responses(
        [{"id": "tc1", "name": "desktop", "response": out}],
        jpeg_bytes=fresh_jpg,
        finished=False,
    )
    fr0 = msg_continue["toolResponse"]["functionResponses"][0]
    assert "scheduling" not in fr0
    assert fr0["parts"][0]["inlineData"]["mimeType"] == "image/jpeg"
    assert base64.b64decode(fr0["parts"][0]["inlineData"]["data"]) == fresh_jpg

    msg_done = wire.encode_tool_responses(
        [{"id": "tc1", "name": "desktop", "response": out}],
        jpeg_bytes=fresh_jpg,
        finished=True,
    )
    fr1 = msg_done["toolResponse"]["functionResponses"][0]
    assert fr1["scheduling"] == "SILENT"
    assert fr1["parts"][0]["inlineData"]["mimeType"] == "image/jpeg"
    assert fr1["response"]["active_window_title"] == "*Aneesh.txt - Notepad"
    assert fr1["response"]["current_file"] == "Aneesh.txt"


# ==============================================================================
# 5. 3-Key Shortcuts in desktop_tool.py & win_input.py
# ==============================================================================
def test_three_key_shortcuts_normalized_and_dispatched() -> None:
    assert normalize_shortcut("ctrl+shift+s") == "primary+shift+s"
    assert normalize_shortcut("primary+shift+s") == "primary+shift+s"
    assert normalize_shortcut("ctrl+shift+t") == "primary+shift+t"
    assert normalize_shortcut("alt+f4") == "alt+f4"
    assert normalize_shortcut("meta+d") == "meta+d"

    steps = validate_steps([{"action": "press", "text": "ctrl+shift+s", "effect": "none"}])
    assert steps[0]["text"] == "primary+shift+s"

    sent_events: list[tuple[int, bool]] = []

    def _fake_send(inp: Any) -> int:
        ki = inp.union.ki
        is_up = bool(ki.dwFlags & 0x0002)
        sent_events.append((int(ki.wVk), not is_up))
        return 1

    drv = Win32InputDriver(send_input_fn=_fake_send)
    norm = drv.press_shortcut("ctrl+shift+s")
    assert norm == "primary+shift+s"
    # Held in order (Ctrl, Shift, S), released in exact reverse order (S, Shift, Ctrl)
    assert sent_events == [
        (VK_MAP["primary"], True),
        (VK_MAP["shift"], True),
        (VK_MAP["s"], True),
        (VK_MAP["s"], False),
        (VK_MAP["shift"], False),
        (VK_MAP["primary"], False),
    ]


# ==============================================================================
# 6. Fix 3 & 4: media_auto_duck=False Default, Continuous Live, Studio Status & main.py Wiring
# ==============================================================================
def test_media_auto_duck_default_false_continuous_live_and_studio_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from jimmy_desktop.config import AppSettings
    from jimmy_desktop.core.state_bus import CompanionStateBus
    from jimmy_desktop.brain.llm_client import MultiProviderLLMClient
    from jimmy_desktop.brain.router import LocalIntentRouter
    from jimmy_desktop.characters.manager import CharacterManager
    from jimmy_desktop.security.vault import SecretVault
    from jimmy_desktop.voice.gemini_live import LONG_SILENCE_STANDBY_SEC

    # 1. media_auto_duck defaults to False
    cfg = AppSettings()
    assert cfg.media_auto_duck is False
    assert MediaAudioGuard().enabled is False

    # 2. Continuous live stays open across turns and only expires at >= 180s silence
    now = [100.0]
    ctrl = GeminiLiveController(
        api_key_getter=lambda: "AIzaSyDummy",
        model_getter=lambda: "gemini-4-live",
        system_instruction_getter=lambda: "test",
        clock_fn=lambda: now[0],
    )
    assert LONG_SILENCE_STANDBY_SEC == 180.0
    assert ctrl.is_long_silence_expired() is False
    now[0] = 279.0
    assert ctrl.is_long_silence_expired() is False
    ctrl.touch_activity()  # new turn keeps session continuously open
    now[0] = 400.0
    assert ctrl.is_long_silence_expired() is False
    now[0] = 460.0
    assert ctrl.is_long_silence_expired() is True
    assert ctrl.check_standby_phrase("stop listening") is True
    assert ctrl.check_standby_phrase("so jao") is True
    assert ctrl.check_standby_phrase("notepad kholo") is False

    # 3. Studio MiaVoicePage updates live_model_status from Connecting -> Connected -> Stopped
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from jimmy_desktop.ui.studio_pages import MiaVoicePage

    _app = QApplication.instance() or QApplication([])
    bus = CompanionStateBus()
    vault = SecretVault(tmp_path / "secrets.bin")
    llm = MultiProviderLLMClient(vault)
    cm = CharacterManager(custom_sprites_dir=tmp_path / "cs", active_id="cutiepie")
    page = MiaVoicePage(cfg, bus, cm, llm, router=LocalIntentRouter(training_log_path=tmp_path / "r.jsonl"))
    try:
        assert page.media_duck_switch.isChecked() is False
        assert "Wake Engine:" in page.kws_status_lbl.text()
        bus.set_voice_status("Connecting Gemini Live...")
        assert "Connecting" in page.live_model_status.text()
        bus.set_voice_status("Live Connected (gemini-4-live) · Listening")
        assert "Live Connected" in page.live_model_status.text()
        bus.set_voice_status("Live Stopped")
        assert page.live_model_status.text() == "Live Stopped"
    finally:
        page.release_resources()
        page.close()

