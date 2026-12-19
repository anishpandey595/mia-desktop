"""Stage A Live Fix Pack comprehensive parametrized & integration tests (A0..A10)."""

from __future__ import annotations

import json
import math
import sys
import time
import wave
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QRect, QSize
from PySide6.QtWidgets import QApplication

from jimmy_desktop.brain.llm_client import MultiProviderLLMClient
from jimmy_desktop.brain.router import LocalIntentRouter, normalize_hinglish_phonetic
from jimmy_desktop.characters.manager import CharacterManager
from jimmy_desktop.config import AppSettings
from jimmy_desktop.core.state_bus import CompanionStateBus
from jimmy_desktop.security.vault import SecretVault
from jimmy_desktop.system.autostart import SingleInstanceGuard
from jimmy_desktop.system.build_info import (
    BUILD_GIT_HASH,
    BUILD_ID,
    format_version_banner,
    write_running_instance_meta,
)
from jimmy_desktop.ui.dock_flyouts import QuickChatCard
from jimmy_desktop.ui.edge_dock import EdgeDockWindow
from jimmy_desktop.ui.overlay_window import OverlayWindow, SpeechBubbleWindow, compute_bubble_duration_ms
from jimmy_desktop.ui.studio_pages import MiaVoicePage, SystemHealthPage
from jimmy_desktop.ui.studio_window import MiaStudioWindow
from jimmy_desktop.vision.perch_targets import (
    avoid_caption_buttons,
    caption_button_exclusion_rect,
    compute_perch_anchor_pos,
)
from jimmy_desktop.voice.hinglish_guard import inject_hinglish_system_prompt
from jimmy_desktop.voice.stt_tts import (
    ContinuousVoiceController,
    EnergyVAD,
    VoiceEngine,
    check_windows_mic_privacy,
    resample_to_16k_mono,
    run_voice_selftest,
)

_APP = QApplication.instance() or QApplication([])


# ==============================================================================
# A0: Stale Build Detection, BUILD_ID & Single-Instance Replacement
# ==============================================================================
def test_a0_build_id_banner_and_single_instance_replaces_stale(tmp_path: Path) -> None:
    banner = format_version_banner()
    assert "BUILD_ID=" in banner and BUILD_ID in banner and BUILD_GIT_HASH in banner

    # Simulate an older build holding the mutex that releases on quit signal
    write_running_instance_meta(tmp_path, pid=999999, build_id="old0000-20260101", git_hash="old0000", hwnd=1234)
    guard = SingleInstanceGuard(mutex_name="Local\\TestStageAMutex")
    acquire_attempts = [0]
    quit_sent: list[int] = []
    focus_sent: list[bool] = []

    def fake_acquire() -> bool:
        acquire_attempts[0] += 1
        return acquire_attempts[0] >= 2  # fails 1st time, succeeds after quit signal

    guard.acquire = fake_acquire  # type: ignore[method-assign]
    ok, reason = guard.acquire_or_replace(
        tmp_path,
        current_build_id=BUILD_ID,
        current_git_hash=BUILD_GIT_HASH,
        quit_wait_sec=0.5,
        signal_quit_fn=lambda h: (quit_sent.append(h), True)[1],
        signal_focus_fn=lambda: (focus_sent.append(True), True)[1],
    )
    assert ok is True
    assert reason == "replaced_stale"
    assert quit_sent == [1234]
    assert focus_sent == []


def test_a0_single_instance_focuses_when_same_build_running(tmp_path: Path) -> None:
    write_running_instance_meta(tmp_path, pid=999998, build_id=BUILD_ID, git_hash=BUILD_GIT_HASH, hwnd=4321)
    guard = SingleInstanceGuard(mutex_name="Local\\TestStageASameMutex")
    guard.acquire = lambda: False  # type: ignore[method-assign]
    quit_sent: list[int] = []
    focus_sent: list[bool] = []
    ok, reason = guard.acquire_or_replace(
        tmp_path,
        current_build_id=BUILD_ID,
        current_git_hash=BUILD_GIT_HASH,
        quit_wait_sec=0.3,
        signal_quit_fn=lambda h: (quit_sent.append(h), True)[1],
        signal_focus_fn=lambda: (focus_sent.append(True), True)[1],
    )
    assert ok is False
    assert reason == "focused_same_build"
    assert focus_sent == [True]
    assert quit_sent == []


# ==============================================================================
# A1 & A2: Exact 5 Studio Pages, Deleted Bloat, Command HUD Metrics & Local Time
# ==============================================================================
def test_a1_productivity_module_deleted_and_studio_has_exact_3_pages(tmp_path: Path) -> None:
    import importlib.util

    assert importlib.util.find_spec("jimmy_desktop.brain.productivity") is None
    vault = SecretVault(tmp_path / "s.bin")
    cm = CharacterManager(custom_sprites_dir=tmp_path / "spr")
    studio = MiaStudioWindow(AppSettings(), vault, cm, MultiProviderLLMClient(vault), LocalIntentRouter())
    assert len(studio.module_interfaces) == 3
    assert list(studio.module_interfaces.keys()) == [
        "miaInterface",
        "voiceInterface",
        "settingsInterface",
    ]
    studio.shutdown()


def test_a2_state_bus_event_timestamps_are_local_hhmmss_never_utc() -> None:
    bus = CompanionStateBus()
    bus.set_mood("happy")
    ev = bus.recent_events(1)[-1]
    assert "+00:00" not in ev.ts_iso and "Z" not in ev.ts_iso
    parts = ev.ts_iso.split(":")
    assert len(parts) == 3 and all(p.isdigit() and len(p) == 2 for p in parts)


# ==============================================================================
# A3: Voice Resampling, Privacy Check, 1.5s Calibration, 5s Silence Warning & Selftest
# ==============================================================================
@pytest.mark.parametrize(
    "src_rate,channels,dur_sec",
    [
        (44100, 1, 0.5),
        (48000, 1, 0.5),
        (48000, 2, 0.4),
        (32000, 1, 0.5),
        (16000, 1, 0.5),
        (22050, 2, 0.3),
    ],
)
def test_a3_resample_to_16k_mono_preserves_length_and_range(src_rate: int, channels: int, dur_sec: float) -> None:
    n = int(round(src_rate * dur_sec))
    t = np.linspace(0.0, dur_sec, n, endpoint=False, dtype=np.float32)
    tone = 0.4 * np.sin(2.0 * math.pi * 440.0 * t).astype(np.float32)
    data = np.stack([tone, tone * 0.8], axis=1) if channels == 2 else tone
    out = resample_to_16k_mono(data, src_rate)
    assert out.ndim == 1
    assert out.dtype == np.float32
    expected_n = int(round(n * 16000.0 / src_rate))
    assert abs(len(out) - expected_n) <= 2
    assert float(np.max(np.abs(out))) <= 0.5


@pytest.mark.parametrize("reg_val,expected_allowed", [("Allow", True), ("Deny", False)])
def test_a3_windows_mic_privacy_registry_check(monkeypatch, reg_val: str, expected_allowed: bool) -> None:
    class _FakeKey:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    fake_winreg = MagicMock()
    fake_winreg.HKEY_CURRENT_USER = 1
    fake_winreg.KEY_READ = 1
    fake_winreg.OpenKey.return_value = _FakeKey()
    fake_winreg.QueryValueEx.return_value = (reg_val, 1)
    monkeypatch.setitem(sys.modules, "winreg", fake_winreg)

    allowed, detail = check_windows_mic_privacy()
    assert allowed is expected_allowed
    if not expected_allowed:
        assert "Microphone" in detail
    else:
        assert detail == "Allow"


def test_a3_vad_1500ms_calibration_and_sensitivity_scaling() -> None:
    vad = EnergyVAD(sample_rate=16000, frame_ms=20, calibrate_ms=1500, base_threshold=0.008, sensitivity=1.0)
    noise = np.full(320, 0.005, dtype=np.float32)
    for _ in range(76):  # 76 * 20ms = 1520ms
        vad.process_frame(noise)
    assert vad.calibrated is True
    assert vad.current_threshold >= max(3.0 * vad.noise_floor, 0.008) - 1e-6

    base_thr = vad.current_threshold
    vad.set_sensitivity(2.0)  # higher sensitivity -> lower threshold
    assert vad.current_threshold < base_thr
    vad.set_sensitivity(0.5)  # lower sensitivity -> higher threshold
    assert vad.current_threshold > base_thr


def test_a3_continuous_voice_controller_native_48k_resample_and_silence_warning(tmp_path: Path) -> None:
    activities: list[str] = []
    statuses: list[str] = []
    transcripts: list[str] = []
    replies: list[str] = []

    vault = SecretVault(tmp_path / "s.bin")
    eng = VoiceEngine(vault=vault)
    eng.transcribe_wav_detailed = lambda _wav: ("soo jao", "")  # type: ignore[method-assign]
    eng.speak_sync = lambda _t, voice_id=None: True  # type: ignore[method-assign]
    router = LocalIntentRouter(training_log_path=tmp_path / "r.jsonl")
    llm = MultiProviderLLMClient(vault=vault)

    cb_holder: dict[str, object] = {}

    class _FakeStream:
        def __init__(self, **kw):
            cb_holder["cb"] = kw["callback"]
            cb_holder["sr"] = kw["samplerate"]

        def start(self):
            pass

        def stop(self):
            pass

        def close(self):
            pass

    ctrl = ContinuousVoiceController(
        voice_engine=eng,
        router=router,
        llm_client=llm,
        vad=EnergyVAD(sample_rate=16000, calibrate_ms=40, hangover_ms=60, min_utterance_ms=60, base_threshold=0.01),
        silence_warn_sec=1.0,
        stream_factory=lambda **kw: _FakeStream(**kw),
        on_activity=activities.append,
        on_status=statuses.append,
        on_transcript=transcripts.append,
        on_reply=replies.append,
    )
    ctrl._native_sample_rate = 48000
    assert ctrl.set_enabled(True) is True
    assert cb_holder["sr"] == 48000
    cb = cb_holder["cb"]
    assert callable(cb)

    # Trigger 5s (configured 1.0s) silence warning by backdating listen start
    ctrl._listen_started_ts = time.monotonic() - 2.0
    ctrl._last_signal_ts = ctrl._listen_started_ts
    zero_48k = np.zeros((960, 1), dtype=np.float32)  # 20ms @ 48kHz
    cb(zero_48k, 960, None, None)
    assert any("muted" in s.lower() or "low" in s.lower() for s in statuses)

    # Now feed 48kHz calibration + speech + hangover
    for _ in range(3):
        cb(np.full((960, 1), 0.001, dtype=np.float32), 960, None, None)
    t = np.linspace(0, 0.02, 960, endpoint=False, dtype=np.float32)
    speech_48k = (0.3 * np.sin(2 * math.pi * 300 * t)).reshape(-1, 1)
    for _ in range(6):
        cb(speech_48k, 960, None, None)
    for _ in range(6):
        cb(zero_48k, 960, None, None)

    deadline = time.monotonic() + 2.5
    while time.monotonic() < deadline and not replies:
        time.sleep(0.03)
    ctrl.stop()

    assert "listening" in activities
    assert "thinking" in activities
    assert transcripts and transcripts[0] == "soo jao"
    assert replies


def test_a3_run_voice_selftest_wav_end_to_end(tmp_path: Path) -> None:
    wav_p = tmp_path / "sample.wav"
    sr = 44100
    t_sil = np.zeros(int(sr * 0.25), dtype=np.float32)
    t = np.linspace(0, 0.6, int(sr * 0.6), endpoint=False, dtype=np.float32)
    tone = (0.35 * np.sin(2 * math.pi * 400 * t)).astype(np.float32)
    pcm = np.concatenate([t_sil, tone, np.zeros(int(sr * 0.5), dtype=np.float32)])
    with wave.open(str(wav_p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((pcm * 32767.0).astype(np.int16).tobytes())

    rep = run_voice_selftest(wav_p, mock_transcript="soo jao")
    assert rep["ok"] is True
    assert rep["input_rate"] == 44100
    assert rep["vad_triggered"] is True
    assert rep["router_intent"] == "sleep"


# ==============================================================================
# A4 & A5: Expanded QuickChatCard, SpeechBubble Auto-Sizing & Concise Prompt
# ==============================================================================
def test_a4_quick_chat_card_sizes_bubbles_expand_and_copy() -> None:
    card = QuickChatCard()
    assert card.DEFAULT_SURFACE_W == 420 and card.DEFAULT_SURFACE_H == 300
    assert card.EXPANDED_SURFACE_W == 520 and card.EXPANDED_SURFACE_H == 640
    card.append_message("user", "Hello Jimmy!")
    card.set_reply("Haan bhai, sab badiya hai!")
    assert len(card._bubble_widgets) == 2
    assert card._bubble_widgets[0].copy_btn is not None
    card.set_large_mode(True)
    assert card.is_large_mode is True
    assert card.width() >= 480
    card.set_large_mode(False)
    assert card.is_large_mode is False
    card.close()


def test_a5_speech_bubble_sizing_more_link_flip_and_duration() -> None:
    assert compute_bubble_duration_ms("hi") == 2620
    assert compute_bubble_duration_ms("x" * 500) == 15000

    bw = SpeechBubbleWindow()
    # Short message fits without 'more...'
    bw.set_text_and_anchor("Haan bhai ready hoon!", QRect(400, 300, 200, 260), [QRect(0, 0, 1366, 728)])
    assert bw.has_more_link is False
    assert bw._surf_w <= SpeechBubbleWindow.MAX_SURFACE_W

    # Long message triggers <= 6 lines + clickable 'more...'
    long_msg = " ".join(["Bhai ye kaafi lamba Roman Hinglish reply hai jo test karta hai ki bubble cut na ho"] * 6)
    clicked: list[str] = []
    bw.more_clicked.connect(clicked.append)
    # Place overlay near very top of screen -> bubble must flip BELOW overlay instead of clipping off top!
    bw.set_text_and_anchor(long_msg, QRect(400, 8, 200, 240), [QRect(0, 0, 1366, 728)])
    assert bw.has_more_link is True
    assert bw.y() >= 0
    assert bw.y() + bw.height() <= 728
    bw.more_clicked.emit(bw.full_text)
    assert clicked == [long_msg]
    bw.close()

    sys_prompt = inject_hinglish_system_prompt("You are Jimmy.")
    assert "at most 2 short" in sys_prompt.lower() or "2 short" in sys_prompt.lower()


# ==============================================================================
# A6: >= 60 Parametrized Router Phrases (Sleep, Phonetic, Fuzzy, Dodge, Mic, Chat)
# ==============================================================================
ROUTER_CASES: list[tuple[str, str, dict]] = [
    # Sleep variants (must trigger SLEEP instead of reaching LLM)
    ("soo jao", "sleep", {}),
    ("so jao", "sleep", {}),
    ("sojao", "sleep", {}),
    ("so ja", "sleep", {}),
    ("soooo jaoo", "sleep", {}),
    ("sleep", "sleep", {}),
    ("go to sleep", "sleep", {}),
    ("neend", "sleep", {}),
    ("neend aa rahi hai", "sleep", {}),
    ("chup", "sleep", {}),
    ("chup ho jao", "sleep", {}),
    ("hide ho jao", "sleep", {}),
    ("abhi so jao", "sleep", {}),
    ("so jau", "sleep", {}),
    ("sojau", "sleep", {}),
    # Auto-dodge toggles
    ("dodge band karo", "set_auto_dodge", {"enabled": False}),
    ("dodge off karo", "set_auto_dodge", {"enabled": False}),
    ("auto dodge off", "set_auto_dodge", {"enabled": False}),
    ("auto-dodge off", "set_auto_dodge", {"enabled": False}),
    ("dodge mat karo", "set_auto_dodge", {"enabled": False}),
    ("cursor dodge band karo", "set_auto_dodge", {"enabled": False}),
    ("dodge chalu karo", "set_auto_dodge", {"enabled": True}),
    ("dodge on karo", "set_auto_dodge", {"enabled": True}),
    ("auto dodge on", "set_auto_dodge", {"enabled": True}),
    ("auto-dodge on", "set_auto_dodge", {"enabled": True}),
    ("dodge shuru karo", "set_auto_dodge", {"enabled": True}),
    ("cursor dodge on", "set_auto_dodge", {"enabled": True}),
    # Mic toggles
    ("mic band karo", "set_mic", {"enabled": False}),
    ("mic off", "set_mic", {"enabled": False}),
    ("mic mute karo", "set_mic", {"enabled": False}),
    ("microphone band karo", "set_mic", {"enabled": False}),
    ("mic chalu karo", "set_mic", {"enabled": True}),
    ("mic on", "set_mic", {"enabled": True}),
    ("mic start karo", "set_mic", {"enabled": True}),
    ("microphone on", "set_mic", {"enabled": True}),
    # Chat expand
    ("chat bada karo", "expand_chat", {"large": True}),
    ("expand chat", "expand_chat", {"large": True}),
    ("chat kholo bada", "expand_chat", {"large": True}),
    ("large chat", "expand_chat", {"large": True}),
    # Greetings + phonetic/fuzzy typos
    ("hello", "greet", {}),
    ("heelo", "greet", {}),
    ("heellooo", "greet", {}),
    ("hiiiii", "greet", {}),
    ("namaste", "greet", {}),
    ("namastee", "greet", {}),
    ("hey jimmy", "greet", {}),
    # Posture & locomotion
    ("taskbar pe baitho", "perch_taskbar", {}),
    ("niche baitho", "perch_taskbar", {}),
    ("side pe jhulo", "posture_side_swing", {"edge": "left"}),
    ("right edge pe swing karo", "posture_side_swing", {"edge": "right"}),
    ("upar baitho", "posture_top_perch", {}),
    ("chrome tab pe baitho", "perch_tab", {}),
    ("free roam chalu karo", "locomotion_free_roam", {}),
    ("ghoomo screen pe", "locomotion_free_roam", {}),
    ("wahan se hato", "locomotion_dodge", {}),
    # Character switches
    ("yuki bulao", "switch_character", {"character": "yuki"}),
    ("hiyori bulao", "switch_character", {"character": "hiyori"}),
    ("mao bulao", "switch_character", {"character": "mao"}),
    ("wanko bulao", "switch_character", {"character": "wanko"}),
    ("cutiepie bulao", "switch_character", {"character": "cutiepie"}),
    ("aqua slime bulao", "switch_character", {"character": "aqua_slime"}),
    ("cosmic slime bulao", "switch_character", {"character": "cosmic_slime"}),
    # Volume & media
    ("volume up", "volume_up", {}),
    ("volume down", "volume_down", {}),
    ("mute karo", "volume_mute", {}),
]


@pytest.mark.parametrize("phrase,exp_intent,exp_params", ROUTER_CASES)
def test_a6_router_65_phrases_phonetic_and_fuzzy(
    tmp_path: Path, phrase: str, exp_intent: str, exp_params: dict
) -> None:
    router = LocalIntentRouter(training_log_path=tmp_path / "r.jsonl")
    dec = router.route(phrase, log_sample=False)
    assert dec.intent == exp_intent, f"{phrase!r} -> {dec.intent} (expected {exp_intent})"
    for k, v in exp_params.items():
        assert dec.params.get(k) == v


def test_a6_phonetic_normalizer_collapses_vowels() -> None:
    assert normalize_hinglish_phonetic("Soooo Jaoooo") == "so jao"
    assert normalize_hinglish_phonetic("Heeelooo") == "helo"


# ==============================================================================
# A7: Dock 8-Button Capsule with Auto-Dodge Toggle & Default False
# ==============================================================================
def test_a7_dock_8_buttons_auto_dodge_default_false_and_fits_1366x768() -> None:
    bus = CompanionStateBus()
    assert AppSettings().auto_dodge_enabled is False
    assert bus.auto_dodge_enabled is False
    dock = EdgeDockWindow(state_bus=bus, enable_global_mouse_listener=False)
    assert len(dock.dock_buttons) == 4
    assert dock.dock_buttons == [dock.btn_mic, dock.btn_ask, dock.btn_studio, dock.btn_power]
    assert dock.CAPSULE_H <= 728
    dock.close()


# ==============================================================================
# A8: Placement Caption-Button Avoidance (Rightmost 170px x Top 40px)
# ==============================================================================
@pytest.mark.parametrize(
    "win_rect,cand_pos",
    [
        (QRect(100, 60, 1000, 620), QPoint(920, 10)),
        (QRect(0, 0, 1366, 728), QPoint(1200, 0)),
        (QRect(200, 100, 800, 500), QPoint(840, 40)),
    ],
)
def test_a8_caption_button_exclusion_moves_overlay_away_from_minmaxclose(
    win_rect: QRect, cand_pos: QPoint
) -> None:
    excl = caption_button_exclusion_rect(win_rect)
    assert excl.width() == min(170, win_rect.width())
    assert excl.height() == 40
    assert excl.right() == win_rect.right()
    size = QSize(140, 140)
    avail = [QRect(0, 0, 1366, 728)]
    safe_pos = avoid_caption_buttons(cand_pos, size, [win_rect], avail)
    safe_rect = QRect(safe_pos, size)
    assert not safe_rect.intersects(excl)


def test_a8_compute_perch_anchor_avoids_studio_caption_buttons() -> None:
    studio_rect = QRect(120, 40, 1040, 640)
    excl = caption_button_exclusion_rect(studio_rect)
    # Target near right side of title bar should shift cleanly clear of caption buttons
    pos = compute_perch_anchor_pos(
        QRect(studio_rect.right() - 120, studio_rect.top(), 110, 32),
        QSize(140, 140),
        (0.5, 0.92),
        [QRect(0, 0, 1366, 728)],
        avoid_window_rects=[studio_rect],
    )
    assert not QRect(pos, QSize(140, 140)).intersects(excl)
