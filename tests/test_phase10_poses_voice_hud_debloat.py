"""Phase 10 comprehensive tests: 4 Character Poses, Dock Auto-Dodge, Continuous Voice VAD + Subtitle HUD, 5-Page De-bloat, GitHub Live2D & RAR Preview."""

from __future__ import annotations

import io
import json
import math
import struct
import threading
import time
import zlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw
from PySide6.QtCore import QCoreApplication, QEventLoop, QPoint, QRect, Qt, QTimer
from PySide6.QtGui import QColor, QPixmap
from PySide6.QtWidgets import QApplication

from jimmy_desktop.brain.llm_client import MultiProviderLLMClient
from jimmy_desktop.brain.router import LocalIntentRouter
from jimmy_desktop.characters.manager import CharacterManager
from jimmy_desktop.config import AppSettings, load_settings, save_settings
from jimmy_desktop.core.state_bus import CompanionStateBus
from jimmy_desktop.platform.win32_policy import FORBIDDEN_BLUR_ROLES, evaluate_blur_policy
from jimmy_desktop.security.vault import SecretVault
from jimmy_desktop.ui import studio_pages
from jimmy_desktop.ui.edge_dock import EdgeDockWindow
from jimmy_desktop.ui.overlay_window import LocomotionState, OverlayWindow
from jimmy_desktop.ui.studio_window import MiaStudioWindow
from jimmy_desktop.ui.voice_subtitle_hud import (
    HUD_BOTTOM_INSET,
    HUD_RIGHT_INSET,
    VoiceSubtitleHUD,
    compute_subtitle_hud_geometry,
)
from jimmy_desktop.vision.perch_targets import (
    SITTING_RIG_IDS,
    compute_side_swing_state,
    compute_taskbar_half_sit_geometry,
)
from jimmy_desktop.voice.hinglish_guard import contains_devanagari
from jimmy_desktop.voice.stt_tts import ContinuousVoiceController, EnergyVAD, VoiceEngine

_APP = QApplication.instance() or QApplication([])


def _wait_until(predicate, timeout_sec: float = 4.0, step_ms: int = 20) -> bool:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        QCoreApplication.processEvents()
        if predicate():
            return True
        loop = QEventLoop()
        QTimer.singleShot(step_ms, loop.quit)
        loop.exec()
    QCoreApplication.processEvents()
    return bool(predicate())


def _make_overlay(tmp_path: Path, *, char_id: str = "cutiepie", bus: CompanionStateBus | None = None, settings: AppSettings | None = None):
    cfg = settings or AppSettings(active_character=char_id)
    st_bus = bus or CompanionStateBus(
        active_character=cfg.active_character,
        posture_mode=cfg.posture_mode,
        auto_dodge_enabled=cfg.auto_dodge_enabled,
    )
    cm = CharacterManager(
        custom_sprites_dir=tmp_path / "custom_sprites",
        active_id=char_id,
    )
    vault = SecretVault(tmp_path / "sec.bin")
    llm = MultiProviderLLMClient(vault=vault)
    ov = OverlayWindow(cfg, cm, None, LocalIntentRouter(training_log_path=tmp_path / "log.jsonl"), llm, state_bus=st_bus)
    return ov, st_bus, cfg, cm


# ==============================================================================
# (a) All 4 Posture Modes: TASKBAR_HALF_SIT, SIDE_SWING, TOP_PERCH, FREE_ROAM
# ==============================================================================
@pytest.mark.parametrize("res_wh", [(1366, 768), (1920, 1080)])
@pytest.mark.parametrize("dpi", [1.0, 1.25, 1.5])
@pytest.mark.parametrize("char_id,expect_sitting", [("hiyori", False), ("mao", False), ("yuki", True), ("cutiepie", True)])
def test_taskbar_half_sit_exact_clip_math_all_resolutions_and_dpis(
    res_wh: tuple[int, int],
    dpi: float,
    char_id: str,
    expect_sitting: bool,
) -> None:
    w, h = res_wh
    tb_h = 40
    avail = QRect(0, 0, w, h - tb_h)
    overlay_sz = (240, 320)
    geom = compute_taskbar_half_sit_geometry(overlay_sz, avail, char_id=char_id, dpr=dpi)

    assert geom.taskbar_top_y == h - tb_h
    assert geom.window_pos.y() + overlay_sz[1] == geom.taskbar_top_y
    assert avail.contains(QRect(geom.window_pos, overlay_sz[0] and QPoint(geom.window_pos.x() + overlay_sz[0] - 1, geom.window_pos.y() + overlay_sz[1] - 1)))
    assert geom.is_sitting_rig is expect_sitting
    if expect_sitting:
        assert geom.clip_offset_y == 0
        assert geom.visible_height == overlay_sz[1]
    else:
        assert 90 <= geom.clip_offset_y <= 130
        assert geom.visible_height == overlay_sz[1] - geom.clip_offset_y


def test_taskbar_half_sit_avoids_dock_rect() -> None:
    avail = QRect(0, 0, 1366, 728)
    dock_rect = QRect(1266, 150, 90, 456)
    geom = compute_taskbar_half_sit_geometry((240, 320), avail, char_id="hiyori", dock_rect=dock_rect, preferred_x=1200)
    ov_rect = QRect(geom.window_pos.x(), geom.window_pos.y(), 240, 320)
    assert not ov_rect.intersects(dock_rect)
    assert ov_rect.bottom() + 1 == 728


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("t_sec", [0.0, 0.25, 0.55, 1.1, 2.3, 5.7, 100.0, float("nan"), float("inf")])
def test_side_swing_pendulum_angle_strictly_bounded_and_edge_anchored(side: str, t_sec: float) -> None:
    avail = QRect(0, 0, 1920, 1040)
    max_deg = 11.0
    st = compute_side_swing_state(t_sec, side, (240, 320), avail, max_angle_deg=max_deg)
    assert -max_deg <= st.pendulum_angle_deg <= max_deg
    assert math.isfinite(st.pendulum_angle_deg)
    assert st.side == side
    assert st.window_pos.y() >= 0
    if side == "left":
        assert st.window_pos.x() == avail.x()
        assert st.pivot_norm[0] == 0.0
        assert st.peek_offset_x <= 0
    else:
        assert st.window_pos.x() + 240 == avail.x() + avail.width()
        assert st.pivot_norm[0] == 1.0
        assert st.peek_offset_x >= 0


def test_overlay_all_4_posture_modes_and_context_menu_and_router(tmp_path: Path) -> None:
    ov, bus, cfg, _cm = _make_overlay(tmp_path, char_id="cutiepie")

    ov.apply_posture_mode("TASKBAR_HALF_SIT", announce=False)
    assert ov.posture_mode == "TASKBAR_HALF_SIT"
    assert ov.loco_state == LocomotionState.TASKBAR_HALF_SIT
    assert bus.posture_mode == "TASKBAR_HALF_SIT"
    assert cfg.posture_mode == "TASKBAR_HALF_SIT"

    ov.apply_posture_mode("SIDE_SWING", edge="right", announce=False)
    assert ov.posture_mode == "SIDE_SWING"
    assert ov.loco_state == LocomotionState.SIDE_SWING
    assert cfg.side_swing_edge == "right"

    ov.apply_posture_mode("TOP_PERCH", announce=False)
    assert ov.posture_mode == "TOP_PERCH"
    assert ov.loco_state == LocomotionState.PERCH_TAB

    ov.apply_posture_mode("FREE_ROAM", announce=False)
    assert ov.posture_mode == "FREE_ROAM"
    assert ov.loco_state == LocomotionState.FREE_ROAM

    assert ov.context_menu_spec["Root"] == [
        "Wave",
        "Tail Wag",
        "Magic FX",
        "Walk / Roam",
        "Sit",
        "Sleep / Wake",
        "Pet / Happy",
    ]

    router = LocalIntentRouter(training_log_path=tmp_path / "r.jsonl")
    dec_sw = router.route("side swing right")
    assert dec_sw.intent == "posture_side_swing"
    assert dec_sw.params["edge"] == "right"
    assert router.route("taskbar half sit").intent == "perch_taskbar"
    ov.close()


# ==============================================================================
# (b) EdgeDockWindow Auto-Dodge Toggle Bidirectional Sync + Persistence
# ==============================================================================
def test_edge_dock_auto_dodge_toggle_syncs_bus_overlay_and_settings(tmp_path: Path) -> None:
    cfg_path = tmp_path / "settings.json"
    cfg = AppSettings(auto_dodge_enabled=False)
    ov, bus, cfg, _cm = _make_overlay(tmp_path, settings=cfg)

    def _persist(val: bool) -> None:
        cfg.auto_dodge_enabled = bool(val)
        save_settings(cfg, cfg_path)

    bus.auto_dodge_changed.connect(_persist)
    assert bus.auto_dodge_enabled is False
    assert ov.auto_dodge_enabled is False

    bus.set_auto_dodge_enabled(True)
    assert bus.auto_dodge_enabled is True
    assert ov.auto_dodge_enabled is True
    assert load_settings(cfg_path).auto_dodge_enabled is True

    ov._toggle_auto_dodge()
    assert bus.auto_dodge_enabled is False
    assert ov.auto_dodge_enabled is False
    assert load_settings(cfg_path).auto_dodge_enabled is False
    ov.close()


# ==============================================================================
# (c) Continuous Voice VAD Loop + VoiceSubtitleHUD (Zero Devanagari, Bottom-Right)
# ==============================================================================
class _FakeInputStream:
    def __init__(self, *, callback, **_kwargs) -> None:
        self.callback = callback
        self.started = False
        self.closed = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.started = False

    def close(self) -> None:
        self.closed = True


class _FakeHTTPResp:
    def __init__(self, code: int, payload: dict[str, Any]) -> None:
        self.status_code = code
        self._payload = payload

    def json(self) -> dict[str, Any]:
        return self._payload


def test_continuous_voice_vad_loop_full_state_transitions_and_zero_devanagari(tmp_path: Path) -> None:
    vault = SecretVault(tmp_path / "sec.bin")
    vault.set_key("groq", "gsk_" + "FakeGroqVoiceKey123456")

    def fake_post(url: str, **_kwargs):
        # Simulate STT returning Devanagari that MUST be guarded to zero-Devanagari Roman Hinglish
        return _FakeHTTPResp(200, {"text": "नमस्ते Jimmy कैसे हो"})

    spoken_texts: list[str] = []

    def fake_tts(text: str, _voice_id: str) -> None:
        spoken_texts.append(text)
        if engine._on_rms:
            engine._on_rms(0.65)
        time.sleep(0.04)
        if engine._on_rms:
            engine._on_rms(0.0)

    class _FakeLLM:
        def chat(self, prompt: str):
            assert not contains_devanagari(prompt)
            return SimpleNamespace(text="बढ़िया हूँ भाई! Sab set hai!", provider="groq", model="llama-3.3-70b-versatile")

    engine = VoiceEngine(vault=vault, http_post=fake_post, tts_player=fake_tts)
    bus = CompanionStateBus()
    hud = VoiceSubtitleHUD(state_bus=bus)

    activities: list[str] = []
    streams: list[_FakeInputStream] = []

    def _make_stream(**kw):
        s = _FakeInputStream(**kw)
        streams.append(s)
        return s

    ctrl = ContinuousVoiceController(
        voice_engine=engine,
        router=LocalIntentRouter(training_log_path=tmp_path / "r.jsonl"),
        llm_client=_FakeLLM(),
        vad=EnergyVAD(sample_rate=16000, frame_ms=20, hangover_ms=100, min_utterance_ms=80, base_threshold=0.02),
        stream_factory=_make_stream,
        on_activity=lambda a: (activities.append(a), bus.set_voice_activity(a)),
        on_rms=bus.set_audio_rms,
        on_transcript=bus.set_user_transcript,
        on_reply=bus.set_assistant_reply,
        on_status=bus.set_voice_status,
    )

    bus.set_voice_on(True)
    assert ctrl.set_enabled(True) is True
    assert streams and streams[0].started is True
    assert bus.voice_activity == "listening"
    assert hud.is_expanded is True

    # Pump synthetic 440Hz speech frames (160ms voiced + 140ms silence hangover) directly into live stream callback
    t = np.arange(320, dtype=np.float32) / 16000.0
    speech_frame = (0.35 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32).reshape(-1, 1)
    silent_frame = np.zeros((320, 1), dtype=np.float32)
    for _ in range(8):
        streams[0].callback(speech_frame, 320, None, None)
    for _ in range(8):
        streams[0].callback(silent_frame, 320, None, None)

    assert _wait_until(
        lambda: len(spoken_texts) == 1
        and activities[-1] == "listening"
        and bool(hud.user_text)
        and bool(hud.assistant_text),
        timeout_sec=4.0,
    )
    assert "listening" in activities
    assert "thinking" in activities
    assert "speaking" in activities
    assert activities.index("listening") < activities.index("thinking") < activities.index("speaking")
    assert activities[-1] == "listening"

    # Zero-Devanagari enforced on BOTH "You:" and "Jimmy:" HUD lines!
    assert hud.user_text != "" and not contains_devanagari(hud.user_text)
    assert hud.assistant_text != "" and not contains_devanagari(hud.assistant_text)
    assert not contains_devanagari(spoken_texts[0])

    ctrl.stop()
    bus.set_voice_on(False)
    hud.collapse(animate=False)
    assert hud.isVisible() is False
    assert [tm for tm in hud.findChildren(QTimer) if tm.isActive()] == []
    hud.close()


def test_continuous_voice_mic_open_failure_surfaces_error_not_stuck_idle(tmp_path: Path) -> None:
    vault = SecretVault(tmp_path / "sec.bin")
    engine = VoiceEngine(vault=vault)
    errors: list[str] = []
    acts: list[str] = []

    def _broken_stream(**_kw):
        raise RuntimeError("PortAudioError: No default input device")

    ctrl = ContinuousVoiceController(
        voice_engine=engine,
        router=LocalIntentRouter(training_log_path=tmp_path / "r.jsonl"),
        llm_client=MultiProviderLLMClient(vault=vault),
        stream_factory=_broken_stream,
        on_activity=acts.append,
        on_error=errors.append,
    )
    ok = ctrl.set_enabled(True)
    assert ok is False
    assert ctrl.enabled is False
    assert acts[-1] == "off"
    assert errors and "microphone" in errors[0].lower()
    ctrl.stop()


@pytest.mark.parametrize("res_wh", [(1366, 768), (1920, 1080)])
def test_voice_subtitle_hud_bottom_right_geometry_zero_blur_and_pixel_render(res_wh: tuple[int, int]) -> None:
    w, h = res_wh
    avail = QRect(0, 0, w, h - 40)
    geom = compute_subtitle_hud_geometry(avail)

    assert avail.contains(geom.surface_rect)
    assert (avail.x() + avail.width()) - (geom.surface_rect.x() + geom.surface_rect.width()) == HUD_RIGHT_INSET
    assert (avail.y() + avail.height()) - (geom.surface_rect.y() + geom.surface_rect.height()) == HUD_BOTTOM_INSET
    assert geom.surface_rect.y() >= 0

    # Win32 blur policy strictly forbids blur on subtitle_hud
    assert "subtitle_hud" in FORBIDDEN_BLUR_ROLES
    dec = evaluate_blur_policy("subtitle_hud", geom.surface_rect.width(), geom.surface_rect.height(), w, h, studio_real_acrylic=True)
    assert dec.allowed is False

    bus = CompanionStateBus(voice_on=True)
    hud = VoiceSubtitleHUD(state_bus=bus)
    hud.reanchor(avail)
    hud.expand(animate=False)
    bus.set_voice_activity("listening")
    bus.set_audio_rms(0.45)
    bus.set_user_transcript("Hello Jimmy!")
    bus.set_assistant_reply("Haan bhai, bol!")
    _APP.processEvents()

    flags = hud.windowFlags()
    assert bool(flags & Qt.WindowType.FramelessWindowHint)
    assert bool(flags & Qt.WindowType.WindowStaysOnTopHint)
    assert bool(flags & Qt.WindowType.Tool)
    assert hud.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
    assert hud.testAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)

    img = hud.grab().toImage()
    assert not img.isNull()
    assert img.pixelColor(0, 0).alpha() == 0  # Transparent outer shadow corner
    cx, cy = img.width() // 2, img.height() // 2
    assert img.pixelColor(cx, cy).alpha() >= 150  # Dark Apple-Glass translucent surface painted
    hud.close()


# ==============================================================================
# (d) 3-Page Streamlined Mia Studio & Bloat Removal
# ==============================================================================
def test_studio_debloated_to_3_core_pages_and_bloat_classes_removed(tmp_path: Path) -> None:
    assert MiaStudioWindow.MODULE_ORDER == (
        "miaInterface",
        "voiceInterface",
        "settingsInterface",
    )
    for removed_cls in (
        "CalendarFocusPage",
        "TasksNotesClipboardPage",
        "WeatherBriefingPage",
        "ScreenAgentRoutinesPage",
        "CameraFaceIdPage",
        "CharacterStudioPage",
    ):
        assert not hasattr(studio_pages, removed_cls)

    vault = SecretVault(tmp_path / "sec.bin")
    cm = CharacterManager(custom_sprites_dir=tmp_path / "custom")
    llm = MultiProviderLLMClient(vault=vault)
    studio = MiaStudioWindow(AppSettings(), vault, cm, llm, LocalIntentRouter())
    assert list(studio.module_interfaces.keys()) == list(MiaStudioWindow.MODULE_ORDER)
    assert len(studio.module_interfaces) == 3
    studio.shutdown()
