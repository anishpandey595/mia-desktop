"""Phase 2 comprehensive tests: registry, importer (bg/hair/shared bbox), cache cap, animation physics, perching, menus & Live2D fallback."""

from __future__ import annotations

import json
import math
import time
import wave
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw
from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from jimmy_desktop.brain.llm_client import MultiProviderLLMClient
from jimmy_desktop.brain.router import LocalIntentRouter
from jimmy_desktop.characters.live_animator import LiveCharacterAnimator, Spring2D, WavRmsDriver
from jimmy_desktop.characters.manager import CharacterManager
from jimmy_desktop.characters.registry import (
    CHARACTER_REGISTRY,
    CHARACTER_STATES,
    get_character_spec,
    ordered_character_ids,
    resolve_state_fallback,
)
from jimmy_desktop.characters.sprite_importer import import_character_sprites, remove_background_auto
from jimmy_desktop.characters.sprite_loader import PixmapLRUCache, SpriteLoader
from jimmy_desktop.config import AppSettings
from jimmy_desktop.core.state_bus import CompanionStateBus
from jimmy_desktop.security.vault import SecretVault
from jimmy_desktop.ui.overlay_window import OverlayWindow
from jimmy_desktop.vision.perch_targets import (
    DebouncedChromeScanner,
    LandmarkMatcher,
    avoid_dock_rect,
    compute_perch_anchor_pos,
    physical_rect_to_logical,
)

_APP = QApplication.instance() or QApplication([])


def test_registry_exact_order_labels_and_fallbacks() -> None:
    assert ordered_character_ids() == ["cutiepie"]
    assert [s.display_name for s in CHARACTER_REGISTRY] == ["Mia"]
    assert get_character_spec("cutiepie").display_name == "Mia"
    assert resolve_state_fallback("happy") == ("happy", "idle")
    assert resolve_state_fallback("listening") == ("listening", "idle")
    assert resolve_state_fallback("blink") == ("blink", "idle")


@pytest.mark.parametrize("bg_kind", ["white", "solid_green", "soft_gradient", "already_transparent"])
def test_importer_removes_bg_preserves_white_eyes_and_hair_strands(tmp_path: Path, bg_kind: str) -> None:
    w, h = 140, 140
    if bg_kind == "already_transparent":
        img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.ellipse((35, 35, 105, 105), fill=(40, 50, 90, 255))
        d.ellipse((55, 58, 65, 68), fill=(255, 255, 255, 255))
    else:
        arr = np.zeros((h, w, 3), dtype=np.uint8)
        if bg_kind == "white":
            arr[:, :] = (255, 255, 255)
        elif bg_kind == "solid_green":
            arr[:, :] = (30, 185, 85)
        else:
            # Soft gradient background
            xs = np.linspace(235, 190, w)[None, :]
            ys = np.linspace(240, 200, h)[:, None]
            arr[:, :, 0] = np.clip((xs + ys) * 0.5, 0, 255)
            arr[:, :, 1] = np.clip((xs + ys) * 0.52, 0, 255)
            arr[:, :, 2] = np.clip((xs + ys) * 0.55, 0, 255)
        img = Image.fromarray(arr, mode="RGB")
        d = ImageDraw.Draw(img)
        # Dark outline body
        d.ellipse((35, 35, 105, 105), fill=(30, 40, 70), outline=(15, 18, 30), width=4)
        # Interior white eye detail (MUST stay opaque!)
        d.ellipse((54, 56, 68, 70), fill=(255, 255, 255), outline=(15, 18, 30), width=2)
        # Thin 2px hair strand extending from head
        d.line((70, 36, 95, 18), fill=(235, 180, 70), width=2)

    matted = remove_background_auto(img)
    m_arr = np.asarray(matted)
    # Corner background transparent
    assert m_arr[2, 2, 3] == 0
    assert m_arr[h - 3, w - 3, 3] == 0
    # Interior white eye opaque
    assert m_arr[63, 61, 3] == 255
    # Thin hair strand preserved
    if bg_kind != "already_transparent":
        assert m_arr[26, 83, 3] > 150


def test_importer_shared_bbox_and_baseline_across_states(tmp_path: Path) -> None:
    idle = Image.new("RGB", (200, 200), (255, 255, 255))
    ImageDraw.Draw(idle).rectangle((60, 50, 140, 170), fill=(40, 80, 160))

    happy = Image.new("RGB", (200, 200), (255, 255, 255))
    # Taller raised hand on happy state
    ImageDraw.Draw(happy).rectangle((60, 25, 140, 170), fill=(40, 80, 160))

    p1 = tmp_path / "idle.png"
    p2 = tmp_path / "happy.png"
    idle.save(p1)
    happy.save(p2)

    out = import_character_sprites({"idle": p1, "happy": p2}, character_id="yuki", output_dir=tmp_path / "out")
    im1 = Image.open(out["idle"])
    im2 = Image.open(out["happy"])
    assert im1.size == im2.size
    # Bottom opaque y coordinate must match across states (no vertical baseline jump)
    bb1 = im1.getbbox()
    bb2 = im2.getbbox()
    assert bb1 is not None and bb2 is not None
    assert abs(bb1[3] - bb2[3]) <= 1


def test_pixmap_lru_cache_cap_and_missing_logged_once(tmp_path: Path, caplog) -> None:
    from PySide6.QtGui import QPixmap

    cache = PixmapLRUCache(max_bytes=100 * 100 * 4 * 2)  # room for 2 items of 100x100
    for i in range(4):
        cache.put(("k", i), QPixmap(100, 100))
    assert len(cache) <= 2
    assert cache.total_bytes <= cache.max_bytes

    caplog.set_level("INFO")
    loader = SpriteLoader(tmp_path / "empty_sprites", enable_watcher=False)
    loader.get_frame("yuki", "idle", 240, 320)
    loader.get_frame("yuki", "idle", 240, 320)
    hits = [r for r in caplog.records if "No sprite PNG for yuki/idle" in r.message]
    assert len(hits) == 1


def test_blink_interval_bounds_and_double_blink_rate_over_1000_samples() -> None:
    anim = LiveCharacterAnimator(seed=12345)
    intervals = [anim._sample_blink_interval() for _ in range(1000)]
    assert all(2.8 <= iv <= 5.5 for iv in intervals)

    # Simulate blink sequences with deterministic rng check
    double_count = 0
    total_blinks = 0
    sim = LiveCharacterAnimator(seed=777)
    was_closed = False
    in_double_gap = False
    for _ in range(1000 * 140):
        pose = sim.step(0.033, "idle", (300, 300), (300, 300))
        if sim._blink_phase == "closed1" and not was_closed:
            total_blinks += 1
            was_closed = True
        elif sim._blink_phase == "gap" and not in_double_gap:
            double_count += 1
            in_double_gap = True
        elif sim._blink_phase == "open":
            was_closed = False
            in_double_gap = False
        if total_blinks >= 500:
            break
    rate = double_count / float(max(1, total_blinks))
    assert 0.07 <= rate <= 0.17


def test_breathing_amplitude_bounds_tilt_clamp_and_hysteresis() -> None:
    anim = LiveCharacterAnimator(seed=1, blink_interval_sec=99.0)
    scales = []
    offsets = []
    for _ in range(120):
        p = anim.step(0.033, "idle", (400, 400), (9000, -9000))
        scales.append(p.breath_scale_y)
        offsets.append(p.breath_offset_y)
        assert -5.0 <= p.tilt_deg <= 5.0
    assert min(scales) >= 1.0 - 0.0121
    assert max(scales) <= 1.0 + 0.0121
    assert min(offsets) >= -1.51
    assert max(offsets) <= 1.51

    # Hysteresis: facing=1 on right cursor, stays 1 inside +-24px deadband
    anim.step(0.07, "idle", (400, 400), (500, 400))
    p_right = anim.step(0.07, "idle", (400, 400), (500, 400))
    assert p_right.facing == 1
    p_deadband = anim.step(0.07, "idle", (400, 400), (390, 400))  # -10px inside 24px deadband
    assert p_deadband.facing == 1
    p_left = anim.step(0.07, "idle", (400, 400), (350, 400))
    assert p_left.facing == -1


@pytest.mark.parametrize("k,c", [(120.0, 12.0), (180.0, 15.0), (260.0, 20.0), (140.0, 11.0)])
def test_spring_stability_energy_decays_and_settles_under_1_5s(k: float, c: float) -> None:
    sp = Spring2D(stiffness=k, damping=c)
    sp.impulse(180.0, -140.0)
    e0 = sp.energy()
    for _ in range(45):  # 45 * 0.033s = 1.485s < 1.5s
        x, y = sp.step(0.033)
        assert math.isfinite(x) and math.isfinite(y)
    assert sp.energy() < e0 * 0.05
    assert abs(sp.x) < 1.0 and abs(sp.y) < 1.0


def test_slime_squash_preserves_volume() -> None:
    anim = LiveCharacterAnimator(stiffness=140.0, damping=11.0, is_slime=True, blink_interval_sec=99.0)
    anim.add_velocity_impulse(300.0, -250.0)
    for _ in range(30):
        pose = anim.step(0.033, "idle", (400, 400), (400, 400))
        assert pose.squash_x * pose.squash_y == pytest.approx(1.0, abs=0.02)


def test_rms_envelope_attack_release_and_wav_driver(tmp_path: Path) -> None:
    anim = LiveCharacterAnimator(blink_interval_sec=99.0)
    # Attack monotonicity
    anim.set_audio_rms(0.9)
    vals_up = [anim.step(0.02, "idle", (200, 200), (200, 200), is_speaking=True).mouth_open for _ in range(6)]
    assert vals_up == sorted(vals_up)
    assert vals_up[-1] > 0.6

    # Release monotonicity
    anim.set_audio_rms(0.0)
    vals_down = [anim.step(0.02, "idle", (200, 200), (200, 200), is_speaking=False).mouth_open for _ in range(8)]
    assert vals_down == sorted(vals_down, reverse=True)
    assert vals_down[-1] < vals_down[0]

    # WAV test driver on synthetic 440Hz sine WAV
    wav_p = tmp_path / "tone.wav"
    sr = 16000
    t = np.linspace(0, 0.2, int(sr * 0.2), endpoint=False)
    pcm = (np.sin(2 * np.pi * 440 * t) * 16000).astype(np.int16)
    with wave.open(str(wav_p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    seq = WavRmsDriver(wav_p).frame_rms_sequence(block_ms=20)
    assert len(seq) == 10
    assert all(0.5 < v <= 1.0 for v in seq)


@pytest.mark.parametrize("dpr", [1.0, 1.25, 1.5])
def test_perch_anchor_math_across_dpr_and_multimonitor(dpr: float) -> None:
    # Physical rect on secondary monitor shifted at logical (-1920, 0)
    phys = (-1920 + int(200 * dpr), int(40 * dpr), -1920 + int(420 * dpr), int(80 * dpr))
    logical = physical_rect_to_logical(
        phys,
        dpr=dpr,
        screen_phys_origin=(-1920, 0),
        screen_logical_origin=(-1920, 0),
    )
    assert logical == QRect(-1720, 40, 220, 40)

    screens = [QRect(-1920, 0, 1920, 1040), QRect(0, 0, 1366, 728)]
    dock_r = QRect(1286, 179, 70, 370)
    pos = compute_perch_anchor_pos(logical, (240, 320), (0.5, 0.88), screens, dock_r)
    assert pos.y() >= 0
    assert -1920 <= pos.x() <= -240

    # Dock rect avoidance
    avoided = avoid_dock_rect(QPoint(1250, 200), (240, 320), dock_r, screens)
    assert not QRect(avoided, QRect(0, 0, 240, 320).size()).intersects(dock_r)


def test_landmark_matcher_accepts_085_rejects_084_on_synthetic_screens(tmp_path: Path) -> None:
    screen = Image.new("RGB", (400, 300), (24, 28, 40))
    d = ImageDraw.Draw(screen)
    d.rectangle((150, 100, 210, 160), fill=(90, 200, 250))
    d.ellipse((165, 115, 195, 145), fill=(175, 82, 222))
    tpl = screen.crop((150, 100, 210, 160))
    tpl.save(tmp_path / "gemini_logo.png")
    (tmp_path / "manifest.json").write_text(
        json.dumps([{"title_contains": "Gemini", "png": "gemini_logo.png"}]),
        encoding="utf-8",
    )

    m85 = LandmarkMatcher(landmarks_dir=tmp_path, confidence_threshold=0.85)
    hit = m85.find_landmark("Gemini - Google Chrome", screen, downscale=1)
    assert hit is not None and hit.confidence >= 0.85

    # Synthetic threshold boundary check: 0.85 vs 0.84
    from unittest.mock import patch

    with patch("jimmy_desktop.vision.perch_targets.normalized_cross_correlation", return_value=(0.85, 100, 80)):
        assert m85.find_landmark("Gemini - Google Chrome", screen, downscale=1) is not None
    with patch("jimmy_desktop.vision.perch_targets.normalized_cross_correlation", return_value=(0.84, 100, 80)):
        assert m85.find_landmark("Gemini - Google Chrome", screen, downscale=1) is None


def test_4s_debounce_and_busy_skip() -> None:
    now = [0.0]
    calls = [0]

    def fake_uia(_h: int):
        calls[0] += 1
        return [{"name": "Gemini", "rect": [20, 0, 220, 34], "selected": True}]

    sc = DebouncedChromeScanner(debounce_sec=4.0, clock_fn=lambda: now[0])
    # Busy skips scan
    assert sc.scan_if_needed(1, "Gemini - Chrome", 240, 320, (0, 0, 1366, 768), uia_fetcher=fake_uia, busy_background=True) == []
    assert calls[0] == 0

    tabs = sc.scan_if_needed(1, "Gemini - Chrome", 240, 320, (0, 0, 1366, 768), uia_fetcher=fake_uia)
    assert len(tabs) == 1 and calls[0] == 1
    now[0] += 3.9
    sc.scan_if_needed(1, "Other - Chrome", 240, 320, (0, 0, 1366, 768), uia_fetcher=fake_uia)
    assert calls[0] == 1  # Debounced!
    now[0] += 0.2
    sc.scan_if_needed(1, "Other - Chrome", 240, 320, (0, 0, 1366, 768), uia_fetcher=fake_uia)
    assert calls[0] == 2


def test_animator_timer_stops_on_sleep_hide_and_drops_to_10fps(tmp_path: Path) -> None:
    bus = CompanionStateBus(behavior="FREE_ROAM")
    ov = OverlayWindow(
        AppSettings(),
        CharacterManager(custom_sprites_dir=tmp_path),
        None,
        LocalIntentRouter(),
        MultiProviderLLMClient(vault=SecretVault(tmp_path / "s.bin")),
        state_bus=bus,
    )
    ov.show()
    assert ov._anim_timer.isActive() is True

    # Simulate >20s quiet with far cursor -> animator drops to 10 FPS
    anim = ov.animator
    for _ in range(220):
        pose = anim.step(0.1, "idle", (100.0, 100.0), (900.0, 900.0), is_speaking=False)
    assert pose.recommended_fps == 10

    # SLEEP stops timer
    bus.set_behavior("SLEEP")
    assert ov.isVisible() is False
    assert ov._anim_timer.isActive() is False
    ov.close()


def test_click_vs_drag_thresholds_and_exact_menus(tmp_path: Path) -> None:
    bus = CompanionStateBus()
    ov = OverlayWindow(
        AppSettings(auto_dodge_enabled=False),
        CharacterManager(custom_sprites_dir=tmp_path),
        None,
        LocalIntentRouter(),
        MultiProviderLLMClient(vault=SecretVault(tmp_path / "s.bin")),
        state_bus=bus,
    )
    assert ov.auto_dodge_enabled is False

    # Short click (<6px, <250ms) opens QuickActionPill
    ov.move(200, 200)
    press = QMouseEvent(
        QMouseEvent.Type.MouseButtonPress,
        QPoint(50, 50),
        QPoint(250, 250),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    rel = QMouseEvent(
        QMouseEvent.Type.MouseButtonRelease,
        QPoint(52, 52),
        QPoint(252, 252),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    )
    ov.mousePressEvent(press)
    ov.mouseReleaseEvent(rel)
    assert ov.quick_pill.isHidden() is False
    assert [b.toolTip() for b in ov.quick_pill.buttons] == ["Play", "Move", "Pose"]
    assert all(b.text() == "" for b in ov.quick_pill.buttons)

    # Drag (>6px) moves window and keeps QuickActionPill hidden
    ov.quick_pill.hide()
    ov.mousePressEvent(press)
    move_ev = QMouseEvent(
        QMouseEvent.Type.MouseMove,
        QPoint(90, 90),
        QPoint(290, 290),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    rel_far = QMouseEvent(
        QMouseEvent.Type.MouseButtonRelease,
        QPoint(90, 90),
        QPoint(290, 290),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    )
    ov.mouseMoveEvent(move_ev)
    ov.mouseReleaseEvent(rel_far)
    assert ov.quick_pill.isHidden() is True
    assert ov.pos() != QPoint(200, 200)

    # Right-click menu exact 3 categorized companion submenus (zero Side Bar duplicates)
    menu = ov.build_context_menu()
    texts = [menu.view.item(i).text().strip() for i in range(menu.view.count())]
    assert texts == ["Play", "Move", "Pose"]
    ov.close()
