"""Targeted tests for CutiePie/Yuki Phase 1 assets, 3-layer MotionEngine, and OverlayWindow integration."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from PySide6.QtCore import QRectF
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QApplication

from jimmy_desktop.brain.router import LocalIntentRouter
from jimmy_desktop.characters.registry import CUTIEPIE_CHAR_ID
from jimmy_desktop.characters.manager import CharacterManager
from jimmy_desktop.config import AppSettings
from jimmy_desktop.core.motion_engine import MotionEngine, YukiMotionEngine
from jimmy_desktop.core.state_bus import CompanionStateBus
from jimmy_desktop.ui.overlay_window import OverlayWindow
from jimmy_desktop.ui.yuki_companion import (
    DEFAULT_ASSETS_DIR,
    YukiCompanionWindow,
    YukiHybridRenderer,
    YukiSpriteBank,
    render_cutiepie_preview_pixmap,
)

_APP = QApplication.instance() or QApplication([])


def _qimage_rgba(img: QImage) -> np.ndarray:
    conv = img.convertToFormat(QImage.Format.Format_RGBA8888)
    return np.frombuffer(bytes(conv.bits()), dtype=np.uint8).reshape((conv.height(), conv.width(), 4)).copy()


def _make_overlay(tmp_path: Path, *, active_character: str = CUTIEPIE_CHAR_ID) -> OverlayWindow:
    cm = CharacterManager(
        custom_sprites_dir=tmp_path / "custom_sprites",
        active_id=active_character,
    )
    bus = CompanionStateBus(active_character=active_character, behavior="FREE_ROAM")
    settings = AppSettings(active_character=active_character, posture_mode="FREE_ROAM")
    ov = OverlayWindow(
        settings,
        cm,
        None,
        LocalIntentRouter(),
        None,
        state_bus=bus,
        enable_win_events=False,
    )
    return ov


def test_processed_yuki_assets_and_alignment() -> None:
    manifest_path = DEFAULT_ASSETS_DIR / "manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    for key in ("standing", "sitting_left", "sitting_right", "sleeping"):
        assert key in manifest["base"]
        assert (DEFAULT_ASSETS_DIR / manifest["base"][key]["path"]).exists()
    for key in ("standing", "sitting_left", "sleeping"):
        assert manifest["base"][key]["notail_clean"] is True
        assert (DEFAULT_ASSETS_DIR / manifest["base"][key]["notail_path"]).exists()
    assert manifest["base"]["sitting_right"]["notail_clean"] is False
    assert "fallback" in manifest["base"]["sitting_right"]

    # Internal white blouse stays 100% opaque on standing.png
    st = np.array(Image.open(DEFAULT_ASSETS_DIR / "base" / "standing.png").convert("RGBA"))
    sh, sw = st.shape[:2]
    shirt = st[int(sh * 0.28): int(sh * 0.40), int(sw * 0.42): int(sw * 0.58)]
    assert int(shirt[:, :, 3].min()) == 255

    walk_sizes = {tuple(x["size"]) for x in manifest["animations"]["walk"]}
    wave_sizes = {tuple(x["size"]) for x in manifest["animations"]["wave"]}
    assert len(manifest["animations"]["walk"]) == 6
    assert len(manifest["animations"]["wave"]) == 5
    assert len(walk_sizes) == 1
    assert len(wave_sizes) == 1
    assert len(manifest["tail"]) == 5
    assert len(manifest["face"]["eyes"]) == 6
    assert len(manifest["face"]["mouths"]) == 6
    assert len(manifest["face"]["portraits"]) == 6


def test_motion_engine_auto_idle_default_text_triggers_rms_and_moods() -> None:
    eng = MotionEngine(seed=42)
    assert eng.auto_idle_life is True
    assert eng.auto_idle_enabled is True
    eng.set_screen_bounds(20.0, 1000.0, 500.0)

    # Layer 2: Blinking + breathing within 3-6s
    saw_blink = False
    breath_vals = []
    for _ in range(int(7.0 / 0.036)):
        snap = eng.step(0.036)
        breath_vals.append(snap.breath_scale_y)
        if snap.is_blinking:
            saw_blink = True
    assert saw_blink
    assert max(breath_vals) > min(breath_vals)
    assert max(breath_vals) <= 1.02

    # Voice/chat text triggers (Hi/Bye -> wave, Sit -> sit_left, Stand -> stand, Walk -> walk, Sleep -> sleep)
    assert eng.trigger_for_text("Hi CutiePie!") == "wave"
    assert eng.step(0.036).pose_key == "wave"
    assert eng.trigger_for_text("bye see ya") == "wave"
    assert eng.trigger_for_text("baith ja taskbar pe") == "sit_left"
    assert eng.step(0.036).is_sitting_pose is True
    assert eng.trigger_for_text("khadi ho jao") == "stand"
    s_stand = eng.step(0.036)
    assert s_stand.pose_key == "stand"
    assert s_stand.requires_full_legs is True
    assert eng.trigger_for_text("chalo thoda ghoom aao") == "walk"
    s_walk = eng.step(0.036)
    assert s_walk.pose_key == "walk"
    assert abs(eng.consume_walk_dx()) > 0.5
    assert eng.trigger_for_text("good night so ja") == "sleep"
    assert eng.step(0.036).is_sleeping is True

    # Real-time RMS lip-sync drives mouth_key progression
    eng.set_pose("stand")
    eng.set_audio_rms(0.0, is_speaking=False)
    for _ in range(15):
        eng.step(0.036)
    assert eng.step(0.036).mouth_key == "smile"

    eng.set_audio_rms(0.22, is_speaking=True)
    for _ in range(8):
        eng.step(0.036)
    assert eng.step(0.036).mouth_key == "open_small"

    eng.set_audio_rms(0.85, is_speaking=True)
    for _ in range(8):
        eng.step(0.036)
    assert eng.step(0.036).mouth_key == "surprised"

    # Moods map to eyes & emotes cleanly
    eng.set_audio_rms(0.0, is_speaking=False)
    for _ in range(20):
        eng.step(0.036)
    eng.set_mood("happy")
    s_hap = eng.step(0.036)
    assert s_hap.eye_key == "happy"
    assert s_hap.emote_key == "sparkles_01"

    eng.set_mood("annoyed")
    s_ann = eng.step(0.036)
    assert s_ann.mouth_key == "pout"
    assert s_ann.emote_key == "sweat"

    eng.set_mood("sleepy")
    s_slp = eng.step(0.036)
    assert s_slp.is_sleeping is True
    assert s_slp.emote_key == "zzz"


def test_overlay_cutiepie_walk_translation_edge_bounce_and_exact_clipping(tmp_path: Path) -> None:
    ov = _make_overlay(tmp_path, active_character=CUTIEPIE_CHAR_ID)
    ov.show()
    _APP.processEvents()

    assert ov.cutiepie_motion is not None
    assert ov.cutiepie_renderer is not None
    assert ov.cutiepie_motion.auto_idle_life is True
    assert ov._cutiepie_timer.isActive() is True

    avail = ov._primary_avail_rect()
    taskbar_y = avail.bottom() - ov.height() + 1

    # 1. Sitting flush on bottom taskbar -> 0 px clip (full legs visible past taskbar line!)
    ov.trigger_cutiepie_action("sit_left")
    assert ov.y() == taskbar_y
    assert ov.cutiepie_snapshot.is_sitting_pose is True
    assert ov.compute_cutiepie_clip_bottom_px() == 0

    ov.trigger_cutiepie_action("sit_right")
    assert ov.compute_cutiepie_clip_bottom_px() == 0

    # 2. Stand / Walk / Wave / Hair Touch / Catch / Shy Hands -> strictly 0 px clip (full legs & shoes!)
    for act in ("stand", "wave", "hair_touch", "catch", "shy_hands", "walk_roam"):
        ov.trigger_cutiepie_action(act)
        assert ov.compute_cutiepie_clip_bottom_px() == 0, f"Expected 0 clip on {act}"

    # 3. Sitting pose dragged/moved higher up on screen (or TOP_PERCH) -> strictly 0 px clip!
    ov.trigger_cutiepie_action("sit_left")
    assert ov.compute_cutiepie_clip_bottom_px() == 0
    ov.move(ov.x(), max(avail.top() + 20, taskbar_y - 160))
    assert ov.compute_cutiepie_clip_bottom_px() == 0

    ov.apply_posture_mode("TOP_PERCH", announce=False, animate=False)
    assert ov.compute_cutiepie_clip_bottom_px() == 0

    # 4. Real horizontal OverlayWindow.x() movement during walk + edge turn-around (NO moonwalking!)
    ov.trigger_cutiepie_action("reset_taskbar")
    start_x = avail.left() + 260
    ov.move(start_x, taskbar_y)
    ov._sync_cutiepie_bounds()
    ov.cutiepie_motion.trigger_walk(start_x + 180, start_x, return_pose="sit_right")
    xs = [ov.x()]
    for _ in range(15):
        ov._cutiepie_last_tick_ts -= 0.04
        ov._on_cutiepie_tick()
        xs.append(ov.x())
    assert xs[-1] > xs[0] + 20, f"Expected OverlayWindow.x() to move right during walk, got {xs[0]} -> {xs[-1]}"
    assert ov.compute_cutiepie_clip_bottom_px() == 0

    # Edge bounce test: walk into left edge and confirm direction flips cleanly
    min_x = avail.left() + 4
    ov.move(min_x + 2, taskbar_y)
    ov._sync_cutiepie_bounds()
    ov.cutiepie_motion.trigger_walk(min_x - 100, min_x + 2)
    ov.cutiepie_motion._facing = -1
    ov.cutiepie_motion._walk_target_x = float(min_x - 80)
    ov._cutiepie_last_tick_ts -= 0.05
    ov._on_cutiepie_tick()
    assert ov.cutiepie_motion._facing == 1

    # 5. Voice/Chat handle_user_text triggers wave / sit / stand / sleep live
    assert ov.handle_user_text("hello cutiepie") == "wave"
    assert ov.cutiepie_snapshot.pose_key == "wave"
    assert ov.compute_cutiepie_clip_bottom_px() == 0

    assert ov.handle_user_text("baith ja") == "sit_left"
    assert ov.compute_cutiepie_clip_bottom_px() == 0

    assert ov.handle_user_text("khadi ho") == "stand"
    assert ov.compute_cutiepie_clip_bottom_px() == 0

    # 6. Mia's 28 FPS timer stays cleanly active when Mia is active, and context menu includes Mia Actions
    assert ov._cutiepie_timer.isActive() is True
    assert ov.cutiepie_motion.is_active is True

    # Context menu has companion animations only
    assert ov.context_menu_spec["Root"] == [
        "Wave",
        "Tail Wag",
        "Magic FX",
        "Walk / Roam",
        "Sit",
        "Sleep / Wake",
        "Pet / Happy",
    ]

    ov.close()


def test_cutiepie_visual_lipsync_clipping_previews_and_zero_webengine() -> None:
    bank = YukiSpriteBank(DEFAULT_ASSETS_DIR, display_height=300, dpr=1.0)
    assert bank.loaded
    for sp in list(bank.base_full.values()) + bank.walk_frames + bank.wave_frames:
        assert sp.pixmap.height() <= 340

    renderer = YukiHybridRenderer(bank)
    eng = YukiMotionEngine(seed=7, auto_idle=False)
    eng.set_pose("stand")

    # Silent vs speaking RMS visibly changes mouth region
    eng.set_audio_rms(0.0, is_speaking=False)
    for _ in range(10):
        s_quiet = eng.step(0.036)
    eng.set_audio_rms(0.85, is_speaking=True)
    for _ in range(10):
        s_loud = eng.step(0.036)

    def _render(snap, clip_px=0):
        im = QImage(320, 340, QImage.Format.Format_RGBA8888)
        im.fill(0)
        p = QPainter(im)
        renderer.render(p, QRectF(0, 0, 320, 340), snap, clip_bottom_px=clip_px)
        p.end()
        return _qimage_rgba(im)

    arr_quiet = _render(s_quiet, 0)
    arr_loud = _render(s_loud, 0)
    assert not np.array_equal(arr_quiet, arr_loud)

    # Full legs visible (bottom boot band has opaque pixels) when stand/walk
    assert int((arr_quiet[290:338, :, 3] > 200).sum()) > 100

    # Half-leg clip shifts sitting pose down behind taskbar edge vs unclipped
    eng.set_pose("sit_left")
    s_sit = eng.step(0.036)
    arr_sit_full = _render(s_sit, 0)
    arr_sit_clip = _render(s_sit, 75)
    assert not np.array_equal(arr_sit_full, arr_sit_clip)

    # Preview helper returns crisp non-empty anime art for both portrait and full-body
    p_port = render_cutiepie_preview_pixmap(48, 48, dpr=1.0, mood="happy", prefer_portrait=True)
    p_full = render_cutiepie_preview_pixmap(150, 166, dpr=1.0, mood="annoyed", prefer_portrait=False)
    assert p_port is not None and not p_port.isNull()
    assert p_full is not None and not p_full.isNull()

    # Standalone window still respects 24-30 FPS cap
    win = YukiCompanionWindow(display_height=300)
    assert 33 <= win._timer.interval() <= 42
    win._timer.stop()
    win.close()

    assert "PySide6.QtWebEngineWidgets" not in sys.modules
    assert "PySide6.QtWebEngineCore" not in sys.modules
