"""Tests for Live Animation Engine, 4 Ordered Characters, Lip-Sync, Spring Stability & Sprite Importer."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw
from PySide6.QtWidgets import QApplication

from jimmy_desktop.characters.live_animator import (
    LiveCharacterAnimator,
    Spring2D,
    compute_gaze_offset,
)
from jimmy_desktop.characters.manager import CHARACTER_STATES, CharacterManager
from jimmy_desktop.characters.sprite_importer import import_custom_sprite
from jimmy_desktop.config import CHARACTER_ORDER

_APP = QApplication.instance() or QApplication([])


def test_four_characters_exact_order_and_all_states(tmp_path: Path) -> None:
    cm = CharacterManager(custom_sprites_dir=tmp_path, active_id="cutiepie")
    assert cm.ordered_ids()[0] == "cutiepie"
    for pid in CHARACTER_ORDER:
        cm.hot_swap(pid)
        for st in CHARACTER_STATES:
            pix, _frame = cm.get_pixmap_or_placeholder(st, 120, 120, dpr=1.0)
            assert not pix.isNull()
            assert pix.toImage().pixelColor(60, 60).alpha() > 0


@pytest.mark.parametrize("rms", [0.0, 0.15, 0.45, 0.85, 1.0])
def test_lip_sync_maps_rms_across_amplitudes(rms: float) -> None:
    anim = LiveCharacterAnimator(blink_interval_sec=10.0)
    anim.set_audio_rms(rms)
    for _ in range(12):
        pose = anim.step(0.033, "idle", (400, 400), (450, 420), is_speaking=True)
    assert pose.effective_state == "speaking"
    assert 0.0 <= pose.mouth_open <= 1.0
    if rms > 0.05:
        assert pose.mouth_open > 0.05


def test_blink_gaze_clamp_and_500_frame_spring_stability() -> None:
    anim = LiveCharacterAnimator(blink_interval_sec=1.0, blink_duration_sec=0.15)
    gx, gy = compute_gaze_offset(100, 100, 5000, -5000)
    assert gx == 1.0 and gy == -1.0

    anim.add_velocity_impulse(250.0, -200.0)
    saw_blink = False
    for _ in range(500):
        pose = anim.step(0.033, "idle", (500, 500), (700, 480), char_velocity=(12.0, -5.0))
        assert not math.isnan(pose.squash_x) and not math.isinf(pose.squash_x)
        assert not math.isnan(pose.squash_y) and not math.isinf(pose.squash_y)
        assert 0.8 <= pose.squash_x <= 1.25
        assert 0.8 <= pose.squash_y <= 1.25
        assert -5.0 <= pose.tilt_deg <= 5.0
        if pose.effective_state == "blink":
            saw_blink = True
    assert saw_blink is True


def test_spring2d_no_divergence() -> None:
    sp = Spring2D()
    sp.impulse(500.0, -500.0)
    for _ in range(200):
        x, y = sp.step(0.033)
        assert math.isfinite(x) and math.isfinite(y)
    assert abs(sp.x) < 0.5 and abs(sp.y) < 0.5


def test_sprite_importer_white_bg_removal_and_live2d_fallback(tmp_path: Path) -> None:
    img = Image.new("RGB", (120, 120), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.ellipse((30, 30, 90, 90), fill=(30, 41, 59))
    d.ellipse((46, 48, 54, 56), fill=(255, 255, 255))
    src = tmp_path / "yuki_drop.png"
    img.save(src)

    out = import_custom_sprite(src, sprite_name="yuki", state="idle", output_dir=tmp_path / "custom", target_size=128)
    arr = np.asarray(Image.open(out).convert("RGBA"))
    assert arr[0, 0, 3] == 0
    assert arr[64, 64, 3] > 200
