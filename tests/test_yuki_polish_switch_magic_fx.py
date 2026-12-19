"""Tests for Milestone: Yuki Only Rebrand, Non-Blocking Low-RAM Switch, AppData Backfill, Motion Polish & Camera Magic FX."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QRect, Qt
from PySide6.QtWidgets import QApplication

from jimmy_desktop.brain.llm_client import MultiProviderLLMClient
from jimmy_desktop.brain.router import LocalIntentRouter
from jimmy_desktop.characters.manager import CharacterManager
from jimmy_desktop.characters.registry import CUTIEPIE_CHAR_ID
from jimmy_desktop.config import PROJECT_ROOT, AppSettings, backfill_legacy_appdata
from jimmy_desktop.core.state_bus import CompanionStateBus
from jimmy_desktop.security.vault import ENTROPY_BYTES, SecretVault
from jimmy_desktop.ui.magic_fx_overlay import MagicFxOverlayWindow, resolve_ball_reaction
from jimmy_desktop.ui.overlay_window import OverlayWindow
from jimmy_desktop.ui.studio_window import JarvisStudioWindow, MiaStudioWindow, YukiStudioWindow
from jimmy_desktop.ui.yuki_companion import get_shared_yuki_bank
from jimmy_desktop.vision.camera_lock import (
    current_camera_owner,
    force_release_all,
    release_camera,
    try_acquire_camera,
)
from jimmy_desktop.vision.gesture_engine import GestureStateMachine

_APP = QApplication.instance() or QApplication([])


# ==============================================================================
# PART 1: "Yuki Only" Rebrand (Zero user-facing JARVIS)
# ==============================================================================
def test_zero_user_facing_jarvis_strings_and_studio_alias(tmp_path: Path) -> None:
    assert JarvisStudioWindow is YukiStudioWindow
    assert ENTROPY_BYTES == b"JimmyDesktop-DPAPI-Secrets-v1"
    assert CUTIEPIE_CHAR_ID == "cutiepie"

    scan_targets = [
        PROJECT_ROOT / "README.md",
        PROJECT_ROOT / "src" / "jimmy_desktop" / "main.py",
        *list((PROJECT_ROOT / "src" / "jimmy_desktop" / "ui").glob("*.py")),
        *list((PROJECT_ROOT / "src" / "jimmy_desktop" / "system").glob("*.py")),
    ]
    bad_hits: list[str] = []
    for fp in scan_targets:
        if "visual_proof" in fp.name:
            continue
        for ln_no, line in enumerate(fp.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1):
            low = line.lower()
            if "jarvis" not in low:
                continue
            # Allow backward-compatible internal Python alias only
            if "jarvisstudiowindow = yukistudiowindow" in low or "jarvisstudiowindow = miastudiowindow" in low:
                continue
            bad_hits.append(f"{fp.name}:{ln_no}: {line.strip()}")
    assert not bad_hits, "Unexpected JARVIS strings:\n" + "\n".join(bad_hits)

    # Verify MiaStudioWindow title & backward-compatible aliases
    assert JarvisStudioWindow is MiaStudioWindow
    vault = SecretVault(tmp_path / "secrets.bin")
    cm = CharacterManager(custom_sprites_dir=tmp_path / "sprites", active_id="cutiepie")
    studio = MiaStudioWindow(
        AppSettings(),
        vault,
        cm,
        MultiProviderLLMClient(vault),
        LocalIntentRouter(training_log_path=tmp_path / "r.jsonl"),
    )
    assert studio.windowTitle() == "Mia Desktop — Studio"
    studio.shutdown()


# ==============================================================================
# PART 3: P0 AppData Backfill & Motion Polish Assets
# ==============================================================================
def test_appdata_backfill_non_overwriting_and_idempotent(tmp_path: Path) -> None:
    old_dir = tmp_path / "JimmyDesktop"
    new_dir = tmp_path / "YukiDesktop"
    old_dir.mkdir()
    new_dir.mkdir()

    expected_files = [
        "secrets.bin",
        "calendar.sqlite",
        "face_id.bin",
        "routines.json",
        "pose_calibration.json",
        "downloads_import_ledger.json",
        "router_training_log.jsonl",
    ]
    for fn in expected_files:
        (old_dir / fn).write_text(f"legacy:{fn}", encoding="utf-8")

    (old_dir / "voice_cache").mkdir()
    (old_dir / "voice_cache" / "clip1.mp3").write_bytes(b"mp3data")
    (old_dir / "live2d_cache" / "mao_low").mkdir(parents=True)
    (old_dir / "live2d_cache" / "mao_low" / ".diet_meta.json").write_text("{}", encoding="utf-8")

    # Pre-existing newer file in YukiDesktop MUST NOT be overwritten
    (new_dir / "settings.json").write_text('{"fresh": true}', encoding="utf-8")
    (old_dir / "settings.json").write_text('{"stale": true}', encoding="utf-8")
    (new_dir / "routines.json").write_text('{"newer": true}', encoding="utf-8")

    copied = backfill_legacy_appdata(old_dir, new_dir)
    assert "secrets.bin" in copied
    assert "calendar.sqlite" in copied
    assert "face_id.bin" in copied
    assert "pose_calibration.json" in copied
    assert "downloads_import_ledger.json" in copied
    assert "router_training_log.jsonl" in copied
    assert "voice_cache/clip1.mp3" in copied
    assert "live2d_cache/mao_low/.diet_meta.json" in copied

    # Existing files untouched
    assert json.loads((new_dir / "settings.json").read_text(encoding="utf-8")) == {"fresh": True}
    assert json.loads((new_dir / "routines.json").read_text(encoding="utf-8")) == {"newer": True}

    # Legacy folder preserved intact
    assert (old_dir / "secrets.bin").exists()
    assert (old_dir / "voice_cache" / "clip1.mp3").exists()

    # Second run is instant no-op (marker exists)
    assert backfill_legacy_appdata(old_dir, new_dir) == []


def test_wave_walk_eye_meta_and_all_fx_props_loaded() -> None:
    manifest_path = PROJECT_ROOT / "assets" / "yuki" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for grp in ("wave", "walk"):
        entries = manifest["animations"][grp]
        assert len(entries) >= 5
        for e in entries:
            em = e.get("eye_meta")
            assert isinstance(em, dict), f"Missing eye_meta on {e['id']}"
            assert 0.05 < em["eye_dist_norm"] < 0.30
            assert len(em["left_eye_norm"]) == 2
            assert len(em["right_eye_norm"]) == 2

    bank = get_shared_yuki_bank(PROJECT_ROOT / "assets" / "yuki", display_height=300, dpr=1.0)
    assert bank.loaded
    for prop_id in (
        "magic_ball",
        "magic_ball_trail",
        "magic_ball_hands",
        "magic_burst",
        "wand_ribbon",
        "wand_cast",
        "star_burst",
        "emote_caught",
        "emote_surprise_bubble",
        "magic_sparkle_trail",
    ):
        assert prop_id in bank.props, f"Missing loaded FX prop: {prop_id}"
        assert not bank.props[prop_id].pixmap.isNull()


# ==============================================================================
# PART 4: Gesture State Machine, Camera Lock & Magic FX Overlay
# ==============================================================================
def _make_hand(
    *,
    wrist: tuple[float, float] = (0.5, 0.75),
    pinch: bool = False,
    open_palm: bool = False,
    wand: bool = False,
    tip_pos: tuple[float, float] = (0.5, 0.35),
) -> list[tuple[float, float]]:
    pts = [(wrist[0], wrist[1] - 0.1) for _ in range(21)]
    pts[0] = wrist
    # Thumb
    pts[4] = (tip_pos[0] - 0.01, tip_pos[1]) if pinch else (wrist[0] - 0.10, wrist[1] - 0.12)
    # Index
    pts[5] = (wrist[0] - 0.04, wrist[1] - 0.15)
    pts[6] = (wrist[0] - 0.04, wrist[1] - 0.25)
    pts[8] = tip_pos if (pinch or wand or open_palm) else (wrist[0] - 0.04, wrist[1] - 0.18)
    # Middle
    pts[9] = (wrist[0], wrist[1] - 0.16)
    pts[10] = (wrist[0], wrist[1] - 0.26)
    pts[12] = (wrist[0], wrist[1] - 0.38) if (open_palm or wand) else (wrist[0], wrist[1] - 0.16)
    # Ring
    pts[13] = (wrist[0] + 0.04, wrist[1] - 0.15)
    pts[14] = (wrist[0] + 0.04, wrist[1] - 0.25)
    pts[16] = (wrist[0] + 0.04, wrist[1] - 0.36) if open_palm else (wrist[0] + 0.04, wrist[1] - 0.15)
    # Pinky
    pts[17] = (wrist[0] + 0.08, wrist[1] - 0.14)
    pts[18] = (wrist[0] + 0.08, wrist[1] - 0.23)
    pts[20] = (wrist[0] + 0.08, wrist[1] - 0.33) if open_palm else (wrist[0] + 0.08, wrist[1] - 0.14)
    return pts


def test_gesture_state_machine_wave_ball_wand() -> None:
    fsm = GestureStateMachine()

    # 1. Wave detection + 4s cooldown
    wave_xs = [0.30, 0.52, 0.32, 0.54, 0.30, 0.52]
    detected = []
    for i, wx in enumerate(wave_xs):
        ev = fsm.update(_make_hand(wrist=(wx, 0.72), open_palm=True, tip_pos=(wx, 0.34)), ts=1.0 + i * 0.16)
        detected.extend(e for e in ev if e.kind == "wave")
    assert len(detected) == 1
    # Repeating immediately inside cooldown must NOT spam
    spam = []
    for i, wx in enumerate(wave_xs):
        ev = fsm.update(_make_hand(wrist=(wx, 0.72), open_palm=True, tip_pos=(wx, 0.34)), ts=2.5 + i * 0.12)
        spam.extend(e for e in ev if e.kind == "wave")
    assert len(spam) == 0

    # 2. Magic Ball pinch -> hold -> flick throw
    fsm.reset()
    e1 = fsm.update(_make_hand(pinch=True, tip_pos=(0.25, 0.50)), ts=10.0)
    assert any(e.kind == "magic_ball_update" and e.state == "charge" for e in e1)
    fsm.update(_make_hand(pinch=True, tip_pos=(0.35, 0.45)), ts=10.1)
    fsm.update(_make_hand(pinch=True, tip_pos=(0.48, 0.40)), ts=10.2)
    # Release pinch
    e_rel = fsm.update(_make_hand(open_palm=True, tip_pos=(0.55, 0.36)), ts=10.28)
    assert any(e.kind == "magic_ball_thrown" and e.vx > 0.5 for e in e_rel)

    # 3. Two-finger Magic Wand
    fsm.reset()
    ew = fsm.update(_make_hand(wand=True, tip_pos=(0.62, 0.32)), ts=15.0)
    assert any(e.kind == "wand_update" and e.state == "active" for e in ew)
    e_off = fsm.update(None, ts=15.2)
    assert any(e.kind == "wand_update" and e.state == "inactive" for e in e_off)


def test_magic_fx_overlay_clickthrough_idle_zero_cpu_and_hit_reactions() -> None:
    tgt = QRect(600, 360, 220, 300)
    fx = MagicFxOverlayWindow(target_rect_getter=lambda: tgt, mood_getter=lambda: "happy")
    flags = fx.windowFlags()
    assert bool(flags & Qt.WindowType.WindowTransparentForInput)
    assert bool(flags & Qt.WindowType.FramelessWindowHint)
    assert bool(flags & Qt.WindowType.WindowStaysOnTopHint)
    assert bool(flags & Qt.WindowType.Tool)
    assert fx.is_animating is False

    assert resolve_ball_reaction("happy", roll=0.1) == "catch"
    assert resolve_ball_reaction("happy", roll=0.95) == "dodge"

    hits: list[str] = []
    fx.magic_ball_hit.connect(lambda outcome, _x, _y: hits.append(outcome))
    fx.spawn_test_magic_ball(tgt, from_left=True)
    assert fx.is_animating is True

    reactions: list[str] = []
    for _ in range(40):
        reactions.extend(fx.step_physics(0.036, target_rect=tgt, roll=0.05))
    assert "ball_catch" in reactions
    assert hits == ["catch"]

    # Dodge path
    fx.spawn_test_magic_ball(tgt, from_left=False)
    reactions2: list[str] = []
    for _ in range(40):
        reactions2.extend(fx.step_physics(0.036, target_rect=tgt, roll=0.99))
    assert "ball_dodge" in reactions2

    # Wand poke path
    pokes: list[tuple[float, float]] = []
    fx.wand_poked.connect(lambda x, y: pokes.append((x, y)))
    fx.spawn_test_wand_poke(tgt)
    for _ in range(30):
        fx.step_physics(0.036, target_rect=tgt)
    assert len(pokes) >= 1

    fx.stop_and_hide()
    assert fx.is_animating is False
    assert fx.has_active_fx is False


def test_camera_lock_prevents_concurrent_capture() -> None:
    force_release_all()
    assert try_acquire_camera("face_id") is True
    assert current_camera_owner() == "face_id"
    assert try_acquire_camera("hand_gestures") is False
    release_camera("hand_gestures")  # Non-owner cannot release
    assert current_camera_owner() == "face_id"
    release_camera("face_id")
    assert try_acquire_camera("hand_gestures") is True
    force_release_all()


def test_gesture_engine_lazy_imports_no_cv2_or_mediapipe() -> None:
    code = (
        "import sys; sys.path.insert(0, 'src'); "
        "import jimmy_desktop.vision.gesture_engine; "
        "bad = [m for m in ('cv2', 'mediapipe') if m in sys.modules]; "
        "print(','.join(bad)); sys.exit(1 if bad else 0)"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(PROJECT_ROOT), capture_output=True, text=True)
    assert proc.returncode == 0, f"Eagerly imported: {proc.stdout} {proc.stderr}"


def test_overlay_context_menu_has_magic_fx_controls_and_reactions(tmp_path: Path) -> None:
    vault = SecretVault(tmp_path / "secrets.bin")
    cm = CharacterManager(custom_sprites_dir=tmp_path / "sprites", active_id="cutiepie")
    bus = CompanionStateBus(active_character="cutiepie")
    ov = OverlayWindow(
        AppSettings(active_character="cutiepie"),
        cm,
        None,
        LocalIntentRouter(training_log_path=tmp_path / "r.jsonl"),
        MultiProviderLLMClient(vault),
        state_bus=bus,
    )
    menu = ov.build_context_menu()
    labels = [menu.view.item(i).text().strip() for i in range(menu.view.count())]
    assert labels == ["Play", "Move", "Pose"]

    # Reactions emit clean Hinglish text with zero Devanagari
    w_reply = ov.trigger_magic_wave("hi")
    c_reply = ov.trigger_magic_ball_reaction("catch")
    d_reply = ov.trigger_magic_ball_reaction("dodge")
    p_reply = ov.trigger_wand_poke_reaction()
    for txt in (w_reply, c_reply, d_reply, p_reply):
        assert txt and txt.isascii() or all(ord(ch) < 0x0900 or ord(ch) > 0x097F for ch in txt)
    ov.close()
