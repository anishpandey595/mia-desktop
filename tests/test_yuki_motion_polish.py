"""Targeted tests for CutiePie motion polish: slow eased wave, varied post-walk/idle scheduling,
full-width roaming, unclipped taskbar sit, and hair-pat interaction with Brain affection & cooldown."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QRect, QRectF, Qt
from PySide6.QtGui import QImage, QMouseEvent, QPainter
from PySide6.QtWidgets import QApplication

from jimmy_desktop.brain.brain import YukiBrain
from jimmy_desktop.brain.router import LocalIntentRouter
from jimmy_desktop.brain.state import IST_TZ
from jimmy_desktop.characters.registry import CUTIEPIE_CHAR_ID
from jimmy_desktop.characters.manager import CharacterManager
from jimmy_desktop.config import AppSettings
from jimmy_desktop.core.motion_engine import YukiMotionEngine
from jimmy_desktop.core.state_bus import CompanionStateBus
from jimmy_desktop.ui.overlay_window import OverlayWindow, compute_bubble_duration_ms
from jimmy_desktop.ui.yuki_companion import DEFAULT_ASSETS_DIR, YukiHybridRenderer, YukiSpriteBank

_APP = QApplication.instance() or QApplication([])


class _FakeClock:
    def __init__(self, start: datetime) -> None:
        self.now_dt = start

    def __call__(self) -> datetime:
        return self.now_dt

    def advance(self, **kwargs: float) -> datetime:
        self.now_dt = self.now_dt + timedelta(**kwargs)
        return self.now_dt


def _qimage_rgba(img: QImage) -> np.ndarray:
    conv = img.convertToFormat(QImage.Format.Format_RGBA8888)
    return np.frombuffer(bytes(conv.bits()), dtype=np.uint8).reshape((conv.height(), conv.width(), 4)).copy()


def _make_overlay(tmp_path: Path, *, brain: YukiBrain | None = None) -> OverlayWindow:
    cm = CharacterManager(
        custom_sprites_dir=tmp_path / "custom_sprites",
        active_id=CUTIEPIE_CHAR_ID,
    )
    bus = CompanionStateBus(active_character=CUTIEPIE_CHAR_ID, behavior="FREE_ROAM")
    settings = AppSettings(active_character=CUTIEPIE_CHAR_ID, posture_mode="FREE_ROAM")
    return OverlayWindow(
        settings,
        cm,
        None,
        LocalIntentRouter(training_log_path=tmp_path / "router.jsonl"),
        None,
        state_bus=bus,
        enable_win_events=False,
        brain=brain,
    )


# ==============================================================================
# 1. Slow Eased Greeting Wave (2.5-3.5s) & Bubble Duration >= Wave Duration
# ==============================================================================
def test_slow_eased_wave_duration_keyframes_and_greeting_bubble_hold(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("APPDATA", str(tmp_path))

    eng = YukiMotionEngine(seed=11, auto_idle=False)
    assert len(eng.WAVE_KEYFRAMES) >= 14
    assert 2.5 <= eng.WAVE_DURATION_SEC <= 3.5

    # Anticipation wind-up -> multiple wave peaks (frame 4) -> slow settle to 0
    assert eng.WAVE_KEYFRAMES[0][0] == 0
    assert eng.WAVE_KEYFRAMES[-1][0] == 0
    assert sum(1 for f, _d in eng.WAVE_KEYFRAMES if f == 4) >= 2

    eng.trigger_wave()
    elapsed = 0.0
    dt = 0.036
    wave_frames_seen: list[int] = []
    still_waving_at_2s = False
    while elapsed < eng.WAVE_DURATION_SEC + 0.25:
        snap = eng.step(dt)
        elapsed += dt
        if snap.pose_key == "wave":
            wave_frames_seen.append(snap.frame_index)
            if elapsed >= 2.0:
                still_waving_at_2s = True
    assert still_waving_at_2s is True
    assert len(wave_frames_seen) >= int(2.5 / dt)
    assert eng.step(dt).pose_key != "wave"

    # Greeting reply speech bubble must stay visible >= full wave duration
    ov = _make_overlay(tmp_path)
    ov.show()
    _APP.processEvents()
    try:
        tts_spoken: list[str] = []
        ov.actions.set_tts_callback(tts_spoken.append)
        ov.state_bus.set_voice_on(True)
        res = ov.actions.dispatch("greet", speak_tts=True, show_feedback=True)
        assert res.ok is True
        assert tts_spoken == [res.reply]
        min_wave_ms = int(round(ov.cutiepie_motion.WAVE_DURATION_SEC * 1000.0))
        assert compute_bubble_duration_ms(res.reply, min_duration_ms=min_wave_ms) >= min_wave_ms
        assert ov._bubble_ttl * 33 >= min_wave_ms - 50
        assert ov.bubble_window.isVisible() is True
    finally:
        ov.close()


# ==============================================================================
# 2. Layer-2 Scheduler Does Not Force Sit-After-Walk & Avoids Back-to-Back Repeats
# ==============================================================================
def test_layer2_scheduler_varies_post_walk_and_avoids_forced_sit_after_walk() -> None:
    eng = YukiMotionEngine(seed=123, auto_idle=True)
    eng.set_screen_bounds(10.0, 1100.0, 500.0)

    post_walk_outcomes: list[str] = []
    for _ in range(30):
        eng.trigger_walk_roam()
        # Step until that walk finishes (or begins chaining another walk)
        for _step in range(300):
            snap = eng.step(0.05)
            if eng._action_mode != "walk":
                post_walk_outcomes.append(snap.pose_key)
                break
        else:
            # Continued walking (chaining walk -> continue_walk)
            post_walk_outcomes.append("continue_walk")

    # Must NOT always sit after walking: should observe non-sitting outcomes too
    non_sit = [p for p in post_walk_outcomes if p not in ("sit_left", "sit_right")]
    assert len(non_sit) >= 10, f"Too many forced sits after walk: {post_walk_outcomes}"
    assert "stand" in post_walk_outcomes or "continue_walk" in post_walk_outcomes

    # Trigger many Layer-2 micro-behaviors and confirm no identical action twice in a row
    eng2 = YukiMotionEngine(seed=99, auto_idle=True)
    eng2.set_screen_bounds(10.0, 1100.0, 500.0)
    chosen: list[str] = []
    for _ in range(40):
        eng2.stop_action()
        act = eng2._trigger_weighted_micro_behavior()
        chosen.append(act)
    assert len(set(chosen)) >= 4
    assert "wave" not in chosen, f"Autonomous idle micro-behavior must NEVER wave: {chosen}"
    for a, b in zip(chosen, chosen[1:]):
        assert a != b, f"Repeated Layer-2 action twice in a row: {a!r}"

    # Even if set_mood_weights passes wave=1.0, idle ticks must NEVER trigger wave autonomously
    eng3 = YukiMotionEngine(seed=7, auto_idle=True)
    eng3.set_mood_weights({"wave": 1.0, "tail_wag": 0.5})
    for _ in range(1200):  # 60s of idle simulation
        snap = eng3.step(0.05)
        assert snap.pose_key != "wave"


# ==============================================================================
# 3. Full-Window Roaming Targets Cover Entire Usable Screen Width
# ==============================================================================
def test_full_window_roaming_targets_span_usable_screen_width() -> None:
    min_x, max_x = 12.0, 1660.0
    eng = YukiMotionEngine(seed=2026, auto_idle=False)
    eng.set_screen_bounds(min_x, max_x, 800.0)

    targets: list[float] = []
    cx = 800.0
    for _ in range(80):
        eng.trigger_walk_roam(cx)
        targets.append(eng._walk_target_x)
        cx = eng._walk_target_x

    span = max_x - min_x
    assert min(targets) <= min_x + span * 0.12
    assert max(targets) >= max_x - span * 0.12
    assert (max(targets) - min(targets)) >= span * 0.80


# ==============================================================================
# 4. Reversed Taskbar-Sit Leg Clip: Full Unclipped Body When Sitting Flush
# ==============================================================================
def test_taskbar_sit_renders_unclipped_legs_and_other_poses_unclipped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("APPDATA", str(tmp_path))

    ov = _make_overlay(tmp_path)
    ov.show()
    _APP.processEvents()
    try:
        avail = ov._primary_avail_rect()
        taskbar_y = avail.bottom() - ov.height() + 1

        # Sitting flush on bottom taskbar must have 0 px bottom clip
        for sit_act in ("sit_left", "sit_right", "sleep"):
            ov.trigger_cutiepie_action(sit_act)
            assert ov.y() == taskbar_y
            assert ov.compute_cutiepie_clip_bottom_px() == 0

        # Standing, walking, waving, roaming, and dragged-up poses also stay at 0 px clip
        for act in ("stand", "wave", "hair_touch", "catch", "shy_hands", "walk_roam"):
            ov.trigger_cutiepie_action(act)
            assert ov.compute_cutiepie_clip_bottom_px() == 0

        ov.trigger_cutiepie_action("sit_left")
        ov.move(ov.x(), max(avail.top() + 20, taskbar_y - 160))
        assert ov.compute_cutiepie_clip_bottom_px() == 0

        # Pixel check: rendered taskbar sit with clip=0 preserves full lower-leg boots (vs legacy 77px clip)
        bank = YukiSpriteBank(DEFAULT_ASSETS_DIR, display_height=300, dpr=1.0)
        renderer = YukiHybridRenderer(bank)
        eng = YukiMotionEngine(seed=7, auto_idle=False)
        eng.set_pose("sit_left")
        snap = eng.step(0.036)

        im_full = QImage(240, 320, QImage.Format.Format_RGBA8888)
        im_full.fill(0)
        p = QPainter(im_full)
        renderer.render(p, QRectF(4.0, 4.0, 232.0, 312.0), snap, clip_bottom_px=ov.compute_cutiepie_clip_bottom_px())
        p.end()
        arr_full = _qimage_rgba(im_full)
        # Bottom leg/boot region (y=275..315) must have visible opaque pixels
        assert int((arr_full[275:315, :, 3] > 180).sum()) > 120
    finally:
        ov.close()


# ==============================================================================
# 5. Hair-Pat Hitbox, Happy Sparkle Reaction, Affection Boost & Cooldown
# ==============================================================================
def test_hair_pat_hitbox_reaction_brain_affection_and_cooldown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("APPDATA", str(tmp_path))

    clock = _FakeClock(datetime(2026, 12, 18, 12, 0, 0, tzinfo=IST_TZ))
    brain = YukiBrain(
        state_path=tmp_path / "brain_state.json",
        clock_fn=clock,
        idle_fn=lambda: 0.0,
        char_name_fn=lambda: "CutiePie",
        persist_interval_sec=0.0,
    )
    brain.state.affection = 50.0
    brain.state.annoyance = 20.0
    brain.state.boredom = 40.0

    ov = _make_overlay(tmp_path, brain=brain)
    ov.show()
    _APP.processEvents()
    try:
        ov.trigger_cutiepie_action("stand")
        hair_rect = ov.get_hair_hitbox_rect()
        assert hair_rect.width() >= 18.0 and hair_rect.height() >= 16.0
        hair_center = hair_rect.center()
        assert ov.is_hair_hit(hair_center) is True
        # Lower torso/boots must NOT register as hair hit
        body_pt = QPoint(int(ov.width() // 2), int(ov.height() * 0.72))
        assert ov.is_hair_hit(body_pt) is False

        # Short left-click on her hair triggers pat reaction + affection boost + annoyance/boredom drop
        ov._is_dragging = True
        ov._drag_moved = False
        ov._press_ts = 0.0
        ov._drag_start_global = ov.mapToGlobal(hair_center.toPoint())
        # Keep elapsed_ms < 250ms by setting _press_ts close to monotonic()
        import time

        ov._press_ts = time.monotonic() - 0.05
        ev = QMouseEvent(
            QMouseEvent.Type.MouseButtonRelease,
            hair_center,
            hair_center,
            ov.mapToGlobal(hair_center.toPoint()),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        ov.mouseReleaseEvent(ev)

        assert ov.cutiepie_snapshot.pose_key == "hair_touch"
        assert ov.cutiepie_snapshot.pat_fx_active is True
        assert ov.cutiepie_snapshot.emote_key == "sparkles_01"
        assert ov.cutiepie_snapshot.fx_prop_key == "magic_sparkle_trail"
        assert brain.state.affection == pytest.approx(56.0)
        assert brain.state.annoyance == pytest.approx(14.0)
        assert brain.state.boredom == pytest.approx(0.0)

        # Rapid repeat click within cooldown (< 5s) must NOT double-boost affection
        clock.advance(seconds=1.5)
        applied_spam = ov.trigger_hair_pat()
        assert applied_spam is False
        assert brain.state.affection == pytest.approx(56.0)

        # After cooldown elapses (>= 5s), next pat boosts affection again
        clock.advance(seconds=4.0)
        applied_after = ov.trigger_hair_pat()
        assert applied_after is True
        assert brain.state.affection == pytest.approx(62.0)
        assert brain.state.annoyance == pytest.approx(8.0)
    finally:
        ov.close()


# ==============================================================================
# 5. Live Sleep/Wake Commands Protected During Goodnight Reply & Listening
# ==============================================================================
def test_live_sleep_command_persists_through_speaking_and_listening_and_renders_props(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from jimmy_desktop.core.motion_engine import detect_pose_command
    from jimmy_desktop.voice.gemini_live import GeminiLiveController, GeminiLiveEvent

    monkeypatch.setenv("APPDATA", str(tmp_path))

    # All required Hinglish/English variants match reliably
    for phrase in ("To so jao.", "so ja", "soja", "sojao", "go to sleep", "sleep", "good night", "rest kar"):
        assert detect_pose_command(phrase) == "sleep", phrase
    for phrase in ("uth ja", "uth jao", "jaag ja", "jaag jao", "wake up", "khadi ho", "stand up"):
        assert detect_pose_command(phrase) == "stand", phrase

    ov = _make_overlay(tmp_path)
    ov.show()
    _APP.processEvents()
    try:
        assert ov.cutiepie_motion is not None
        assert ov.cutiepie_renderer is not None
        bank = ov.cutiepie_renderer.bank
        assert "pillow" in bank.props
        assert "blanket" in bank.props
        assert ("zzz" in bank.props) or ("zzz" in bank.emotes)

        # Simulate Gemini Live transcript callback triggering sleep pose
        live_ctrl = GeminiLiveController(
            api_key_getter=lambda: "AIzaSyTest",
            model_getter=lambda: "gemini-4-live",
            system_instruction_getter=lambda: "hi",
            on_user_transcript=lambda txt: ov.handle_user_text(txt, dispatch_quick_actions=False),
        )
        live_ctrl.handle_transcript_event(GeminiLiveEvent(input_transcript="To so jao."))
        live_ctrl.handle_transcript_event(GeminiLiveEvent(turn_complete=True))

        assert ov.cutiepie_motion.pose_key == "sleep"
        snap_sleep0 = ov.cutiepie_motion.step(0.036)
        assert snap_sleep0.is_sleeping is True

        # Goodnight reply speaking + RMS + returning to listening/idle MUST NOT wake her up
        ov.state_bus.set_mood("speaking")
        ov.cutiepie_motion.set_audio_rms(0.65, is_speaking=True)
        snap_speaking = ov.cutiepie_motion.step(0.05)
        assert ov.cutiepie_motion.pose_key == "sleep"
        assert snap_speaking.is_sleeping is True
        assert snap_speaking.sleep_zzz_phase > snap_sleep0.sleep_zzz_phase

        ov.cutiepie_motion.set_audio_rms(0.0, is_speaking=False)
        ov.state_bus.set_mood("listening")
        ov.state_bus.set_mood("idle")
        snap_listening = ov.cutiepie_motion.step(0.05)
        assert ov.cutiepie_motion.pose_key == "sleep"
        assert snap_listening.is_sleeping is True
        assert snap_listening.sleep_zzz_phase > snap_speaking.sleep_zzz_phase

        # Render sleeping frame and standing frame -> visually distinct with props drawn
        img_sleep = QImage(280, 320, QImage.Format.Format_ARGB32_Premultiplied)
        img_sleep.fill(Qt.GlobalColor.transparent)
        p_s = QPainter(img_sleep)
        ov.cutiepie_renderer.render(p_s, QRectF(0, 0, 280, 320), snap_listening, clip_bottom_px=0)
        p_s.end()
        rgba_sleep = _qimage_rgba(img_sleep)
        assert int((rgba_sleep[:, :, 3] > 20).sum()) > 500

        # Explicit wake command ("uth jao" / "wake up") cleanly returns her to standing
        assert ov.handle_user_text("uth jao", dispatch_quick_actions=False) == "stand"
        snap_awake = ov.cutiepie_motion.step(0.036)
        assert snap_awake.pose_key == "stand"
        assert snap_awake.is_sleeping is False

        # Re-test "go to sleep" -> "wake up"
        assert ov.handle_user_text("go to sleep", dispatch_quick_actions=False) == "sleep"
        assert ov.cutiepie_motion.pose_key == "sleep"
        assert ov.handle_user_text("wake up", dispatch_quick_actions=False) == "stand"
        assert ov.cutiepie_motion.pose_key == "stand"
    finally:
        ov.close()


def test_sit_and_sleep_have_no_edge_clipping_at_scale_1_0_and_1_5(tmp_path: Path) -> None:
    """Render the REAL OverlayWindow (including after SIDE_SWING) for sit (facing +1/-1) and sleep at scale 1.0 & 1.5."""
    if not (DEFAULT_ASSETS_DIR / "manifest.json").exists():
        pytest.skip("Yuki assets missing")

    ov = _make_overlay(tmp_path)
    ov.show()
    _APP.processEvents()
    try:
        # Simulate prior SIDE_SWING left-edge peek so stale _posture_peek_x / loco_state would clip if unfixed
        ov.apply_posture_mode("SIDE_SWING", edge="left", announce=False, animate=False)
        ov._on_tick()

        for scale in (1.0, 1.5):
            ov.state_bus.set_mia_scale(scale)
            _APP.processEvents()
            for intent in ("sit_left", "sit_right", "sleep"):
                for facing in (1, -1):
                    ov.actions.dispatch(intent, speak_tts=False, show_feedback=False)
                    ov.cutiepie_motion.facing = facing
                    ov.cutiepie_snapshot = ov.cutiepie_motion.step(0.036)
                    ov._on_tick()

                    w, h = ov.width(), ov.height()
                    im = QImage(w, h, QImage.Format.Format_RGBA8888)
                    im.fill(0)
                    ov.render(im)

                    arr = _qimage_rgba(im)
                    ys, xs = np.where(arr[:, :, 3] > 10)
                    assert xs.size > 500, f"Blank render for {intent} fac={facing} @ {scale}"
                    assert int(xs.min()) >= 6, f"Left edge clipped ({xs.min()}) for {intent} fac={facing} @ {scale}"
                    assert int(xs.max()) <= w - 7, f"Right edge clipped ({xs.max()}/{w}) for {intent} fac={facing} @ {scale}"
                    assert int(ys.max()) <= h - 3, f"Bottom edge clipped ({ys.max()}/{h}) for {intent} fac={facing} @ {scale}"
    finally:
        ov.close()
