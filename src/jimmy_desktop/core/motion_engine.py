"""Lightweight 3-Layer Organic Motion Engine for CutiePie / Yuki 2D Desktop Companion.

Architecture:
- Layer 1 (Triggered Actions): wave_hi / wave_bye, walk_left / walk_right, sleep,
  sit_left, sit_right, stand, hair_touch, catch, shy_hands, sit_glance, plus
  voice/chat text triggers (`trigger_for_text`) and live RMS lip-sync (`set_audio_rms`)
  + mood expressions (`set_mood`).
- Layer 2 (Random Idle Life Engine): enabled (`auto_idle_life = True`) by default;
  natural random blinking (3-6s + 14% double-blink), continuous ease-in-out breathing
  (1-2% vertical scale), and weighted autonomous micro-behaviors every 15-45s
  (tail wag burst, hair touch, side switch, stand/sit transition, taskbar walk roam,
  and occasional cheerful wave).
- Layer 3 (Procedural Spring Physics): damped harmonic spring rotation on the isolated tail
  layer anchored at Yuki's hip + secondary body squash/tilt on drags and pokes.

Designed for low-end laptops (Intel i3-5005U): pure math, zero allocations per frame,
and capped at 24-30 FPS (default 28 FPS).
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass
from typing import Any

SITTING_POSES: frozenset[str] = frozenset({"sit_left", "sit_right", "sleep"})
FULL_LEG_POSES: frozenset[str] = frozenset(
    {"stand", "walk", "wave", "hair_touch", "catch", "shy_hands", "sit_glance"}
)

_RE_SLEEP = re.compile(
    r"\b(good\s*night|goodnight|so\s*jao?|sojao?|go\s+to\s+sleep|sleep|neend|nap|rest\s*karo?)\b",
    re.IGNORECASE,
)
_RE_WAVE = re.compile(r"\b(hi|hello|hey|namaste|namaskar|bye|goodbye|good\s*bye|tata|see\s*ya|wave)\b", re.IGNORECASE)
_RE_WALK = re.compile(r"\b(chal|chalo|walk|ghoom|ghoomo|roam|tahal|stroll)\b", re.IGNORECASE)
_RE_STAND = re.compile(
    r"\b(khadi\s*ho|khade\s*ho|stand|stand\s*up|uth\s*jao?|utho|jaag\s*jao?|jag\s*jao?|wake\s*up)\b",
    re.IGNORECASE,
)
_RE_SIT = re.compile(r"\b(baith|baitho|baith\s*jao?|sit|sit\s*down|perch)\b", re.IGNORECASE)

_VOICE_HUD_MOODS: frozenset[str] = frozenset({"idle", "speaking", "listening", "thinking"})


def detect_pose_command(text: str) -> str | None:
    """Return explicit pose command ('sleep' | 'walk' | 'stand' | 'sit_left' | 'sit_right' | 'wave') or None."""
    raw = (text or "").strip()
    if not raw:
        return None
    if _RE_SLEEP.search(raw):
        return "sleep"
    if _RE_WALK.search(raw):
        return "walk"
    if _RE_STAND.search(raw):
        return "stand"
    if _RE_SIT.search(raw):
        return "sit_right" if re.search(r"\bright\b", raw, re.IGNORECASE) else "sit_left"
    if _RE_WAVE.search(raw):
        return "wave"
    return None


def _clamp_finite(val: float, lo: float, hi: float, default: float = 0.0) -> float:
    try:
        f = float(val)
    except Exception:
        return default
    if not math.isfinite(f):
        return default
    return max(lo, min(hi, f))


@dataclass
class Spring1D:
    """Damped harmonic oscillator x'' = -k*(x - target) - c*x' with substep stability."""

    x: float = 0.0
    v: float = 0.0
    stiffness: float = 150.0
    damping: float = 11.0

    def impulse(self, dv: float) -> None:
        self.v += _clamp_finite(dv, -2000.0, 2000.0, 0.0)

    def step(self, dt: float, target: float = 0.0) -> float:
        dt = max(0.001, min(0.1, _clamp_finite(dt, 0.001, 0.1, 0.036)))
        target = _clamp_finite(target, -180.0, 180.0, 0.0)
        substeps = max(1, int(math.ceil(dt / 0.01)))
        h = dt / float(substeps)
        k = max(1.0, float(self.stiffness))
        c = max(0.5, float(self.damping))
        for _ in range(substeps):
            a = -k * (self.x - target) - c * self.v
            self.v += a * h
            self.x += self.v * h
        return self.x


def get_hair_hitbox_norm(pose_key: str, eye_meta: dict[str, Any] | None = None) -> tuple[float, float, float, float]:
    """Return normalized (x0, y0, x1, y1) hair/crown hit-region in sprite [0..1] coordinates for a pose."""
    pk = (pose_key or "stand").strip().lower()
    if pk == "sleep":
        return (0.24, 0.14, 0.62, 0.34)
    if eye_meta and isinstance(eye_meta.get("center_norm"), (list, tuple)) and len(eye_meta["center_norm"]) >= 2:
        cx = float(eye_meta["center_norm"][0])
        cy = float(eye_meta["center_norm"][1])
        return (
            max(0.05, cx - 0.18),
            max(0.01, cy - 0.16),
            min(0.95, cx + 0.18),
            max(0.09, cy - 0.01),
        )
    if pk in ("wave", "walk"):
        return (0.32, 0.02, 0.68, 0.18)
    return (0.32, 0.02, 0.68, 0.18)


@dataclass(frozen=True)
class YukiMotionSnapshot:
    """Immutable per-tick state consumed by YukiHybridRenderer.render."""

    pose_key: str               # "stand" | "sit_left" | "sit_right" | "sleep" | "wave" | "walk" | "hair_touch" | "catch" | "shy_hands" | "sit_glance"
    idle_anchor_pose: str       # "stand" | "sit_left" | "sit_right"
    frame_index: int            # 0..4 for wave, 0..5 for walk, 0 otherwise
    facing: int                 # +1 (right) or -1 (left)
    pos_dx: float               # horizontal translation delta (px) for this tick
    is_blinking: bool
    blink_amount: float         # 0.0 (open) .. 1.0 (closed)
    breath_scale_y: float       # ~1.000 .. 1.018
    breath_offset_y: float      # subtle vertical float (px)
    tail_angle_deg: float       # hip-pivoted spring rotation (deg)
    tail_variant: str           # "tail_01" .. "tail_05"
    body_squash_x: float
    body_squash_y: float
    body_tilt_deg: float
    sleep_zzz_phase: float      # 0.0 .. 1.0 floating Zzz cycle
    auto_idle_enabled: bool
    is_sleeping: bool
    mood: str = "idle"
    eye_key: str = "normal"     # "normal" | "sleepy" | "closed" | "happy" | "wink" | "surprised"
    mouth_key: str = "smile"    # "smile" | "open_small" | "yawn" | "happy" | "pout" | "surprised"
    mouth_open: float = 0.0     # 0.0 .. 1.0 smoothed lip-sync envelope
    emote_key: str | None = None
    is_sitting_pose: bool = False
    requires_full_legs: bool = True
    pat_fx_active: bool = False
    fx_prop_key: str | None = None


class YukiMotionEngine:
    """Drives all 3 animation layers cleanly at 24-30 FPS."""

    TARGET_FPS = 28
    TICK_MS = 36  # ~27.8 FPS

    BLINK_MIN_SEC = 3.0
    BLINK_MAX_SEC = 6.0
    BLINK_DURATION_SEC = 0.14
    DOUBLE_BLINK_PROB = 0.14
    DOUBLE_BLINK_GAP_SEC = 0.09

    BREATH_PERIOD_AWAKE_SEC = 3.8
    BREATH_AMP_AWAKE = 0.014
    BREATH_PERIOD_SLEEP_SEC = 5.2
    BREATH_AMP_SLEEP = 0.018

    MICRO_MIN_SEC = 15.0
    MICRO_MAX_SEC = 45.0

    # Eased anticipation -> 3 waves with holds -> slow settle (~3.20 s total)
    WAVE_KEYFRAMES: tuple[tuple[int, float], ...] = (
        (0, 0.20),
        (1, 0.24),
        (2, 0.20),
        (3, 0.16),
        (4, 0.22),
        (3, 0.16),
        (2, 0.14),
        (3, 0.16),
        (4, 0.24),
        (3, 0.16),
        (2, 0.14),
        (3, 0.16),
        (4, 0.24),
        (3, 0.18),
        (2, 0.18),
        (1, 0.22),
        (0, 0.20),
    )
    WAVE_SEQUENCE = tuple(frame for frame, _dur in WAVE_KEYFRAMES)
    WAVE_DURATION_SEC = round(sum(dur for _frame, dur in WAVE_KEYFRAMES), 3)
    WAVE_FRAME_SEC = WAVE_DURATION_SEC / float(len(WAVE_KEYFRAMES))
    WALK_FRAME_SEC = 0.105
    WALK_SPEED_PX_PER_SEC = 115.0

    LIP_ATTACK_TAU_SEC = 0.030
    LIP_RELEASE_TAU_SEC = 0.085

    def __init__(
        self,
        *,
        seed: int | None = None,
        auto_idle: bool = True,
        auto_idle_life: bool | None = None,
    ) -> None:
        self._rng = random.Random(seed)
        enabled = auto_idle if auto_idle_life is None else bool(auto_idle_life)
        self.auto_idle_enabled = bool(enabled)
        self._active = True

        # Base / active pose state
        self._idle_pose = "sit_left"     # "sit_left" | "sit_right" | "stand"
        self._pose_key = "sit_left"
        self._facing = -1
        self._is_dragging = False

        # Triggered action timers
        self._action_mode: str | None = None  # None | "wave" | "walk" | "hold_idle"
        self._action_elapsed = 0.0
        self._action_duration = 0.0
        self._return_pose = "sit_left"
        self._walk_return_pose_explicit: str | None = None
        self._walk_current_x = 0.0
        self._walk_target_x = 0.0
        self._walk_stride_accum = 0.0
        self._walk_dx_accum = 0.0
        self._pat_fx_remaining = 0.0
        self._last_idle_action: str = ""

        # Mood & real-time lip-sync state
        self._mood = "idle"
        self._audio_rms = 0.0
        self._mouth_env = 0.0
        self._is_speaking = False

        # Layer 2: Blinking
        self._elapsed = 0.0
        self._blink_timer = self._rng.uniform(self.BLINK_MIN_SEC, self.BLINK_MAX_SEC)
        self._blink_phase = "open"  # "open" | "closed1" | "gap" | "closed2"
        self._blink_phase_t = 0.0
        self._pending_double_blink = False

        # Layer 2: Weighted micro-behavior scheduler (15-45s; calm idle only — NEVER autonomous wave)
        self._micro_timer = self._rng.uniform(self.MICRO_MIN_SEC, self.MICRO_MAX_SEC)
        self._micro_weights: dict[str, float] = {
            "tail_wag": 0.35,
            "side_switch": 0.18,
            "stand_sit": 0.16,
            "walk": 0.19,
            "interval_scale": 1.0,
        }

        # Layer 3: Procedural springs
        self.tail_spring = Spring1D(stiffness=145.0, damping=10.5)
        self.squash_spring = Spring1D(stiffness=220.0, damping=15.0)
        self.tilt_spring = Spring1D(stiffness=160.0, damping=14.0)
        self._tail_variant = "tail_01"

        # Tail wag burst state (2-4 wags then relaxes)
        self._wag_burst_left = 0
        self._wag_burst_timer = 0.0
        self._wag_dir = 1.0

        # Sleep Zzz animation phase & explicit manual sleep lock
        self._zzz_phase = 0.25
        self._manual_sleep_locked = False

        # Screen work-area bounds for autonomous taskbar walks
        self._screen_min_x = 24.0
        self._screen_max_x = 1200.0
        self._current_screen_x = 800.0

        self._last_snapshot: YukiMotionSnapshot | None = None

    # ------------------------------------------------------------------
    # Properties & Configuration
    # ------------------------------------------------------------------

    @property
    def auto_idle_life(self) -> bool:
        return self.auto_idle_enabled

    @auto_idle_life.setter
    def auto_idle_life(self, value: bool) -> None:
        self.set_auto_idle(bool(value))

    @property
    def is_active(self) -> bool:
        return self._active

    @property
    def pose_key(self) -> str:
        return self._pose_key

    @property
    def mood(self) -> str:
        return self._mood

    @property
    def manual_sleep_locked(self) -> bool:
        return self._manual_sleep_locked

    def enter_locked_sleep(self) -> None:
        """Enter explicit user-requested sleep and lock against Layer-2 auto-idle & transient mood wakeups."""
        self._is_speaking = False
        self._audio_rms = 0.0
        self._mouth_env = 0.0
        self.set_pose("sleep")
        self._manual_sleep_locked = True
        self._mood = "sleepy"

    def wake_from_sleep(self, pose: str = "stand") -> None:
        """Explicitly release manual sleep lock and wake Mia into an awake pose."""
        self._manual_sleep_locked = False
        self._mood = "idle"
        target_pose = pose if pose in ("stand", "sit_left", "sit_right") else "stand"
        self.set_pose(target_pose)

    def set_active(self, active: bool) -> None:
        self._active = bool(active)
        if not self._active:
            self._walk_dx_accum = 0.0

    def pause(self) -> None:
        self.set_active(False)

    def resume(self) -> None:
        self.set_active(True)

    def set_screen_bounds(self, min_x: float, max_x: float, current_x: float) -> None:
        self._screen_min_x = float(min_x)
        self._screen_max_x = max(float(min_x) + 40.0, float(max_x))
        self._current_screen_x = float(current_x)

    def set_auto_idle(self, enabled: bool) -> None:
        self.auto_idle_enabled = bool(enabled)
        if self.auto_idle_enabled:
            self._micro_timer = self._rng.uniform(self.MICRO_MIN_SEC, self.MICRO_MAX_SEC)

    def set_tail_variant(self, tail_id: str) -> None:
        if tail_id in ("tail_01", "tail_02", "tail_03", "tail_04", "tail_05"):
            self._tail_variant = tail_id

    def set_audio_rms(self, rms: float, *, is_speaking: bool | None = None) -> None:
        """Drive real-time lip-sync from TTS audio RMS in [0.0, 1.0]."""
        self._audio_rms = _clamp_finite(rms, 0.0, 1.0, 0.0)
        if is_speaking is not None:
            self._is_speaking = bool(is_speaking)

    def set_mood(self, mood: str) -> None:
        """Apply mood expression (`idle`/`speaking`/`annoyed`/`sleepy`/`sad`/`thinking`/`happy`/`listening`/`playful`/`bored`)."""
        norm = (mood or "idle").strip().lower()
        if norm == "neutral":
            norm = "idle"
        if norm not in ("idle", "speaking", "annoyed", "sleepy", "sad", "thinking", "happy", "listening", "blink", "playful", "bored"):
            norm = "idle"
        prev = self._mood
        if norm == "speaking":
            self._is_speaking = True
        elif prev == "speaking":
            self._is_speaking = False

        # Protect explicit manual sleep lock from ALL transient/ambient mood changes.
        if self._manual_sleep_locked and norm != "sleepy":
            return

        # Protect explicit/active sleep pose from being overwritten by live voice HUD transitions.
        if self._pose_key == "sleep" and norm in _VOICE_HUD_MOODS:
            return

        self._mood = norm
        if norm == "sleepy":
            if self._pose_key != "sleep" and self._action_mode is None:
                self.set_pose("sleep")
        elif prev == "sleepy" and self._pose_key == "sleep" and norm != "sleepy":
            self.set_pose(self._idle_pose)
        elif norm in ("happy", "playful") and prev not in ("happy", "playful"):
            self.trigger_tail_wag(bursts=2)
        elif norm == "blink":
            self._blink_phase = "closed1"
            self._blink_phase_t = 0.0

    def set_mood_weights(self, weights: dict[str, float] | None) -> None:
        """Reweight Layer-2 autonomous micro-behaviors from YukiBrain mood state."""
        if not weights:
            return
        updated = dict(self._micro_weights)
        for k in ("tail_wag", "side_switch", "stand_sit", "walk", "interval_scale"):
            if k in weights:
                updated[k] = max(0.0, float(weights[k]))
        updated.pop("wave", None)
        self._micro_weights = updated

    def stop_action(self) -> None:
        """Immediately halt any active walk/wave/hold action and settle into current idle pose."""
        self._action_mode = None
        self._walk_dx_accum = 0.0
        if self._pose_key in ("walk", "wave", "hair_touch", "catch", "shy_hands", "sit_glance"):
            self._pose_key = self._idle_pose
        self._reset_micro_timer()

    def trigger_for_text(self, text: str) -> str | None:
        """Trigger gestures/poses naturally from incoming user voice/chat text."""
        cmd = detect_pose_command(text)
        if cmd is None:
            return None
        if cmd == "sleep":
            self.set_mood("sleepy")
            self.set_pose("sleep")
            return "sleep"
        if self._mood == "sleepy":
            self._mood = "idle"
        if cmd == "walk":
            self.trigger_walk_roam(self._current_screen_x)
            return "walk"
        if cmd in ("stand", "sit_left", "sit_right"):
            self.set_pose(cmd)
            return cmd
        if cmd == "wave":
            self.trigger_wave()
            return "wave"
        return None

    # ------------------------------------------------------------------
    # Walk Displacement & Edge Turn-Around
    # ------------------------------------------------------------------

    def consume_walk_dx(self) -> float:
        """Return and clear accumulated horizontal walk delta (px) for OverlayWindow.move()."""
        dx = self._walk_dx_accum
        self._walk_dx_accum = 0.0
        return dx

    def handle_screen_edge_clamp(self, actual_x: float, min_x: float, max_x: float) -> bool:
        """Sync actual clamped X; if walking into a screen edge, flip direction cleanly."""
        self._screen_min_x = float(min_x)
        self._screen_max_x = max(float(min_x) + 40.0, float(max_x))
        self._current_screen_x = float(actual_x)
        if self._action_mode != "walk":
            return False
        self._walk_current_x = float(actual_x)
        hit_left = actual_x <= self._screen_min_x + 1.5 and self._facing < 0
        hit_right = actual_x >= self._screen_max_x - 1.5 and self._facing > 0
        if hit_left or hit_right:
            new_dir = 1.0 if hit_left else -1.0
            span = self._screen_max_x - self._screen_min_x
            dist = self._rng.uniform(max(120.0, span * 0.25), max(160.0, span * 0.75))
            self._facing = int(new_dir)
            self._walk_target_x = max(
                self._screen_min_x,
                min(self._screen_max_x, actual_x + new_dir * dist),
            )
            return True
        return False

    # ------------------------------------------------------------------
    # Layer 1 Triggers
    # ------------------------------------------------------------------

    def set_pose(self, pose: str, *, hold_sec: float | None = None) -> None:
        norm = pose.strip().lower()
        self._action_mode = None
        self._walk_dx_accum = 0.0
        if norm in ("stand", "sit_left", "sit_right"):
            self._manual_sleep_locked = False
            self._idle_pose = norm
            self._pose_key = norm
            self._facing = 1 if norm == "sit_right" else -1
            if self._mood == "sleepy":
                self._mood = "idle"
            self.squash_spring.impulse(-0.65)
            self.tail_spring.impulse(self._rng.choice([-45.0, 45.0]))
        elif norm == "sleep":
            self._pose_key = "sleep"
            self._mood = "sleepy"
            self._facing = -1
            self._wag_burst_left = 0
            self._zzz_phase = 0.25
            self.squash_spring.impulse(-0.4)
        elif norm in ("hair_touch", "catch", "shy_hands", "sit_glance"):
            self._pose_key = norm
            self._action_mode = "hold_idle"
            self._action_elapsed = 0.0
            self._action_duration = float(hold_sec if hold_sec is not None else 2.8)
            self._return_pose = self._idle_pose
            self.squash_spring.impulse(-0.45)
            self.tail_spring.impulse(35.0)
        self._reset_micro_timer()

    def trigger_wave(self, *, return_pose: str | None = None) -> None:
        self._manual_sleep_locked = False
        if self._pose_key == "sleep":
            self._idle_pose = "sit_left"
        self._return_pose = return_pose or self._idle_pose
        self._pose_key = "wave"
        self._action_mode = "wave"
        self._action_elapsed = 0.0
        self._action_duration = self.WAVE_DURATION_SEC
        self._walk_dx_accum = 0.0
        self.trigger_tail_wag(bursts=3)
        self._reset_micro_timer()

    def trigger_walk(self, target_x: float, current_x: float, *, return_pose: str | None = None) -> None:
        clamped_target = max(self._screen_min_x, min(self._screen_max_x, float(target_x)))
        dx = clamped_target - float(current_x)
        if abs(dx) < 8.0:
            # If already near that edge, bounce toward the opposite side
            mid = 0.5 * (self._screen_min_x + self._screen_max_x)
            clamped_target = mid
            dx = clamped_target - float(current_x)
            if abs(dx) < 8.0:
                return
        self._current_screen_x = float(current_x)
        self._walk_current_x = float(current_x)
        self._walk_target_x = clamped_target
        self._walk_return_pose_explicit = return_pose
        self._return_pose = return_pose or "stand"
        self._pose_key = "walk"
        self._action_mode = "walk"
        self._action_elapsed = 0.0
        self._walk_stride_accum = 0.0
        self._walk_dx_accum = 0.0
        self._facing = 1 if self._walk_target_x >= self._walk_current_x else -1
        self._reset_micro_timer()

    def trigger_walk_roam(self, current_x: float | None = None) -> None:
        """Pick a spontaneous destination across the full usable primary-screen width."""
        cx = self._current_screen_x if current_x is None else float(current_x)
        min_x = self._screen_min_x
        max_x = self._screen_max_x
        span = max_x - min_x
        if span < 40.0:
            return
        min_step = min(90.0, span * 0.22)
        left_span = max(0.0, (cx - min_step) - min_x)
        right_span = max(0.0, max_x - (cx + min_step))
        total_span = left_span + right_span
        if total_span <= 1.0:
            target = min_x if abs(cx - max_x) < abs(cx - min_x) else max_x
        else:
            pick = self._rng.uniform(0.0, total_span)
            if pick < left_span:
                target = min_x + pick
            else:
                target = (cx + min_step) + (pick - left_span)
        self.trigger_walk(target, cx, return_pose=None)

    def trigger_tail_wag(self, bursts: int | None = None) -> None:
        count = int(bursts if bursts is not None else self._rng.randint(2, 4))
        self._wag_burst_left = max(1, count)
        self._wag_burst_timer = 0.0
        self._wag_dir = 1.0
        self.tail_spring.impulse(120.0)

    def on_hair_pat(self, *, duration_sec: float = 2.6) -> None:
        """React happily when the user pats CutiePie's hair (hair_touch pose + sparkle FX + tail wag)."""
        if self._pose_key == "sleep":
            self._idle_pose = "sit_left"
        self._pat_fx_remaining = max(1.2, float(duration_sec))
        self.set_pose("hair_touch", hold_sec=self._pat_fx_remaining)
        self.squash_spring.impulse(-0.55)
        self.tilt_spring.impulse(self._rng.choice([-18.0, 18.0]))
        self.trigger_tail_wag(bursts=3)

    def on_poke(self) -> None:
        """React organically when the user clicks/pokes CutiePie."""
        self.squash_spring.impulse(-1.4)
        self.tilt_spring.impulse(self._rng.choice([-35.0, 35.0]))
        if self._pose_key == "sleep":
            self.set_pose("sit_left")
            self.trigger_tail_wag(bursts=2)
            return
        self.trigger_tail_wag(bursts=3)
        if self._action_mode is None and self._rng.random() < 0.35:
            self.set_pose("shy_hands", hold_sec=2.2)

    def on_drag_start(self) -> None:
        self._is_dragging = True
        self._walk_dx_accum = 0.0
        if self._action_mode == "walk":
            self._action_mode = None
            self._pose_key = self._idle_pose

    def on_drag_delta(self, dx: float, dy: float) -> None:
        self.tail_spring.impulse(-float(dx) * 3.8 + float(dy) * 1.2)
        self.tilt_spring.impulse(max(-40.0, min(40.0, -float(dx) * 1.4)))

    def on_drag_end(self) -> None:
        self._is_dragging = False
        self.squash_spring.impulse(-1.1)
        self.tail_spring.impulse(65.0)

    def _reset_micro_timer(self) -> None:
        scale = max(0.4, min(2.5, float(self._micro_weights.get("interval_scale", 1.0))))
        self._micro_timer = self._rng.uniform(self.MICRO_MIN_SEC * scale, self.MICRO_MAX_SEC * scale)

    def _resolve_expression(self, mouth_open: float) -> tuple[str, str, str | None]:
        """Map mood + lip-sync envelope -> (eye_key, mouth_key, emote_key)."""
        mood = self._mood
        if self._pose_key == "sleep" or mood == "sleepy":
            eye_key = "closed" if self._pose_key == "sleep" else "sleepy"
            emote_key = "zzz"
        elif mood in ("sad", "bored"):
            eye_key = "sleepy"
            emote_key = "sweat" if mood == "sad" else None
        elif mood in ("happy", "playful"):
            eye_key = "happy"
            emote_key = "sparkles_01"
        elif mood == "annoyed":
            eye_key = "sleepy"
            emote_key = "sweat"
        elif mood == "thinking":
            eye_key = "normal"
            emote_key = "sparkles_02"
        else:
            eye_key = "normal"
            emote_key = None

        # Real-time lip-sync mouth overrides idle mouth whenever RMS/speaking is active
        if mouth_open >= 0.62:
            mouth_key = "surprised"
        elif mouth_open >= 0.30:
            mouth_key = "happy"
        elif mouth_open >= 0.08:
            mouth_key = "open_small"
        elif mood in ("annoyed", "sad"):
            mouth_key = "pout"
        elif mood == "sleepy":
            mouth_key = "yawn"
        elif mood in ("happy", "playful"):
            mouth_key = "happy"
        else:
            mouth_key = "smile"

        if self._pat_fx_remaining > 0.0 and not self._pose_key == "sleep":
            eye_key = "happy"
            emote_key = "sparkles_01"
            mouth_key = "happy" if mouth_open < 0.08 else mouth_key

        return eye_key, mouth_key, emote_key

    # ------------------------------------------------------------------
    # Per-Tick Step
    # ------------------------------------------------------------------

    def step(self, dt: float) -> YukiMotionSnapshot:
        if not self._active and self._last_snapshot is not None:
            return self._last_snapshot

        dt = max(0.001, min(0.1, _clamp_finite(dt, 0.001, 0.1, 0.036)))
        self._elapsed += dt
        if self._pat_fx_remaining > 0.0:
            self._pat_fx_remaining = max(0.0, self._pat_fx_remaining - dt)

        pos_dx = 0.0
        frame_idx = 0
        wave_bob_y = 0.0

        # 1. Layer 1 Action Progression
        if self._action_mode == "wave":
            self._action_elapsed += dt
            if self._action_elapsed >= self._action_duration:
                self._action_mode = None
                self._pose_key = self._return_pose
                frame_idx = 0
            else:
                acc_t = 0.0
                frame_idx = self.WAVE_KEYFRAMES[-1][0]
                for kf_idx, kf_dur in self.WAVE_KEYFRAMES:
                    acc_t += kf_dur
                    if self._action_elapsed < acc_t:
                        frame_idx = kf_idx
                        break
                u_wave = max(0.0, min(1.0, self._action_elapsed / max(0.05, self._action_duration)))
                # Smooth ease-in-out anticipation-hold-return envelope
                ease_env = math.sin(math.pi * u_wave) ** 1.4
                wave_bob_y = -2.0 * ease_env

        elif self._action_mode == "walk":
            self._action_elapsed += dt
            remaining = self._walk_target_x - self._walk_current_x
            step_dist = self.WALK_SPEED_PX_PER_SEC * dt
            if abs(remaining) <= step_dist:
                walk_dir = 1.0 if remaining >= 0 else -1.0
                pos_dx = remaining
                self._walk_current_x = self._walk_target_x
                self._current_screen_x = self._walk_target_x
                self._walk_dx_accum += pos_dx
                self._action_mode = None
                self.squash_spring.impulse(-0.6)
                self.trigger_tail_wag(bursts=2)
                if self._walk_return_pose_explicit is not None:
                    self._idle_pose = self._walk_return_pose_explicit
                    self._pose_key = self._walk_return_pose_explicit
                    self._walk_return_pose_explicit = None
                else:
                    self._pick_post_walk_action(walk_dir)
            else:
                dir_sign = 1.0 if remaining > 0 else -1.0
                pos_dx = dir_sign * step_dist
                self._walk_current_x += pos_dx
                self._current_screen_x = self._walk_current_x
                self._walk_dx_accum += pos_dx
                self._facing = int(dir_sign)
                frame_idx = int(self._action_elapsed / self.WALK_FRAME_SEC) % 6
                self._walk_stride_accum += dt
                if self._walk_stride_accum >= self.WALK_FRAME_SEC * 3:
                    self._walk_stride_accum = 0.0
                    self.tail_spring.impulse(35.0 * dir_sign)

        elif self._action_mode == "hold_idle":
            self._action_elapsed += dt
            if self._action_elapsed >= self._action_duration:
                self._action_mode = None
                self._pose_key = self._return_pose

        # 2. Layer 2: Natural Blinking (paused while sleeping)
        blink_amount = 0.0
        if self._pose_key == "sleep":
            self._blink_phase = "open"
        else:
            if self._blink_phase == "open":
                self._blink_timer -= dt
                if self._blink_timer <= 0.0:
                    self._blink_phase = "closed1"
                    self._blink_phase_t = 0.0
                    self._pending_double_blink = self._rng.random() < self.DOUBLE_BLINK_PROB
            elif self._blink_phase == "closed1":
                self._blink_phase_t += dt
                blink_amount = 1.0
                if self._blink_phase_t >= self.BLINK_DURATION_SEC:
                    if self._pending_double_blink:
                        self._blink_phase = "gap"
                        self._blink_phase_t = 0.0
                    else:
                        self._blink_phase = "open"
                        self._blink_timer = self._rng.uniform(self.BLINK_MIN_SEC, self.BLINK_MAX_SEC)
            elif self._blink_phase == "gap":
                self._blink_phase_t += dt
                if self._blink_phase_t >= self.DOUBLE_BLINK_GAP_SEC:
                    self._blink_phase = "closed2"
                    self._blink_phase_t = 0.0
            elif self._blink_phase == "closed2":
                self._blink_phase_t += dt
                blink_amount = 1.0
                if self._blink_phase_t >= self.BLINK_DURATION_SEC:
                    self._blink_phase = "open"
                    self._blink_timer = self._rng.uniform(self.BLINK_MIN_SEC, self.BLINK_MAX_SEC)

        # 3. Layer 2: Real-Time Lip-Sync Envelope
        target_rms = self._audio_rms
        if target_rms <= 0.01 and self._is_speaking:
            # Gentle fallback speech cadence when speaking flag is true without RMS ticks
            target_rms = 0.30 + 0.28 * abs(math.sin(self._elapsed * 11.0))
        tau = self.LIP_ATTACK_TAU_SEC if target_rms > self._mouth_env else self.LIP_RELEASE_TAU_SEC
        alpha_env = 1.0 - math.exp(-dt / max(0.005, tau))
        self._mouth_env = _clamp_finite(
            self._mouth_env + (target_rms - self._mouth_env) * alpha_env,
            0.0,
            1.0,
            0.0,
        )

        # 4. Layer 2: Continuous Breathing
        if self._manual_sleep_locked:
            self._pose_key = "sleep"
            self._action_mode = None
            self._walk_dx_accum = 0.0
        is_sleep = self._pose_key == "sleep" or self._manual_sleep_locked
        b_period = self.BREATH_PERIOD_SLEEP_SEC if is_sleep else self.BREATH_PERIOD_AWAKE_SEC
        b_amp = self.BREATH_AMP_SLEEP if is_sleep else self.BREATH_AMP_AWAKE
        breath_wave = 0.5 * (1.0 - math.cos(2.0 * math.pi * (self._elapsed / b_period)))
        breath_scale_y = 1.0 + b_amp * breath_wave
        breath_offset_y = -1.2 * breath_wave + wave_bob_y

        if is_sleep or self._mood == "sleepy":
            self._zzz_phase = (self._zzz_phase + dt * 0.35) % 1.0

        # 5. Layer 2: Weighted Random Micro-Behaviors (15-45s while awake & idle; NEVER when manual_sleep_locked)
        if (
            self.auto_idle_enabled
            and not is_sleep
            and not self._manual_sleep_locked
            and not self._is_dragging
            and self._action_mode is None
            and not self._is_speaking
        ):
            self._micro_timer -= dt
            if self._micro_timer <= 0.0:
                self._trigger_weighted_micro_behavior()
                self._reset_micro_timer()

        # 6. Layer 3: Procedural Spring Physics (Tail + Squash + Tilt)
        if self._wag_burst_left > 0:
            self._wag_burst_timer -= dt
            if self._wag_burst_timer <= 0.0:
                self.tail_spring.impulse(145.0 * self._wag_dir)
                self._wag_dir *= -1.0
                self._wag_burst_left -= 1
                self._wag_burst_timer = 0.20

        tail_target = 1.4 * math.sin(2.0 * math.pi * (self._elapsed / (b_period * 1.4)))
        if is_sleep:
            tail_target *= 0.45
        tail_angle = max(-22.0, min(22.0, self.tail_spring.step(dt, target=tail_target)))

        sq = max(-0.08, min(0.08, self.squash_spring.step(dt, target=0.0)))
        squash_y = 1.0 + sq
        squash_x = 1.0 - sq * 0.6
        body_tilt = max(-8.0, min(8.0, self.tilt_spring.step(dt, target=0.0)))

        eye_key, mouth_key, emote_key = self._resolve_expression(self._mouth_env)

        snap = YukiMotionSnapshot(
            pose_key=self._pose_key,
            idle_anchor_pose=self._idle_pose,
            frame_index=frame_idx,
            facing=self._facing,
            pos_dx=pos_dx,
            is_blinking=blink_amount > 0.5,
            blink_amount=blink_amount,
            breath_scale_y=breath_scale_y,
            breath_offset_y=breath_offset_y,
            tail_angle_deg=tail_angle,
            tail_variant=self._tail_variant,
            body_squash_x=squash_x,
            body_squash_y=squash_y,
            body_tilt_deg=body_tilt,
            sleep_zzz_phase=self._zzz_phase,
            auto_idle_enabled=self.auto_idle_enabled,
            is_sleeping=is_sleep,
            mood=self._mood,
            eye_key=eye_key,
            mouth_key=mouth_key,
            mouth_open=self._mouth_env,
            emote_key=emote_key,
            is_sitting_pose=self._pose_key in SITTING_POSES,
            requires_full_legs=self._pose_key in FULL_LEG_POSES,
            pat_fx_active=self._pat_fx_remaining > 0.0,
            fx_prop_key="magic_sparkle_trail" if self._pat_fx_remaining > 0.0 else None,
        )
        self._last_snapshot = snap
        return snap

    def _pick_weighted_choice(self, candidates: tuple[tuple[str, float], ...], *, avoid_repeat: str = "") -> str:
        """Pick weighted-random action while avoiding repeating `avoid_repeat` when alternatives exist."""
        filtered = [(k, max(0.0, float(wt))) for k, wt in candidates if k != avoid_repeat and wt > 0.0]
        if not filtered:
            filtered = [(k, max(0.0, float(wt))) for k, wt in candidates if wt > 0.0]
        if not filtered:
            return candidates[0][0]
        total = sum(wt for _k, wt in filtered)
        roll = self._rng.random() * total
        acc = 0.0
        for k, wt in filtered:
            acc += wt
            if roll <= acc:
                return k
        return filtered[-1][0]

    def _pick_post_walk_action(self, walk_dir: float) -> str:
        """Choose next idle state after a spontaneous walk without hardcoding sit-after-walk."""
        sit_pose = "sit_right" if walk_dir > 0 else "sit_left"
        choice = self._pick_weighted_choice(
            (
                ("stand", 0.30),
                ("continue_walk", 0.24),
                ("sit", 0.18),
                ("micro_behavior", 0.16),
                ("pause", 0.12),
            ),
            avoid_repeat=self._last_idle_action,
        )
        self._last_idle_action = choice
        if choice == "continue_walk":
            self.trigger_walk_roam(self._current_screen_x)
        elif choice == "sit":
            self._idle_pose = sit_pose
            self._pose_key = sit_pose
        elif choice == "micro_behavior":
            self._idle_pose = "stand"
            micro_pose = self._rng.choice(["hair_touch", "shy_hands", "sit_glance"])
            self.set_pose(micro_pose, hold_sec=self._rng.uniform(2.2, 3.1))
        elif choice == "pause":
            self._idle_pose = "stand"
            self._pose_key = "stand"
            self._micro_timer = self._rng.uniform(3.0, 7.0)
        else:  # "stand"
            self._idle_pose = "stand"
            self._pose_key = "stand"
        return choice

    def _trigger_weighted_micro_behavior(self) -> str:
        w = self._micro_weights
        candidates = (
            ("tail_wag", float(w.get("tail_wag", 0.35))),
            ("side_switch", float(w.get("side_switch", 0.18))),
            ("stand_sit", float(w.get("stand_sit", 0.16))),
            ("walk", float(w.get("walk", 0.19))),
            ("pause", 0.12),
        )
        choice = self._pick_weighted_choice(candidates, avoid_repeat=self._last_idle_action)
        self._last_idle_action = choice
        if choice == "tail_wag":
            self.trigger_tail_wag(bursts=self._rng.randint(2, 4))
        elif choice == "side_switch":
            if self._idle_pose == "sit_left":
                self.set_pose("sit_right")
            elif self._idle_pose == "sit_right":
                self.set_pose("sit_left")
            else:
                self.set_pose("sit_glance", hold_sec=2.6)
        elif choice == "stand_sit":
            if self._idle_pose == "stand":
                self.set_pose(self._rng.choice(["sit_left", "sit_right"]))
            else:
                self.set_pose("stand")
        elif choice == "walk":
            self.trigger_walk_roam(self._current_screen_x)
        elif choice == "pause":
            self._micro_timer = self._rng.uniform(3.0, 7.0)
        else:
            self.trigger_tail_wag(bursts=2)
        return choice


# Convenient alias
MotionEngine = YukiMotionEngine


def compute_side_edge_park_pos(
    work_area: tuple[int, int, int, int],
    sprite_w: int,
    sprite_h: int,
    *,
    margin_x: int = 16,
    margin_y: int = 0,
) -> tuple[int, int]:
    """Compute bottom-right side-edge park (x, y) clamped cleanly to ANY monitor work_area (left, top, w, h)."""
    left, top, width, height = work_area
    sw = max(1, int(sprite_w))
    sh = max(1, int(sprite_h))
    max_x = int(left) + max(0, int(width) - sw)
    max_y = int(top) + max(0, int(height) - sh)
    px = max(int(left), min(max_x, int(left) + int(width) - sw - max(0, int(margin_x))))
    py = max(int(top), min(max_y, int(top) + int(height) - sh - max(0, int(margin_y))))
    return (px, py)
