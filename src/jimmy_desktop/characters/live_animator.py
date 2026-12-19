"""Natural Live Animation Engine: 3.6s breathing, 2.8-5.5s blink + 12% double-blink, 15Hz gaze+-5deg, 30/90ms lip-sync, part springs & 10FPS idle throttle."""

from __future__ import annotations

import math
import random
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass
class Spring2D:
    """Damped harmonic oscillator x'' = -k*(x - target) - c*x' with substep stability."""

    x: float = 0.0
    y: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    stiffness: float = 180.0
    damping: float = 16.0

    def impulse(self, ix: float, iy: float) -> None:
        self.vx += float(ix)
        self.vy += float(iy)

    def energy(self) -> float:
        return 0.5 * self.stiffness * (self.x * self.x + self.y * self.y) + 0.5 * (self.vx * self.vx + self.vy * self.vy)

    def step(self, dt: float, target_x: float = 0.0, target_y: float = 0.0) -> tuple[float, float]:
        dt = max(0.001, min(0.1, float(dt)))
        # Sub-step for unconditional numerical stability across high stiffness k
        substeps = max(1, int(math.ceil(dt / 0.01)))
        h = dt / float(substeps)
        k = max(1.0, float(self.stiffness))
        c = max(0.5, float(self.damping))
        for _ in range(substeps):
            ax = -k * (self.x - target_x) - c * self.vx
            ay = -k * (self.y - target_y) - c * self.vy
            self.vx += ax * h
            self.vy += ay * h
            self.x += self.vx * h
            self.y += self.vy * h
        return (self.x, self.y)


@dataclass(frozen=True)
class LivePose:
    effective_state: str
    is_blinking: bool
    eye_open: float      # 0.0 .. 1.0
    gaze_x: float        # -1.0 .. 1.0
    gaze_y: float        # -1.0 .. 1.0
    tilt_deg: float      # clamped +-5.0 deg
    facing: int          # -1 (left) or +1 (right)
    mouth_open: float    # 0.0 .. 1.0
    mouth_frame: int     # 0 .. 3
    breath_scale_y: float
    breath_offset_y: float
    spring_dx: float
    spring_dy: float
    squash_x: float
    squash_y: float
    shear_x: float
    ears_offset: tuple[float, float]
    tail_offset: tuple[float, float]
    hands_offset: tuple[float, float]
    recommended_fps: int


def compute_gaze_offset(
    char_center_x: float,
    char_center_y: float,
    cursor_x: float,
    cursor_y: float,
    max_range_px: float = 320.0,
) -> tuple[float, float]:
    """Compute normalized (-1..1, -1..1) eye/head gaze tracking vector toward cursor."""
    dx = (cursor_x - char_center_x) / max(32.0, max_range_px)
    dy = (cursor_y - char_center_y) / max(32.0, max_range_px)
    return (max(-1.0, min(1.0, dx)), max(-1.0, min(1.0, dy)))


class WavRmsDriver:
    """Test/demo driver extracting per-frame normalized RMS [0..1] from a 16-bit PCM WAV file."""

    def __init__(self, wav_path: Path | None = None, samples: np.ndarray | None = None, sample_rate: int = 16000) -> None:
        if wav_path is not None:
            with wave.open(str(wav_path), "rb") as wf:
                self.sample_rate = wf.getframerate()
                n_ch = wf.getnchannels()
                raw = wf.readframes(wf.getnframes())
                arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                if n_ch > 1:
                    arr = arr.reshape(-1, n_ch).mean(axis=1)
                self.samples = arr
        else:
            self.sample_rate = int(sample_rate)
            self.samples = samples if samples is not None else np.zeros(0, dtype=np.float32)

    def frame_rms_sequence(self, block_ms: int = 20) -> list[float]:
        block_len = max(1, int(round(self.sample_rate * (block_ms / 1000.0))))
        out: list[float] = []
        for start in range(0, len(self.samples), block_len):
            blk = self.samples[start : start + block_len]
            if len(blk) == 0:
                continue
            rms = float(np.sqrt(np.mean(blk * blk)))
            out.append(max(0.0, min(1.0, rms * 2.8)))
        return out


class LiveCharacterAnimator:
    """Drives 30 FPS (10 FPS idle) natural animation: breathing, blinking, 15Hz gaze, lip-sync & part springs."""

    BREATH_PERIOD_SEC = 3.6
    BREATH_AMP_SCALE = 0.012
    BREATH_AMP_PX = 1.5
    BLINK_MIN_SEC = 2.8
    BLINK_MAX_SEC = 5.5
    DOUBLE_BLINK_PROB = 0.12
    BLINK_CLOSED_SEC = 0.12
    DOUBLE_BLINK_GAP_SEC = 0.09
    GAZE_SAMPLE_PERIOD_SEC = 1.0 / 15.0
    HYSTERESIS_PX = 24.0
    MAX_TILT_DEG = 5.0
    ATTACK_TAU_SEC = 0.030
    RELEASE_TAU_SEC = 0.090
    IDLE_THROTTLE_SEC = 20.0
    FAR_CURSOR_PX = 220.0

    def __init__(
        self,
        *,
        seed: int | None = None,
        blink_interval_sec: float | None = None,
        blink_duration_sec: float = BLINK_CLOSED_SEC,
        stiffness: float = 180.0,
        damping: float = 16.0,
        is_slime: bool = False,
    ) -> None:
        self._rng = random.Random(seed)
        self._fixed_blink_interval = blink_interval_sec
        self.blink_duration_sec = float(blink_duration_sec)
        self.is_slime = bool(is_slime)

        self._elapsed = 0.0
        self._blink_elapsed = 0.0
        self._next_blink_interval = self._sample_blink_interval()
        self._blink_phase = "open"  # "open" | "closed1" | "gap" | "closed2"
        self._pending_double = False

        self._gaze_accum = self.GAZE_SAMPLE_PERIOD_SEC
        self._gaze_raw = (0.0, 0.0)
        self._facing = 1
        # Critically damped tilt & gaze smoothing: c = 2*sqrt(k)
        self._tilt_spring = Spring2D(stiffness=120.0, damping=2.0 * math.sqrt(120.0))

        self._audio_rms = 0.0
        self._mouth_env = 0.0

        self.spring = Spring2D(stiffness=stiffness, damping=damping)
        self.ears_spring = Spring2D(stiffness=220.0, damping=18.0)
        self.tail_spring = Spring2D(stiffness=110.0, damping=12.0)
        self.hands_spring = Spring2D(stiffness=190.0, damping=17.0)

        self._last_mood = "idle"
        self._quiet_sec = 0.0
        self.current_fps = 30

    def _sample_blink_interval(self) -> float:
        if self._fixed_blink_interval is not None:
            return float(self._fixed_blink_interval)
        return self._rng.uniform(self.BLINK_MIN_SEC, self.BLINK_MAX_SEC)

    def set_physics(self, *, stiffness: float, damping: float, is_slime: bool) -> None:
        self.spring.stiffness = float(stiffness)
        self.spring.damping = float(damping)
        self.is_slime = bool(is_slime)

    def set_audio_rms(self, rms: float) -> None:
        self._audio_rms = max(0.0, min(1.0, float(rms)))

    def add_velocity_impulse(self, vx: float, vy: float) -> None:
        self.spring.impulse(vx * 0.22, vy * 0.22)
        self.ears_spring.impulse(vx * 0.14, vy * 0.20)
        self.tail_spring.impulse(-vx * 0.25, vy * 0.12)
        self.hands_spring.impulse(vx * 0.18, vy * 0.15)
        self._quiet_sec = 0.0

    def on_landing_impact(self, speed: float = 120.0) -> None:
        self.spring.impulse(0.0, abs(speed) * 0.35)
        self.ears_spring.impulse(0.0, abs(speed) * 0.25)
        self._quiet_sec = 0.0

    def reset_idle_timer(self) -> None:
        self._quiet_sec = 0.0

    def _step_blink(self, dt: float) -> bool:
        self._blink_elapsed += dt
        if self._blink_phase == "open":
            if self._blink_elapsed >= self._next_blink_interval:
                self._blink_phase = "closed1"
                self._blink_elapsed = 0.0
                self._pending_double = (
                    False if self._fixed_blink_interval is not None else (self._rng.random() < self.DOUBLE_BLINK_PROB)
                )
        elif self._blink_phase == "closed1":
            if self._blink_elapsed >= self.blink_duration_sec:
                self._blink_elapsed = 0.0
                if self._pending_double:
                    self._blink_phase = "gap"
                else:
                    self._blink_phase = "open"
                    self._next_blink_interval = self._sample_blink_interval()
        elif self._blink_phase == "gap":
            if self._blink_elapsed >= self.DOUBLE_BLINK_GAP_SEC:
                self._blink_elapsed = 0.0
                self._blink_phase = "closed2"
        elif self._blink_phase == "closed2":
            if self._blink_elapsed >= self.blink_duration_sec:
                self._blink_elapsed = 0.0
                self._blink_phase = "open"
                self._next_blink_interval = self._sample_blink_interval()
        return self._blink_phase in ("closed1", "closed2")

    def step(
        self,
        dt: float,
        base_mood: str,
        char_center: tuple[float, float],
        cursor_pos: tuple[float, float],
        is_speaking: bool = False,
        char_velocity: tuple[float, float] = (0.0, 0.0),
    ) -> LivePose:
        dt = max(0.001, min(0.12, float(dt)))
        self._elapsed += dt

        if base_mood != self._last_mood:
            self._last_mood = base_mood
            self._quiet_sec = 0.0

        # Power-saving 10 FPS check after 20s without motion/speech while cursor is far
        dist_cursor = math.hypot(cursor_pos[0] - char_center[0], cursor_pos[1] - char_center[1])
        moving = math.hypot(char_velocity[0], char_velocity[1]) > 0.5
        speaking_active = bool(is_speaking or self._audio_rms > 0.02)
        if moving or speaking_active or dist_cursor < self.FAR_CURSOR_PX:
            self._quiet_sec = 0.0
        else:
            self._quiet_sec += dt
        rec_fps = 10 if self._quiet_sec >= self.IDLE_THROTTLE_SEC else 30
        self.current_fps = rec_fps

        # 1. Breathing: scale_y 1 + 0.012*sin(2*pi*t/3.6s) + 1.5px vertical float
        breath = math.sin(2.0 * math.pi * self._elapsed / self.BREATH_PERIOD_SEC)
        breath_scale_y = 1.0 + self.BREATH_AMP_SCALE * breath
        breath_offset_y = -self.BREATH_AMP_PX * breath

        # 2. Blinking
        is_blinking = self._step_blink(dt)
        eye_open = 0.0 if is_blinking else 1.0

        # 3. Cursor gaze sampled at 15 Hz + facing hysteresis + +-5 deg clamped critically damped tilt
        self._gaze_accum += dt
        if self._gaze_accum >= self.GAZE_SAMPLE_PERIOD_SEC:
            self._gaze_accum = 0.0
            self._gaze_raw = compute_gaze_offset(char_center[0], char_center[1], cursor_pos[0], cursor_pos[1])
            dx_px = cursor_pos[0] - char_center[0]
            if dx_px > self.HYSTERESIS_PX:
                self._facing = 1
            elif dx_px < -self.HYSTERESIS_PX:
                self._facing = -1

        target_tilt = max(-self.MAX_TILT_DEG, min(self.MAX_TILT_DEG, self._gaze_raw[0] * self.MAX_TILT_DEG))
        tilt_x, _ = self._tilt_spring.step(dt, target_x=target_tilt, target_y=0.0)
        tilt_deg = max(-self.MAX_TILT_DEG, min(self.MAX_TILT_DEG, tilt_x))

        # 4. Lip-sync envelope: 30ms attack / 90ms release
        target_rms = self._audio_rms if (self._audio_rms > 0.01 or not is_speaking) else (
            0.35 + 0.50 * abs(math.sin(self._elapsed * 14.0))
        )
        tau = self.ATTACK_TAU_SEC if target_rms >= self._mouth_env else self.RELEASE_TAU_SEC
        alpha = 1.0 - math.exp(-dt / max(0.005, tau))
        self._mouth_env = max(0.0, min(1.0, self._mouth_env + alpha * (target_rms - self._mouth_env)))
        mouth_open = self._mouth_env if (speaking_active or self._mouth_env > 0.02) else 0.0
        if mouth_open < 0.08:
            mouth_frame = 0
        elif mouth_open < 0.35:
            mouth_frame = 1
        elif mouth_open < 0.70:
            mouth_frame = 2
        else:
            mouth_frame = 3

        # 5. Secondary springs per part + mood targets + volume-preserving squash-stretch
        ear_target_y = -6.0 if base_mood in ("happy", "listening") else (6.0 if base_mood in ("annoyed", "sleepy") else 0.0)
        tail_target_x = math.sin(self._elapsed * 2.4) * (5.0 if base_mood == "happy" else 2.5)
        hands_target_y = -5.0 * abs(math.sin(self._elapsed * 4.5)) if (is_speaking or base_mood in ("happy", "speaking")) else 0.0

        sx, sy = self.spring.step(dt, target_x=-char_velocity[0] * 0.08, target_y=-char_velocity[1] * 0.08)
        ex, ey = self.ears_spring.step(dt, target_x=-char_velocity[0] * 0.05, target_y=ear_target_y)
        tx, ty = self.tail_spring.step(dt, target_x=tail_target_x - char_velocity[0] * 0.07, target_y=0.0)
        hx, hy = self.hands_spring.step(dt, target_x=0.0, target_y=hands_target_y)

        # Volume preservation: sx_squash * sy_squash == 1.0
        slime_mult = 1.35 if self.is_slime else 1.0
        sy_raw = max(0.84, min(1.18, breath_scale_y - (sy * 0.012 * slime_mult)))
        sx_raw = 1.0 / sy_raw

        shear_x = max(-0.08, min(0.08, sx * 0.004))

        eff_state = base_mood
        if is_blinking and base_mood in ("idle", "happy", "listening", "thinking"):
            eff_state = "blink"
        elif is_speaking or self._audio_rms > 0.05:
            eff_state = "speaking"

        return LivePose(
            effective_state=eff_state,
            is_blinking=is_blinking,
            eye_open=eye_open,
            gaze_x=round(self._gaze_raw[0], 3),
            gaze_y=round(self._gaze_raw[1], 3),
            tilt_deg=round(tilt_deg, 3),
            facing=self._facing,
            mouth_open=round(mouth_open, 4),
            mouth_frame=mouth_frame,
            breath_scale_y=round(breath_scale_y, 5),
            breath_offset_y=round(breath_offset_y, 3),
            spring_dx=round(sx, 3),
            spring_dy=round(sy, 3),
            squash_x=round(sx_raw, 4),
            squash_y=round(sy_raw, 4),
            shear_x=round(shear_x, 4),
            ears_offset=(round(ex, 2), round(ey, 2)),
            tail_offset=(round(tx, 2), round(ty, 2)),
            hands_offset=(round(hx, 2), round(hy, 2)),
            recommended_fps=rec_fps,
        )


def apply_live_pose_to_frame(base_img: Image.Image, pose: LivePose) -> Image.Image:
    """Apply subtle squash-and-stretch breathing & spring deformation to a PIL RGBA frame (optional PIL helper)."""
    w, h = base_img.size
    new_w = max(16, int(round(w * pose.squash_x)))
    new_h = max(16, int(round(h * pose.squash_y)))
    if (new_w, new_h) == (w, h):
        return base_img
    resized = base_img.resize((new_w, new_h), Image.Resampling.BILINEAR)
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ox = (w - new_w) // 2 + int(round(max(-6.0, min(6.0, pose.spring_dx))))
    oy = h - new_h
    canvas.paste(resized, (ox, oy), resized)
    return canvas
