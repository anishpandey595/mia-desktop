"""Lightweight On-Demand Camera Hand Gesture Engine (MediaPipe Tasks Vision API).

Designed for low-spec hardware (Intel i3-5005U / 8 GB RAM / Intel HD 5500):
- OFF by default; captures at 320x240 throttled to ~9 FPS on a background QThread.
- STRICT LAZY IMPORTS: `mediapipe` and `cv2` are NEVER imported at module import time.
- Uses modern MediaPipe Tasks Vision API (`HandLandmarker` with CPU delegate) for Python 3.13 compatibility.
- Downloads `hand_landmarker.task` on-demand into `%APPDATA%\\YukiDesktop\\models\\` only when enabled.
- Coordinates webcam ownership via `vision.camera_lock` so Face ID and Gestures never fight over VideoCapture(0).
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from PySide6.QtCore import QThread, Signal

from jimmy_desktop.config import AppPaths
from jimmy_desktop.vision.camera_lock import current_camera_owner, release_camera, try_acquire_camera

log = logging.getLogger(__name__)

HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
HAND_LANDMARKER_FILENAME = "hand_landmarker.task"
CAPTURE_WIDTH = 320
CAPTURE_HEIGHT = 240
TARGET_FPS = 9.0
FRAME_INTERVAL_SEC = 1.0 / TARGET_FPS
CAMERA_OWNER_GESTURES = "hand_gestures"

# MediaPipe 21-point hand landmark indices
WRIST = 0
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_TIP = 12
RING_MCP = 13
RING_PIP = 14
RING_TIP = 16
PINKY_MCP = 17
PINKY_PIP = 18
PINKY_TIP = 20


def get_hand_landmarker_path(models_dir: Path | None = None) -> Path:
    base = Path(models_dir) if models_dir is not None else AppPaths.from_root().models_dir
    return base / HAND_LANDMARKER_FILENAME


def ensure_hand_landmarker_model(
    models_dir: Path | None = None,
    *,
    timeout_sec: float = 30.0,
    progress_cb: Callable[[str], None] | None = None,
) -> Path:
    """Ensure `hand_landmarker.task` exists locally, downloading on-demand with clean timeout."""
    dst = get_hand_landmarker_path(models_dir)
    if dst.exists() and dst.stat().st_size > 100_000:
        return dst
    import urllib.request

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp_{os.getpid()}")
    if progress_cb:
        progress_cb("Downloading hand gesture model (~7.5 MB)...")
    log.info("Downloading MediaPipe hand_landmarker.task from %s", HAND_LANDMARKER_URL)
    try:
        req = urllib.request.Request(HAND_LANDMARKER_URL, headers={"User-Agent": "YukiDesktop/3.0"})
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp, tmp.open("wb") as out:
            total = int(resp.headers.get("Content-Length") or 0)
            read_bytes = 0
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                out.write(chunk)
                read_bytes += len(chunk)
                if progress_cb and total > 0:
                    pct = min(100, int(round(100.0 * read_bytes / float(total))))
                    progress_cb(f"Downloading hand gesture model... {pct}%")
        os.replace(tmp, dst)
        if progress_cb:
            progress_cb("Hand gesture model ready!")
        return dst
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


@dataclass(frozen=True)
class GestureEvent:
    """Normalized output emitted by `GestureStateMachine.update()`."""

    kind: str  # "wave" | "magic_ball_update" | "magic_ball_thrown" | "wand_update"
    nx: float = 0.5
    ny: float = 0.5
    vx: float = 0.0
    vy: float = 0.0
    state: str = ""  # "charge" | "hold" | "release" | "active" | "inactive" | "wave"


def _dist2d(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _finger_extended(lm: Sequence[tuple[float, float]], tip: int, pip: int, mcp: int) -> bool:
    """True when fingertip is noticeably farther from wrist than PIP & higher (smaller y) than PIP."""
    w = lm[WRIST]
    return (_dist2d(lm[tip], w) > _dist2d(lm[pip], w) * 1.08) and (lm[tip][1] < lm[mcp][1] + 0.04)


def _finger_curled(lm: Sequence[tuple[float, float]], tip: int, pip: int) -> bool:
    w = lm[WRIST]
    return _dist2d(lm[tip], w) < _dist2d(lm[pip], w) * 1.06


class GestureStateMachine:
    """Pure, deterministic gesture recognizer over 21 normalized hand landmarks (testable without webcam)."""

    PINCH_ON_DIST = 0.055
    PINCH_OFF_DIST = 0.080
    WAVE_WINDOW_SEC = 1.25
    WAVE_MIN_SPAN_X = 0.14
    WAVE_MIN_REVERSALS = 2
    WAVE_COOLDOWN_SEC = 4.0
    THROW_MIN_SPEED = 0.25

    def __init__(self) -> None:
        self._pinching = False
        self._wand_active = False
        self._last_wave_ts = -10.0
        self._wrist_hist: deque[tuple[float, float]] = deque(maxlen=24)  # (ts, wrist_x)
        self._pinch_hist: deque[tuple[float, float, float]] = deque(maxlen=8)  # (ts, nx, ny)
        self._last_pinch_pos: tuple[float, float] = (0.5, 0.5)

    def reset(self) -> None:
        self._pinching = False
        self._wand_active = False
        self._wrist_hist.clear()
        self._pinch_hist.clear()

    def _detect_wave(self, ts: float, wrist_x: float, open_palm: bool) -> bool:
        if not open_palm:
            return False
        self._wrist_hist.append((ts, wrist_x))
        # Trim history outside wave window
        while self._wrist_hist and (ts - self._wrist_hist[0][0]) > self.WAVE_WINDOW_SEC:
            self._wrist_hist.popleft()
        if len(self._wrist_hist) < 5 or (ts - self._last_wave_ts) < self.WAVE_COOLDOWN_SEC:
            return False
        xs = [p[1] for p in self._wrist_hist]
        if (max(xs) - min(xs)) < self.WAVE_MIN_SPAN_X:
            return False
        # Count meaningful horizontal direction reversals
        reversals = 0
        last_dir = 0
        prev_x = xs[0]
        for x in xs[1:]:
            dx = x - prev_x
            if abs(dx) < 0.015:
                continue
            cur_dir = 1 if dx > 0 else -1
            if last_dir != 0 and cur_dir != last_dir:
                reversals += 1
            last_dir = cur_dir
            prev_x = x
        if reversals >= self.WAVE_MIN_REVERSALS:
            self._last_wave_ts = ts
            self._wrist_hist.clear()
            return True
        return False

    def _compute_throw_velocity(self, fallback_nx: float, fallback_ny: float) -> tuple[float, float]:
        if len(self._pinch_hist) < 2:
            return (0.0, 0.0)
        t0, x0, y0 = self._pinch_hist[0]
        t1, x1, y1 = self._pinch_hist[-1]
        dt = max(0.03, t1 - t0)
        vx = (x1 - x0) / dt
        vy = (y1 - y0) / dt
        # Clamp to sane normalized screen speeds
        vx = max(-3.5, min(3.5, vx))
        vy = max(-3.5, min(3.5, vy))
        _ = (fallback_nx, fallback_ny)
        return (vx, vy)

    def update(self, landmarks: Sequence[tuple[float, float]] | None, ts: float) -> list[GestureEvent]:
        """Feed one frame of 21 normalized (x, y) landmarks (or None when no hand is visible)."""
        events: list[GestureEvent] = []
        if not landmarks or len(landmarks) < 21:
            if self._pinching:
                self._pinching = False
                nx, ny = self._last_pinch_pos
                vx, vy = self._compute_throw_velocity(nx, ny)
                self._pinch_hist.clear()
                if math.hypot(vx, vy) >= self.THROW_MIN_SPEED:
                    events.append(GestureEvent("magic_ball_thrown", nx, ny, vx, vy, "throw"))
                events.append(GestureEvent("magic_ball_update", nx, ny, 0.0, 0.0, "release"))
            if self._wand_active:
                self._wand_active = False
                events.append(GestureEvent("wand_update", 0.5, 0.5, 0.0, 0.0, "inactive"))
            return events

        # Normalize to list of (x, y) tuples clamped to [0, 1]
        lm = [(max(0.0, min(1.0, float(p[0]))), max(0.0, min(1.0, float(p[1])))) for p in landmarks]

        idx_ext = _finger_extended(lm, INDEX_TIP, INDEX_PIP, INDEX_MCP)
        mid_ext = _finger_extended(lm, MIDDLE_TIP, MIDDLE_PIP, MIDDLE_MCP)
        rng_ext = _finger_extended(lm, RING_TIP, RING_PIP, RING_MCP)
        pnk_ext = _finger_extended(lm, PINKY_TIP, PINKY_PIP, PINKY_MCP)
        rng_curled = _finger_curled(lm, RING_TIP, RING_PIP)
        pnk_curled = _finger_curled(lm, PINKY_TIP, PINKY_PIP)

        pinch_dist = _dist2d(lm[THUMB_TIP], lm[INDEX_TIP])
        pinch_x = (lm[THUMB_TIP][0] + lm[INDEX_TIP][0]) * 0.5
        pinch_y = (lm[THUMB_TIP][1] + lm[INDEX_TIP][1]) * 0.5

        # 1. Magic Ball: thumb-index pinch hold -> flick/release throw
        if not self._pinching and pinch_dist <= self.PINCH_ON_DIST:
            self._pinching = True
            self._last_pinch_pos = (pinch_x, pinch_y)
            self._pinch_hist.clear()
            self._pinch_hist.append((ts, pinch_x, pinch_y))
            events.append(GestureEvent("magic_ball_update", pinch_x, pinch_y, 0.0, 0.0, "charge"))
            if self._wand_active:
                self._wand_active = False
                events.append(GestureEvent("wand_update", lm[INDEX_TIP][0], lm[INDEX_TIP][1], 0.0, 0.0, "inactive"))
            return events

        if self._pinching:
            self._last_pinch_pos = (pinch_x, pinch_y)
            self._pinch_hist.append((ts, pinch_x, pinch_y))
            if pinch_dist >= self.PINCH_OFF_DIST:
                self._pinching = False
                vx, vy = self._compute_throw_velocity(pinch_x, pinch_y)
                self._pinch_hist.clear()
                if math.hypot(vx, vy) >= self.THROW_MIN_SPEED:
                    events.append(GestureEvent("magic_ball_thrown", pinch_x, pinch_y, vx, vy, "throw"))
                events.append(GestureEvent("magic_ball_update", pinch_x, pinch_y, 0.0, 0.0, "release"))
            else:
                events.append(GestureEvent("magic_ball_update", pinch_x, pinch_y, 0.0, 0.0, "hold"))
            return events

        # 2. Magic Wand: index + middle extended together, ring + pinky curled
        is_wand = idx_ext and mid_ext and rng_curled and pnk_curled
        if is_wand:
            tip_x, tip_y = lm[INDEX_TIP]
            self._wand_active = True
            events.append(GestureEvent("wand_update", tip_x, tip_y, 0.0, 0.0, "active"))
            return events
        if self._wand_active:
            self._wand_active = False
            events.append(GestureEvent("wand_update", lm[INDEX_TIP][0], lm[INDEX_TIP][1], 0.0, 0.0, "inactive"))

        # 3. Open-palm Wave Hi/Bye
        open_palm = idx_ext and mid_ext and rng_ext and pnk_ext
        if self._detect_wave(ts, lm[WRIST][0], open_palm):
            events.append(GestureEvent("wave", lm[WRIST][0], lm[WRIST][1], 0.0, 0.0, "wave"))

        return events


class GestureWorkerThread(QThread):
    """Low-CPU 320x240 @ 9 FPS background hand-gesture thread emitting clean throttled Qt signals."""

    wave_detected = Signal(str)
    magic_ball_update = Signal(float, float, str)  # (nx, ny, state)
    magic_ball_thrown = Signal(float, float, float, float)  # (nx, ny, vx, vy)
    wand_update = Signal(float, float, bool)  # (nx, ny, active)
    wand_poke_hit = Signal(float, float)  # (nx, ny)
    status_changed = Signal(str)
    error_occurred = Signal(str)

    def __init__(
        self,
        *,
        camera_index: int = 0,
        models_dir: Path | None = None,
        capture_factory: Callable[[int], object] | None = None,
        wand_cooldown_sec: float = 1.4,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.camera_index = int(camera_index)
        self.models_dir = models_dir
        self._capture_factory = capture_factory
        self._wand_cooldown_sec = float(wand_cooldown_sec)
        self._stop_event = threading.Event()
        self._fsm = GestureStateMachine()
        self._last_wand_emit_ts = 0.0
        self._last_ball_emit_ts = 0.0

    def stop_worker(self, wait_ms: int = 1800) -> None:
        self._stop_event.set()
        if self.isRunning():
            self.wait(wait_ms)

    def _emit_events(self, events: list[GestureEvent], now: float) -> None:
        for ev in events:
            if ev.kind == "wave":
                self.wave_detected.emit(ev.state or "wave")
            elif ev.kind == "magic_ball_thrown":
                self.magic_ball_thrown.emit(ev.nx, ev.ny, ev.vx, ev.vy)
            elif ev.kind == "magic_ball_update":
                if ev.state in ("charge", "release") or (now - self._last_ball_emit_ts) >= 0.045:
                    self._last_ball_emit_ts = now
                    self.magic_ball_update.emit(ev.nx, ev.ny, ev.state)
            elif ev.kind == "wand_update":
                active = ev.state == "active"
                if (not active) or (now - self._last_wand_emit_ts) >= 0.045:
                    self._last_wand_emit_ts = now
                    self.wand_update.emit(ev.nx, ev.ny, active)

    def run(self) -> None:
        if not try_acquire_camera(CAMERA_OWNER_GESTURES):
            owner = current_camera_owner() or "another feature"
            msg = f"Webcam busy ({owner} active) — pause it to use Magic FX."
            self.status_changed.emit(msg)
            self.error_occurred.emit(msg)
            return

        cap = None
        landmarker = None
        try:
            model_path = ensure_hand_landmarker_model(
                self.models_dir,
                progress_cb=lambda s: self.status_changed.emit(s),
            )
            if self._stop_event.is_set():
                return

            # STRICT LAZY IMPORTS inside worker thread only
            import cv2
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            options = mp_vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(
                    model_asset_path=str(model_path),
                    delegate=mp_python.BaseOptions.Delegate.CPU,
                ),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_hands=1,
                min_hand_detection_confidence=0.55,
                min_hand_presence_confidence=0.50,
                min_tracking_confidence=0.50,
            )
            landmarker = mp_vision.HandLandmarker.create_from_options(options)

            if self._capture_factory is not None:
                cap = self._capture_factory(self.camera_index)
            else:
                cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
                if cap is None or not cap.isOpened():
                    cap = cv2.VideoCapture(self.camera_index)

            if cap is None or not cap.isOpened():
                msg = "Webcam unavailable — use right-click Magic FX Test menu!"
                self.status_changed.emit(msg)
                self.error_occurred.emit(msg)
                return

            cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_HEIGHT)
            cap.set(cv2.CAP_PROP_FPS, 10)
            self.status_changed.emit("Gestures ON (Wave / Pinch Ball / 2-Finger Wand)")
            self._fsm.reset()

            start_mono = time.monotonic()
            last_ts_ms = -1

            while not self._stop_event.is_set():
                t0 = time.monotonic()
                ok, frame = cap.read()
                if not ok or frame is None:
                    self._stop_event.wait(0.12)
                    continue

                # Resize defensively if driver ignored 320x240 hint
                if frame.shape[1] > CAPTURE_WIDTH or frame.shape[0] > CAPTURE_HEIGHT:
                    frame = cv2.resize(frame, (CAPTURE_WIDTH, CAPTURE_HEIGHT))
                # Mirror horizontally for natural AR screen mapping
                frame_rgb = cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

                ts_ms = int((t0 - start_mono) * 1000.0)
                if ts_ms <= last_ts_ms:
                    ts_ms = last_ts_ms + 1
                last_ts_ms = ts_ms

                result = landmarker.detect_for_video(mp_img, ts_ms)
                lm_pts: list[tuple[float, float]] | None = None
                if result and result.hand_landmarks:
                    hand0 = result.hand_landmarks[0]
                    lm_pts = [(float(p.x), float(p.y)) for p in hand0]

                events = self._fsm.update(lm_pts, t0)
                if events:
                    self._emit_events(events, t0)

                elapsed = time.monotonic() - t0
                sleep_s = max(0.015, FRAME_INTERVAL_SEC - elapsed)
                self._stop_event.wait(sleep_s)
        except Exception as exc:
            log.exception("GestureWorkerThread error: %s", exc)
            err = f"Gesture camera error: {str(exc)[:90]}"
            self.status_changed.emit(err)
            self.error_occurred.emit(err)
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            if landmarker is not None:
                try:
                    landmarker.close()
                except Exception:
                    pass
            release_camera(CAMERA_OWNER_GESTURES)
            if not self._stop_event.is_set():
                pass
            else:
                self.status_changed.emit("Gestures OFF (webcam released)")


__all__ = [
    "CAMERA_OWNER_GESTURES",
    "CAPTURE_HEIGHT",
    "CAPTURE_WIDTH",
    "GestureEvent",
    "GestureStateMachine",
    "GestureWorkerThread",
    "HAND_LANDMARKER_FILENAME",
    "HAND_LANDMARKER_URL",
    "TARGET_FPS",
    "ensure_hand_landmarker_model",
    "get_hand_landmarker_path",
]
