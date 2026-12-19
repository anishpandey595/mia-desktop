"""Pure-Qt Transparent Click-Through AR Magic FX Canvas for Yuki Desktop.

Zero Win32 blur APIs (100% pure QPainter translucent topmost overlay).
Zero idle CPU: timer runs (~28 FPS CoarseTimer) ONLY while active FX projectiles,
wand ribbon, or burst particles exist, and hides completely once idle.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field
from typing import Callable

from PySide6.QtCore import QPointF, QRect, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QGuiApplication, QPainter
from PySide6.QtWidgets import QWidget

from jimmy_desktop.ui.yuki_companion import YukiSpriteBank, get_shared_yuki_bank


def resolve_ball_reaction(mood: str = "idle", roll: float | None = None) -> str:
    """Mood-weighted decision when a Magic Ball reaches Yuki's bounding box ('catch' or 'dodge')."""
    m = (mood or "idle").strip().lower()
    catch_prob = {
        "happy": 0.78,
        "speaking": 0.72,
        "listening": 0.72,
        "idle": 0.62,
        "thinking": 0.55,
        "annoyed": 0.30,
        "sleepy": 0.25,
    }.get(m, 0.60)
    r = random.random() if roll is None else max(0.0, min(1.0, float(roll)))
    return "catch" if r < catch_prob else "dodge"


@dataclass
class MagicBallState:
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    flying: bool = False
    active: bool = True
    age: float = 0.0
    max_age: float = 2.8
    trail: list[tuple[float, float]] = field(default_factory=list)


@dataclass
class BurstParticle:
    kind: str  # "magic_burst" | "star_burst" | "emote_caught" | "emote_surprise_bubble" | "wand_cast"
    x: float
    y: float
    age: float = 0.0
    duration: float = 0.72
    scale: float = 1.0
    rise_px: float = 24.0


@dataclass
class WandState:
    x: float = 0.0
    y: float = 0.0
    active: bool = False
    angle_deg: float = 0.0
    trail: list[tuple[float, float]] = field(default_factory=list)
    scripted_pts: list[tuple[float, float, float]] = field(default_factory=list)  # (t, x, y)
    scripted_t: float = 0.0


class MagicFxOverlayWindow(QWidget):
    """Click-through translucent overlay painting Magic Ball, Wand Ribbon, Bursts & Emotes."""

    magic_ball_hit = Signal(str, float, float)  # ("catch"|"dodge", x, y)
    wand_poked = Signal(float, float)  # (x, y)

    TICK_MS = 36  # ~28 FPS while FX active; 0% idle CPU when hidden
    GRAVITY_PX_S2 = 220.0
    WAND_COOLDOWN_SEC = 1.35

    def __init__(
        self,
        *,
        target_rect_getter: Callable[[], QRect] | None = None,
        mood_getter: Callable[[], str] | None = None,
        bank: YukiSpriteBank | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Yuki Magic FX Overlay")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.NoDropShadowWindowHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

        self._target_rect_getter = target_rect_getter
        self._mood_getter = mood_getter
        self._bank = bank or get_shared_yuki_bank(display_height=300, dpr=1.0)

        self._held_ball: MagicBallState | None = None
        self._projectiles: list[MagicBallState] = []
        self._bursts: list[BurstParticle] = []
        self._wand = WandState()
        self._last_wand_poke_ts: float = -10.0
        self._last_tick_ts: float = time.monotonic()

        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.CoarseTimer)
        self._timer.setInterval(self.TICK_MS)
        self._timer.timeout.connect(self._on_tick)

        self._sync_screen_geometry()
        self.hide()

    @property
    def has_active_fx(self) -> bool:
        return bool(
            (self._held_ball is not None and self._held_ball.active)
            or self._projectiles
            or self._bursts
            or self._wand.active
            or self._wand.scripted_pts
        )

    @property
    def is_animating(self) -> bool:
        return self._timer.isActive()

    def _sync_screen_geometry(self) -> None:
        scr = QGuiApplication.primaryScreen()
        geo = scr.geometry() if scr else QRect(0, 0, 1366, 768)
        if self.geometry() != geo:
            self.setGeometry(geo)

    def _norm_to_screen(self, nx: float, ny: float) -> tuple[float, float]:
        geo = self.geometry()
        x = geo.left() + max(0.0, min(1.0, float(nx))) * max(1, geo.width())
        y = geo.top() + max(0.0, min(1.0, float(ny))) * max(1, geo.height())
        return (x, y)

    def _ensure_running(self) -> None:
        self._sync_screen_geometry()
        self._last_tick_ts = time.monotonic()
        if not self.isVisible():
            self.show()
        if not self._timer.isActive():
            self._timer.start()

    def _stop_if_idle(self) -> None:
        if not self.has_active_fx:
            self._timer.stop()
            self.hide()

    # -- Public Gesture / Live Slots --
    def on_magic_ball_update(self, nx: float, ny: float, state: str) -> None:
        sx, sy = self._norm_to_screen(nx, ny)
        st = (state or "").strip().lower()
        if st in ("charge", "hold"):
            if self._held_ball is None:
                self._held_ball = MagicBallState(x=sx, y=sy, flying=False, active=True)
            else:
                self._held_ball.x = sx
                self._held_ball.y = sy
                self._held_ball.trail.append((sx, sy))
                if len(self._held_ball.trail) > 10:
                    self._held_ball.trail = self._held_ball.trail[-10:]
            self._ensure_running()
        elif st == "release":
            self._held_ball = None
            self.update()
            self._stop_if_idle()

    def on_magic_ball_thrown(self, nx: float, ny: float, vx_norm: float, vy_norm: float) -> None:
        geo = self.geometry()
        sx, sy = self._norm_to_screen(nx, ny)
        self._held_ball = None
        vx = float(vx_norm) * max(320, geo.width()) * 0.9
        vy = float(vy_norm) * max(240, geo.height()) * 0.9
        # Gentle minimum launch bias if almost stationary release
        if math.hypot(vx, vy) < 120.0:
            tgt = self._get_target_rect()
            if tgt is not None:
                dx = tgt.center().x() - sx
                dy = tgt.center().y() - sy
                d = max(1.0, math.hypot(dx, dy))
                vx = (dx / d) * 620.0
                vy = (dy / d) * 620.0 - 90.0
        self._projectiles.append(MagicBallState(x=sx, y=sy, vx=vx, vy=vy, flying=True, trail=[(sx, sy)]))
        self._ensure_running()

    def on_wand_update(self, nx: float, ny: float, active: bool) -> None:
        sx, sy = self._norm_to_screen(nx, ny)
        if active:
            if self._wand.active:
                dx = sx - self._wand.x
                dy = sy - self._wand.y
                if math.hypot(dx, dy) > 1.5:
                    self._wand.angle_deg = math.degrees(math.atan2(dy, dx))
            self._wand.x = sx
            self._wand.y = sy
            self._wand.active = True
            self._wand.trail.append((sx, sy))
            if len(self._wand.trail) > 14:
                self._wand.trail = self._wand.trail[-14:]
            self._check_wand_hit(sx, sy)
            self._ensure_running()
        else:
            self._wand.active = False
            self._wand.trail.clear()
            self.update()
            self._stop_if_idle()

    def spawn_burst(
        self,
        kind: str,
        x: float,
        y: float,
        *,
        duration: float = 0.72,
        scale: float = 1.0,
        rise_px: float = 24.0,
    ) -> None:
        self._bursts.append(BurstParticle(kind=kind, x=x, y=y, duration=duration, scale=scale, rise_px=rise_px))
        self._ensure_running()

    # -- No-Webcam Test Hooks --
    def spawn_test_magic_ball(self, target_rect: QRect | None = None, *, from_left: bool = True) -> None:
        """Launch a glowing Magic Ball toward Yuki's bounding box for instant no-webcam testing."""
        self._sync_screen_geometry()
        tgt = target_rect or self._get_target_rect() or QRect(900, 400, 260, 310)
        geo = self.geometry()
        sx = float(geo.left() + 48) if from_left else float(geo.right() - 48)
        if abs(sx - tgt.center().x()) < 220:
            alt_left = float(max(geo.left() + 24, tgt.center().x() - 360))
            alt_right = float(min(geo.right() - 24, tgt.center().x() + 360))
            sx = alt_left if from_left else alt_right
            if abs(sx - tgt.center().x()) < 160:
                sx = alt_left if abs(alt_left - tgt.center().x()) >= abs(alt_right - tgt.center().x()) else alt_right
        sy = float(max(geo.top() + 80, tgt.center().y() - 60))
        flight_t = 0.58
        tx = float(tgt.center().x())
        ty = float(tgt.center().y() - 10)
        vx = (tx - sx) / flight_t
        vy = (ty - sy - 0.5 * self.GRAVITY_PX_S2 * flight_t * flight_t) / flight_t
        self._projectiles.append(MagicBallState(x=sx, y=sy, vx=vx, vy=vy, flying=True, trail=[(sx, sy)]))
        self._ensure_running()

    def spawn_test_wand_poke(self, target_rect: QRect | None = None) -> None:
        """Sweep a Magic Wand ribbon toward Yuki and trigger a star burst poke hit."""
        self._sync_screen_geometry()
        tgt = target_rect or self._get_target_rect() or QRect(900, 400, 260, 310)
        cx = float(tgt.center().x())
        cy = float(tgt.center().y() - tgt.height() * 0.12)
        self._wand.scripted_t = 0.0
        self._wand.scripted_pts = [
            (0.00, cx - 180.0, cy - 75.0),
            (0.22, cx - 95.0, cy - 18.0),
            (0.38, cx, cy),
            (0.55, cx - 70.0, cy + 22.0),
            (0.75, cx - 160.0, cy - 25.0),
        ]
        self._wand.trail.clear()
        self._wand.active = True
        self._ensure_running()

    def _get_target_rect(self) -> QRect | None:
        if self._target_rect_getter is None:
            return None
        try:
            r = self._target_rect_getter()
            if r is not None and r.isValid() and not r.isEmpty():
                return r
        except Exception:
            pass
        return None

    def _check_wand_hit(self, sx: float, sy: float, now: float | None = None) -> bool:
        ts = time.monotonic() if now is None else now
        if (ts - self._last_wand_poke_ts) < self.WAND_COOLDOWN_SEC:
            return False
        tgt = self._get_target_rect()
        if tgt is None:
            return False
        hit_box = QRectF(tgt).adjusted(14.0, 10.0, -14.0, -10.0)
        if hit_box.contains(QPointF(sx, sy)):
            self._last_wand_poke_ts = ts
            self.spawn_burst("star_burst", sx, sy, duration=0.68, scale=1.08, rise_px=12.0)
            self.spawn_burst("wand_cast", sx, sy - 8.0, duration=0.55, scale=0.85, rise_px=6.0)
            self.wand_poked.emit(sx, sy)
            return True
        return False

    def step_physics(self, dt: float, *, target_rect: QRect | None = None, roll: float | None = None) -> list[str]:
        """Pure physics advance (used by both QTimer and unit tests). Returns list of triggered reaction names."""
        dt = max(0.004, min(0.08, float(dt)))
        reactions: list[str] = []
        tgt = target_rect if target_rect is not None else self._get_target_rect()
        geo = self.geometry()

        # Advance active Magic Ball projectiles
        alive: list[MagicBallState] = []
        for ball in self._projectiles:
            ball.age += dt
            ball.vy += self.GRAVITY_PX_S2 * dt
            ball.x += ball.vx * dt
            ball.y += ball.vy * dt
            ball.trail.append((ball.x, ball.y))
            if len(ball.trail) > 12:
                ball.trail = ball.trail[-12:]

            hit = False
            if tgt is not None:
                hit_box = QRectF(tgt).adjusted(10.0, 10.0, -10.0, -10.0)
                if hit_box.contains(QPointF(ball.x, ball.y)):
                    hit = True
                    mood = self._mood_getter() if self._mood_getter is not None else "idle"
                    outcome = resolve_ball_reaction(mood, roll=roll)
                    self._bursts.append(BurstParticle("magic_burst", ball.x, ball.y, duration=0.72, scale=1.15, rise_px=8.0))
                    emote = "emote_caught" if outcome == "catch" else "emote_surprise_bubble"
                    self._bursts.append(
                        BurstParticle(
                            emote,
                            float(tgt.center().x() + tgt.width() * 0.24),
                            float(tgt.top() + tgt.height() * 0.16),
                            duration=1.15,
                            scale=0.95,
                            rise_px=26.0,
                        )
                    )
                    self.magic_ball_hit.emit(outcome, ball.x, ball.y)
                    reactions.append(f"ball_{outcome}")

            if not hit and ball.age < ball.max_age and geo.adjusted(-480, -480, 480, 480).contains(int(ball.x), int(ball.y)):
                alive.append(ball)
        self._projectiles = alive

        # Advance scripted wand sweep (for no-webcam test hook)
        if self._wand.scripted_pts:
            self._wand.scripted_t += dt
            pts = self._wand.scripted_pts
            t = self._wand.scripted_t
            if t >= pts[-1][0]:
                self._wand.scripted_pts = []
                self._wand.active = False
                self._wand.trail.clear()
            else:
                for i in range(len(pts) - 1):
                    t0, x0, y0 = pts[i]
                    t1, x1, y1 = pts[i + 1]
                    if t0 <= t <= t1:
                        u = (t - t0) / max(0.001, t1 - t0)
                        nx = x0 + (x1 - x0) * u
                        ny = y0 + (y1 - y0) * u
                        self._wand.angle_deg = math.degrees(math.atan2(y1 - y0, x1 - x0))
                        self._wand.x = nx
                        self._wand.y = ny
                        self._wand.trail.append((nx, ny))
                        if len(self._wand.trail) > 14:
                            self._wand.trail = self._wand.trail[-14:]
                        if self._check_wand_hit(nx, ny):
                            reactions.append("wand_poke")
                        break

        # Advance burst & emote particles
        self._bursts = [b for b in self._bursts if (b.age + dt) < b.duration]
        for b in self._bursts:
            b.age += dt

        return reactions

    def _on_tick(self) -> None:
        now = time.monotonic()
        dt = max(0.004, min(0.08, now - self._last_tick_ts))
        self._last_tick_ts = now
        self.step_physics(dt)
        self.update()
        self._stop_if_idle()

    def _draw_prop(
        self,
        painter: QPainter,
        key: str,
        cx: float,
        cy: float,
        *,
        scale: float = 1.0,
        opacity: float = 1.0,
        angle_deg: float = 0.0,
    ) -> None:
        sp = self._bank.props.get(key)
        if sp is None or sp.pixmap.isNull():
            return
        local_x = cx - self.geometry().left()
        local_y = cy - self.geometry().top()
        w = sp.logical_w * scale
        h = sp.logical_h * scale
        painter.save()
        painter.setOpacity(max(0.0, min(1.0, opacity)))
        painter.translate(local_x, local_y)
        if abs(angle_deg) > 0.1:
            painter.rotate(angle_deg)
        painter.drawPixmap(QRectF(-w / 2.0, -h / 2.0, w, h), sp.pixmap, QRectF(sp.pixmap.rect()))
        painter.restore()

    def paintEvent(self, _event) -> None:
        if not self.has_active_fx:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        # 1. Held/charging Magic Ball (with hands sparkle halo)
        if self._held_ball is not None and self._held_ball.active:
            hb = self._held_ball
            self._draw_prop(p, "magic_ball_hands", hb.x, hb.y, scale=0.95, opacity=0.88)
            self._draw_prop(p, "magic_ball", hb.x, hb.y, scale=1.05, opacity=0.98)

        # 2. Flying Magic Ball projectiles & fading trails
        for ball in self._projectiles:
            n = len(ball.trail)
            for idx, (tx, ty) in enumerate(ball.trail[:-1]):
                frac = (idx + 1) / float(max(1, n))
                self._draw_prop(p, "magic_ball_trail", tx, ty, scale=0.45 + 0.35 * frac, opacity=0.35 * frac)
            ang = math.degrees(math.atan2(ball.vy, ball.vx)) if math.hypot(ball.vx, ball.vy) > 5.0 else 0.0
            self._draw_prop(p, "magic_ball", ball.x, ball.y, scale=1.0, opacity=1.0, angle_deg=ang * 0.25)

        # 3. Magic Wand ribbon trail & tip cast
        if self._wand.active or self._wand.trail:
            tn = len(self._wand.trail)
            for idx, (wx, wy) in enumerate(self._wand.trail[:-1]):
                frac = (idx + 1) / float(max(1, tn))
                self._draw_prop(p, "magic_sparkle_trail", wx, wy, scale=0.4 + 0.4 * frac, opacity=0.55 * frac)
            self._draw_prop(p, "wand_ribbon", self._wand.x, self._wand.y, scale=0.95, opacity=0.92, angle_deg=self._wand.angle_deg * 0.35)

        # 4. Impact Bursts & Emotes
        for b in self._bursts:
            u = max(0.0, min(1.0, b.age / max(0.01, b.duration)))
            fade = max(0.0, min(1.0, (1.0 - u) * 1.4)) if u > 0.35 else min(1.0, u * 4.5 + 0.35)
            cur_scale = b.scale * (0.72 + 0.48 * math.sin(min(1.0, u * 1.4) * math.pi * 0.5))
            cur_y = b.y - b.rise_px * u
            self._draw_prop(p, b.kind, b.x, cur_y, scale=cur_scale, opacity=fade)

        p.end()

    def stop_and_hide(self) -> None:
        self._held_ball = None
        self._projectiles.clear()
        self._bursts.clear()
        self._wand = WandState()
        self._timer.stop()
        self.hide()


__all__ = [
    "BurstParticle",
    "MagicBallState",
    "MagicFxOverlayWindow",
    "WandState",
    "resolve_ball_reaction",
]
