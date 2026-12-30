"""Bounded transparent HWND_TOPMOST PySide6 Companion Overlay (P2: SpriteLoader, Live2D, 30/10 FPS Animator, 3-Tier Perch)."""

from __future__ import annotations

import gc
import logging
import math
import random
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from PySide6.QtCore import QObject, QPoint, QPointF, QRect, QRectF, QRunnable, QSize, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QColor, QCursor, QImageReader, QPainter, QPainterPath, QPen, QPixmap, QPixmapCache, QRegion, QTransform
from PySide6.QtWidgets import QApplication, QHBoxLayout, QVBoxLayout, QWidget

if TYPE_CHECKING:
    from jimmy_desktop.brain.llm_client import MultiProviderLLMClient
from jimmy_desktop.brain.local_replies import LocalReplyEngine, is_action_intent
from jimmy_desktop.brain.router import LocalIntentRouter
from jimmy_desktop.brain.telemetry import DesktopTelemetry, collect_telemetry
from jimmy_desktop.characters.live_animator import LiveCharacterAnimator, LivePose
from jimmy_desktop.characters.manager import CharacterManager
from jimmy_desktop.characters.registry import CHARACTER_REGISTRY, CHARACTER_STATES, CUTIEPIE_CHAR_ID, MIA_CHAR_ID, get_character_spec
from jimmy_desktop.characters.sprite_loader import render_glass_placeholder
from jimmy_desktop.config import AppSettings
from jimmy_desktop.core.state_bus import CompanionStateBus
from jimmy_desktop.platform.win32_policy import set_window_topmost_noactivate
from jimmy_desktop.ui.dock_geometry import (
    clamp_overlay_pos,
    compute_resized_overlay_pos,
    get_overlay_footprint,
)
from jimmy_desktop.ui.glass import PALETTE, UI_FONT_FAMILY, GlassPainter
from jimmy_desktop.vision.perch_targets import (
    DebouncedChromeScanner,
    LandmarkMatcher,
    SideSwingState,
    TaskbarHalfSitGeometry,
    WinEventPerchMonitor,
    avoid_caption_buttons,
    avoid_dock_rect,
    compute_perch_anchor_pos,
    compute_side_swing_state,
    compute_taskbar_half_sit_geometry,
    detect_taskbar_info,
    dodge_cursor,
    ease_out_cubic,
    get_taskbar_perch_target,
)
from jimmy_desktop.voice.hinglish_guard import enforce_hinglish_only

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ActionDispatchResult:
    ok: bool
    intent: str
    character: str
    renderer_kind: str
    reply: str


class CompanionActions:
    """Unified command dispatcher in OverlayWindow shared by HUD, Dock/Studio chat, and Voice."""

    def __init__(
        self,
        overlay: "OverlayWindow",
        *,
        reply_engine: LocalReplyEngine | None = None,
        tts_callback: Callable[[str], None] | None = None,
    ) -> None:
        self.overlay = overlay
        self._reply_engine = reply_engine or LocalReplyEngine()
        self._tts_callback = tts_callback
        self.bound_character: str = ""
        self.renderer_kind: str = "sprite"
        self.rebind()

    def set_tts_callback(self, fn: Callable[[str], None] | None) -> None:
        self._tts_callback = fn

    def rebind(self, char_id: str | None = None) -> str:
        """Bind dispatcher to the active character renderer after boot or character switch."""
        cid = (
            char_id
            or self.overlay.state_bus.active_character
            or self.overlay.char_manager.active_id
            or MIA_CHAR_ID
        ).strip()
        if cid == CUTIEPIE_CHAR_ID:
            if self.overlay.cutiepie_motion is None:
                self.overlay._init_cutiepie_hybrid_engine()
            kind = "cutiepie" if self.overlay.cutiepie_motion is not None else "sprite"
        else:
            kind = "sprite"
        self.bound_character = cid
        self.renderer_kind = kind
        return kind

    def _wake_overlay_if_hidden(self) -> None:
        ov = self.overlay
        if ov.state_bus.behavior == "SLEEP":
            ov.state_bus.set_behavior("FREE_ROAM")
        if not ov.isVisible():
            ov.show()

    def dispatch(
        self,
        intent: str,
        params: dict[str, Any] | None = None,
        *,
        raw_text: str = "",
        speak_tts: bool = True,
        show_feedback: bool = True,
    ) -> ActionDispatchResult:
        """Dispatch a routed intent to the currently bound character renderer with <300ms visible feedback."""
        ov = self.overlay
        intent_norm = (intent or "").strip().lower()
        p = dict(params or {})
        self.rebind()
        cid = self.bound_character
        kind = self.renderer_kind
        ok = False

        if intent_norm == "switch_character":
            target_cid = str(p.get("character") or "yuki").strip()
            ov.state_bus.set_active_character(target_cid)
            self.rebind(target_cid)
            cid = self.bound_character
            kind = self.renderer_kind
            ok = True
        elif intent_norm == "set_mic":
            ov.state_bus.set_voice_on(bool(p.get("enabled", False)))
            ok = True
        elif intent_norm == "expand_chat":
            ov.state_bus.request_chat_expand()
            ok = True
        elif intent_norm == "set_auto_dodge":
            en = bool(p.get("enabled", not ov.auto_dodge_enabled))
            ov.auto_dodge_enabled = en
            if kind == "cutiepie" and en and ov.cutiepie_motion is not None:
                ov.cutiepie_motion.trigger_tail_wag(bursts=2)
                ov.cutiepie_snapshot = ov.cutiepie_motion.step(0.016)
            ok = True
        elif intent_norm in (
            "open_app",
            "web_search",
            "open_url",
            "window_snap",
            "window_close",
            "window_minimize",
            "window_maximize",
            "window_restore",
            "volume_up",
            "volume_down",
            "volume_mute",
            "multi_command",
        ):
            from jimmy_desktop.system.quick_actions import execute_desktop_quick_action

            qres = execute_desktop_quick_action(intent_norm, p)
            ok = bool(qres.ok)
            p["_quick_reply"] = qres.message
            if ok and kind == "cutiepie" and ov.cutiepie_motion is not None:
                ov.cutiepie_motion.trigger_tail_wag(bursts=1)
                ov.cutiepie_snapshot = ov.cutiepie_motion.step(0.016)
        elif kind == "cutiepie" and ov.cutiepie_motion is not None:
            mot = ov.cutiepie_motion
            ov._sync_cutiepie_bounds()
            if intent_norm in ("greet", "wave", "bye"):
                self._wake_overlay_if_hidden()
                ov._posture_clip_y = 0
                if mot.mood == "sleepy":
                    mot.set_mood("idle")
                mot.trigger_wave()
                ov.cutiepie_snapshot = mot.step(0.016)
                ok = True
            elif intent_norm == "sleep":
                ov._posture_trans_active = False
                ov._clear_side_swing_offset()
                ov.is_speaking = False
                ov.park_at_side_edge()
                mot.enter_locked_sleep()
                ov.state_bus.set_behavior("SLEEP")
                ov.state_bus.set_mood("sleepy")
                if not ov.isVisible():
                    ov.show()
                ov.cutiepie_snapshot = mot.step(0.016)
                ov.update()
                ok = True
            elif intent_norm == "wake":
                self._wake_overlay_if_hidden()
                ov._posture_clip_y = 0
                ov._clear_side_swing_offset()
                mot.wake_from_sleep("stand")
                mot.set_mood("happy")
                mot.trigger_tail_wag(bursts=2)
                ov.state_bus.set_behavior("FREE_ROAM")
                ov.state_bus.set_mood("happy")
                ov.cutiepie_snapshot = mot.step(0.016)
                ok = True
            elif intent_norm in ("sit", "sit_left", "sit_right"):
                self._wake_overlay_if_hidden()
                side = (
                    "sit_right"
                    if (
                        intent_norm == "sit_right"
                        or str(p.get("side", "")).lower() == "right"
                        or "right" in raw_text.lower()
                    )
                    else "sit_left"
                )
                ov._posture_trans_active = False
                ov._clear_side_swing_offset()
                ov._snap_cutiepie_to_taskbar()
                mot.set_pose(side)
                ov.cutiepie_snapshot = mot.step(0.016)
                ok = True
            elif intent_norm == "stand":
                self._wake_overlay_if_hidden()
                ov._posture_clip_y = 0
                ov._clear_side_swing_offset()
                mot.set_pose("stand")
                ov.cutiepie_snapshot = mot.step(0.016)
                ok = True
            elif intent_norm in ("walk", "locomotion_free_roam"):
                self._wake_overlay_if_hidden()
                ov._posture_clip_y = 0
                ov._clear_side_swing_offset()
                if mot.mood == "sleepy":
                    mot.set_mood("idle")
                ov._sync_cutiepie_bounds()
                mot.trigger_walk_roam(float(ov.x()))
                ov.cutiepie_snapshot = mot.step(0.016)
                ok = True
            elif intent_norm == "stop":
                mot.stop_action()
                ov._posture_trans_active = False
                ov.target_x = float(ov.x())
                ov.target_y = float(ov.y())
                ov.cutiepie_snapshot = mot.step(0.016)
                ok = True
            elif intent_norm == "locomotion_dodge":
                ok = ov._execute_perch_impl("locomotion_dodge", p)
                mot.squash_spring.impulse(-0.9)
                ov.cutiepie_snapshot = mot.step(0.016)
            elif intent_norm == "happy":
                self._wake_overlay_if_hidden()
                if mot.pose_key == "sleep":
                    ov._posture_clip_y = 0
                    mot.set_pose("stand")
                mot.set_mood("happy")
                mot.trigger_tail_wag(bursts=3)
                ov.state_bus.set_mood("happy")
                ov.cutiepie_snapshot = mot.step(0.016)
                ok = True
            elif intent_norm == "sad":
                self._wake_overlay_if_hidden()
                if mot.pose_key == "sleep":
                    mot.set_pose("sit_left")
                mot.set_mood("sad")
                ov.state_bus.set_mood("sad")
                ov.cutiepie_snapshot = mot.step(0.016)
                ok = True
            elif intent_norm == "angry":
                self._wake_overlay_if_hidden()
                if mot.pose_key == "sleep":
                    mot.set_pose("sit_left")
                mot.set_mood("annoyed")
                ov.state_bus.set_mood("annoyed")
                ov.cutiepie_snapshot = mot.step(0.016)
                ok = True
            elif intent_norm == "shy":
                self._wake_overlay_if_hidden()
                ov._posture_clip_y = 0
                mot.set_mood("happy")
                mot.set_pose("shy_hands", hold_sec=2.8)
                ov.cutiepie_snapshot = mot.step(0.016)
                ok = True
            elif intent_norm in ("hair_touch", "catch", "shy_hands", "tail_wag"):
                ok = ov.trigger_cutiepie_action(intent_norm)
            elif intent_norm in (
                "perch_taskbar",
                "posture_taskbar_half_sit",
                "posture_side_swing",
                "posture_top_perch",
                "perch_tab",
                "perch_target",
            ):
                ok = ov._execute_perch_impl(intent_norm, p)
        else:
            # Custom PNG sprite renderer
            if intent_norm in ("greet", "wave", "bye"):
                self._wake_overlay_if_hidden()
                ov.state_bus.set_mood("happy")
                ov.animator.add_velocity_impulse(0.0, -95.0)
                ok = True
            elif intent_norm == "sleep":
                if not ov.isVisible():
                    ov.show()
                ov.state_bus.set_mood("sleepy")
                ok = True
            elif intent_norm in ("wake", "stand"):
                self._wake_overlay_if_hidden()
                if ov._posture_mode == "TASKBAR_HALF_SIT":
                    ov.apply_posture_mode("FREE_ROAM", announce=False)
                ov.state_bus.set_mood("idle")
                ov.animator.on_landing_impact(90.0)
                ok = True
            elif intent_norm in ("sit", "sit_left", "sit_right"):
                self._wake_overlay_if_hidden()
                ov.apply_posture_mode("TASKBAR_HALF_SIT", announce=False)
                ok = True
            elif intent_norm in ("walk", "locomotion_free_roam"):
                self._wake_overlay_if_hidden()
                ov.apply_posture_mode("FREE_ROAM", announce=False)
                ov._roam_pause_until = 0.0
                ov._step_free_roam_waypoint(time.monotonic())
                ok = True
            elif intent_norm == "stop":
                ov._posture_trans_active = False
                ov.target_x = float(ov.x())
                ov.target_y = float(ov.y())
                ok = True
            elif intent_norm == "happy":
                self._wake_overlay_if_hidden()
                ov.state_bus.set_mood("happy")
                ov.animator.add_velocity_impulse(0.0, -80.0)
                ok = True
            elif intent_norm == "sad":
                self._wake_overlay_if_hidden()
                ov.state_bus.set_mood("sleepy")
                ok = True
            elif intent_norm == "angry":
                self._wake_overlay_if_hidden()
                ov.state_bus.set_mood("annoyed")
                ok = True
            elif intent_norm == "shy":
                self._wake_overlay_if_hidden()
                ov.state_bus.set_mood("happy")
                ov.animator.add_velocity_impulse(45.0, 0.0)
                ok = True
            elif intent_norm in (
                "locomotion_dodge",
                "perch_taskbar",
                "posture_taskbar_half_sit",
                "posture_side_swing",
                "posture_top_perch",
                "perch_tab",
                "perch_target",
            ):
                ok = ov._execute_perch_impl(intent_norm, p)

        if ok and getattr(ov, "brain", None) is not None and not getattr(ov, "_applying_brain_outcome", False):
            try:
                if intent_norm == "sleep":
                    ov.brain.sleep_now(persist=True)
                elif intent_norm == "wake":
                    ov.brain.wake_up(persist=True)
                elif intent_norm in ("greet", "wave", "bye"):
                    ov.brain.record_interaction("greet", persist=True)
                elif intent_norm in ("hair_touch", "catch", "shy_hands", "tail_wag", "happy", "shy"):
                    ov.brain.record_interaction("pat", persist=True)
                else:
                    ov.brain.record_interaction("command", persist=True)
            except Exception:
                pass

        status_str = "ok" if ok else "unsupported"
        ov.state_bus._record("action_dispatched", f"{intent_norm} -> {cid} {status_str}")
        log.info("action_dispatched: %s -> %s %s", intent_norm, cid, status_str)

        disp_name = (
            ov.char_manager.get_speaker_name(cid)
            if hasattr(ov.char_manager, "get_speaker_name")
            else ov.char_manager.get_display_name(cid)
        )
        custom_quick_reply = str(p.get("_quick_reply") or "").strip()
        if custom_quick_reply:
            reply = enforce_hinglish_only(custom_quick_reply)
        elif ok:
            reply = self._reply_engine.reply_for_action(intent_norm, p, char_name=disp_name)
        else:
            reply = enforce_hinglish_only(f"Yeh action abhi {disp_name} pe supported nahi hai!")

        if show_feedback and reply:
            min_dur = 0
            if intent_norm in ("greet", "wave", "bye"):
                wave_ms = (
                    int(round(float(getattr(ov.cutiepie_motion, "WAVE_DURATION_SEC", 3.2)) * 1000.0))
                    if ov.cutiepie_motion is not None
                    else 3200
                )
                min_dur = max(3200, wave_ms)

            def _reveal_feedback() -> None:
                ov.show_bubble(reply, min_duration_ms=min_dur)
                ov.state_bus.emit_command_feedback(raw_text or intent_norm, reply)

            cb = self._tts_callback
            if (
                speak_tts
                and ov.state_bus.voice_on
                and cb is not None
                and getattr(cb, "supports_deferred_reveal", False)
            ):
                try:
                    cb(reply, _reveal_feedback)
                except Exception:
                    _reveal_feedback()
            else:
                _reveal_feedback()
                if speak_tts and ov.state_bus.voice_on and cb is not None:
                    try:
                        cb(reply)
                    except Exception:
                        pass

        ov.update()
        return ActionDispatchResult(
            ok=ok,
            intent=intent_norm,
            character=cid,
            renderer_kind=kind,
            reply=reply,
        )

    def dispatch_text(
        self,
        text: str,
        *,
        speak_tts: bool = True,
        show_feedback: bool = True,
    ) -> ActionDispatchResult | None:
        """Route raw text and dispatch if it resolves to an action intent."""
        clean = enforce_hinglish_only((text or "").strip(), fallback="")
        if not clean:
            return None
        dec = self.overlay.router.route(clean, log_sample=True)
        if is_action_intent(dec.intent):
            return self.dispatch(
                dec.intent,
                dec.params,
                raw_text=clean,
                speak_tts=speak_tts,
                show_feedback=show_feedback,
            )
        return None


class LocomotionState(str, Enum):
    FREE_ROAM = "FREE_ROAM"
    PERCH_TAB = "PERCH_TAB"
    PERCH_LANDMARK = "PERCH_LANDMARK"
    PERCH_TASKBAR = "PERCH_TASKBAR"
    TASKBAR_HALF_SIT = "TASKBAR_HALF_SIT"
    SIDE_SWING = "SIDE_SWING"
    DRAGGED = "DRAGGED"
    DODGE = "DODGE"
    SLEEP_HIDE = "SLEEP_HIDE"


def compute_click_through_mask(
    char_rect: tuple[int, int, int, int],
    bubble_rect: tuple[int, int, int, int] | None = None,
    pill_rect: tuple[int, int, int, int] | None = None,
) -> QRegion:
    """Build QRegion mask covering sprite + optional extra rects."""
    cx, cy, cw, ch = char_rect
    region = QRegion(QRect(cx, cy, max(1, cw), max(1, ch)))
    for extra in (bubble_rect, pill_rect):
        if extra is not None:
            ex, ey, ew, eh = extra
            if ew > 0 and eh > 0:
                region = region.united(QRect(ex, ey, ew, eh))
    return region


class _CategorySubStrip(QWidget):
    """Sleek Liquid-Glass side sub-strip revealed when clicking a category on QuickActionPill."""

    MARGIN = 12

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowFlags(
            Qt.WindowType.Tool
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.NoDropShadowWindowHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self._vbox = QVBoxLayout(self)
        self._vbox.setContentsMargins(self.MARGIN + 8, self.MARGIN + 8, self.MARGIN + 8, self.MARGIN + 8)
        self._vbox.setSpacing(4)
        self.action_buttons: dict[str, QWidget] = {}
        self._surface_w = 148
        self._surface_h = 44
        self.hide()

    def labels(self) -> list[str]:
        return list(self.action_buttons.keys())

    def set_items(self, items: list[tuple[Any, str, Callable[[], None]]]) -> None:
        from PySide6.QtWidgets import QPushButton

        while self._vbox.count():
            it = self._vbox.takeAt(0)
            w = it.widget()
            if w is not None:
                w.deleteLater()
        self.action_buttons.clear()

        for icon, label, cb in items:
            btn = QPushButton(label, self)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setFixedHeight(30)
            if icon is not None:
                try:
                    btn.setIcon(icon.icon(color=QColor("#E2E8F0")))
                except Exception:
                    pass
            btn.setStyleSheet(
                "QPushButton {"
                "  color: #F1F5F9; background: transparent; border: none; border-radius: 7px;"
                "  padding: 4px 10px; text-align: left; font-size: 12px; font-weight: 500;"
                "}"
                "QPushButton:hover { background: rgba(90, 200, 250, 0.22); color: #FFFFFF; }"
                "QPushButton:pressed { background: rgba(90, 200, 250, 0.34); }"
            )
            btn.clicked.connect(cb)
            self._vbox.addWidget(btn)
            self.action_buttons[label] = btn

        self._surface_w = 154
        self._surface_h = 16 + len(items) * 30 + max(0, len(items) - 1) * 4
        self.setFixedSize(self._surface_w + 2 * self.MARGIN, self._surface_h + 2 * self.MARGIN)
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        dpr = self.devicePixelRatioF() or 1.0
        surf = QRectF(self.MARGIN, self.MARGIN, self._surface_w, self._surface_h)
        GlassPainter.paint_surface(
            p,
            surf,
            14.0,
            dpr=dpr,
            margins=(self.MARGIN, self.MARGIN, self.MARGIN, self.MARGIN),
        )


class _OverlayToyFX:
    """Clean, clearly visible pure-QPainter/asset 2D toy FX (ONLY Throw Ball & Magic Wand; 0% idle CPU when inactive)."""

    def __init__(self) -> None:
        self.ball_active: bool = False
        self.ball_x: float = 0.0
        self.ball_y: float = 0.0
        self.ball_vx: float = 0.0
        self.ball_vy: float = 0.0
        self.ball_r: float = 16.0
        self.ball_ttl: float = 0.0
        self.ball_bounces: int = 0
        self.ball_spin: float = 0.0

        self.wand_active: bool = False
        self.wand_t: float = 0.0
        self.wand_dur: float = 1.4

        self._assets_loaded: bool = False
        self._ball_pix: QPixmap | None = None
        self._wand_pix: QPixmap | None = None
        self._star_pix: QPixmap | None = None

    def _ensure_assets(self) -> None:
        if self._assets_loaded:
            return
        self._assets_loaded = True
        try:
            import sys as _sys

            base_root = (
                Path(getattr(_sys, "_MEIPASS"))
                if getattr(_sys, "frozen", False) and hasattr(_sys, "_MEIPASS")
                else Path(__file__).resolve().parents[3]
            )
            fx_dir = base_root / "assets" / "yuki" / "fx_props"
            for attr, fname in (
                ("_ball_pix", "magic_ball.png"),
                ("_wand_pix", "wand_cast.png"),
                ("_star_pix", "star_burst.png"),
            ):
                fp = fx_dir / fname
                if fp.is_file():
                    pm = QPixmap(str(fp))
                    if not pm.isNull():
                        setattr(self, attr, pm)
        except Exception:
            pass

    @property
    def is_active(self) -> bool:
        return bool(self.ball_active or self.wand_active)

    def spawn_ball(self, w: float, h: float) -> None:
        self.ball_active = True
        self.ball_r = max(14.0, min(20.0, w * 0.085))
        self.ball_x = max(self.ball_r + 6.0, w * 0.14)
        self.ball_y = max(self.ball_r + 6.0, h * 0.18)
        self.ball_vx = max(110.0, w * 0.72)
        self.ball_vy = -65.0
        self.ball_ttl = 2.6
        self.ball_bounces = 0
        self.ball_spin = 0.0

    def spawn_magic_wand(self, w: float, h: float) -> None:
        self.wand_active = True
        self.wand_t = 0.0
        self.wand_dur = 1.4

    def step(self, dt: float, w: float, h: float) -> tuple[bool, bool]:
        """Advance ball / wand animation. Returns (is_active, bounced_this_step)."""
        step_dt = max(0.005, min(0.08, float(dt)))
        bounced = False
        if self.ball_active:
            self.ball_ttl -= step_dt
            self.ball_vy += 540.0 * step_dt
            self.ball_x += self.ball_vx * step_dt
            self.ball_y += self.ball_vy * step_dt
            self.ball_spin += self.ball_vx * step_dt * 0.08

            floor_y = max(self.ball_r + 8.0, h - self.ball_r - 10.0)
            if self.ball_y >= floor_y:
                self.ball_y = floor_y
                self.ball_vy = -abs(self.ball_vy) * 0.74
                self.ball_vx *= 0.94
                self.ball_bounces += 1
                bounced = True

            # Bounce cleanly off visible horizontal bounds (never clipped)
            left_x = self.ball_r + 6.0
            right_x = max(left_x + 10.0, w - self.ball_r - 6.0)
            if self.ball_x <= left_x:
                self.ball_x = left_x
                self.ball_vx = abs(self.ball_vx) * 0.88
                bounced = True
            elif self.ball_x >= right_x:
                self.ball_x = right_x
                self.ball_vx = -abs(self.ball_vx) * 0.88
                bounced = True

            if self.ball_ttl <= 0.0:
                self.ball_active = False

        if self.wand_active:
            self.wand_t += step_dt
            if self.wand_t >= self.wand_dur:
                self.wand_active = False

        return (self.is_active, bounced)

    @staticmethod
    def _draw_star(painter: QPainter, cx: float, cy: float, r: float, color: QColor) -> None:
        path = QPainterPath()
        for idx in range(8):
            ang = (math.pi / 4.0) * idx
            rad = r if (idx % 2 == 0) else (r * 0.34)
            px = cx + math.cos(ang) * rad
            py = cy + math.sin(ang) * rad
            if idx == 0:
                path.moveTo(px, py)
            else:
                path.lineTo(px, py)
        path.closeSubpath()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        painter.drawPath(path)

    def render(self, painter: QPainter, w: float, h: float) -> None:
        if not self.is_active:
            return
        self._ensure_assets()
        painter.save()
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        if self.wand_active:
            u = min(1.0, self.wand_t / max(0.1, self.wand_dur))
            fade = min(1.0, (1.0 - u) / 0.25) if u > 0.75 else min(1.0, u / 0.12)
            tip_x = w * (0.18 + 0.64 * u)
            tip_y = h * (0.30 + 0.12 * math.sin(u * math.pi * 2.0))
            painter.setOpacity(max(0.0, min(1.0, fade)))

            if self._wand_pix is not None:
                wsz = max(44.0, min(72.0, w * 0.32))
                wx = max(4.0, min(w - wsz - 4.0, tip_x - wsz * 0.5))
                wy = max(4.0, min(h - wsz - 4.0, tip_y - wsz * 0.35))
                painter.drawPixmap(QRectF(wx, wy, wsz, wsz), self._wand_pix, QRectF(self._wand_pix.rect()))
            else:
                painter.setPen(QPen(QColor(255, 209, 102, 245), 4.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                painter.drawLine(QPointF(tip_x - 32.0, tip_y + 28.0), QPointF(tip_x, tip_y))

            # Crisp glowing star sparkles around the wand tip
            if self._star_pix is not None:
                ssz = max(28.0, min(48.0, w * 0.22))
                painter.drawPixmap(
                    QRectF(tip_x - ssz * 0.5, tip_y - ssz * 0.5, ssz, ssz),
                    self._star_pix,
                    QRectF(self._star_pix.rect()),
                )
            for idx, (ox, oy, sr, col) in enumerate((
                (0.0, 0.0, 11.0, "#FFF3B0"),
                (-18.0, -14.0, 7.5, "#5AC8FA"),
                (16.0, -12.0, 8.0, "#FF6B9D"),
                (-12.0, 16.0, 6.5, "#E0AAFF"),
                (18.0, 10.0, 7.0, "#FFD166"),
            )):
                twinkle = 0.65 + 0.35 * math.sin(self.wand_t * 14.0 + idx * 1.4)
                c = QColor(col)
                c.setAlpha(int(245 * twinkle))
                self._draw_star(painter, tip_x + ox, tip_y + oy, sr * twinkle, c)

        if self.ball_active:
            fade = min(1.0, self.ball_ttl / 0.45)
            painter.setOpacity(max(0.0, min(1.0, fade)))
            cx = max(self.ball_r + 2.0, min(w - self.ball_r - 2.0, self.ball_x))
            cy = max(self.ball_r + 2.0, min(h - self.ball_r - 2.0, self.ball_y))
            d = self.ball_r * 2.0
            if self._ball_pix is not None:
                painter.save()
                painter.translate(cx, cy)
                painter.rotate(math.degrees(self.ball_spin))
                painter.drawPixmap(QRectF(-self.ball_r, -self.ball_r, d, d), self._ball_pix, QRectF(self._ball_pix.rect()))
                painter.restore()
            else:
                painter.setBrush(QColor(255, 107, 157, 245))
                painter.setPen(QPen(QColor(255, 255, 255, 235), 2.0))
                painter.drawEllipse(QPointF(cx, cy), self.ball_r, self.ball_r)
                sx = math.cos(self.ball_spin) * (self.ball_r * 0.62)
                sy = math.sin(self.ball_spin) * (self.ball_r * 0.62)
                painter.setPen(QPen(QColor(255, 230, 150, 230), 2.2))
                painter.drawLine(QPointF(cx - sx, cy - sy), QPointF(cx + sx, cy + sy))

        painter.restore()


class QuickActionPill(QWidget):
    """Categorized 3-Category Companion Pill (Play, Move, Pose) with sleek side sub-strip (zero Side Bar duplicates)."""

    CATEGORIES: tuple[str, ...] = ("Play", "Move", "Pose")

    # Play signals (ONLY 2 clean interactive effects)
    throw_ball_clicked = Signal()
    magic_wand_clicked = Signal()
    # Move signals
    walk_clicked = Signal()
    free_roam_clicked = Signal()
    sit_clicked = Signal()
    stay_here_clicked = Signal()
    # Pose signals
    wave_clicked = Signal()
    tail_wag_clicked = Signal()
    sleep_wake_clicked = Signal()
    # Legacy signal aliases kept for backward compatibility
    magic_fx_clicked = Signal()
    pet_happy_clicked = Signal()
    ask_mia_clicked = Signal()
    chat_clicked = Signal()
    studio_clicked = Signal()
    hide_clicked = Signal()
    voice_clicked = Signal()
    perch_clicked = Signal()
    mood_clicked = Signal()

    MARGIN = 16
    SURFACE_H = 50

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowFlags(
            Qt.WindowType.Tool
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.NoDropShadowWindowHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)

        row = QHBoxLayout(self)
        row.setContentsMargins(self.MARGIN + 10, self.MARGIN + 6, self.MARGIN + 10, self.MARGIN + 6)
        row.setSpacing(6)

        from qfluentwidgets import FluentIcon
        from jimmy_desktop.ui.edge_dock import DockIconButton

        self._sub_specs: dict[str, list[tuple[Any, str, Signal]]] = {
            "Play": [
                (getattr(FluentIcon, "GAME", FluentIcon.HEART), "Throw Ball", self.throw_ball_clicked),
                (getattr(FluentIcon, "IOT", FluentIcon.BRIGHTNESS), "Magic Wand", self.magic_wand_clicked),
            ],
            "Move": [
                (getattr(FluentIcon, "MOVE", FluentIcon.RIGHT_ARROW), "Walk", self.walk_clicked),
                (getattr(FluentIcon, "SYNC", FluentIcon.MOVE), "Free Roam", self.free_roam_clicked),
                (getattr(FluentIcon, "PIN", FluentIcon.DOWN), "Sit", self.sit_clicked),
                (getattr(FluentIcon, "PAUSE", FluentIcon.PIN), "Stay", self.stay_here_clicked),
            ],
            "Pose": [
                (getattr(FluentIcon, "PEOPLE", FluentIcon.HEART), "Wave", self.wave_clicked),
                (getattr(FluentIcon, "SYNC", FluentIcon.HEART), "Tail Wag", self.tail_wag_clicked),
                (getattr(FluentIcon, "QUIET_HOURS", FluentIcon.BRIGHTNESS), "Sleep / Wake", self.sleep_wake_clicked),
            ],
        }

        cat_specs = (
            ("Play", getattr(FluentIcon, "GAME", FluentIcon.IOT)),
            ("Move", getattr(FluentIcon, "MOVE", FluentIcon.RIGHT_ARROW)),
            ("Pose", getattr(FluentIcon, "HEART", FluentIcon.PEOPLE)),
        )
        self.categories: tuple[str, ...] = self.CATEGORIES
        self.buttons: list[DockIconButton] = []
        self.category_buttons: dict[str, DockIconButton] = {}
        self.sub_strip = _CategorySubStrip(None)
        self.active_category: str = ""

        for cat_name, icon in cat_specs:
            btn = DockIconButton(icon, cat_name, diameter=36, parent=self)
            btn.clicked.connect(lambda _c=False, cname=cat_name: self.toggle_category(cname))
            self.buttons.append(btn)
            self.category_buttons[cat_name] = btn
            row.addWidget(btn)

        self._surface_w = 10 * 2 + len(cat_specs) * 36 + (len(cat_specs) - 1) * 6
        self.setFixedSize(self._surface_w + 2 * self.MARGIN, self.SURFACE_H + 2 * self.MARGIN)
        self.hide()

    def toggle_category(self, cat_name: str) -> None:
        if self.active_category == cat_name and not self.sub_strip.isHidden():
            self.close_sub_strip()
            return
        self.open_category(cat_name)

    def open_category(self, cat_name: str) -> None:
        items_raw = self._sub_specs.get(cat_name)
        if not items_raw:
            return
        self.active_category = cat_name
        for cname, b in self.category_buttons.items():
            b.set_active_style(cname == cat_name)

        def _make_cb(sig: Signal) -> Callable[[], None]:
            def _fire() -> None:
                self.hide()
                sig.emit()

            return _fire

        self.sub_strip.set_items([(ic, lbl, _make_cb(sig)) for ic, lbl, sig in items_raw])
        scr = QApplication.primaryScreen()
        avail = scr.availableGeometry() if scr else QRect(0, 0, 1366, 728)
        # Prefer right side of pill; flip to left if near right screen edge
        sx = self.x() + self.width() - self.MARGIN + 2
        if sx + self.sub_strip.width() > avail.right():
            sx = self.x() - self.sub_strip.width() + self.MARGIN - 2
        sx = max(avail.left(), min(avail.right() - self.sub_strip.width(), sx))
        sy = max(avail.top(), min(avail.bottom() - self.sub_strip.height(), self.y()))
        self.sub_strip.move(sx, sy)
        self.sub_strip.show()
        self.sub_strip.raise_()

    def close_sub_strip(self) -> None:
        self.active_category = ""
        for b in self.category_buttons.values():
            b.set_active_style(False)
        self.sub_strip.hide()

    def hideEvent(self, event) -> None:
        self.close_sub_strip()
        super().hideEvent(event)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        dpr = self.devicePixelRatioF() or 1.0
        surf = QRectF(self.MARGIN, self.MARGIN, self._surface_w, self.SURFACE_H)
        GlassPainter.paint_surface(
            p,
            surf,
            27.0,
            dpr=dpr,
            margins=(self.MARGIN, self.MARGIN, self.MARGIN, self.MARGIN),
        )


def compute_bubble_duration_ms(text: str, *, min_duration_ms: int = 0) -> int:
    """Dynamic speech bubble display time: 2.5s + 60ms per char, capped at 15s (respecting min_duration_ms)."""
    base = min(15000, max(2500, 2500 + 60 * len(text or "")))
    return min(15000, max(base, int(min_duration_ms)))


class SpeechBubbleWindow(QWidget):
    """Auto-sized Apple-Glass speech bubble (QFontMetrics, max width 380, max 6 lines + clickable 'more...', smart screen flip)."""

    more_clicked = Signal(str)

    MARGIN = 16
    MAX_SURFACE_W = 380
    MIN_SURFACE_W = 140
    MAX_VISIBLE_LINES = 6

    def __init__(self) -> None:
        super().__init__(None)
        self.setWindowFlags(
            Qt.WindowType.Tool
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.NoDropShadowWindowHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self._text = ""
        self._display_text = ""
        self._has_more = False
        self._more_rect = QRectF()
        self._surf_w = 260
        self._surf_h = 64
        self.setFixedSize(self._surf_w + 2 * self.MARGIN, self._surf_h + 2 * self.MARGIN)
        self.hide()

    @property
    def full_text(self) -> str:
        return self._text

    @property
    def has_more_link(self) -> bool:
        return self._has_more

    def set_text_and_anchor(self, text: str, overlay_rect: QRect, avail_rects: list[QRect]) -> None:
        from PySide6.QtGui import QFontMetrics
        from jimmy_desktop.ui.glass import make_ui_font, sanitize_display_text

        font = make_ui_font(9)
        fm = QFontMetrics(font)
        self._text = sanitize_display_text((text or "").strip(), fm)
        if not self._text:
            self._display_text = ""
            self._has_more = False
            self.hide()
            return

        pad_x = 14
        pad_y = 10
        max_text_w = self.MAX_SURFACE_W - 2 * pad_x
        line_h = max(16, fm.lineSpacing())
        max_text_h = line_h * self.MAX_VISIBLE_LINES

        br = fm.boundingRect(QRect(0, 0, max_text_w, 10000), Qt.TextFlag.TextWordWrap, self._text)
        self._surf_w = max(self.MIN_SURFACE_W, min(self.MAX_SURFACE_W, br.width() + 2 * pad_x + 8))

        # Re-measure at final inner width
        final_inner_w = self._surf_w - 2 * pad_x
        br_final = fm.boundingRect(QRect(0, 0, final_inner_w, 10000), Qt.TextFlag.TextWordWrap, self._text)

        if br_final.height() > max_text_h:
            self._has_more = True
            # Trim cleanly by words so <= 6 lines fit without mid-word truncation + 'more...'
            words = self._text.split()
            lo, hi = 1, len(words)
            best = words[0]
            while lo <= hi:
                mid = (lo + hi) // 2
                cand = " ".join(words[:mid]) + "..."
                cb = fm.boundingRect(QRect(0, 0, final_inner_w, 10000), Qt.TextFlag.TextWordWrap, cand)
                if cb.height() <= max_text_h:
                    best = cand
                    lo = mid + 1
                else:
                    hi = mid - 1
            self._display_text = best
            self._surf_h = max_text_h + 2 * pad_y + 22  # Room for clickable 'more...'
            self.setCursor(Qt.CursorShape.PointingHandCursor)
        else:
            self._has_more = False
            self._display_text = self._text
            self._surf_h = max(44, br_final.height() + 2 * pad_y + 4)
            self.setCursor(Qt.CursorShape.ArrowCursor)

        self.setFixedSize(self._surf_w + 2 * self.MARGIN, self._surf_h + 2 * self.MARGIN)

        primary = avail_rects[0] if avail_rects else QRect(0, 0, 1366, 728)
        cx = overlay_rect.center().x() - self.width() // 2
        above_y = overlay_rect.top() - self.height() + 8
        below_y = overlay_rect.bottom() - 8

        if above_y >= primary.top():
            desired = QPoint(cx, above_y)
        elif below_y + self.height() <= primary.bottom() + 1:
            desired = QPoint(cx, below_y)
        else:
            # Flip beside overlay (prefer left if room, else right)
            left_x = overlay_rect.left() - self.width() + 8
            right_x = overlay_rect.right() - 8
            bx = left_x if left_x >= primary.left() else right_x
            desired = QPoint(bx, max(primary.top(), overlay_rect.top()))

        pos = clamp_overlay_pos(desired, self.size(), avail_rects)
        self.move(pos)
        self.show()
        self.update()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._has_more:
            self.more_clicked.emit(self._text)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def paintEvent(self, _event) -> None:
        if not self._display_text:
            return
        p = QPainter(self)
        dpr = self.devicePixelRatioF() or 1.0
        surf = QRectF(self.MARGIN, self.MARGIN, self._surf_w, self._surf_h)
        GlassPainter.paint_surface(
            p,
            surf,
            16.0,
            dpr=dpr,
            margins=(self.MARGIN, self.MARGIN, self.MARGIN, self.MARGIN),
        )
        from PySide6.QtGui import QFont
        from jimmy_desktop.ui.glass import make_ui_font

        p.setPen(QColor(PALETTE["fg"]))
        p.setFont(make_ui_font(9))
        bot_pad = -26 if self._has_more else -10
        p.drawText(
            surf.adjusted(14, 10, -14, bot_pad),
            Qt.TextFlag.TextWordWrap | Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft,
            self._display_text,
        )
        if self._has_more:
            self._more_rect = QRectF(surf.right() - 74, surf.bottom() - 24, 62, 18)
            p.setPen(QColor(PALETTE["cyan"]))
            p.setFont(make_ui_font(8, QFont.Weight.DemiBold))
            p.drawText(self._more_rect, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, "more...")


class _PoseCalibrationStore:
    """Lightweight per-character taskbar foot offset persistence."""

    def __init__(self, path: Path | None = None) -> None:
        from jimmy_desktop.config import AppPaths

        self.path = path or (AppPaths.from_root().root / "pose_calibration.json")
        self._offsets: dict[str, int] = {}
        try:
            if self.path.exists():
                import json

                raw = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    self._offsets = {str(k): int(v) for k, v in raw.items()}
        except Exception:
            self._offsets = {}

    def get_foot_offset(self, char_id: str) -> int:
        return int(self._offsets.get((char_id or MIA_CHAR_ID).strip(), 0))

    def set_foot_offset(self, char_id: str, offset_px: int, *, persist: bool = True) -> None:
        self._offsets[(char_id or MIA_CHAR_ID).strip()] = max(-60, min(60, int(offset_px)))
        if persist:
            try:
                import json

                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.path.write_text(json.dumps(self._offsets, indent=2), encoding="utf-8")
            except Exception:
                pass


class _WorkerSignals(QObject):
    telemetry_ready = Signal(object)
    reply_ready = Signal(str)


class _TelemetryWorker(QRunnable):
    def __init__(self, busy_procs: list[str], signals: _WorkerSignals) -> None:
        super().__init__()
        self.busy_procs = busy_procs
        self.signals = signals

    def run(self) -> None:
        try:
            self.signals.telemetry_ready.emit(collect_telemetry(self.busy_procs))
        except RuntimeError:
            pass


class OverlayWindow(QWidget):
    """Bounded frameless HWND_TOPMOST Companion Window with Live Animation & 3-Tier Perching."""

    open_studio_requested = Signal()
    face_id_requested = Signal()
    mic_requested = Signal()
    quick_chat_requested = Signal()
    bubble_more_requested = Signal(str)
    fallback_toast_requested = Signal(str)
    magic_fx_test_requested = Signal(str)  # "throw_ball" | "wand_poke" | "wave_hi"
    quit_requested = Signal()

    MAX_ROAM_SPEED_PX_SEC = 180.0

    def __init__(
        self,
        settings: AppSettings,
        char_manager: CharacterManager,
        fsm: Any = None,
        router: LocalIntentRouter | None = None,
        llm_client: MultiProviderLLMClient | None = None,
        state_bus: CompanionStateBus | None = None,
        *,
        dock_rect_provider: Callable[[], QRect | None] | None = None,
        avoid_windows_provider: Callable[[], list[QRect]] | None = None,
        enable_win_events: bool = False,
        brain: Any = None,
    ) -> None:
        super().__init__(None)
        self.settings = settings
        self.char_manager = char_manager
        self.fsm = fsm
        self.router = router or LocalIntentRouter()
        self.llm_client = llm_client
        self.state_bus = state_bus or CompanionStateBus(
            voice_on=settings.voice_on,
            vision_mode=settings.vision_mode,
            behavior=settings.behavior,
            posture_mode=settings.posture_mode,
            auto_dodge_enabled=settings.auto_dodge_enabled,
            active_character=settings.active_character,
            mia_scale=getattr(settings, "mia_scale", 1.0),
        )
        self._dock_rect_provider = dock_rect_provider
        self._avoid_windows_provider = avoid_windows_provider

        spec = get_character_spec(self.state_bus.active_character)
        self.animator = LiveCharacterAnimator(
            stiffness=spec.physics.stiffness,
            damping=spec.physics.damping,
            is_slime=spec.physics.is_slime,
        )

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.NoDropShadowWindowHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

        self._mia_scale: float = max(
            0.60,
            min(1.50, float(getattr(self.state_bus, "mia_scale", getattr(settings, "mia_scale", 1.0)))),
        )
        base_w, base_h = get_overlay_footprint(self.state_bus.active_character)
        self._footprint_w = max(80, int(round(base_w * self._mia_scale)))
        self._footprint_h = max(100, int(round(base_h * self._mia_scale)))
        self.setFixedSize(self._footprint_w, self._footprint_h)

        avail = self._primary_avail_rect()
        init_pos = clamp_overlay_pos(
            QPoint(avail.right() - self._footprint_w - 110, avail.bottom() - self._footprint_h - 40),
            self.size(),
            self._screen_avail_rects(),
        )
        self.move(init_pos)

        self.target_x = float(init_pos.x())
        self.target_y = float(init_pos.y())
        self.loco_state = (
            LocomotionState.SLEEP_HIDE
            if self.state_bus.behavior == "SLEEP"
            else (LocomotionState.PERCH_TAB if self.state_bus.behavior == "PERCH" else LocomotionState.FREE_ROAM)
        )
        self.mood = self.state_bus.mood
        self.is_speaking = False
        self._frame_idx = 0
        self._is_dragging = False
        self._drag_moved = False
        self._press_ts = 0.0
        self._drag_start_global = QPoint(0, 0)
        self._drag_offset = QPoint(0, 0)
        self._last_drag_pos = QPoint(0, 0)
        self._last_interaction_ts = 0.0
        self._gaze = (0.0, 0.0)
        self._mouth_open = 0.0
        self._live_pose: LivePose | None = None
        self._roam_pause_until = time.monotonic() + 2.0
        self._roam_rng = random.Random(42)
        self._active_perch_title = ""
        self._posture_mode: str = self.state_bus.posture_mode
        self._posture_clip_y: int = 0
        self._posture_peek_x: int = 0
        self._swing_t: float = 0.0
        self._swing_angle_deg: float = 0.0
        self._swing_pivot_norm: tuple[float, float] = (0.0, 0.25)
        self._last_half_sit: TaskbarHalfSitGeometry | None = None
        self._last_side_swing: SideSwingState | None = None

        self.bubble_text = ""
        self._bubble_ttl = 0
        self._bubble_hide_at: float = 0.0
        self._last_hair_pat_ts: float = -1e9
        self.HAIR_PAT_COOLDOWN_SEC: float = 5.0
        self.bubble_window = SpeechBubbleWindow()
        self.bubble_window.more_clicked.connect(self.bubble_more_requested.emit)
        self.guide_canvas: Any = None

        # Mia's 3-layer hybrid anime engine (assets/yuki/ + YukiMotionEngine + YukiHybridRenderer)
        self.cutiepie_motion: Any = None
        self.cutiepie_renderer: Any = None
        self.cutiepie_snapshot: Any = None
        self._cutiepie_timer = QTimer(self)
        self._cutiepie_timer.setTimerType(Qt.TimerType.CoarseTimer)
        self._cutiepie_timer.setInterval(36)  # ~28 FPS cap
        self._cutiepie_timer.timeout.connect(self._on_cutiepie_tick)
        self._cutiepie_last_tick_ts = time.monotonic()
        self._init_cutiepie_hybrid_engine()

        self._quick_pill: QuickActionPill | None = None
        self.toy_fx = _OverlayToyFX()

        self.chrome_scanner = DebouncedChromeScanner(debounce_sec=4.0)
        self.landmark_matcher = LandmarkMatcher()
        self.pool = QThreadPool.globalInstance()
        self._signals = _WorkerSignals()
        self._signals.telemetry_ready.connect(self._on_telemetry)
        self._signals.reply_ready.connect(self.show_bubble)

        # ONE 33ms QTimer for the overlay (stopped when hidden/SLEEP; throttles to 100ms after 20s idle)
        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(33)
        self._anim_timer.timeout.connect(self._on_tick)

        self._telemetry_timer = QTimer(self)
        self._telemetry_timer.setInterval(2500)
        self._telemetry_timer.timeout.connect(self._poll_telemetry_async)

        self._win_monitor: WinEventPerchMonitor | None = None
        if enable_win_events:
            self._win_monitor = WinEventPerchMonitor(debounce_sec=4.0, parent=self)
            self._win_monitor.window_event.connect(self._on_win_event)

        self.state_bus.active_character_changed.connect(self._on_bus_character_changed)
        self.state_bus.behavior_changed.connect(self._on_bus_behavior_changed)
        self.state_bus.posture_mode_changed.connect(self._on_bus_posture_changed)
        self.state_bus.auto_dodge_changed.connect(self._on_bus_auto_dodge_changed)
        self.state_bus.mood_changed.connect(self._on_bus_mood_changed)
        self.state_bus.audio_rms_changed.connect(self._on_bus_audio_rms_changed)
        self.state_bus.mia_scale_changed.connect(self._on_bus_mia_scale_changed)
        self.char_manager.sprite_loader.sprites_reloaded.connect(lambda _cid: self.update())

        self.context_menu_spec: dict[str, list[str]] = {
            "Root": [
                "Wave",
                "Tail Wag",
                "Magic FX",
                "Walk / Roam",
                "Sit",
                "Sleep / Wake",
                "Pet / Happy",
            ],
        }
        self.pose_calibration = _PoseCalibrationStore()
        self._posture_trans_active: bool = False
        self._posture_trans_start: float = 0.0
        self._posture_trans_dur: float = 0.60  # 600ms eased OutCubic transition
        self._posture_from_pos: tuple[float, float] = (float(self.x()), float(self.y()))
        self._posture_to_pos: tuple[float, float] = (float(self.x()), float(self.y()))
        self._posture_from_clip: float = 0.0
        self._posture_to_clip: float = 0.0
        self._posture_from_peek: float = 0.0
        self._posture_to_peek: float = 0.0
        self.state_bus.foot_offset_changed.connect(self._on_bus_foot_offset_changed)
        try:
            prim_scr = QApplication.primaryScreen()
            if prim_scr is not None:
                prim_scr.availableGeometryChanged.connect(lambda _r: self.reanchor_for_work_area_change())
        except Exception:
            pass

        self.brain: Any = None
        self._brain_sleep_visual: bool = False
        self._saved_auto_idle_before_sleep: bool | None = None
        self._applying_brain_outcome: bool = False
        self._brain_voice_prev_mode: str | None = None
        self._on_brain_sleep_voice_sync: Callable[[bool], None] | None = None
        if brain is not None:
            self.attach_brain(brain)
        if self._posture_mode != "FREE_ROAM":
            self.apply_posture_mode(self._posture_mode, announce=False, animate=False)
        self._sync_cutiepie_active_state()
        self.actions = CompanionActions(self)

    def _init_cutiepie_hybrid_engine(self) -> None:
        """Initialize CutiePie's 3-layer pre-scaled sprite hybrid renderer when `assets/yuki/manifest.json` exists."""
        try:
            from jimmy_desktop.core.motion_engine import YukiMotionEngine
            from jimmy_desktop.ui.yuki_companion import (
                DEFAULT_ASSETS_DIR,
                YukiHybridRenderer,
                get_shared_yuki_bank,
            )

            if (DEFAULT_ASSETS_DIR / "manifest.json").exists():
                dpr = min(1.25, float(self.devicePixelRatioF() or 1.0))
                target_h = max(240, min(300, self.height() - 8))
                bank = get_shared_yuki_bank(DEFAULT_ASSETS_DIR, display_height=target_h, dpr=dpr)
                if bank.loaded:
                    self.cutiepie_motion = YukiMotionEngine(auto_idle_life=True)
                    self.cutiepie_renderer = YukiHybridRenderer(bank)
                    self._sync_cutiepie_bounds()
                    self.cutiepie_snapshot = self.cutiepie_motion.step(0.016)
        except Exception:
            self.cutiepie_motion = None
            self.cutiepie_renderer = None
            self.cutiepie_snapshot = None

    def _sync_cutiepie_bounds(self) -> None:
        if self.cutiepie_motion is None:
            return
        avail = self._primary_avail_rect()
        min_x = float(avail.left() + 4)
        max_x = float(max(avail.left() + 44, avail.right() - self.width() - 4))
        self.cutiepie_motion.set_screen_bounds(min_x, max_x, float(self.x()))

    def _sync_cutiepie_active_state(self) -> None:
        """Run CutiePie's 28 FPS motion timer ONLY when CutiePie is active and visible; pause otherwise."""
        is_cp = (
            self.state_bus.active_character == CUTIEPIE_CHAR_ID
            and self.cutiepie_motion is not None
            and self.cutiepie_renderer is not None
        )
        if self.cutiepie_motion is not None:
            self.cutiepie_motion.set_active(is_cp)
        if is_cp and self.isVisible() and self.state_bus.behavior != "SLEEP":
            self._sync_cutiepie_bounds()
            self._cutiepie_last_tick_ts = time.monotonic()
            if not self._cutiepie_timer.isActive():
                self._cutiepie_timer.start()
        else:
            if self._cutiepie_timer.isActive():
                self._cutiepie_timer.stop()

    def _clear_side_swing_offset(self) -> None:
        """Reset stale SIDE_SWING horizontal peek/angle/loco_state so Mia stays centered at width/2."""
        self._posture_peek_x = 0
        self._swing_angle_deg = 0.0
        if self._posture_mode in ("TOP_PERCH", "SIDE_SWING"):
            self._posture_mode = "FREE_ROAM"
        if self.loco_state == LocomotionState.SIDE_SWING:
            self.loco_state = LocomotionState.FREE_ROAM

    def _snap_cutiepie_to_taskbar(self, *, side: str | None = None) -> None:
        self._clear_side_swing_offset()
        avail = self._primary_avail_rect()
        y = avail.bottom() - self.height() + 1
        if side == "right":
            x = max(avail.left() + 8, avail.right() - self.width() - 56)
        elif side == "left":
            x = avail.left() + 48
        else:
            x = max(avail.left() + 4, min(avail.right() - self.width() - 4, self.x()))
        self.move(int(x), int(y))
        self.target_x, self.target_y = float(x), float(y)
        self._sync_cutiepie_bounds()

    def compute_cutiepie_clip_bottom_px(self) -> int:
        """Reversed taskbar-sit leg clip: render full body unclipped across all poses including taskbar sit."""
        return 0

    def get_hair_hitbox_rect(self) -> QRectF:
        """Return clickable hair/crown region in local OverlayWindow coordinates for the active pose."""
        if (
            self.state_bus.active_character == CUTIEPIE_CHAR_ID
            and self.cutiepie_renderer is not None
            and self.cutiepie_snapshot is not None
        ):
            target = QRectF(
                4.0 + self._posture_peek_x,
                4.0,
                max(16.0, self.width() - 8.0),
                max(16.0, self.height() - 8.0),
            )
            return self.cutiepie_renderer.compute_hair_hitbox(target, self.cutiepie_snapshot)
        return QRectF(self.width() * 0.28, self.height() * 0.04, self.width() * 0.44, self.height() * 0.18)

    def is_hair_hit(self, local_pos: QPointF | QPoint) -> bool:
        pt = QPointF(local_pos)
        return self.get_hair_hitbox_rect().contains(pt)

    def trigger_hair_pat(self) -> bool:
        """Play happy hair-pat reaction + sparkle FX and boost Brain affection with per-pat cooldown."""
        applied = False
        if self.brain is not None and not self._applying_brain_outcome:
            try:
                if hasattr(self.brain, "record_hair_pat"):
                    applied, _out = self.brain.record_hair_pat(persist=True)
                else:
                    self.brain.record_interaction("pat", persist=True)
                    applied = True
            except Exception:
                applied = False
        else:
            now = time.monotonic()
            if (now - self._last_hair_pat_ts) >= self.HAIR_PAT_COOLDOWN_SEC:
                self._last_hair_pat_ts = now
                applied = True

        if self.state_bus.active_character == CUTIEPIE_CHAR_ID and self.cutiepie_motion is not None:
            self.cutiepie_motion.on_hair_pat()
            self.cutiepie_snapshot = self.cutiepie_motion.step(0.016)
        else:
            self.animator.add_velocity_impulse(0.0, -45.0)
        self.mood = "happy"
        self.state_bus.set_mood("happy")
        self.state_bus._record("hair_pat", self.state_bus.active_character)
        self.update()
        return applied

    def trigger_cutiepie_action(self, action: str) -> bool:
        """Execute a CutiePie pose/action command immediately (from context menu or voice/chat)."""
        if self.cutiepie_motion is None:
            return False
        act = (action or "").strip().lower()
        self._sync_cutiepie_bounds()
        if act in ("sit_left", "sit_right", "sleep"):
            self._posture_trans_active = False
            if self._posture_mode in ("TOP_PERCH", "SIDE_SWING"):
                self._posture_mode = "FREE_ROAM"
            self._snap_cutiepie_to_taskbar()
            self.cutiepie_motion.set_pose(act)
            if act == "sleep":
                self.cutiepie_motion.set_mood("sleepy")
        elif act in ("stand", "hair_touch", "catch", "shy_hands", "sit_glance"):
            self._posture_clip_y = 0
            self.cutiepie_motion.set_pose(act)
        elif act == "wave":
            self._posture_clip_y = 0
            self.cutiepie_motion.trigger_wave()
        elif act in ("walk", "walk_roam"):
            self._posture_clip_y = 0
            self.cutiepie_motion.trigger_walk_roam(float(self.x()))
        elif act == "tail_wag":
            self.cutiepie_motion.trigger_tail_wag(bursts=3)
        elif act == "brain_sleep":
            if self.brain is not None:
                self.brain.sleep_now(persist=True)
                return True
            return self.trigger_cutiepie_action("sleep")
        elif act == "brain_wake":
            if self.brain is not None:
                self.brain.wake_up(persist=True)
                return True
            return self.actions.dispatch("wake", speak_tts=False, show_feedback=False).ok
        elif act == "reset_taskbar":
            self._posture_trans_active = False
            self._posture_mode = "FREE_ROAM"
            self._snap_cutiepie_to_taskbar(side="right")
            self.cutiepie_motion.set_pose("sit_left")
        else:
            return False
        self.cutiepie_snapshot = self.cutiepie_motion.step(0.016)
        self.update()
        return True

    def handle_user_text(self, text: str, *, dispatch_quick_actions: bool = True) -> str | None:
        """Trigger live companion gestures/actions via unified CompanionActions dispatcher."""
        if dispatch_quick_actions:
            res = self.actions.dispatch_text(text, speak_tts=False, show_feedback=False)
        else:
            from jimmy_desktop.brain.local_replies import is_action_intent
            from jimmy_desktop.system.quick_actions import is_desktop_quick_intent

            dec = self.router.route(text, log_sample=False) if self.router is not None else None
            if dec is not None and is_action_intent(dec.intent) and not is_desktop_quick_intent(dec.intent):
                res = self.actions.dispatch(dec.intent, dec.params, raw_text=text, speak_tts=False, show_feedback=False)
            else:
                res = None
        if res is not None and res.ok:
            if res.intent in ("greet", "wave", "bye"):
                return "wave"
            if res.intent in ("sit", "sit_left", "sit_right"):
                if self.cutiepie_snapshot is not None:
                    return self.cutiepie_snapshot.pose_key
                return "sit_left"
            if res.intent in ("walk", "locomotion_free_roam"):
                return "walk"
            if res.intent in ("wake", "stand"):
                return "stand"
            return res.intent
        if self.state_bus.active_character != CUTIEPIE_CHAR_ID or self.cutiepie_motion is None:
            return None
        self._sync_cutiepie_bounds()
        triggered = self.cutiepie_motion.trigger_for_text(text)
        if triggered is None:
            return None
        if triggered in ("sit_left", "sit_right", "sleep"):
            self._posture_trans_active = False
            if self._posture_mode in ("TOP_PERCH", "SIDE_SWING"):
                self._posture_mode = "FREE_ROAM"
            self._snap_cutiepie_to_taskbar()
        else:
            self._posture_clip_y = 0
        self.cutiepie_snapshot = self.cutiepie_motion.step(0.016)
        self.update()
        return triggered

    def _on_cutiepie_tick(self) -> None:
        if (
            self.state_bus.active_character != CUTIEPIE_CHAR_ID
            or self.cutiepie_motion is None
            or not self.isVisible()
            or self.state_bus.behavior == "SLEEP"
        ):
            self._cutiepie_timer.stop()
            return

        try:
            now = time.monotonic()
            dt = max(0.005, min(0.08, now - self._cutiepie_last_tick_ts))
            self._cutiepie_last_tick_ts = now

            self._sync_cutiepie_bounds()
            self.cutiepie_motion.set_audio_rms(self.state_bus.audio_rms, is_speaking=self.is_speaking)
            snap = self.cutiepie_motion.step(dt)
            self.cutiepie_snapshot = snap

            # Reset stale posture clip immediately whenever CutiePie stands/walks/waves/performs full-leg actions
            if not snap.is_sitting_pose and self._posture_clip_y != 0:
                self._posture_clip_y = 0

            walk_dx = self.cutiepie_motion.consume_walk_dx()
            if abs(walk_dx) > 0.001 and not self._is_dragging and not self._posture_trans_active:
                avail = self._primary_avail_rect()
                min_x = avail.left() + 4
                max_x = max(min_x + 40, avail.right() - self.width() - 4)
                new_x = max(min_x, min(max_x, int(round(self.x() + walk_dx))))
                # Keep feet planted cleanly along taskbar when near taskbar
                taskbar_y = avail.bottom() - self.height() + 1
                new_y = taskbar_y if abs(self.y() - taskbar_y) <= 64 else self.y()
                self.move(new_x, new_y)
                self.target_x = float(new_x)
                self.target_y = float(new_y)
                self.cutiepie_motion.handle_screen_edge_clamp(float(new_x), float(min_x), float(max_x))

            self.update()
        except Exception as exc:
            log.debug("CutiePie tick error: %s", exc)

    # -- Screen helpers --
    @property
    def quick_pill(self) -> QuickActionPill:
        if self._quick_pill is None:
            pill = QuickActionPill(None)
            # Play (ONLY 2 clean silent effects)
            pill.throw_ball_clicked.connect(self.trigger_throw_ball)
            pill.magic_wand_clicked.connect(self.trigger_magic_wand)
            # Move (100% silent visual movement & positioning)
            pill.walk_clicked.connect(lambda: self.actions.dispatch("walk", speak_tts=False, show_feedback=False))
            pill.free_roam_clicked.connect(self._trigger_free_roam_silent)
            pill.sit_clicked.connect(lambda: self.actions.dispatch("sit", speak_tts=False, show_feedback=False))
            pill.stay_here_clicked.connect(self._trigger_stay_here_silent)
            # Pose (100% silent visual expressions & gestures)
            pill.wave_clicked.connect(lambda: self.actions.dispatch("wave", speak_tts=False, show_feedback=False))
            pill.tail_wag_clicked.connect(lambda: self.trigger_cutiepie_action("tail_wag"))
            pill.sleep_wake_clicked.connect(self._toggle_sleep_wake)
            # Legacy aliases
            pill.magic_fx_clicked.connect(self.trigger_throw_ball)
            pill.pet_happy_clicked.connect(self._trigger_pet_happy)
            self._quick_pill = pill
        return self._quick_pill

    def trigger_throw_ball(self) -> None:
        """Spawn a 100% silent 2D physics ball on Mia's overlay that bounces cleanly."""
        self.toy_fx.spawn_ball(float(self.width()), float(self.height()))
        if self.cutiepie_motion is not None:
            if self.cutiepie_motion.pose_key == "sleep":
                self.cutiepie_motion.set_pose("stand")
            self.cutiepie_motion.set_mood("happy")
            self.cutiepie_motion.trigger_tail_wag(bursts=1)
        self.state_bus.set_mood("happy")
        self._anim_timer.setInterval(33)
        if not self._anim_timer.isActive():
            self._anim_timer.start()
        self.update()

    def trigger_magic_wand(self) -> None:
        """Trigger a 100% silent glowing magic wand arc across Mia."""
        self.toy_fx.spawn_magic_wand(float(self.width()), float(self.height()))
        if self.cutiepie_motion is not None:
            if self.cutiepie_motion.pose_key == "sleep":
                self.cutiepie_motion.set_pose("stand")
            self.cutiepie_motion.set_mood("happy")
            self.cutiepie_motion.trigger_tail_wag(bursts=1)
        self.state_bus.set_mood("happy")
        self._anim_timer.setInterval(33)
        if not self._anim_timer.isActive():
            self._anim_timer.start()
        self.update()

    def _trigger_free_roam_silent(self) -> None:
        self.state_bus.set_behavior("FREE_ROAM")
        self.actions.dispatch("locomotion_free_roam", speak_tts=False, show_feedback=False)

    def _trigger_stay_here_silent(self) -> None:
        self.state_bus.set_behavior("PERCH")
        self.actions.dispatch("stop", speak_tts=False, show_feedback=False)

    def _trigger_pet_happy(self) -> None:
        self.trigger_hair_pat()
        if self.cutiepie_motion is not None:
            self.cutiepie_motion.trigger_tail_wag(bursts=2)
            self.cutiepie_snapshot = self.cutiepie_motion.step(0.016)
        self.update()

    def park_at_side_edge(self) -> tuple[int, int]:
        """Park Mia cleanly at the bottom-right side edge clamped to the current monitor work area."""
        from jimmy_desktop.core.motion_engine import compute_side_edge_park_pos

        avail = self._primary_avail_rect()
        px, py = compute_side_edge_park_pos(
            (avail.x(), avail.y(), avail.width(), avail.height()),
            max(1, self.width()),
            max(1, self.height()),
        )
        self.move(px, py)
        return (px, py)

    def _toggle_sleep_wake(self) -> None:
        is_sleeping = (
            self.state_bus.behavior == "SLEEP"
            or (self.cutiepie_motion is not None and self.cutiepie_motion.pose_key == "sleep")
        )
        if is_sleeping:
            self.actions.dispatch("wake", speak_tts=False, show_feedback=False)
        else:
            self.actions.dispatch("sleep", speak_tts=False, show_feedback=False)

    def _hide_to_tray(self) -> None:
        self.quick_pill.hide()
        self.hide()

    @staticmethod
    def _screen_avail_rects() -> list[QRect]:
        rects = [s.availableGeometry() for s in QApplication.screens()]
        return rects if rects else [QRect(0, 0, 1366, 728)]

    @staticmethod
    def _primary_avail_rect() -> QRect:
        scr = QApplication.primaryScreen()
        return scr.availableGeometry() if scr else QRect(0, 0, 1366, 728)

    @property
    def auto_dodge_enabled(self) -> bool:
        return self.settings.auto_dodge_enabled

    @auto_dodge_enabled.setter
    def auto_dodge_enabled(self, val: bool) -> None:
        want = bool(val)
        self.settings.auto_dodge_enabled = want
        self.state_bus.set_auto_dodge_enabled(want)

    @property
    def posture_mode(self) -> str:
        return self._posture_mode

    def _on_bus_auto_dodge_changed(self, enabled: bool) -> None:
        self.settings.auto_dodge_enabled = bool(enabled)

    @staticmethod
    def _primary_full_rect() -> QRect:
        scr = QApplication.primaryScreen()
        return scr.geometry() if scr else QRect(0, 0, 1366, 768)

    def reanchor_for_work_area_change(self) -> None:
        """Re-anchor posture cleanly on monitor work-area change or Explorer TaskbarCreated."""
        if self._posture_mode in ("TASKBAR_HALF_SIT", "SIDE_SWING", "TOP_PERCH"):
            self.apply_posture_mode(self._posture_mode, announce=False, animate=False)
        else:
            clamped = clamp_overlay_pos(self.pos(), self.size(), self._screen_avail_rects())
            self.move(clamped)
            self.target_x, self.target_y = float(clamped.x()), float(clamped.y())

    def _on_bus_foot_offset_changed(self, char_id: str, offset_px: int) -> None:
        self.pose_calibration.set_foot_offset(char_id, offset_px, persist=True)
        if self._posture_mode == "TASKBAR_HALF_SIT" and (
            char_id == (self.state_bus.active_character or self.char_manager.active_id)
        ):
            self.apply_posture_mode("TASKBAR_HALF_SIT", announce=False, animate=False)

    def _on_bus_posture_changed(self, mode: str) -> None:
        self.apply_posture_mode(mode, announce=False, animate=True)

    def _start_posture_transition(self, target_pos: QPoint, target_clip_y: int, target_peek_x: int, *, animate: bool) -> None:
        if not animate or not self.isVisible():
            self._posture_trans_active = False
            self._posture_clip_y = int(target_clip_y)
            self._posture_peek_x = int(target_peek_x)
            self.move(target_pos)
            self.target_x, self.target_y = float(target_pos.x()), float(target_pos.y())
            return
        self._posture_trans_active = True
        self._posture_trans_start = time.monotonic()
        self._posture_from_pos = (float(self.x()), float(self.y()))
        self._posture_to_pos = (float(target_pos.x()), float(target_pos.y()))
        self._posture_from_clip = float(self._posture_clip_y)
        self._posture_to_clip = float(target_clip_y)
        self._posture_from_peek = float(self._posture_peek_x)
        self._posture_to_peek = float(target_peek_x)
        self.target_x, self.target_y = float(target_pos.x()), float(target_pos.y())

    def apply_posture_mode(
        self,
        mode: str,
        *,
        edge: str | None = None,
        announce: bool = True,
        animate: bool = True,
    ) -> str:
        """Apply one of the 4 desktop posture modes: TASKBAR_HALF_SIT, SIDE_SWING, TOP_PERCH, FREE_ROAM."""
        norm = (mode or "FREE_ROAM").strip().upper()
        if norm not in ("TASKBAR_HALF_SIT", "SIDE_SWING", "TOP_PERCH", "FREE_ROAM"):
            norm = "FREE_ROAM"
        self._posture_mode = norm
        self.settings.posture_mode = norm
        if edge in ("left", "right"):
            self.settings.side_swing_edge = edge
        if self.state_bus.posture_mode != norm:
            self.state_bus.set_posture_mode(norm)

        avail = self._primary_avail_rect()
        full = self._primary_full_rect()
        dpr = self.devicePixelRatioF() or 1.0
        cid = self.state_bus.active_character or self.char_manager.active_id

        if norm == "TASKBAR_HALF_SIT":
            foot_off = self.pose_calibration.get_foot_offset(cid)
            geom = compute_taskbar_half_sit_geometry(
                self.size(),
                avail,
                char_id=cid,
                dpr=dpr,
                full_rect=full,
                foot_offset_px=foot_off,
                dock_rect=self._dock_rect(),
                preferred_x=self.x(),
            )
            self._last_half_sit = geom
            self._swing_angle_deg = 0.0
            self.loco_state = LocomotionState.TASKBAR_HALF_SIT
            if cid == CUTIEPIE_CHAR_ID and self.cutiepie_motion is not None:
                if self.cutiepie_motion.pose_key not in ("sit_left", "sit_right", "sleep"):
                    self.cutiepie_motion.set_pose("sit_left")
                self.cutiepie_snapshot = self.cutiepie_motion.step(0.016)
            self._start_posture_transition(geom.window_pos, geom.clip_offset_y, 0, animate=animate)
            if not self.isVisible() and self.state_bus.behavior != "SLEEP":
                self.show()
            if announce:
                self.show_bubble("Taskbar Half-Sit ON!")
        elif norm == "SIDE_SWING":
            sw_edge = edge or self.settings.side_swing_edge or "left"
            sw = compute_side_swing_state(
                self._swing_t,
                sw_edge,
                self.size(),
                avail,
                dock_rect=self._dock_rect(),
            )
            self._last_side_swing = sw
            self._swing_angle_deg = sw.pendulum_angle_deg
            self._swing_pivot_norm = sw.pivot_norm
            self.loco_state = LocomotionState.SIDE_SWING
            self._start_posture_transition(sw.window_pos, 0, sw.peek_offset_x, animate=animate)
            if not self.isVisible() and self.state_bus.behavior != "SLEEP":
                self.show()
            if announce:
                self.show_bubble(f"Side Swing ({sw.side.title()}) ON!")
        elif norm == "TOP_PERCH":
            self._swing_angle_deg = 0.0
            self._posture_clip_y = 0
            self._posture_peek_x = 0
            self.set_locomotion(LocomotionState.PERCH_TAB)
        else:  # FREE_ROAM
            self._swing_angle_deg = 0.0
            self._start_posture_transition(self.pos(), 0, 0, animate=animate)
            self.loco_state = LocomotionState.FREE_ROAM
            if not self.isVisible() and self.state_bus.behavior != "SLEEP":
                self.show()
            if announce:
                self.show_bubble("Free-Roam ON!")

        self.update()
        return norm

    @property
    def sprite_size(self) -> int:
        return min(self._footprint_w, self._footprint_h)

    def _on_bus_audio_rms_changed(self, rms: float) -> None:
        self.animator.set_audio_rms(rms)
        if self.cutiepie_motion is not None:
            self.cutiepie_motion.set_audio_rms(rms, is_speaking=self.is_speaking)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        set_window_topmost_noactivate(int(self.winId()))
        if self.state_bus.behavior != "SLEEP":
            self._anim_timer.setInterval(33)
            if not self._anim_timer.isActive():
                self._anim_timer.start()
            if not self._telemetry_timer.isActive():
                self._telemetry_timer.start()
            if self._win_monitor is not None and not self._win_monitor.isRunning():
                self._win_monitor.start()
        self._sync_cutiepie_active_state()

    def ensure_visible_on_screen(self) -> QPoint:
        """Guarantee OverlayWindow is sized, clamped inside the primary monitor work area, visible, and topmost."""
        if self.width() <= 0 or self.height() <= 0:
            self.setFixedSize(max(80, int(self._footprint_w)), max(100, int(self._footprint_h)))
        avail = self._primary_avail_rect()
        clamped = clamp_overlay_pos(self.pos(), self.size(), [avail])
        if clamped != self.pos():
            self.move(clamped)
            self.target_x = float(clamped.x())
            self.target_y = float(clamped.y())
        if not self.isVisible():
            self.show()
        self.raise_()
        set_window_topmost_noactivate(int(self.winId()))
        self._sync_cutiepie_active_state()
        return clamped

    def hideEvent(self, event) -> None:
        self._anim_timer.stop()
        self._cutiepie_timer.stop()
        self._telemetry_timer.stop()
        if self.cutiepie_motion is not None:
            self.cutiepie_motion.set_active(False)
        if self._quick_pill is not None:
            self._quick_pill.hide()
        self.bubble_window.hide()
        super().hideEvent(event)

    def attach_brain(self, brain: Any, *, sleep_voice_sync: Callable[[bool], None] | None = None) -> None:
        """Attach YukiBrain cleanly to OverlayWindow without spawning extra threads."""
        self.brain = brain
        if sleep_voice_sync is not None:
            self._on_brain_sleep_voice_sync = sleep_voice_sync
        if brain is not None and hasattr(brain, "add_listener"):
            brain.add_listener(self._on_brain_outcome)
            try:
                self.state_bus.emit_brain_snapshot(
                    {
                        "energy": round(float(brain.state.energy), 1),
                        "affection": round(float(brain.state.affection), 1),
                        "annoyance": round(float(brain.state.annoyance), 1),
                        "boredom": round(float(brain.state.boredom), 1),
                        "mood_label": brain.state.mood_label,
                        "circadian_phase": brain.state.circadian_phase,
                    }
                )
            except Exception:
                pass

    def _set_brain_sleep_visual(self, sleeping: bool) -> None:
        want = bool(sleeping)
        if want:
            self._brain_sleep_visual = True
            self._posture_trans_active = False
            self.target_x = float(self.x())
            self.target_y = float(self.y())
            if self.cutiepie_motion is not None:
                if self._saved_auto_idle_before_sleep is None:
                    self._saved_auto_idle_before_sleep = bool(self.cutiepie_motion.auto_idle_enabled)
                self.cutiepie_motion.set_auto_idle(False)
                self.cutiepie_motion.stop_action()
                self.cutiepie_motion.set_pose("sleep")
                self.cutiepie_motion.set_mood("sleepy")
                self.cutiepie_snapshot = self.cutiepie_motion.step(0.016)
            if self._cutiepie_timer.interval() != 120:
                self._cutiepie_timer.setInterval(120)
            if self._anim_timer.interval() != 100:
                self._anim_timer.setInterval(100)
            if self.isVisible():
                self.update()
            return

        if self._brain_sleep_visual:
            self._brain_sleep_visual = False
            if self.cutiepie_motion is not None and self._saved_auto_idle_before_sleep is not None:
                self.cutiepie_motion.set_auto_idle(self._saved_auto_idle_before_sleep)
                self._saved_auto_idle_before_sleep = None
            if self._cutiepie_timer.interval() != 36:
                self._cutiepie_timer.setInterval(36)
            if self._anim_timer.interval() != 33:
                self._anim_timer.setInterval(33)

    def _on_brain_outcome(self, outcome: Any) -> None:
        """Apply YukiBrain circadian/mood/proactive outcomes to MotionEngine, Live2D, FPS, and bubbles."""
        if outcome is None or self.brain is None:
            return
        self._applying_brain_outcome = True
        try:
            st = self.brain.state
            self.state_bus.emit_brain_snapshot(
                {
                    "energy": round(float(st.energy), 1),
                    "affection": round(float(st.affection), 1),
                    "annoyance": round(float(st.annoyance), 1),
                    "boredom": round(float(st.boredom), 1),
                    "mood_label": st.mood_label,
                    "circadian_phase": st.circadian_phase,
                }
            )
            if self.cutiepie_motion is not None:
                self.cutiepie_motion.set_mood_weights(getattr(outcome, "micro_weights", None))

            act = getattr(outcome, "pose_action", None)
            if act == "wind_down_yawn":
                self._brain_sleep_visual = False
                if self.cutiepie_motion is not None:
                    self.cutiepie_motion.set_pose("sit_glance", hold_sec=4.8)
                    self.cutiepie_motion.set_mood("sleepy")
                    self.cutiepie_snapshot = self.cutiepie_motion.step(0.016)
                self.mood = "sleepy"
            elif act == "sleep":
                self._set_brain_sleep_visual(True)
                self.mood = "sleepy"
            elif act == "groggy_wake":
                self._set_brain_sleep_visual(False)
                self._posture_clip_y = 0
                if self.cutiepie_motion is not None:
                    self.cutiepie_motion.set_pose("sit_left")
                    self.cutiepie_motion.set_mood("sleepy")
                    self.cutiepie_snapshot = self.cutiepie_motion.step(0.016)
                self.mood = "sleepy"
            elif act == "stretch_wake":
                self._set_brain_sleep_visual(False)
                self._posture_clip_y = 0
                if self.cutiepie_motion is not None:
                    self.cutiepie_motion.set_pose("stand")
                    self.cutiepie_motion.set_mood("happy")
                    self.cutiepie_motion.trigger_tail_wag(bursts=3)
                    self.cutiepie_snapshot = self.cutiepie_motion.step(0.016)
                self.mood = "happy"

            if (
                not self.is_speaking
                and not self._brain_sleep_visual
                and act is None
                and (self.cutiepie_motion is None or self.cutiepie_motion.pose_key != "sleep")
            ):
                if getattr(outcome, "mood_changed", False):
                    mm = getattr(outcome, "motion_mood", "idle")
                    self.mood = mm
                    if self.cutiepie_motion is not None:
                        self.cutiepie_motion.set_mood(mm)
                        self.cutiepie_snapshot = self.cutiepie_motion.step(0.016)

            if self._on_brain_sleep_voice_sync is not None:
                self._on_brain_sleep_voice_sync(bool(getattr(outcome, "named_wake_only", False)))

            speech = getattr(outcome, "speech_text", "")
            skind = getattr(outcome, "speech_kind", "") or "brain"
            popups_allowed = bool(getattr(self.settings, "proactive_popups_enabled", False))
            voice_busy = bool(
                self.is_speaking
                or self.state_bus.voice_activity in ("listening", "thinking", "speaking")
            )
            if speech and not voice_busy and (popups_allowed or skind not in ("proactive", "circadian_greeting", "circadian_wind_down")):
                self.show_bubble(speech)
                self.state_bus.emit_command_feedback(skind, speech)
                if (
                    self.state_bus.voice_on
                    and hasattr(self, "actions")
                    and getattr(self.actions, "_tts_callback", None) is not None
                ):
                    try:
                        self.actions._tts_callback(speech)
                    except Exception:
                        pass

            self.update()
        finally:
            self._applying_brain_outcome = False

    def closeEvent(self, event) -> None:
        if self.brain is not None:
            try:
                self.brain.stop_qt_timer()
                self.brain.flush()
            except Exception:
                pass
        self._anim_timer.stop()
        self._cutiepie_timer.stop()
        self._telemetry_timer.stop()
        if self.cutiepie_motion is not None:
            self.cutiepie_motion.set_active(False)
        QPixmapCache.clear()
        if self._win_monitor is not None:
            self._win_monitor.stop()
        if self._quick_pill is not None:
            self._quick_pill.close()
        self.bubble_window.close()
        if self.guide_canvas is not None:
            self.guide_canvas.close()
            self.guide_canvas = None
        super().closeEvent(event)

    # -- Character sizing & state bus --
    def _on_bus_character_changed(self, char_id: str) -> None:
        if char_id != CUTIEPIE_CHAR_ID:
            if self._cutiepie_timer.isActive():
                self._cutiepie_timer.stop()
            if self.cutiepie_motion is not None:
                self.cutiepie_motion.set_active(False)
        self.char_manager.release_inactive_caches(char_id)
        QPixmapCache.clear()
        gc.collect()

        try:
            self.char_manager.hot_swap(char_id)
        except Exception as exc:
            log.warning("Character switch warning for %s: %s", char_id, exc)
            self.fallback_toast_requested.emit(f"Switch warning ({char_id}): {str(exc)[:80]}")
        spec = get_character_spec(char_id)
        self.animator.set_physics(
            stiffness=spec.physics.stiffness,
            damping=spec.physics.damping,
            is_slime=spec.physics.is_slime,
        )
        self.settings.active_character = char_id
        self.refresh_sprite_scale()
        if char_id == CUTIEPIE_CHAR_ID and self._posture_mode == "FREE_ROAM":
            self._snap_cutiepie_to_taskbar()
        self._sync_cutiepie_active_state()
        if self._posture_mode in ("TASKBAR_HALF_SIT", "SIDE_SWING"):
            self.apply_posture_mode(self._posture_mode, announce=False)
        if hasattr(self, "actions"):
            self.actions.rebind(char_id)

    def _on_bus_behavior_changed(self, behavior: str) -> None:
        self.settings.behavior = behavior
        if behavior == "SLEEP":
            self.set_locomotion(LocomotionState.SLEEP_HIDE)
        elif behavior == "PERCH":
            self.set_locomotion(LocomotionState.PERCH_TAB)
        else:
            self.set_locomotion(LocomotionState.FREE_ROAM)
        self._sync_cutiepie_active_state()

    def _on_bus_mood_changed(self, mood: str) -> None:
        if (
            self.state_bus.active_character == CUTIEPIE_CHAR_ID
            and self.cutiepie_motion is not None
            and self.cutiepie_motion.pose_key == "sleep"
            and (mood or "").strip().lower() in ("idle", "speaking", "listening", "thinking")
        ):
            # Keep sleeping pose/mood intact while live voice finishes replying or returns to listening.
            self.cutiepie_motion.set_mood(mood)
            self.mood = "sleepy"
            self.update()
            return
        self.mood = mood
        self.animator.reset_idle_timer()
        if self.state_bus.active_character == CUTIEPIE_CHAR_ID and self.cutiepie_motion is not None:
            self.cutiepie_motion.set_mood(mood)
            self.cutiepie_snapshot = self.cutiepie_motion.step(0.016)
        self.update()

    def _on_bus_mia_scale_changed(self, scale: float) -> None:
        clamped = round(max(0.60, min(1.50, float(scale))), 2)
        self._mia_scale = clamped
        self.settings.mia_scale = clamped
        self.refresh_sprite_scale()

    def refresh_sprite_scale(self) -> None:
        char_id = self.state_bus.active_character or self.char_manager.active_id
        scale = max(
            0.60,
            min(1.50, float(getattr(self.state_bus, "mia_scale", getattr(self.settings, "mia_scale", 1.0)))),
        )
        self._mia_scale = round(scale, 2)
        base_w, base_h = get_overlay_footprint(char_id)
        new_w = max(80, int(round(base_w * self._mia_scale)))
        new_h = max(100, int(round(base_h * self._mia_scale)))
        old_pos = self.pos()
        old_size = self.size()
        avail = self._primary_avail_rect()
        was_on_taskbar = abs((old_pos.y() + old_size.height()) - (avail.bottom() + 1)) <= 24

        self._footprint_w, self._footprint_h = new_w, new_h
        new_pos = compute_resized_overlay_pos(
            old_pos,
            old_size,
            (new_w, new_h),
            self._screen_avail_rects(),
        )
        if was_on_taskbar:
            tb_y = max(avail.top(), avail.bottom() - new_h + 1)
            new_pos = QPoint(new_pos.x(), tb_y)
        self.setFixedSize(new_w, new_h)
        self.move(new_pos)
        self.target_x = float(new_pos.x())
        self.target_y = float(new_pos.y())
        self._sync_cutiepie_bounds()
        if self.bubble_window.isVisible() and self.bubble_text:
            self.bubble_window.set_text_and_anchor(
                self.bubble_text,
                self.geometry(),
                self._screen_avail_rects(),
            )
        self.update()

    def wheelEvent(self, event) -> None:
        """Strictly lock external wheel resizing: Mia size is controlled ONLY from Studio."""
        event.ignore()

    def _dock_rect(self) -> QRect | None:
        if self._dock_rect_provider is None:
            return None
        return self._dock_rect_provider()

    def _avoid_window_rects(self) -> list[QRect]:
        if self._avoid_windows_provider is None:
            return []
        try:
            return [r for r in self._avoid_windows_provider() if isinstance(r, QRect) and r.isValid()]
        except Exception:
            return []

    def set_locomotion(self, state: LocomotionState) -> None:
        self.loco_state = state
        self.animator.reset_idle_timer()
        if state == LocomotionState.SLEEP_HIDE:
            self.mood = "sleepy"
            self.hide()
        elif state in (LocomotionState.PERCH_TAB, LocomotionState.PERCH_LANDMARK, LocomotionState.PERCH_TASKBAR):
            self.mood = "happy"
            avail = self._primary_avail_rect()
            if state == LocomotionState.PERCH_TASKBAR:
                tg = get_taskbar_perch_target(
                    self.width(),
                    self.height(),
                    (avail.left(), avail.top(), avail.right() + 1, avail.bottom() + 1),
                )
                pos = avoid_dock_rect(QPoint(tg.x, tg.y), self.size(), self._dock_rect() or QRect(), self._screen_avail_rects())
                self.target_x, self.target_y = float(pos.x()), float(pos.y())
            else:
                pos = compute_perch_anchor_pos(
                    QRect(avail.center().x() - 90, max(0, avail.top() + 8), 180, 32),
                    self.size(),
                    get_character_spec(self.state_bus.active_character).seat_norm,
                    self._screen_avail_rects(),
                    self._dock_rect(),
                    avoid_window_rects=self._avoid_window_rects(),
                )
                self.target_x, self.target_y = float(pos.x()), float(pos.y())
            if not self.isVisible():
                self.show()
            self.show_bubble("Perch mode ON!")
        else:
            self.mood = "idle"
            if not self.isVisible():
                self.show()
            self.show_bubble("Free-Roam ON!")

    def _execute_perch_impl(self, intent: str, slots: dict | None = None) -> bool:
        """Low-level perch & dodge geometry handler called by CompanionActions."""
        _ = slots or {}
        if intent == "sleep":
            self.state_bus.set_behavior("SLEEP")
            return True
        if intent == "locomotion_free_roam":
            self.state_bus.set_behavior("FREE_ROAM")
            return True
        if intent == "perch_tab":
            self.state_bus.set_behavior("PERCH")
            self.set_locomotion(LocomotionState.PERCH_TAB)
            return True
        if intent == "perch_taskbar" or intent == "posture_taskbar_half_sit":
            self.state_bus.set_behavior("PERCH")
            self.apply_posture_mode("TASKBAR_HALF_SIT")
            return True
        if intent == "posture_side_swing":
            edge = str((slots or {}).get("edge") or self.settings.side_swing_edge or "left")
            self.apply_posture_mode("SIDE_SWING", edge=edge)
            return True
        if intent == "posture_top_perch":
            self.state_bus.set_behavior("PERCH")
            self.apply_posture_mode("TOP_PERCH")
            return True
        if intent == "perch_target":
            self.state_bus.set_behavior("PERCH")
            self.set_locomotion(LocomotionState.PERCH_LANDMARK)
            return True
        if intent == "locomotion_dodge":
            avail = self._primary_avail_rect()
            shifted = clamp_overlay_pos(
                QPoint(self.x() - 120 if self.x() > avail.center().x() else self.x() + 120, self.y()),
                self.size(),
                self._screen_avail_rects(),
            )
            self.target_x, self.target_y = float(shifted.x()), float(shifted.y())
            return True
        return False

    def execute_perch_command(self, intent: str, slots: dict | None = None) -> bool:
        """Tier 3 voice/chat command handler routed through CompanionActions."""
        if hasattr(self, "actions"):
            return self.actions.dispatch(intent, slots, speak_tts=False, show_feedback=False).ok
        return self._execute_perch_impl(intent, slots)

    def _on_win_event(self, hwnd: int, title: str, phys_rect: tuple[int, int, int, int]) -> None:
        if self.isVisible():
            set_window_topmost_noactivate(int(self.winId()))
        if self.loco_state not in (LocomotionState.PERCH_TAB, LocomotionState.PERCH_LANDMARK):
            return
        if self.state_bus.busy_state:
            return
        avail = self._primary_avail_rect()
        srect = (avail.left(), avail.top(), avail.right() + 1, avail.bottom() + 1)
        tabs = self.chrome_scanner.scan_if_needed(
            hwnd,
            title,
            self.width(),
            self.height(),
            srect,
            busy_background=self.state_bus.busy_state,
        )
        fg_qrect = QRect(phys_rect[0], phys_rect[1], max(1, phys_rect[2] - phys_rect[0]), max(1, phys_rect[3] - phys_rect[1]))
        avoid_wins = self._avoid_window_rects() + [fg_qrect]
        if tabs and self.loco_state == LocomotionState.PERCH_TAB:
            t0 = tabs[0]
            pos = avoid_dock_rect(QPoint(t0.x, t0.y), self.size(), self._dock_rect() or QRect(), self._screen_avail_rects())
            pos = avoid_caption_buttons(pos, self.size(), avoid_wins, self._screen_avail_rects())
            self.target_x, self.target_y = float(pos.x()), float(pos.y())
            self._active_perch_title = title
            return
        hit = self.landmark_matcher.find_landmark_on_title_change(title, fg_rect=phys_rect)
        if hit is not None:
            pos = compute_perch_anchor_pos(
                QRect(hit.x, hit.y, max(24, hit.width), max(24, hit.height)),
                self.size(),
                get_character_spec(self.state_bus.active_character).seat_norm,
                self._screen_avail_rects(),
                self._dock_rect(),
                avoid_window_rects=avoid_wins,
            )
            self.target_x, self.target_y = float(pos.x()), float(pos.y())
            self._active_perch_title = title
        elif self._active_perch_title and title != self._active_perch_title:
            # Target disappeared -> gracefully unperch to FREE_ROAM
            self._active_perch_title = ""
            self.state_bus.set_behavior("FREE_ROAM")

    def toggle_quick_pill(self) -> None:
        if not self.quick_pill.isHidden():
            self.quick_pill.hide()
            return
        avail = self._screen_avail_rects()
        desired = QPoint(
            self.x() + (self.width() - self.quick_pill.width()) // 2,
            self.y() - self.quick_pill.height() - 6,
        )
        pos = clamp_overlay_pos(desired, self.quick_pill.size(), avail)
        self.quick_pill.move(pos)
        self.quick_pill.show()

    def clear_bubble(self) -> None:
        """Clear any stale or proactive speech bubble immediately."""
        self.bubble_text = ""
        self._bubble_ttl = 0
        self._bubble_hide_at = 0.0
        self.bubble_window.hide()

    def show_bubble(self, text: str, ticks: int | None = None, *, min_duration_ms: int = 0) -> None:
        self.bubble_text = enforce_hinglish_only(text)
        dur_ms = compute_bubble_duration_ms(self.bubble_text, min_duration_ms=min_duration_ms)
        self._bubble_ttl = int(ticks) if ticks is not None else max(75, int(round(dur_ms / 33.0)))
        self._bubble_hide_at = (time.monotonic() + (dur_ms / 1000.0)) if ticks is None else 0.0
        if self.isVisible() and self.bubble_text:
            self.bubble_window.set_text_and_anchor(
                self.bubble_text,
                self.geometry(),
                self._screen_avail_rects(),
            )
        else:
            self.bubble_window.hide()

    def show_guide_highlight(
        self,
        rect: QRect | tuple[int, int, int, int] | None,
        label: str = "",
        duration_ms: int = 2500,
    ) -> None:
        if rect is None:
            if self.guide_canvas is not None:
                self.guide_canvas.hide()
                self.guide_canvas.deleteLater()
                self.guide_canvas = None
            return
        from jimmy_desktop.ui.guide_canvas import GuideAnnotationCanvas

        canvas = GuideAnnotationCanvas()
        self.guide_canvas = canvas
        canvas.finished.connect(self._on_guide_canvas_finished)
        safe_caption = enforce_hinglish_only(label, fallback="") if label else None
        canvas.show_highlight(rect, duration_ms=duration_ms, caption=safe_caption)

    def _on_guide_canvas_finished(self) -> None:
        self.guide_canvas = None

    def _poll_telemetry_async(self) -> None:
        self.pool.start(_TelemetryWorker(self.settings.busy_processes, self._signals))

    def _on_telemetry(self, snap: DesktopTelemetry) -> None:
        self.state_bus.set_busy_state(snap.busy_dev_active or snap.is_fullscreen)
        if self.brain is not None:
            self.brain.update_desktop_hint(
                idle_seconds=snap.idle_seconds,
                foreground_process=snap.foreground_process,
                is_fullscreen=snap.is_fullscreen,
                user_notification_state=getattr(snap, "user_notification_state", 5),
            )
            return
        if self.fsm is not None and hasattr(self.fsm, "step"):
            popups_on = bool(self.settings.proactive_enabled and getattr(self.settings, "proactive_popups_enabled", False))
            voice_busy = bool(
                self.is_speaking
                or self.state_bus.voice_activity in ("listening", "thinking", "speaking")
            )
            event = self.fsm.step(snap, proactive_enabled=bool(popups_on and not voice_busy))
            if not self.is_speaking:
                self.mood = event.mood
            if event.speak_text and popups_on and not voice_busy:
                self.show_bubble(event.speak_text)

    def _step_free_roam_waypoint(self, now: float) -> None:
        if self.state_bus.active_character == CUTIEPIE_CHAR_ID and self.cutiepie_motion is not None:
            # CutiePie's 3-layer MotionEngine drives autonomous taskbar walking/sitting directly
            return
        if self.loco_state != LocomotionState.FREE_ROAM or self._is_dragging:
            return
        dx = self.target_x - self.x()
        dy = self.target_y - self.y()
        if abs(dx) <= 2.0 and abs(dy) <= 2.0:
            if now >= self._roam_pause_until:
                avail = self._primary_avail_rect()
                pad_l = 8
                pad_r = 12
                nx = self._roam_rng.randint(avail.left() + pad_l, max(avail.left() + pad_l, avail.right() - self.width() - pad_r))
                ny = self._roam_rng.randint(max(0, avail.top() + 40), max(0, avail.bottom() - self.height() - 24))
                pos = avoid_dock_rect(QPoint(nx, ny), self.size(), self._dock_rect() or QRect(), self._screen_avail_rects())
                self.target_x, self.target_y = float(pos.x()), float(pos.y())
                self._roam_pause_until = now + self._roam_rng.uniform(4.5, 9.0)

    def _on_tick(self) -> None:
        if not self.isVisible() or (self.state_bus.behavior == "SLEEP" and not self.toy_fx.is_active):
            self._anim_timer.stop()
            return

        now = time.monotonic()
        self._frame_idx = (self._frame_idx + 1) % 2
        if self._bubble_ttl > 0:
            self._bubble_ttl -= 1
            if self._bubble_ttl == 0 and (self._bubble_hide_at <= 0.0 or now >= self._bubble_hide_at):
                self.bubble_text = ""
                self._bubble_hide_at = 0.0
                self.bubble_window.hide()
        elif self._bubble_hide_at > 0.0 and now >= self._bubble_hide_at and self.bubble_text:
            self.bubble_text = ""
            self._bubble_hide_at = 0.0
            self.bubble_window.hide()

        pos = QCursor.pos()
        recently_interacted = (now - self._last_interaction_ts) < 1.5
        if not self._is_dragging and not recently_interacted and self.settings.auto_dodge_enabled:
            scr = self._primary_avail_rect()
            srect = (scr.left(), scr.top(), scr.right() + 1, scr.bottom() + 1)
            dodged, nx, ny = dodge_cursor(
                self.x(),
                self.y(),
                self.width(),
                self.height(),
                pos.x(),
                pos.y(),
                srect,
                dodge_step_px=self.settings.dodge_distance_px,
                is_dragging=False,
            )
            if dodged:
                self.loco_state = LocomotionState.DODGE
                clamped = clamp_overlay_pos((nx, ny), self.size(), self._screen_avail_rects())
                self.move(clamped)
                self.target_x, self.target_y = float(clamped.x()), float(clamped.y())

        if self.loco_state == LocomotionState.FREE_ROAM:
            self._step_free_roam_waypoint(now)
        elif self._posture_mode == "SIDE_SWING" and self.loco_state == LocomotionState.SIDE_SWING:
            dt_sw = self._anim_timer.interval() / 1000.0
            self._swing_t += dt_sw
            sw = compute_side_swing_state(
                self._swing_t,
                self.settings.side_swing_edge,
                self.size(),
                self._primary_avail_rect(),
                dock_rect=self._dock_rect(),
            )
            self._last_side_swing = sw
            self._swing_angle_deg = sw.pendulum_angle_deg
            self._swing_pivot_norm = sw.pivot_norm
            self._posture_peek_x = sw.peek_offset_x
        elif not self._posture_trans_active and self._posture_peek_x != 0:
            self._posture_peek_x = 0

        vx = 0.0
        vy = 0.0
        dt = self._anim_timer.interval() / 1000.0
        if self._posture_trans_active:
            u = min(1.0, (now - self._posture_trans_start) / max(0.05, self._posture_trans_dur))
            e = ease_out_cubic(u)
            nx = int(round(self._posture_from_pos[0] + (self._posture_to_pos[0] - self._posture_from_pos[0]) * e))
            ny = int(round(self._posture_from_pos[1] + (self._posture_to_pos[1] - self._posture_from_pos[1]) * e))
            self._posture_clip_y = int(round(self._posture_from_clip + (self._posture_to_clip - self._posture_from_clip) * e))
            self._posture_peek_x = int(round(self._posture_from_peek + (self._posture_to_peek - self._posture_from_peek) * e))
            self.move(nx, ny)
            if u >= 1.0:
                self._posture_trans_active = False

        if not self._is_dragging and not self._posture_trans_active:
            dx = self.target_x - self.x()
            dy = self.target_y - self.y()
            dist = math.hypot(dx, dy)
            if dist > 1.5:
                max_step = self.MAX_ROAM_SPEED_PX_SEC * dt
                step_scale = min(0.16, max_step / dist) if dist > 0 else 0.0
                vx, vy = dx * step_scale, dy * step_scale
                clamped = clamp_overlay_pos(
                    (int(round(self.x() + vx)), int(round(self.y() + vy))),
                    self.size(),
                    self._screen_avail_rects(),
                )
                dr = self._dock_rect()
                if dr is not None:
                    clamped = avoid_dock_rect(clamped, self.size(), dr, self._screen_avail_rects())
                aw = self._avoid_window_rects()
                if aw:
                    clamped = avoid_caption_buttons(clamped, self.size(), aw, self._screen_avail_rects())
                self.move(clamped)

        pose = self.animator.step(
            dt=dt,
            base_mood=self.mood,
            char_center=(self.x() + self.width() / 2.0, self.y() + self.height() / 2.0),
            cursor_pos=(float(pos.x()), float(pos.y())),
            is_speaking=self.is_speaking,
            char_velocity=(vx / max(0.01, dt), vy / max(0.01, dt)),
        )
        self._live_pose = pose
        self._gaze = (pose.gaze_x, pose.gaze_y)
        self._mouth_open = pose.mouth_open

        # Advance 2D interactive toys & sparkles (0% idle CPU when inactive)
        toy_active = False
        if self.toy_fx.is_active:
            toy_active, bounced = self.toy_fx.step(dt, float(self.width()), float(self.height()))
            if bounced and self.cutiepie_motion is not None:
                self.cutiepie_motion.trigger_tail_wag(bursts=1)
            self.update()

        # Dynamic 30 FPS <-> 10 FPS idle power-saving switch
        want_interval = 33 if toy_active else (100 if pose.recommended_fps == 10 else 33)
        if self._anim_timer.interval() != want_interval:
            self._anim_timer.setInterval(want_interval)

        if not self._cutiepie_timer.isActive() or toy_active:
            self.update()

    # -- Mouse interactions (click <6px & <250ms vs smooth drag) --
    def mousePressEvent(self, event) -> None:
        now = time.monotonic()
        self._last_interaction_ts = now
        self.animator.reset_idle_timer()
        if event.button() == Qt.MouseButton.LeftButton:
            gpos = event.globalPosition().toPoint()
            self._is_dragging = True
            self._drag_moved = False
            self._press_ts = now
            self._drag_start_global = gpos
            self._last_drag_pos = gpos
            self._drag_offset = gpos - self.pos()
            if self.state_bus.active_character == CUTIEPIE_CHAR_ID and self.cutiepie_motion is not None:
                self.cutiepie_motion.on_drag_start()
            if self.fsm is not None and hasattr(self.fsm, "on_user_interaction"):
                self.fsm.on_user_interaction()
        elif event.button() == Qt.MouseButton.RightButton:
            self._open_context_menu(event.globalPosition().toPoint())

    def mouseMoveEvent(self, event) -> None:
        if self._is_dragging:
            gpos = event.globalPosition().toPoint()
            if (gpos - self._drag_start_global).manhattanLength() >= 6:
                self._drag_moved = True
                self.quick_pill.hide()
                self.loco_state = LocomotionState.DRAGGED
                self._posture_clip_y = 0
            if self._drag_moved:
                dv = gpos - self._last_drag_pos
                self._last_drag_pos = gpos
                self.animator.add_velocity_impulse(float(dv.x()) * 6.0, float(dv.y()) * 6.0)
                if self.state_bus.active_character == CUTIEPIE_CHAR_ID and self.cutiepie_motion is not None:
                    self.cutiepie_motion.on_drag_delta(float(dv.x()), float(dv.y()))
                clamped = clamp_overlay_pos(
                    gpos - self._drag_offset,
                    self.size(),
                    self._screen_avail_rects(),
                )
                self.move(clamped)
                self.target_x = float(clamped.x())
                self.target_y = float(clamped.y())
                if self.state_bus.active_character == CUTIEPIE_CHAR_ID:
                    self._sync_cutiepie_bounds()
                if self.bubble_window.isVisible():
                    self.bubble_window.set_text_and_anchor(
                        self.bubble_text,
                        self.geometry(),
                        self._screen_avail_rects(),
                    )

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._is_dragging:
            self._is_dragging = False
            elapsed_ms = (time.monotonic() - self._press_ts) * 1000.0
            dist = (event.globalPosition().toPoint() - self._drag_start_global).manhattanLength()
            if not self._drag_moved and dist < 6 and elapsed_ms < 250.0:
                if self.is_hair_hit(event.position()):
                    self.trigger_hair_pat()
                else:
                    if self.state_bus.active_character == CUTIEPIE_CHAR_ID and self.cutiepie_motion is not None:
                        self.cutiepie_motion.on_poke()
                    if self.brain is not None and not self._applying_brain_outcome:
                        self.brain.record_interaction("poke", persist=True)
                    self.toggle_quick_pill()
            else:
                self.animator.on_landing_impact(140.0)
                if self.state_bus.active_character == CUTIEPIE_CHAR_ID and self.cutiepie_motion is not None:
                    avail = self._primary_avail_rect()
                    taskbar_y = avail.bottom() - self.height() + 1
                    if abs(self.y() - taskbar_y) <= 55:
                        self.move(self.x(), taskbar_y)
                        self.target_y = float(taskbar_y)
                    else:
                        self._posture_clip_y = 0
                    self._sync_cutiepie_bounds()
                    self.cutiepie_motion.on_drag_end()
                if self.brain is not None and not self._applying_brain_outcome:
                    self.brain.record_interaction("drag", persist=True)
                self.loco_state = (
                    LocomotionState.PERCH_TAB
                    if self.state_bus.behavior == "PERCH"
                    else LocomotionState.FREE_ROAM
                )

    def mouseDoubleClickEvent(self, _event) -> None:
        self.quick_pill.hide()
        self.open_studio_requested.emit()

    def trigger_magic_wave(self, kind: str = "wave") -> str:
        """React to camera hand wave (or simulated wave) with wave animation + time-aware Hinglish greeting."""
        from datetime import datetime

        hour = datetime.now().hour
        if 5 <= hour < 12:
            reply = "Good morning! Wave dekh ke accha laga!"
        elif 12 <= hour < 17:
            reply = "Hey! Good afternoon, kaisa chal raha hai?"
        elif 17 <= hour < 22:
            reply = "Good evening! Hi hi!"
        else:
            reply = "Late night hi! Thoda rest bhi kar lena!"
        if self.cutiepie_motion is not None:
            self.cutiepie_motion.trigger_wave()
        self.state_bus.set_mood("happy")
        self.show_bubble(reply)
        self.state_bus.emit_command_feedback("[gesture:wave]", reply)
        if self.brain is not None and hasattr(self.brain, "on_user_chat"):
            try:
                self.brain.on_user_chat("hi")
            except Exception:
                pass
        return reply

    def trigger_magic_ball_reaction(self, outcome: str = "catch") -> str:
        """React to Magic Ball impact ('catch' -> catch pose + affection up; 'dodge' -> tilt + surprise)."""
        if outcome == "catch":
            reply = "Pakad liya! Nice throw!"
            if self.cutiepie_motion is not None:
                self.cutiepie_motion.set_pose("catch")
                self.cutiepie_motion.set_mood("happy")
                self.cutiepie_motion.on_hair_pat()
            self.state_bus.set_mood("happy")
            if self.brain is not None and hasattr(self.brain, "mood_engine"):
                try:
                    self.brain.mood_engine.affection = min(100.0, float(getattr(self.brain.mood_engine, "affection", 50.0)) + 2.0)
                except Exception:
                    pass
        else:
            reply = "Whoa! Bach gayi, fast throw tha!"
            if self.cutiepie_motion is not None:
                self.cutiepie_motion.on_poke()
                self.cutiepie_motion.set_mood("thinking")
            self.state_bus.set_mood("thinking")
        self.show_bubble(reply)
        self.state_bus.emit_command_feedback(f"[gesture:ball_{outcome}]", reply)
        return reply

    def trigger_wand_poke_reaction(self) -> str:
        """React to Magic Wand poke with pout/annoyed expression, spring tilt & playful Hinglish reply."""
        reply = "Hey! Wand se mat chhedo na, gussa aa jayega!"
        if self.cutiepie_motion is not None:
            self.cutiepie_motion.on_poke()
            self.cutiepie_motion.set_mood("annoyed")
        self.state_bus.set_mood("annoyed")
        self.show_bubble(reply)
        self.state_bus.emit_command_feedback("[gesture:wand_poke]", reply)
        return reply

    def build_context_menu(self):
        from qfluentwidgets import Action, FluentIcon, RoundMenu

        menu = RoundMenu(parent=self)

        play_menu = RoundMenu("Play", menu)
        play_menu.setIcon(getattr(FluentIcon, "GAME", FluentIcon.IOT))
        play_menu.addAction(
            Action(getattr(FluentIcon, "GAME", FluentIcon.HEART), "Throw Ball", triggered=lambda _c=False: self.trigger_throw_ball())
        )
        play_menu.addAction(
            Action(getattr(FluentIcon, "IOT", FluentIcon.BRIGHTNESS), "Magic Wand", triggered=lambda _c=False: self.trigger_magic_wand())
        )
        menu.addMenu(play_menu)

        move_menu = RoundMenu("Move", menu)
        move_menu.setIcon(getattr(FluentIcon, "MOVE", FluentIcon.RIGHT_ARROW))
        move_menu.addAction(
            Action(getattr(FluentIcon, "MOVE", FluentIcon.RIGHT_ARROW), "Walk", triggered=lambda _c=False: self.actions.dispatch("walk", speak_tts=False, show_feedback=False))
        )
        move_menu.addAction(
            Action(getattr(FluentIcon, "SYNC", FluentIcon.MOVE), "Free Roam", triggered=lambda _c=False: self._trigger_free_roam_silent())
        )
        move_menu.addAction(
            Action(getattr(FluentIcon, "PIN", FluentIcon.DOWN), "Sit", triggered=lambda _c=False: self.actions.dispatch("sit", speak_tts=False, show_feedback=False))
        )
        move_menu.addAction(
            Action(getattr(FluentIcon, "PAUSE", FluentIcon.PIN), "Stay", triggered=lambda _c=False: self._trigger_stay_here_silent())
        )
        menu.addMenu(move_menu)

        pose_menu = RoundMenu("Pose", menu)
        pose_menu.setIcon(getattr(FluentIcon, "HEART", FluentIcon.PEOPLE))
        pose_menu.addAction(
            Action(getattr(FluentIcon, "PEOPLE", FluentIcon.HEART), "Wave", triggered=lambda _c=False: self.actions.dispatch("wave", speak_tts=False, show_feedback=False))
        )
        pose_menu.addAction(
            Action(getattr(FluentIcon, "SYNC", FluentIcon.HEART), "Tail Wag", triggered=lambda _c=False: self.trigger_cutiepie_action("tail_wag"))
        )
        pose_menu.addAction(
            Action(getattr(FluentIcon, "QUIET_HOURS", FluentIcon.BRIGHTNESS), "Sleep / Wake", triggered=lambda _c=False: self._toggle_sleep_wake())
        )
        menu.addMenu(pose_menu)
        return menu

    def _open_context_menu(self, global_pos: QPoint) -> None:
        menu = self.build_context_menu()
        menu.exec(global_pos)

    def _cycle_test_mood(self) -> None:
        cur = self.mood if self.mood in CHARACTER_STATES else "idle"
        nxt = CHARACTER_STATES[(CHARACTER_STATES.index(cur) + 1) % len(CHARACTER_STATES)]
        self.state_bus.set_mood(nxt)

    def _cycle_character(self) -> None:
        pack = self.char_manager.cycle_next()
        if pack:
            self.state_bus.set_active_character(pack.pack_id)
            self.show_bubble(f"Switched to {pack.name}!")

    def _toggle_auto_dodge(self) -> None:
        nxt = not self.settings.auto_dodge_enabled
        self.settings.auto_dodge_enabled = nxt
        self.state_bus.set_auto_dodge_enabled(nxt)
        state_str = "ON" if nxt else "OFF"
        self.show_bubble(f"Cursor Auto-Dodge {state_str}!")

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        try:
            # Always clear full translucent surface to transparent before painting every frame (prevents ghosting/smearing!)
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
            painter.fillRect(self.rect(), Qt.GlobalColor.transparent)
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            painter.setClipRect(0, 0, self.width(), self.height())

            if self.state_bus.active_character == CUTIEPIE_CHAR_ID:
                if self.cutiepie_renderer is not None and self.cutiepie_snapshot is not None:
                    clip_px = self.compute_cutiepie_clip_bottom_px()
                    peek_x = self._posture_peek_x if self._posture_mode == "SIDE_SWING" else 0
                    self.cutiepie_renderer.render(
                        painter,
                        QRectF(
                            8.0 + peek_x,
                            4.0,
                            max(16.0, self.width() - 16.0),
                            max(16.0, self.height() - 10.0),
                        ),
                        self.cutiepie_snapshot,
                        clip_bottom_px=clip_px,
                    )
                    if self.toy_fx.is_active:
                        self.toy_fx.render(painter, float(self.width()), float(self.height()))
                    self.clearMask()
                    return
                ph_pix = render_glass_placeholder(CUTIEPIE_CHAR_ID, self.width(), self.height(), dpr=self.devicePixelRatioF() or 1.0, display_name="Mia", subtitle="Mia Companion")
                painter.drawPixmap(0, 0, ph_pix)
                if self.toy_fx.is_active:
                    self.toy_fx.render(painter, float(self.width()), float(self.height()))
                self.clearMask()
                return

            dpr = self.devicePixelRatioF() or 1.0
            pose = self._live_pose
            state = pose.effective_state if pose else self.mood
            draw_w = max(64, self.width() - 12)
            draw_h = max(64, self.height() - 12)

            frame = self.char_manager.get_sprite_frame(state, draw_w, draw_h, dpr=dpr)
            if frame.pixmap is None or frame.pixmap.isNull():
                # Glass placeholder card (NO transforms that distort text; subtle breath float only)
                ph_pix = render_glass_placeholder(self.state_bus.active_character, self.width(), self.height(), dpr=dpr)
                dy = int(round(pose.breath_offset_y)) if pose else 0
                painter.drawPixmap(0, dy, ph_pix)
                self.clearMask()
                return

            pix = frame.pixmap
            # Select mouth overlay if speaking and mouth_0..3 sprites exist
            mouth_pix = None
            if frame.mouth_frames and pose is not None and (pose.mouth_frame > 0 or self.is_speaking):
                mouth_pix = frame.mouth_frames[min(len(frame.mouth_frames) - 1, pose.mouth_frame)]

            pw = pix.width() / (pix.devicePixelRatio() or 1.0)
            ph = pix.height() / (pix.devicePixelRatio() or 1.0)

            # Anchor around bottom-center (shifted down cleanly by _posture_clip_y in TASKBAR_HALF_SIT)
            anchor_x = self.width() / 2.0 + float(self._posture_peek_x)
            anchor_y = float(self.height()) - 4.0 + float(self._posture_clip_y) + (pose.breath_offset_y if pose else 0.0)

            painter.save()
            xform = QTransform()
            if self._posture_mode == "SIDE_SWING" and abs(self._swing_angle_deg) > 0.05:
                piv_x = self.width() * self._swing_pivot_norm[0]
                piv_y = self.height() * self._swing_pivot_norm[1]
                xform.translate(piv_x, piv_y)
                xform.rotate(self._swing_angle_deg)
                xform.translate(-piv_x, -piv_y)
            xform.translate(anchor_x, anchor_y)
            if pose is not None:
                xform.rotate(pose.tilt_deg)
                xform.shear(pose.shear_x, 0.0)
                xform.scale(pose.squash_x * float(pose.facing), pose.squash_y)
            painter.setTransform(xform, combine=True)

            # Optional tail behind body
            if frame.parts.tail is not None and pose is not None:
                tx, ty = pose.tail_offset
                painter.drawPixmap(QPointF(-pw / 2.0 + tx, -ph + ty), frame.parts.tail)

            # Main sprite
            painter.drawPixmap(QPointF(-pw / 2.0, -ph), pix)
            if mouth_pix is not None:
                painter.drawPixmap(QPointF(-pw / 2.0, -ph), mouth_pix)

            # Optional ears & hands parts with secondary spring offsets
            if frame.parts.ears is not None and pose is not None:
                ex, ey = pose.ears_offset
                painter.drawPixmap(QPointF(-pw / 2.0 + ex, -ph + ey), frame.parts.ears)
            if frame.parts.hands is not None and pose is not None:
                hx, hy = pose.hands_offset
                painter.drawPixmap(QPointF(-pw / 2.0 + hx, -ph + hy), frame.parts.hands)

            # Procedural blink eyelid ONLY when blink fell back to idle without blink frame
            if pose is not None and pose.is_blinking and frame.needs_procedural_eyelid:
                eye_y = -ph * 0.62
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(20, 22, 32, 165))
                painter.drawRoundedRect(QRectF(-pw * 0.22, eye_y, pw * 0.16, 4.0), 2.0, 2.0)
                painter.drawRoundedRect(QRectF(pw * 0.06, eye_y, pw * 0.16, 4.0), 2.0, 2.0)

            painter.restore()
            if self.toy_fx.is_active:
                self.toy_fx.render(painter, float(self.width()), float(self.height()))
        except Exception as exc:
            log.debug("Overlay paintEvent error: %s", exc)
        finally:
            if painter.isActive():
                painter.end()
