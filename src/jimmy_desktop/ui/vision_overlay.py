"""Transparent click-through visual grounding overlay (pure Qt QPainter, ZERO Win32 blur).

Provides:
- 240 ms Click-Pulse Ring after every desktop click/double_click/right_click.
- "Show numbers" mode (`NumberOverlayController`) with UIA 1..N badges & 20 s auto-expiry.
- Normalized 0..1000 `box` / `line` / `label` / `clear_overlay` grounding annotations.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Callable

from jimmy_desktop.vision.uia_windows import UIASnapshot, capture_uia_snapshot

log = logging.getLogger(__name__)

CLICK_PULSE_DURATION_MS = 240
DEFAULT_NUMBERS_TTL_SEC = 20.0
MAX_NUMBER_BADGES = 48

_SHOW_NUMBERS_RE = re.compile(
    r"\b(?:show\s+numbers|numbers\s+dikhao|number\s+dikhao|badges\s+dikhao|show\s+badges)\b",
    re.IGNORECASE,
)
_CLICK_NUMBER_RE = re.compile(
    r"(?:\bclick(?:\s+on)?\s+(?:number\s+|#)?(\d{1,2})\b|\b(?:number\s+|#)?(\d{1,2})\s+(?:pe|par|ko)\s+click(?:\s+karo|\s+kar\s+do)?\b)",
    re.IGNORECASE,
)


def is_show_numbers_phrase(text: str) -> bool:
    return bool(_SHOW_NUMBERS_RE.search(text or ""))


def parse_click_number_phrase(text: str) -> int | None:
    """Parse 'click 4' or '4 pe click karo' into integer badge index 4 (or None)."""
    m = _CLICK_NUMBER_RE.search(text or "")
    if not m:
        return None
    raw = m.group(1) or m.group(2)
    if not raw:
        return None
    val = int(raw)
    return val if val >= 1 else None


def norm_to_px(
    nx: float,
    ny: float,
    bounds: tuple[int, int, int, int],
) -> tuple[int, int]:
    bx, by, bw, bh = bounds
    px = bx + int(round((max(0.0, min(1000.0, float(nx))) / 1000.0) * max(1, bw)))
    py = by + int(round((max(0.0, min(1000.0, float(ny))) / 1000.0) * max(1, bh)))
    return (px, py)


@dataclass(frozen=True)
class NumberBadge:
    index: int
    name: str
    role: str
    cx: int
    cy: int
    x: int
    y: int
    w: int
    h: int


@dataclass(frozen=True)
class OverlayAnnotation:
    kind: str  # "box" | "line" | "label"
    x: float
    y: float
    w: float = 0.0
    h: float = 0.0
    x2: float = 0.0
    y2: float = 0.0
    text: str = ""
    color: str = "#38BDF8"


class NumberOverlayController:
    """Tracks UIA-bound 1..N badges with 20 s auto-expiry and executes 'click N' directly on badge center."""

    def __init__(
        self,
        *,
        snapshot_fn: Callable[[], UIASnapshot] | None = None,
        bounds_fn: Callable[[], tuple[int, int, int, int]] | None = None,
        ttl_sec: float = DEFAULT_NUMBERS_TTL_SEC,
        clock_fn: Callable[[], float] | None = None,
        overlay_sink: Any = None,
    ) -> None:
        self._snapshot_fn = snapshot_fn or capture_uia_snapshot
        self._bounds_fn = bounds_fn or (lambda: (0, 0, 1920, 1080))
        self.ttl_sec = max(1.0, float(ttl_sec))
        self._clock = clock_fn or time.monotonic
        self._overlay_sink = overlay_sink

        self._badges: dict[int, NumberBadge] = {}
        self._expires_at: float = 0.0

    @property
    def is_active(self) -> bool:
        if not self._badges:
            return False
        if self._clock() >= self._expires_at:
            self.clear()
            return False
        return True

    @property
    def badges(self) -> list[NumberBadge]:
        if not self.is_active:
            return []
        return [self._badges[k] for k in sorted(self._badges)]

    def show_numbers(self, *, snapshot: UIASnapshot | None = None) -> list[NumberBadge]:
        snap = snapshot if snapshot is not None else self._snapshot_fn()
        badges: dict[int, NumberBadge] = {}
        for idx, ctrl in enumerate(snap.controls[:MAX_NUMBER_BADGES], start=1):
            cx, cy = ctrl.center
            badges[idx] = NumberBadge(
                index=idx,
                name=ctrl.name,
                role=ctrl.role,
                cx=int(round(cx)),
                cy=int(round(cy)),
                x=int(round(ctrl.x)),
                y=int(round(ctrl.y)),
                w=max(1, int(round(ctrl.width))),
                h=max(1, int(round(ctrl.height))),
            )
        self._badges = badges
        self._expires_at = self._clock() + self.ttl_sec if badges else 0.0
        if self._overlay_sink is not None and hasattr(self._overlay_sink, "set_number_badges"):
            try:
                self._overlay_sink.set_number_badges(list(badges.values()), ttl_ms=int(self.ttl_sec * 1000))
            except Exception:
                pass
        return list(badges.values())

    def get_badge(self, number: int) -> NumberBadge | None:
        if not self.is_active:
            return None
        return self._badges.get(int(number))

    def clear(self) -> None:
        self._badges.clear()
        self._expires_at = 0.0
        if self._overlay_sink is not None and hasattr(self._overlay_sink, "clear_numbers"):
            try:
                self._overlay_sink.clear_numbers()
            except Exception:
                pass

    def click_number(
        self,
        number: int,
        *,
        desktop_executor: Any,
        bounds: tuple[int, int, int, int] | None = None,
    ) -> Any:
        """Click directly on badge #N's bound center via DesktopExecutor (converting to 0..1000 coords)."""
        badge = self.get_badge(number)
        if badge is None:
            raise LookupError(f"Number badge #{number} not active or expired.")
        bx, by, bw, bh = bounds if bounds is not None else self._bounds_fn()
        nx = max(0.0, min(1000.0, ((badge.cx - bx) / max(1.0, float(bw))) * 1000.0))
        ny = max(0.0, min(1000.0, ((badge.cy - by) / max(1.0, float(bh))) * 1000.0))
        step = {
            "action": "click",
            "x": round(nx, 2),
            "y": round(ny, 2),
            "target": badge.name,
            "effect": "none",
        }
        res = desktop_executor.execute_steps([step], include_fresh_jpeg=True)
        self.clear()
        return res


class VisionOverlayController:
    """Lazy-created fullscreen click-through Qt QPainter overlay controller (hidden when idle, ZERO Win32 blur)."""

    def __init__(self, *, bounds_fn: Callable[[], tuple[int, int, int, int]] | None = None) -> None:
        self._bounds_fn = bounds_fn or (lambda: (0, 0, 1920, 1080))
        self._window: Any = None
        self._annotations: list[OverlayAnnotation] = []
        self._badges: list[NumberBadge] = []
        self._last_pulse: tuple[int, int, int] | None = None

    @property
    def annotations(self) -> tuple[OverlayAnnotation, ...]:
        return tuple(self._annotations)

    @property
    def last_pulse(self) -> tuple[int, int, int] | None:
        return self._last_pulse

    def _ensure_window(self) -> Any:
        if self._window is not None:
            return self._window
        try:
            from PySide6.QtWidgets import QApplication

            if QApplication.instance() is None:
                return None
            self._window = _create_vision_overlay_window(self._bounds_fn())
            return self._window
        except Exception:
            return None

    def show_click_pulse(self, x_px: int, y_px: int, *, duration_ms: int = CLICK_PULSE_DURATION_MS) -> None:
        self._last_pulse = (int(x_px), int(y_px), int(duration_ms))
        win = self._ensure_window()
        if win is not None:
            win.trigger_click_pulse(int(x_px), int(y_px), duration_ms=int(duration_ms))

    def add_box(self, x: float, y: float, w: float, h: float, *, text: str = "", color: str = "#38BDF8") -> OverlayAnnotation:
        ann = OverlayAnnotation(kind="box", x=x, y=y, w=w, h=h, text=text, color=color)
        self._annotations.append(ann)
        win = self._ensure_window()
        if win is not None:
            win.set_annotations(self._annotations)
        return ann

    def add_line(self, x: float, y: float, x2: float, y2: float, *, color: str = "#38BDF8") -> OverlayAnnotation:
        ann = OverlayAnnotation(kind="line", x=x, y=y, x2=x2, y2=y2, color=color)
        self._annotations.append(ann)
        win = self._ensure_window()
        if win is not None:
            win.set_annotations(self._annotations)
        return ann

    def add_label(self, x: float, y: float, text: str, *, color: str = "#38BDF8") -> OverlayAnnotation:
        ann = OverlayAnnotation(kind="label", x=x, y=y, text=text, color=color)
        self._annotations.append(ann)
        win = self._ensure_window()
        if win is not None:
            win.set_annotations(self._annotations)
        return ann

    def set_number_badges(self, badges: list[NumberBadge], *, ttl_ms: int = int(DEFAULT_NUMBERS_TTL_SEC * 1000)) -> None:
        self._badges = list(badges)
        win = self._ensure_window()
        if win is not None:
            win.set_number_badges(self._badges, ttl_ms=ttl_ms)

    def clear_numbers(self) -> None:
        self._badges.clear()
        if self._window is not None:
            self._window.set_number_badges([], ttl_ms=0)

    def clear_overlay(self) -> None:
        self._annotations.clear()
        self._badges.clear()
        if self._window is not None:
            self._window.clear_all()


def _create_vision_overlay_window(bounds: tuple[int, int, int, int]) -> Any:
    """Build a pure Qt QPainter fullscreen click-through overlay widget (ZERO Win32 blur APIs)."""
    from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
    from PySide6.QtGui import QColor, QFont, QPainter, QPen
    from PySide6.QtWidgets import QWidget

    class _VisionOverlayWindow(QWidget):
        def __init__(self, rect_bounds: tuple[int, int, int, int]) -> None:
            super().__init__(None)
            self._bounds = rect_bounds
            self._annotations: list[OverlayAnnotation] = []
            self._badges: list[NumberBadge] = []
            self._pulse_pos: tuple[int, int] | None = None
            self._pulse_start: float = 0.0
            self._pulse_dur_sec: float = CLICK_PULSE_DURATION_MS / 1000.0

            self.setWindowFlags(
                Qt.WindowType.FramelessWindowHint
                | Qt.WindowType.WindowStaysOnTopHint
                | Qt.WindowType.Tool
                | Qt.WindowType.WindowTransparentForInput
            )
            self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
            self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
            self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
            bx, by, bw, bh = rect_bounds
            self.setGeometry(bx, by, bw, bh)

            self._anim_timer = QTimer(self)
            self._anim_timer.setInterval(16)
            self._anim_timer.timeout.connect(self._tick_pulse)

            self._ttl_timer = QTimer(self)
            self._ttl_timer.setSingleShot(True)
            self._ttl_timer.timeout.connect(self._on_numbers_expired)

        def _sync_visibility(self) -> None:
            has_content = bool(self._annotations or self._badges or self._pulse_pos is not None)
            if has_content:
                if not self.isVisible():
                    self.show()
                self.update()
            else:
                if self.isVisible():
                    self.hide()

        def trigger_click_pulse(self, x_px: int, y_px: int, *, duration_ms: int = CLICK_PULSE_DURATION_MS) -> None:
            self._pulse_pos = (x_px, y_px)
            self._pulse_start = time.monotonic()
            self._pulse_dur_sec = max(0.05, duration_ms / 1000.0)
            self._anim_timer.start()
            self._sync_visibility()

        def _tick_pulse(self) -> None:
            if self._pulse_pos is None or (time.monotonic() - self._pulse_start) >= self._pulse_dur_sec:
                self._pulse_pos = None
                self._anim_timer.stop()
            self._sync_visibility()

        def set_annotations(self, anns: list[OverlayAnnotation]) -> None:
            self._annotations = list(anns)
            self._sync_visibility()

        def set_number_badges(self, badges: list[NumberBadge], *, ttl_ms: int = 20000) -> None:
            self._badges = list(badges)
            self._ttl_timer.stop()
            if self._badges and ttl_ms > 0:
                self._ttl_timer.start(int(ttl_ms))
            self._sync_visibility()

        def _on_numbers_expired(self) -> None:
            self._badges.clear()
            self._sync_visibility()

        def clear_all(self) -> None:
            self._annotations.clear()
            self._badges.clear()
            self._pulse_pos = None
            self._anim_timer.stop()
            self._ttl_timer.stop()
            self._sync_visibility()

        def paintEvent(self, _event: Any) -> None:
            p = QPainter(self)
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            bx, by, bw, bh = self._bounds

            # 1. Annotations (box / line / label)
            for ann in self._annotations:
                col = QColor(ann.color or "#38BDF8")
                pen = QPen(col, 2.5)
                p.setPen(pen)
                x1, y1 = norm_to_px(ann.x, ann.y, self._bounds)
                if ann.kind == "box":
                    w_px = max(4, int(round((ann.w / 1000.0) * bw)))
                    h_px = max(4, int(round((ann.h / 1000.0) * bh)))
                    fill = QColor(col)
                    fill.setAlpha(36)
                    p.fillRect(QRectF(x1 - bx, y1 - by, w_px, h_px), fill)
                    p.drawRoundedRect(QRectF(x1 - bx, y1 - by, w_px, h_px), 6.0, 6.0)
                    if ann.text:
                        p.drawText(x1 - bx + 4, max(16, y1 - by - 6), ann.text)
                elif ann.kind == "line":
                    x2, y2 = norm_to_px(ann.x2, ann.y2, self._bounds)
                    p.drawLine(QPointF(x1 - bx, y1 - by), QPointF(x2 - bx, y2 - by))
                elif ann.kind == "label" and ann.text:
                    p.setFont(QFont("Segoe UI", 10, QFont.Weight.DemiBold))
                    pill = QRectF(x1 - bx, y1 - by, max(48, len(ann.text) * 8 + 16), 24)
                    p.fillRect(pill, QColor(15, 23, 42, 210))
                    p.drawRoundedRect(pill, 6.0, 6.0)
                    p.setPen(QColor(248, 250, 252))
                    p.drawText(pill, Qt.AlignmentFlag.AlignCenter, ann.text)

            # 2. Show-Numbers 1..N badges
            if self._badges:
                p.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
                for b in self._badges:
                    rx = b.cx - bx - 12
                    ry = b.cy - by - 11
                    pill = QRectF(rx, ry, 24, 22)
                    p.setBrush(QColor(14, 165, 233, 230))
                    p.setPen(QPen(QColor(255, 255, 255, 220), 1.5))
                    p.drawRoundedRect(pill, 6.0, 6.0)
                    p.setPen(QColor(255, 255, 255))
                    p.drawText(pill, Qt.AlignmentFlag.AlignCenter, str(b.index))

            # 3. 240 ms Click-Pulse Ring
            if self._pulse_pos is not None:
                prog = min(1.0, max(0.0, (time.monotonic() - self._pulse_start) / self._pulse_dur_sec))
                radius = 8.0 + prog * 26.0
                alpha = int(round(220 * (1.0 - prog)))
                ring_col = QColor(56, 189, 248, max(0, alpha))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(ring_col, 3.0))
                px, py = self._pulse_pos
                p.drawEllipse(QPointF(px - bx, py - by), radius, radius)

            p.end()

    return _VisionOverlayWindow(bounds)


__all__ = [
    "CLICK_PULSE_DURATION_MS",
    "DEFAULT_NUMBERS_TTL_SEC",
    "MAX_NUMBER_BADGES",
    "NumberBadge",
    "NumberOverlayController",
    "OverlayAnnotation",
    "VisionOverlayController",
    "is_show_numbers_phrase",
    "norm_to_px",
    "parse_click_number_phrase",
]
