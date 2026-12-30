"""Transparent click-through visual grounding overlay (pure Qt QPainter, ZERO Win32 blur).

Provides:
- 240 ms Click-Pulse Ring after every desktop click/double_click/right_click.
- Normalized 0..1000 `box` / `line` / `label` / `clear_overlay` grounding annotations.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Callable

log = logging.getLogger(__name__)

CLICK_PULSE_DURATION_MS = 240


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


class VisionOverlayController:
    """Lazy-created fullscreen click-through Qt QPainter overlay controller (hidden when idle, ZERO Win32 blur)."""

    def __init__(self, *, bounds_fn: Callable[[], tuple[int, int, int, int]] | None = None) -> None:
        self._bounds_fn = bounds_fn or (lambda: (0, 0, 1920, 1080))
        self._window: Any = None
        self._annotations: list[OverlayAnnotation] = []
        self._last_pulse: tuple[int, int, int] | None = None
        self._bridge: Any = None
        self._init_gui_bridge()

    def _init_gui_bridge(self) -> None:
        """Create a GUI-thread signal bridge so worker-thread calls never touch QWidgets/QTimers directly."""
        try:
            from PySide6.QtCore import QObject, QThread, Qt, Signal
            from PySide6.QtWidgets import QApplication

            app = QApplication.instance()
            if app is None:
                return

            ctrl = self

            class _OverlayBridge(QObject):
                pulse_sig = Signal(int, int, int)
                ann_sig = Signal(object)
                clear_sig = Signal()

                def __init__(self) -> None:
                    super().__init__()
                    self.pulse_sig.connect(self._on_pulse, Qt.ConnectionType.QueuedConnection)
                    self.ann_sig.connect(self._on_ann, Qt.ConnectionType.QueuedConnection)
                    self.clear_sig.connect(self._on_clear, Qt.ConnectionType.QueuedConnection)

                def _on_pulse(self, x: int, y: int, dur: int) -> None:
                    win = ctrl._ensure_window()
                    if win is not None:
                        win.trigger_click_pulse(x, y, duration_ms=dur)

                def _on_ann(self, items: object) -> None:
                    win = ctrl._ensure_window()
                    if win is not None and isinstance(items, list):
                        win.set_annotations(items)

                def _on_clear(self) -> None:
                    if ctrl._window is not None:
                        ctrl._window.clear_all()

            br = _OverlayBridge()
            if QThread.currentThread() != app.thread():
                br.moveToThread(app.thread())
            self._bridge = br
        except Exception:
            self._bridge = None

    @staticmethod
    def _on_gui_thread() -> bool:
        try:
            from PySide6.QtCore import QThread
            from PySide6.QtWidgets import QApplication

            app = QApplication.instance()
            return app is None or QThread.currentThread() == app.thread()
        except Exception:
            return True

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
        if not self._on_gui_thread():
            if self._bridge is not None:
                self._bridge.pulse_sig.emit(int(x_px), int(y_px), int(duration_ms))
            return
        win = self._ensure_window()
        if win is not None:
            win.trigger_click_pulse(int(x_px), int(y_px), duration_ms=int(duration_ms))

    def add_box(self, x: float, y: float, w: float, h: float, *, text: str = "", color: str = "#38BDF8") -> OverlayAnnotation:
        ann = OverlayAnnotation(kind="box", x=x, y=y, w=w, h=h, text=text, color=color)
        self._annotations.append(ann)
        if not self._on_gui_thread():
            if self._bridge is not None:
                self._bridge.ann_sig.emit(list(self._annotations))
            return ann
        win = self._ensure_window()
        if win is not None:
            win.set_annotations(self._annotations)
        return ann

    def add_line(self, x: float, y: float, x2: float, y2: float, *, color: str = "#38BDF8") -> OverlayAnnotation:
        ann = OverlayAnnotation(kind="line", x=x, y=y, x2=x2, y2=y2, color=color)
        self._annotations.append(ann)
        if not self._on_gui_thread():
            if self._bridge is not None:
                self._bridge.ann_sig.emit(list(self._annotations))
            return ann
        win = self._ensure_window()
        if win is not None:
            win.set_annotations(self._annotations)
        return ann

    def add_label(self, x: float, y: float, text: str, *, color: str = "#38BDF8") -> OverlayAnnotation:
        ann = OverlayAnnotation(kind="label", x=x, y=y, text=text, color=color)
        self._annotations.append(ann)
        if not self._on_gui_thread():
            if self._bridge is not None:
                self._bridge.ann_sig.emit(list(self._annotations))
            return ann
        win = self._ensure_window()
        if win is not None:
            win.set_annotations(self._annotations)
        return ann

    def clear_overlay(self) -> None:
        self._annotations.clear()
        if not self._on_gui_thread():
            if self._bridge is not None:
                self._bridge.clear_sig.emit()
            return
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

        def _sync_visibility(self) -> None:
            has_content = bool(self._annotations or self._pulse_pos is not None)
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

        def clear_all(self) -> None:
            self._annotations.clear()
            self._pulse_pos = None
            self._anim_timer.stop()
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

            # 2. 240 ms Click-Pulse Ring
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
    "OverlayAnnotation",
    "VisionOverlayController",
    "norm_to_px",
]
