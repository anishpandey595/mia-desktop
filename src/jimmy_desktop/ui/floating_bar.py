"""Sleek Jiwa-Grade Floating Command Pill (Ctrl+Space) — pure Qt QPainter dark matte pill (320x44, ZERO Win32 blur).

Features:
- Top-center compact pill: Mia badge | borderless "Ask Mia..." input | circular Mic button (+ conditional Stop chip).
- Never shows "Stopped" clutter when idle; Stop chip appears ONLY while a task is actively running.
- Double-Esc hide: 1st Esc stops active desktop/voice action; 2nd Esc within 1.0 s hides the pill.
- Submits commands directly to Gemini Live (`clientContent` + inline JPEG) or active router/LLM.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable

from jimmy_desktop.voice.hinglish_guard import enforce_hinglish_only

log = logging.getLogger(__name__)

FLOATING_BAR_WIDTH = 320
FLOATING_BAR_HEIGHT = 44
DOUBLE_ESC_WINDOW_SEC = 1.0


class DoubleEscController:
    """State machine for Double-Esc behavior: 1st Esc -> 'stop', 2nd Esc within 1.0 s -> 'hide'."""

    def __init__(
        self,
        *,
        window_sec: float = DOUBLE_ESC_WINDOW_SEC,
        clock_fn: Callable[[], float] | None = None,
    ) -> None:
        self.window_sec = max(0.1, float(window_sec))
        self._clock = clock_fn or time.monotonic
        self._last_esc_ts: float = -1e9

    def on_escape(self) -> str:
        """Process an Esc keypress. Returns 'stop' on first press or 'hide' on second press within window."""
        now = self._clock()
        if (now - self._last_esc_ts) <= self.window_sec:
            self._last_esc_ts = -1e9
            return "hide"
        self._last_esc_ts = now
        return "stop"

    def reset(self) -> None:
        self._last_esc_ts = -1e9


def dispatch_floating_command(
    text: str,
    *,
    gemini_live_ctrl: Any = None,
    fallback_submit: Callable[[str], None] | None = None,
    capture_jpeg_fn: Callable[[], bytes | None] | None = None,
    unified_router: Any = None,
) -> str:
    """Route a floating bar command through UnifiedCommandRouter when supplied, else Gemini Live / fallback router/LLM."""
    clean = enforce_hinglish_only((text or "").strip(), fallback="")
    if not clean:
        return "empty"
    if unified_router is not None and hasattr(unified_router, "route_text"):
        outcome = unified_router.route_text(clean, entrypoint="floating_bar")
        return str(getattr(outcome, "route", "router_llm"))
    if gemini_live_ctrl is not None and getattr(gemini_live_ctrl, "running", False):
        if hasattr(gemini_live_ctrl, "send_text_command"):
            jpg = capture_jpeg_fn() if callable(capture_jpeg_fn) else None
            if gemini_live_ctrl.send_text_command(clean, jpeg_bytes=jpg):
                return "gemini_live"
    if callable(fallback_submit):
        fallback_submit(clean)
        return "router_llm"
    return "ignored"


def create_floating_command_bar(
    *,
    on_submit: Callable[[str], None] | None = None,
    on_stop: Callable[[], None] | None = None,
    on_mic_toggle: Callable[[], None] | None = None,
    on_hide: Callable[[], None] | None = None,
    clock_fn: Callable[[], float] | None = None,
) -> Any:
    """Create the sleek Jiwa-grade top-center dark matte pill FloatingCommandBar (320x44, ZERO Win32 blur)."""
    from PySide6.QtCore import QRectF, QSize, Qt
    from PySide6.QtGui import QColor, QKeyEvent, QPainter, QPainterPath, QPen
    from PySide6.QtWidgets import QApplication, QHBoxLayout, QLabel, QLineEdit, QPushButton, QWidget

    try:
        from qfluentwidgets import FluentIcon
    except Exception:
        FluentIcon = None  # type: ignore[assignment]

    class _MiaBadge(QWidget):
        """Tiny crisp circular Mia badge on the left edge of the pill."""

        def __init__(self, parent: QWidget | None = None) -> None:
            super().__init__(parent)
            self.setFixedSize(24, 24)
            self._pix = None
            try:
                from jimmy_desktop.system.app_installer import load_app_qicon

                ic = load_app_qicon()
                if not ic.isNull():
                    self._pix = ic.pixmap(QSize(20, 20))
            except Exception:
                self._pix = None

        def paintEvent(self, _event: Any) -> None:
            p = QPainter(self)
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            r = QRectF(1.0, 1.0, self.width() - 2.0, self.height() - 2.0)
            p.setBrush(QColor("#242832"))
            p.setPen(QPen(QColor("#343A46"), 1.0))
            p.drawEllipse(r)
            if self._pix is not None and not self._pix.isNull():
                clip = QPainterPath()
                clip.addEllipse(r.adjusted(1.5, 1.5, -1.5, -1.5))
                p.setClipPath(clip)
                p.drawPixmap(2, 2, 20, 20, self._pix)
            else:
                p.setPen(QColor("#5AC8FA"))
                p.drawText(r, Qt.AlignmentFlag.AlignCenter, "M")
            p.end()

    class FloatingCommandBar(QWidget):
        def __init__(self) -> None:
            super().__init__(None)
            self._on_submit = on_submit
            self._on_stop = on_stop
            self._on_mic_toggle = on_mic_toggle
            self._on_hide = on_hide
            self.esc_ctrl = DoubleEscController(clock_fn=clock_fn)
            self._is_running = False
            self._mic_active = False

            self.setWindowFlags(
                Qt.WindowType.FramelessWindowHint
                | Qt.WindowType.WindowStaysOnTopHint
                | Qt.WindowType.Tool
            )
            self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
            self.setFixedSize(FLOATING_BAR_WIDTH, FLOATING_BAR_HEIGHT)

            lay = QHBoxLayout(self)
            lay.setContentsMargins(10, 6, 8, 6)
            lay.setSpacing(8)

            self.badge = _MiaBadge(self)
            lay.addWidget(self.badge, 0, Qt.AlignmentFlag.AlignVCenter)

            self.input_edit = QLineEdit(self)
            self.input_edit.setPlaceholderText("Ask Mia...")
            self.input_edit.setStyleSheet(
                "QLineEdit { background: transparent; color: #F4F6FA; border: none; "
                "font-size: 13px; selection-background-color: #38BDF8; }"
                "QLineEdit::placeholder { color: #7C8496; }"
            )
            self.input_edit.returnPressed.connect(self._handle_submit)
            lay.addWidget(self.input_edit, 1)

            # Hidden status label retained for API compatibility (never clutters idle UI)
            self.status_lbl = QLabel("", self)
            self.status_lbl.setVisible(False)

            # Compact Stop chip — visible ONLY while a task is actively running
            self.btn_stop = QPushButton("■ Stop", self)
            self.btn_stop.setCursor(Qt.CursorShape.PointingHandCursor)
            self.btn_stop.setFixedHeight(26)
            self.btn_stop.setMinimumWidth(56)
            self.btn_stop.setStyleSheet(
                "QPushButton { background: rgba(239, 68, 68, 0.90); color: #FFFFFF; border: none; "
                "border-radius: 13px; font-size: 11px; font-weight: 600; padding: 0 9px; }"
                "QPushButton:hover { background: rgba(220, 38, 38, 1.0); }"
            )
            self.btn_stop.clicked.connect(self._trigger_stop)
            self.btn_stop.setVisible(False)
            lay.addWidget(self.btn_stop, 0, Qt.AlignmentFlag.AlignVCenter)

            # Crisp circular white/accent Mic button
            self.btn_mic = QPushButton("", self)
            self.btn_mic.setCursor(Qt.CursorShape.PointingHandCursor)
            self.btn_mic.setToolTip("Toggle Microphone")
            self.btn_mic.setFixedSize(28, 28)
            self.btn_mic.clicked.connect(self._handle_mic_click)
            self._refresh_mic_button()
            lay.addWidget(self.btn_mic, 0, Qt.AlignmentFlag.AlignVCenter)

            self._reposition_top_center()

        def _reposition_top_center(self) -> None:
            scr = QApplication.primaryScreen()
            if scr is not None:
                avail = scr.availableGeometry()
                x = avail.x() + (avail.width() - self.width()) // 2
                y = avail.y() + 18
                self.move(x, y)

        def _refresh_mic_button(self) -> None:
            if self._mic_active:
                self.btn_mic.setStyleSheet(
                    "QPushButton { background: #5AC8FA; color: #111317; border: none; "
                    "border-radius: 14px; font-size: 12px; font-weight: 700; }"
                    "QPushButton:hover { background: #7DD3FC; }"
                )
            else:
                self.btn_mic.setStyleSheet(
                    "QPushButton { background: #F4F6FA; color: #111317; border: none; "
                    "border-radius: 14px; font-size: 12px; font-weight: 700; }"
                    "QPushButton:hover { background: #FFFFFF; }"
                )
            if FluentIcon is not None:
                ic = FluentIcon.MICROPHONE.icon(color=QColor("#111317"))
                self.btn_mic.setIcon(ic)
                self.btn_mic.setIconSize(QSize(14, 14))
                self.btn_mic.setText("")
            else:
                self.btn_mic.setText("M")

        def set_mic_active(self, active: bool) -> None:
            self._mic_active = bool(active)
            self._refresh_mic_button()

        def set_running(self, running: bool) -> None:
            self._is_running = bool(running)
            self.btn_stop.setVisible(self._is_running)

        @property
        def is_running(self) -> bool:
            return self._is_running

        def set_status(self, text: str) -> None:
            clean = enforce_hinglish_only(text or "", fallback="").strip()
            self.status_lbl.setText(clean[:28])
            low = clean.lower()
            if not low or any(tok in low for tok in ("stopped", "idle", "off", "ready", "done", "standby")):
                self.set_running(False)
            elif any(tok in low for tok in ("running", "executing", "thinking", "speaking", "connecting")):
                self.set_running(True)

        def _handle_mic_click(self) -> None:
            if self._on_mic_toggle is not None:
                try:
                    self._on_mic_toggle()
                except Exception:
                    pass

        def _trigger_stop(self) -> None:
            self.set_running(False)
            self.status_lbl.setText("")
            if self._on_stop is not None:
                try:
                    self._on_stop()
                except Exception:
                    pass

        def _handle_submit(self) -> None:
            txt = enforce_hinglish_only(self.input_edit.text().strip(), fallback="")
            if not txt:
                return
            self.input_edit.clear()
            self.set_running(True)
            if self._on_submit is not None:
                try:
                    self._on_submit(txt)
                except Exception:
                    pass

        def handle_escape_key(self) -> str:
            action = self.esc_ctrl.on_escape()
            if action == "hide":
                self.hide()
                self._notify_hidden()
            else:
                self._trigger_stop()
            return action

        def _notify_hidden(self) -> None:
            self.set_running(False)
            if self._on_hide is not None:
                try:
                    self._on_hide()
                except Exception:
                    pass

        def keyPressEvent(self, event: QKeyEvent) -> None:
            if event.key() == Qt.Key.Key_Escape:
                self.handle_escape_key()
                event.accept()
                return
            super().keyPressEvent(event)

        def toggle_bar(self) -> None:
            if self.isVisible():
                self.hide()
                self._notify_hidden()
            else:
                self.esc_ctrl.reset()
                self._reposition_top_center()
                self.show()
                self.raise_()
                self.activateWindow()
                self.input_edit.setFocus()

        def paintEvent(self, _event: Any) -> None:
            p = QPainter(self)
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            rect = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
            path = QPainterPath()
            path.addRoundedRect(rect, 22.0, 22.0)
            p.fillPath(path, QColor("#181A1F"))
            p.setPen(QPen(QColor("#2A2D35"), 1.0))
            p.drawPath(path)
            p.end()

    return FloatingCommandBar()


__all__ = [
    "DOUBLE_ESC_WINDOW_SEC",
    "DoubleEscController",
    "FLOATING_BAR_HEIGHT",
    "FLOATING_BAR_WIDTH",
    "create_floating_command_bar",
    "dispatch_floating_command",
]
