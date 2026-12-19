"""Apple-Glass Modal Approval Dialog for Desktop Automation (verified local facts only, 400ms settle guard, Ctrl+Shift+Enter)."""

from __future__ import annotations

import time

from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QKeySequence, QPainter, QShortcut
from PySide6.QtWidgets import QDialog, QHBoxLayout, QVBoxLayout, QWidget
from qfluentwidgets import BodyLabel, PrimaryPushButton, PushButton, SubtitleLabel, Theme, TitleLabel, setTheme

from jimmy_desktop.ui.glass import GlassPainter
from jimmy_desktop.vision.risk_policy import escape_control_chars
from jimmy_desktop.voice.hinglish_guard import enforce_hinglish_only

CLICK_SETTLE_MS = 400


class ScreenAgentConfirmDialog(QDialog):
    """Mandatory glass confirmation before sensitive/destructive actions.

    Security guarantees:
    - Displays ONLY locally verified facts (action, AX label, foreground app, [U+XXXX]-escaped text).
    - Default button is always No (Cancel), auto-cancels after timeout_sec.
    - 400 ms click-settle guard prevents pre-existing clicks from accidentally approving.
    - Ctrl+Shift+Enter keyboard shortcut for explicit approval (only after 400 ms settle).
    - Voice approval explicitly disabled when allow_voice=False (pay/delete/run/unknown/unlabelled).
    """

    def __init__(
        self,
        action_summary: str,
        explanation: str = "",
        timeout_sec: int = 15,
        parent: QWidget | None = None,
        *,
        allow_voice: bool = False,
        settle_ms: int = CLICK_SETTLE_MS,
    ) -> None:
        setTheme(Theme.DARK)
        super().__init__(parent)
        self.setWindowTitle("Mia — Confirm Desktop Action")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.Dialog
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.NoDropShadowWindowHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setFixedSize(480, 310)

        self.remaining_sec = max(1, int(timeout_sec))
        self.timed_out = False
        self.allow_voice = bool(allow_voice)
        self._settle_ms = max(0, int(settle_ms))
        self._shown_at: float = 0.0
        self._settled: bool = self._settle_ms == 0

        layout = QVBoxLayout(self)
        layout.setContentsMargins(34, 26, 34, 26)
        layout.setSpacing(8)

        title = TitleLabel("Confirmation Required", self)
        title.setStyleSheet("color: #FF9F0A; background: transparent;")
        layout.addWidget(title)

        safe_action = enforce_hinglish_only(
            escape_control_chars(action_summary, preserve_whitespace=True),
            fallback="Confirm action",
        )
        self.action_lbl = SubtitleLabel(safe_action, self)
        self.action_lbl.setWordWrap(True)
        self.action_lbl.setStyleSheet("color: #F5F7FA; background: transparent;")
        layout.addWidget(self.action_lbl)

        safe_desc = enforce_hinglish_only(
            escape_control_chars(
                explanation or "Locally verified action requires your approval.",
                preserve_whitespace=True,
            ),
            fallback="Action requires approval.",
        )
        self.desc_lbl = BodyLabel(safe_desc, self)
        self.desc_lbl.setWordWrap(True)
        self.desc_lbl.setStyleSheet("color: #C9CED8; background: transparent;")
        layout.addWidget(self.desc_lbl)

        voice_note = (
            "Manual click or Ctrl+Shift+Enter required (voice approval disabled)."
            if not self.allow_voice
            else "Click Allow, press Ctrl+Shift+Enter, or say Allow."
        )
        self.voice_lbl = BodyLabel(voice_note, self)
        self.voice_lbl.setStyleSheet("color: #FF9F43; font-size: 11px; background: transparent;")
        layout.addWidget(self.voice_lbl)

        self.countdown_lbl = BodyLabel(f"Auto-cancels to No in {self.remaining_sec}s", self)
        self.countdown_lbl.setStyleSheet("color: #5AC8FA; background: transparent;")
        layout.addWidget(self.countdown_lbl)
        layout.addStretch(1)

        row = QHBoxLayout()
        self.btn_no = PrimaryPushButton("No (Cancel)", self)
        self.btn_no.setDefault(True)
        self.btn_no.setAutoDefault(True)
        self.btn_no.clicked.connect(self.reject)

        self.btn_yes = PushButton("Yes, Allow (Ctrl+Shift+Enter)", self)
        self.btn_yes.setAutoDefault(False)
        self.btn_yes.setEnabled(self._settled)
        self.btn_yes.clicked.connect(self._on_allow_triggered)

        row.addStretch(1)
        row.addWidget(self.btn_yes)
        row.addWidget(self.btn_no)
        layout.addLayout(row)

        self._approve_shortcut = QShortcut(QKeySequence("Ctrl+Shift+Return"), self)
        self._approve_shortcut.activated.connect(self._on_allow_triggered)
        self._approve_shortcut_enter = QShortcut(QKeySequence("Ctrl+Shift+Enter"), self)
        self._approve_shortcut_enter.activated.connect(self._on_allow_triggered)

        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._on_tick)

        self._settle_timer = QTimer(self)
        self._settle_timer.setSingleShot(True)
        self._settle_timer.timeout.connect(self._on_settled)

    @property
    def is_settled(self) -> bool:
        if self._settled:
            return True
        if self._shown_at > 0.0 and ((time.monotonic() - self._shown_at) * 1000.0) >= self._settle_ms:
            self._settled = True
            self.btn_yes.setEnabled(True)
            return True
        return False

    def _on_settled(self) -> None:
        self._settled = True
        self.btn_yes.setEnabled(True)

    def _on_allow_triggered(self) -> None:
        if not self.is_settled:
            return
        self.accept()

    def try_voice_approve(self) -> bool:
        """Attempt voice approval — strictly rejected when allow_voice=False or before 400ms settle."""
        if not self.allow_voice or not self.is_settled:
            return False
        self.accept()
        return True

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._shown_at = time.monotonic()
        if self._settle_ms > 0:
            self._settled = False
            self.btn_yes.setEnabled(False)
            self._settle_timer.start(self._settle_ms)
        else:
            self._settled = True
            self.btn_yes.setEnabled(True)
        self.btn_no.setFocus()
        self._timer.start()

    def hideEvent(self, event) -> None:
        self._timer.stop()
        self._settle_timer.stop()
        super().hideEvent(event)

    def _on_tick(self) -> None:
        self.remaining_sec -= 1
        if self.remaining_sec <= 0:
            self.timed_out = True
            self._timer.stop()
            self.reject()
            return
        self.countdown_lbl.setText(f"Auto-cancels to No in {self.remaining_sec}s")

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        dpr = self.devicePixelRatioF() or 1.0
        surf = QRectF(20.0, 20.0, self.width() - 40.0, self.height() - 40.0)
        GlassPainter.paint_surface(p, surf, 18.0, dpr=dpr, margins=(20, 20, 20, 20))
