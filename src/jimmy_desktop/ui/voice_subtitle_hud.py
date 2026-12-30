"""Bottom-Right Dark Apple-Glass Translucent VoiceSubtitleHUD (above taskbar, zero Win32 blur, zero Devanagari)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from PySide6.QtCore import (
    QEasingCurve,
    QPoint,
    QPropertyAnimation,
    QRect,
    QRectF,
    Qt,
    QTimer,
)
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen
from PySide6.QtWidgets import QApplication, QWidget

from jimmy_desktop.core.state_bus import CompanionStateBus
from jimmy_desktop.ui.glass import (
    PALETTE,
    UI_FONT_FAMILY,
    GlassPainter,
    make_ui_font,
    sanitize_display_text,
)
from jimmy_desktop.voice.hinglish_guard import enforce_hinglish_only

HUD_WIDTH = 388
HUD_HEIGHT = 118
HUD_RIGHT_INSET = 14
HUD_BOTTOM_INSET = 10
HUD_SHADOW_MARGIN = 16
HUD_RADIUS = 18.0


@dataclass(frozen=True)
class SubtitleHudGeometry:
    surface_rect: QRect
    window_rect: QRect
    surface_local_rect: QRect
    shadow_margin: int


def compute_subtitle_hud_geometry(
    avail_rect: QRect | tuple[int, int, int, int],
    *,
    width: int = HUD_WIDTH,
    height: int = HUD_HEIGHT,
    right_inset: int = HUD_RIGHT_INSET,
    bottom_inset: int = HUD_BOTTOM_INSET,
    shadow_margin: int = HUD_SHADOW_MARGIN,
) -> SubtitleHudGeometry:
    """Compute exact bottom-right geometry directly above the Windows taskbar (covering Activate Windows area)."""
    avail = QRect(*avail_rect) if not isinstance(avail_rect, QRect) else QRect(avail_rect)
    sw = min(int(width), max(220, avail.width() - 2 * max(4, int(right_inset))))
    sh = min(int(height), max(84, avail.height() - 2 * max(4, int(bottom_inset))))

    sx = max(avail.x(), avail.x() + avail.width() - sw - int(right_inset))
    sy = max(max(0, avail.y()), avail.y() + avail.height() - sh - int(bottom_inset))
    surf_screen = QRect(sx, sy, sw, sh)

    m = max(0, min(int(shadow_margin), sx - avail.x(), sy - max(0, avail.y())))
    win_rect = QRect(sx - m, sy - m, sw + 2 * m, sh + 2 * m)
    surf_local = QRect(m, m, sw, sh)
    return SubtitleHudGeometry(
        surface_rect=surf_screen,
        window_rect=win_rect,
        surface_local_rect=surf_local,
        shadow_margin=m,
    )


class VoiceSubtitleHUD(QWidget):
    """Dark Apple-Glass translucent expanding bottom-right live voice subtitle & waveform HUD."""

    ROLE = "subtitle_hud"

    def __init__(
        self,
        state_bus: CompanionStateBus | None = None,
        *,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.state_bus = state_bus or CompanionStateBus()

        self.setWindowFlags(
            Qt.WindowType.Tool
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.NoDropShadowWindowHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

        self._user_text: str = ""
        self._assistant_text: str = ""
        self._status_text: str = ""
        self._error_text: str = ""
        self._audio_rms: float = 0.0
        self._wave_phase: float = 0.0
        self._expanded: bool = False
        self._fade_anim: QPropertyAnimation | None = None

        self._wave_timer = QTimer(self)
        self._wave_timer.setInterval(33)
        self._wave_timer.timeout.connect(self._on_wave_tick)

        self._error_hide_timer = QTimer(self)
        self._error_hide_timer.setSingleShot(True)
        self._error_hide_timer.setInterval(4500)
        self._error_hide_timer.timeout.connect(self._clear_error_and_sync)

        self._command_hide_timer = QTimer(self)
        self._command_hide_timer.setSingleShot(True)
        self._command_hide_timer.setInterval(3500)
        self._command_hide_timer.timeout.connect(self._on_command_hide_timeout)

        self._geom = compute_subtitle_hud_geometry(self._avail_rect())
        self.reanchor()
        self.hide()

        self._wire_bus()

    @staticmethod
    def _avail_rect() -> QRect:
        scr = QApplication.primaryScreen()
        return scr.availableGeometry() if scr else QRect(0, 0, 1366, 728)

    @property
    def is_expanded(self) -> bool:
        return self._expanded

    @property
    def user_text(self) -> str:
        return self._user_text

    @property
    def assistant_text(self) -> str:
        return self._assistant_text

    @property
    def status_text(self) -> str:
        return self._status_text

    @property
    def hud_geometry(self) -> SubtitleHudGeometry:
        return self._geom

    def reanchor(self, avail_rect: QRect | None = None) -> SubtitleHudGeometry:
        rect = avail_rect if avail_rect is not None else self._avail_rect()
        self._geom = compute_subtitle_hud_geometry(rect)
        self.setGeometry(self._geom.window_rect)
        return self._geom

    def _wire_bus(self) -> None:
        self.state_bus.voice_on_changed.connect(self._on_voice_state_changed)
        self.state_bus.voice_activity_changed.connect(self._on_voice_state_changed)
        self.state_bus.audio_rms_changed.connect(self.set_audio_rms)
        self.state_bus.user_transcript_changed.connect(self.set_transcript)
        self.state_bus.assistant_reply_changed.connect(self.set_reply)
        self.state_bus.voice_status_changed.connect(self.set_status)
        self.state_bus.command_feedback.connect(self.show_command_feedback)
        self.state_bus.active_character_changed.connect(lambda _cid: self.update())

    def _active_speaker_name(self) -> str:
        from jimmy_desktop.characters.manager import clean_speaker_name

        return clean_speaker_name("", self.state_bus.active_character or "cutiepie")

    def _listening_label(self) -> str:
        name = self._active_speaker_name()
        if not name or name == "Companion":
            name = "Mia"
        if not self.state_bus.voice_on:
            act = self.state_bus.voice_activity
            if act == "speaking":
                return f"{name} is replying..."
            if act == "thinking":
                return f"Asking {name}..."
            return name
        return f"{name} is listening..."

    def clear_transient_text(self) -> None:
        """Clear stale user/assistant/error/status text before starting a fresh Live Mic session."""
        self._error_text = ""
        self._user_text = ""
        self._assistant_text = ""
        self._status_text = ""
        self._audio_rms = 0.0
        # Prevent _on_voice_state_changed from re-hydrating stale previous-session replies from state_bus
        if hasattr(self.state_bus, "_user_transcript"):
            self.state_bus._user_transcript = ""
        if hasattr(self.state_bus, "_assistant_reply"):
            self.state_bus._assistant_reply = ""
        self.update()

    def reset_and_hide(self) -> None:
        """Immediately stop animations, clear transient text/status, and hide the HUD."""
        self._wave_timer.stop()
        self._command_hide_timer.stop()
        self._error_hide_timer.stop()
        self._error_text = ""
        self._user_text = ""
        self._assistant_text = ""
        self._status_text = ""
        self._audio_rms = 0.0
        if hasattr(self.state_bus, "_user_transcript"):
            self.state_bus._user_transcript = ""
        if hasattr(self.state_bus, "_assistant_reply"):
            self.state_bus._assistant_reply = ""
        self.collapse(animate=False)
        self.hide()

    def set_audio_rms(self, rms: float) -> None:
        self._audio_rms = max(0.0, min(1.0, float(rms)))
        if self.isVisible():
            self.update()

    def set_transcript(self, text: str) -> None:
        self._error_text = ""
        self._user_text = enforce_hinglish_only(text, fallback="") if text else ""
        if self._user_text and self._should_be_visible() and not self._expanded:
            self.expand(animate=False)
        self.update()

    def set_reply(self, text: str) -> None:
        self._error_text = ""
        self._assistant_text = enforce_hinglish_only(text, fallback="") if text else ""
        if self._assistant_text and self._should_be_visible() and not self._expanded:
            self.expand(animate=False)
        self.update()

    def set_status(self, text: str) -> None:
        self._status_text = enforce_hinglish_only(text, fallback="") if text else ""
        self.update()

    def set_error(self, message: str, *, duration_ms: int = 4500) -> None:
        self._error_text = enforce_hinglish_only(message, fallback="Voice error")
        self._status_text = "Mic / Voice Error"
        self.expand(animate=False)
        self._error_hide_timer.start(max(1000, int(duration_ms)))
        self.update()

    def show_command_feedback(self, user_text: str, reply_text: str, *, duration_ms: int = 3500) -> None:
        """Show immediate command/chat feedback in VoiceSubtitleHUD even when Voice is OFF."""
        self._error_text = ""
        if user_text:
            self._user_text = enforce_hinglish_only(user_text, fallback="")
        if reply_text:
            self._assistant_text = enforce_hinglish_only(reply_text, fallback="")
        if not self._assistant_text and not self._user_text:
            return
        if not self.state_bus.voice_on:
            self._status_text = "Command"
            self._command_hide_timer.start(max(1000, int(duration_ms)))
        else:
            self._command_hide_timer.stop()
        self.expand(animate=False)
        self.update()

    def _on_command_hide_timeout(self) -> None:
        if not self._should_be_visible():
            self.collapse(animate=True)

    def _clear_error_and_sync(self) -> None:
        self._error_text = ""
        self._on_voice_state_changed()

    def _should_be_visible(self) -> bool:
        if self._error_text:
            return True
        if self._command_hide_timer.isActive():
            return True
        if self.state_bus.voice_on:
            return True
        return self.state_bus.voice_activity in ("listening", "thinking", "speaking")

    def _on_voice_state_changed(self, *_args) -> None:
        act = self.state_bus.voice_activity
        if act == "thinking":
            self._assistant_text = ""
        if self.state_bus.user_transcript and not self._user_text:
            self._user_text = enforce_hinglish_only(self.state_bus.user_transcript, fallback="")
        if self.state_bus.assistant_reply and act != "thinking" and not self._assistant_text:
            self._assistant_text = enforce_hinglish_only(self.state_bus.assistant_reply, fallback="")
        if self._should_be_visible():
            self.expand(animate=True)
            if self.state_bus.voice_activity in ("listening", "thinking", "speaking"):
                if not self._wave_timer.isActive():
                    self._wave_timer.start()
            else:
                self._wave_timer.stop()
        else:
            self._wave_timer.stop()
            self.collapse(animate=True)
        self.update()

    def _on_wave_tick(self) -> None:
        if not self.isVisible():
            self._wave_timer.stop()
            return
        self._wave_phase = (self._wave_phase + 0.16) % (2.0 * math.pi)
        self.update()

    def _stop_anim(self) -> None:
        if self._fade_anim is not None:
            self._fade_anim.stop()
            self._fade_anim.deleteLater()
            self._fade_anim = None

    def expand(self, *, animate: bool = True) -> None:
        self.reanchor()
        self._expanded = True
        if not animate:
            self._stop_anim()
            self.setWindowOpacity(1.0)
            self.show()
            return
        if self.isVisible() and self.windowOpacity() >= 0.98:
            return
        self._stop_anim()
        self.setWindowOpacity(0.0)
        self.show()
        anim = QPropertyAnimation(self, b"windowOpacity", self)
        anim.setDuration(180)
        anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        anim.setStartValue(0.0)
        anim.setEndValue(1.0)
        anim.finished.connect(self._on_fade_done)
        self._fade_anim = anim
        anim.start()

    def collapse(self, *, animate: bool = True) -> None:
        self._expanded = False
        self._wave_timer.stop()
        self._command_hide_timer.stop()
        if not animate:
            self._stop_anim()
            self.hide()
            return
        if not self.isVisible():
            return
        self._stop_anim()
        anim = QPropertyAnimation(self, b"windowOpacity", self)
        anim.setDuration(160)
        anim.setEasingCurve(QEasingCurve.Type.InCubic)
        anim.setStartValue(self.windowOpacity())
        anim.setEndValue(0.0)
        anim.finished.connect(self._on_collapse_done)
        self._fade_anim = anim
        anim.start()

    def _on_fade_done(self) -> None:
        self._fade_anim = None

    def _on_collapse_done(self) -> None:
        self._fade_anim = None
        if not self._expanded:
            self.hide()

    def hideEvent(self, event) -> None:
        self._wave_timer.stop()
        self._command_hide_timer.stop()
        super().hideEvent(event)

    def closeEvent(self, event) -> None:
        self._stop_anim()
        self._wave_timer.stop()
        self._error_hide_timer.stop()
        self._command_hide_timer.stop()
        super().closeEvent(event)

    def _status_badge_spec(self) -> tuple[str, str]:
        if self._error_text:
            return ("MIC ERROR", PALETTE["red"])
        act = self.state_bus.voice_activity
        if act == "listening":
            return (self._listening_label(), PALETTE["cyan"])
        if act == "thinking":
            return ("THINKING", PALETTE["amber"])
        if act == "speaking":
            return ("SPEAKING", PALETTE["violet"])
        if self.state_bus.voice_on:
            low_st = (self._status_text or "").lower()
            if "connecting" in low_st or "retrying" in low_st:
                return ("CONNECTING...", PALETTE["amber"])
            return ("MIC READY", PALETTE["cyan"])
        return ("IDLE", PALETTE["gray"])

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        dpr = self.devicePixelRatioF() or 1.0
        surf = QRectF(self._geom.surface_local_rect)
        m = self._geom.shadow_margin
        GlassPainter.paint_surface(
            p,
            surf,
            HUD_RADIUS,
            dpr=dpr,
            margins=(m, m, m, m),
            rim_alpha=0.28,
            extra_glow_alpha=0.06,
        )
        # Subtle extra dark-glass backing so the bottom-right desktop watermark is cleanly masked
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(15, 18, 28, 170))
        p.drawRoundedRect(surf.adjusted(1.0, 1.0, -1.0, -1.0), HUD_RADIUS - 1.0, HUD_RADIUS - 1.0)

        # Header row: status pill + live animated waveform
        badge_txt, badge_hex = self._status_badge_spec()
        badge_col = QColor(badge_hex)
        badge_font = QFont(UI_FONT_FAMILY, 7, QFont.Weight.Bold)
        fm_badge = QFontMetrics(badge_font)
        pill_w = max(96.0, min(surf.width() - 92.0, float(fm_badge.horizontalAdvance(badge_txt)) + 28.0))
        pill_rect = QRectF(surf.left() + 14.0, surf.top() + 11.0, pill_w, 22.0)
        pill_bg = QColor(badge_col)
        pill_bg.setAlpha(42)
        p.setBrush(pill_bg)
        pill_border = QColor(badge_col)
        pill_border.setAlpha(185)
        p.setPen(QPen(pill_border, 1.0))
        p.drawRoundedRect(pill_rect, 11.0, 11.0)

        # Live dot inside pill
        p.setBrush(badge_col)
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QRectF(pill_rect.left() + 8.0, pill_rect.center().y() - 3.5, 7.0, 7.0))

        p.setPen(QColor(PALETTE["fg"]))
        p.setFont(badge_font)
        p.drawText(pill_rect.adjusted(18.0, 0.0, -6.0, 0.0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, badge_txt)

        # Animated 18-bar live voice waveform on right of header
        wave_left = pill_rect.right() + 14.0
        wave_right = surf.right() - 16.0
        wave_w = max(40.0, wave_right - wave_left)
        wave_cy = pill_rect.center().y()
        bars = 18
        step = wave_w / bars
        act = self.state_bus.voice_activity
        base_amp = max(0.18 if act in ("listening", "thinking", "speaking") else 0.08, self._audio_rms)
        for i in range(bars):
            env = math.sin((i + 0.5) / bars * math.pi)
            ripple = 0.45 + 0.55 * abs(math.sin(self._wave_phase + i * 0.55))
            bh = max(3.0, min(18.0, 18.0 * base_amp * env * ripple))
            bx = wave_left + i * step
            bar_col = QColor(badge_col)
            bar_col.setAlpha(215)
            p.setBrush(bar_col)
            p.setPen(Qt.PenStyle.NoPen)
            p.drawRoundedRect(QRectF(bx, wave_cy - bh / 2.0, max(2.2, step - 3.0), bh), 1.5, 1.5)

        # Subtle hairline divider
        div_y = surf.top() + 39.0
        p.setPen(QPen(QColor(255, 255, 255, 28), 1.0))
        p.drawLine(QPoint(int(surf.left() + 14), int(div_y)), QPoint(int(surf.right() - 14), int(div_y)))

        # Subtitle lines: "You: ..." and "Yuki: ..." (strictly zero Devanagari, emoji-safe fonts)
        text_rect_w = int(surf.width() - 28.0)
        font_you = make_ui_font(9)
        font_jimmy = make_ui_font(9, QFont.Weight.DemiBold)
        fm_you = QFontMetrics(font_you)
        fm_jim = QFontMetrics(font_jimmy)

        safe_user = sanitize_display_text(self._user_text, fm_you) if self._user_text else ""
        safe_asst = sanitize_display_text(self._assistant_text, fm_jim) if self._assistant_text else ""
        safe_err = sanitize_display_text(self._error_text, fm_jim) if self._error_text else ""

        you_line = f"You: {safe_user}" if safe_user else (f"You: ({self._status_text or 'Speak anytime...'})")
        speaker = self._active_speaker_name()
        if safe_err:
            jimmy_line = f"{speaker}: {safe_err}"
        elif safe_asst:
            jimmy_line = f"{speaker}: {safe_asst}"
        else:
            jimmy_line = f"{speaker}: Ready — bolo kya kaam hai?"

        elided_you = fm_you.elidedText(you_line, Qt.TextElideMode.ElideRight, text_rect_w)
        elided_jimmy = fm_jim.elidedText(jimmy_line, Qt.TextElideMode.ElideRight, text_rect_w)

        p.setFont(font_you)
        p.setPen(QColor(PALETTE["fg_inactive"]))
        p.drawText(
            QRectF(surf.left() + 14.0, div_y + 7.0, surf.width() - 28.0, 24.0),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            elided_you,
        )

        p.setFont(font_jimmy)
        p.setPen(QColor(PALETTE["red"] if self._error_text else PALETTE["fg"]))
        p.drawText(
            QRectF(surf.left() + 14.0, div_y + 34.0, surf.width() - 28.0, 30.0),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            elided_jimmy,
        )


__all__ = [
    "HUD_BOTTOM_INSET",
    "HUD_HEIGHT",
    "HUD_RADIUS",
    "HUD_RIGHT_INSET",
    "HUD_SHADOW_MARGIN",
    "HUD_WIDTH",
    "SubtitleHudGeometry",
    "VoiceSubtitleHUD",
    "compute_subtitle_hud_geometry",
]
