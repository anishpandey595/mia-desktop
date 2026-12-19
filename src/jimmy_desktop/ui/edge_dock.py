"""Liquid-Glass Edge Handle + Expanded 70x468 Capsule Dock + Custom DockIconButton."""

from __future__ import annotations

import logging
import math
from typing import Any

from PySide6.QtCore import (
    QEasingCurve,
    QEvent,
    QParallelAnimationGroup,
    QPoint,
    QPointF,
    Property,
    QPropertyAnimation,
    QRect,
    QRectF,
    QSize,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QPixmap, QRadialGradient, QTransform
from PySide6.QtWidgets import QAbstractButton, QApplication, QHBoxLayout, QVBoxLayout, QWidget
from qfluentwidgets import FluentIcon, ToolTipFilter, ToolTipPosition

from jimmy_desktop.core.state_bus import CompanionStateBus
from jimmy_desktop.ui.dock_flyouts import CharacterSwitcherFlyout, HudToast, QuickChatCard
from jimmy_desktop.ui.dock_geometry import (
    CAPSULE_HEIGHT,
    CAPSULE_WIDTH,
    compute_dock_geometry,
    compute_handle_geometry,
)
from jimmy_desktop.ui.glass import PALETTE, GlassPainter

log = logging.getLogger(__name__)

CAMERA_DOT_COLORS: dict[str, str] = {
    "MASTER_VERIFIED": PALETTE["green"],
    "DISTRACTED_AWAY": PALETTE["amber"],
    "STRANGER_LOCK": PALETTE["red"],
    "CAMERA_OFF": PALETTE["gray"],
}


class DockIconButton(QAbstractButton):
    """Custom circular icon-only button (42px diameter, zero text, FluentIcon vector glyph)."""

    pulse_tick = Signal()

    def __init__(
        self,
        fluent_icon: FluentIcon,
        tooltip: str,
        diameter: int = 42,
        parent: QWidget | None = None,
        *,
        hover_accent_hex: str | None = None,
    ) -> None:
        super().__init__(parent)
        self._fluent_icon = fluent_icon
        self._diameter = int(diameter)
        self._hover_scale = 1.0
        self._is_hovered = False
        self._is_pressed = False
        self._active = False
        self._accent = QColor(PALETTE["cyan"])
        self._hover_accent = QColor(hover_accent_hex) if hover_accent_hex else None
        self._status_dot: QColor | None = None
        self._corner_dot: QColor | None = None
        self._pulse_color: QColor | None = None
        self._pulse_phase = 0.0
        self._pulse_active = False

        self.setText("")  # Guardrail: ZERO text inside circular buttons
        self.setFixedSize(self._diameter, self._diameter)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip(tooltip)
        self.installEventFilter(ToolTipFilter(self, showDelay=300, position=ToolTipPosition.LEFT))

        self._scale_anim: QPropertyAnimation | None = None

    def get_hover_scale(self) -> float:
        return self._hover_scale

    def set_hover_scale(self, val: float) -> None:
        self._hover_scale = float(val)
        self.update()

    hoverScale = Property(float, get_hover_scale, set_hover_scale)

    def set_fluent_icon(self, icon: FluentIcon) -> None:
        if icon != self._fluent_icon:
            self._fluent_icon = icon
            self.update()

    def set_active_style(
        self,
        active: bool,
        accent_hex: str = PALETTE["cyan"],
        *,
        corner_dot_hex: str | None = None,
    ) -> None:
        self._active = bool(active)
        self._accent = QColor(accent_hex)
        self._corner_dot = QColor(corner_dot_hex) if corner_dot_hex else None
        self.update()

    def set_status_dot(self, hex_color: str | None) -> None:
        self._status_dot = QColor(hex_color) if hex_color else None
        self.update()

    def set_pulse(self, active: bool, hex_color: str = PALETTE["cyan"]) -> None:
        self._pulse_active = bool(active)
        self._pulse_color = QColor(hex_color) if active else None
        if not active:
            self._pulse_phase = 0.0
        self.update()

    def advance_pulse(self, phase: float) -> None:
        self._pulse_phase = phase % 1.0
        self.pulse_tick.emit()

    def sizeHint(self) -> QSize:
        return QSize(self._diameter, self._diameter)

    def _animate_scale(self, target: float) -> None:
        if self._scale_anim is not None:
            self._scale_anim.stop()
            self._scale_anim.deleteLater()
            self._scale_anim = None
        anim = QPropertyAnimation(self, b"hoverScale", self)
        anim.setDuration(120)
        anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        anim.setStartValue(self._hover_scale)
        anim.setEndValue(target)
        anim.finished.connect(self._on_scale_done)
        self._scale_anim = anim
        anim.start()

    def _on_scale_done(self) -> None:
        self._scale_anim = None

    def stop_animations(self) -> None:
        if self._scale_anim is not None:
            self._scale_anim.stop()
            self._scale_anim.deleteLater()
            self._scale_anim = None

    def enterEvent(self, event) -> None:
        self._is_hovered = True
        self._animate_scale(1.08)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._is_hovered = False
        self._is_pressed = False
        self._animate_scale(1.0)
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._is_pressed = True
            self._hover_scale = 0.96
            self.update()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        self._is_pressed = False
        self._hover_scale = 1.08 if self._is_hovered else 1.0
        self.update()
        super().mouseReleaseEvent(event)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        w, h = float(self.width()), float(self.height())
        cx, cy = w / 2.0, h / 2.0
        base_r = (min(w, h) / 2.0) - 2.0
        # Keep scale within button rect while giving tactile pop
        vis_scale = min(1.04, max(0.92, self._hover_scale))
        r = base_r * vis_scale
        circle_rect = QRectF(cx - r, cy - r, 2.0 * r, 2.0 * r)

        if self._active:
            # Radial outer glow inside button edge
            glow = QRadialGradient(QPointF(cx, cy), r + 2.0)
            g0 = QColor(self._accent)
            g0.setAlpha(75)
            g1 = QColor(self._accent)
            g1.setAlpha(0)
            glow.setColorAt(0.7, g0)
            glow.setColorAt(1.0, g1)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(glow)
            p.drawEllipse(QRectF(cx - r - 1.5, cy - r - 1.5, 2 * (r + 1.5), 2 * (r + 1.5)))

            fill = QColor(self._accent)
            fill.setAlpha(56)  # 0.22
            p.setBrush(fill)
            halo = QColor(self._accent)
            halo.setAlpha(230)  # 0.90
            p.setPen(QPen(halo, 2.0))
            p.drawEllipse(circle_rect)
        elif self._hover_accent is not None and self._is_hovered:
            glow = QRadialGradient(QPointF(cx, cy), r + 2.0)
            g0 = QColor(self._hover_accent)
            g0.setAlpha(72)
            g1 = QColor(self._hover_accent)
            g1.setAlpha(0)
            glow.setColorAt(0.7, g0)
            glow.setColorAt(1.0, g1)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(glow)
            p.drawEllipse(QRectF(cx - r - 1.5, cy - r - 1.5, 2 * (r + 1.5), 2 * (r + 1.5)))

            fill = QColor(self._hover_accent)
            fill.setAlpha(46)
            p.setBrush(fill)
            rim = QColor(self._hover_accent)
            rim.setAlpha(215)
            p.setPen(QPen(rim, 1.5))
            p.drawEllipse(circle_rect)
        else:
            alpha = 31 if self._is_hovered else 15  # 0.12 vs 0.06
            p.setBrush(QColor(255, 255, 255, alpha))
            p.setPen(QPen(QColor(255, 255, 255, 48 if self._is_hovered else 24), 1.0))
            p.drawEllipse(circle_rect)

        if self._hover_accent is not None and self._is_hovered and not self._active:
            icon_color = QColor(self._hover_accent)
        else:
            icon_color = QColor(PALETTE["fg"] if (self._active or self._is_hovered) else PALETTE["fg_inactive"])
        icon_px = max(12, int(round(20 * (min(w, h) / 42.0))))
        icon = self._fluent_icon.icon(color=icon_color)
        icon.paint(p, int(round(cx - icon_px / 2.0)), int(round(cy - icon_px / 2.0)), icon_px, icon_px)

        if self._status_dot is not None:
            dot_r = 4.0
            dx = w - 6.0
            dy = 6.0
            p.setBrush(self._status_dot)
            p.setPen(QPen(QColor(20, 22, 32, 255), 1.5))
            p.drawEllipse(QPointF(dx, dy), dot_r, dot_r)

        if self._corner_dot is not None:
            p.setBrush(self._corner_dot)
            p.setPen(QPen(QColor(20, 22, 32, 255), 1.2))
            p.drawEllipse(QPointF(w - 7.0, h - 7.0), 3.0, 3.0)


class _CollapseChevronButton(QAbstractButton):
    """20px collapse chevron at top of capsule (zero text)."""

    def __init__(self, size: int = 20, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setText("")
        self.setFixedSize(size, size)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("Collapse Dock")
        self.installEventFilter(ToolTipFilter(self, showDelay=300, position=ToolTipPosition.LEFT))
        self._hovered = False

    def enterEvent(self, event) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        col = QColor(PALETTE["fg"] if self._hovered else PALETTE["fg_inactive"])
        icon = FluentIcon.CHEVRON_RIGHT.icon(color=col)
        s = min(self.width(), self.height()) - 4
        icon.paint(p, (self.width() - s) // 2, (self.height() - s) // 2, s, s)


class EdgeHandleWindow(QWidget):
    """Collapsed 18x64 Liquid-Glass right-edge handle flush to dock_screen."""

    clicked = Signal()

    def __init__(self, dock_screen: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._dock_screen_name = dock_screen
        self.setWindowFlags(
            Qt.WindowType.Tool
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.NoDropShadowWindowHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("Open Mia Dock (Ctrl+Shift+J)")

        self._hover_t = 0.0
        self._hover_anim: QPropertyAnimation | None = None
        self._fade_anim: QPropertyAnimation | None = None
        self._connected_screens: set[int] = set()
        self._geom = compute_handle_geometry(self.target_screen().availableGeometry())
        self.reanchor()
        self._wire_screen_signals()

    def get_hover_t(self) -> float:
        return self._hover_t

    def set_hover_t(self, val: float) -> None:
        self._hover_t = max(0.0, min(1.0, float(val)))
        self.update()

    hoverT = Property(float, get_hover_t, set_hover_t)

    def target_screen(self):
        screens = QApplication.screens()
        if self._dock_screen_name:
            for s in screens:
                if s.name() == self._dock_screen_name:
                    return s
        return QApplication.primaryScreen() or (screens[0] if screens else None)

    def _wire_screen_signals(self) -> None:
        app = QApplication.instance()
        if app is not None:
            try:
                app.screenAdded.connect(self._on_screens_changed)
                app.screenRemoved.connect(self._on_screens_changed)
            except Exception:
                pass
        self._attach_screen_signals()

    def _attach_screen_signals(self) -> None:
        for s in QApplication.screens():
            sid = id(s)
            if sid in self._connected_screens:
                continue
            self._connected_screens.add(sid)
            s.availableGeometryChanged.connect(lambda _g: self.reanchor())
            s.geometryChanged.connect(lambda _g: self.reanchor())
            s.logicalDotsPerInchChanged.connect(lambda _d: self.reanchor())

    def _on_screens_changed(self, _screen=None) -> None:
        self._attach_screen_signals()
        self.reanchor()

    def reanchor(self) -> None:
        scr = self.target_screen()
        avail = scr.availableGeometry() if scr else QRect(0, 0, 1366, 728)
        dpr = scr.devicePixelRatio() if scr else 1.0
        self._geom = compute_handle_geometry(avail, dpr=dpr)
        self.setGeometry(self._geom.window_rect)
        self.update()

    def fade_out(self) -> None:
        self._stop_fade()
        anim = QPropertyAnimation(self, b"windowOpacity", self)
        anim.setDuration(120)
        anim.setStartValue(self.windowOpacity())
        anim.setEndValue(0.0)
        anim.finished.connect(self._on_fade_out_done)
        self._fade_anim = anim
        anim.start()

    def _on_fade_out_done(self) -> None:
        self._fade_anim = None
        self.hide()

    def fade_in(self) -> None:
        self._stop_fade()
        self.reanchor()
        self.setWindowOpacity(0.0)
        self.show()
        anim = QPropertyAnimation(self, b"windowOpacity", self)
        anim.setDuration(120)
        anim.setStartValue(0.0)
        anim.setEndValue(1.0)
        anim.finished.connect(self._on_fade_in_done)
        self._fade_anim = anim
        anim.start()

    def _on_fade_in_done(self) -> None:
        self._fade_anim = None

    def _stop_fade(self) -> None:
        if self._fade_anim is not None:
            self._fade_anim.stop()
            self._fade_anim.deleteLater()
            self._fade_anim = None

    def _animate_hover(self, target: float) -> None:
        if self._hover_anim is not None:
            self._hover_anim.stop()
            self._hover_anim.deleteLater()
            self._hover_anim = None
        anim = QPropertyAnimation(self, b"hoverT", self)
        anim.setDuration(120)
        anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        anim.setStartValue(self._hover_t)
        anim.setEndValue(target)
        anim.finished.connect(self._on_hover_done)
        self._hover_anim = anim
        anim.start()

    def _on_hover_done(self) -> None:
        self._hover_anim = None

    def stop_animations(self) -> None:
        self._stop_fade()
        if self._hover_anim is not None:
            self._hover_anim.stop()
            self._hover_anim.deleteLater()
            self._hover_anim = None

    def enterEvent(self, event) -> None:
        self._animate_hover(1.0)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._animate_hover(0.0)
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit()
        super().mouseReleaseEvent(event)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        dpr = self.devicePixelRatioF() or 1.0
        pill = QRectF(self._geom.pill_local_rect)
        m = self._geom.shadow_margin
        rim_alpha = 0.22 + (0.45 - 0.22) * self._hover_t
        glow_alpha = 0.16 * self._hover_t
        GlassPainter.paint_surface(
            p,
            pill,
            self._geom.corner_radius,
            dpr=dpr,
            margins=(m, m, 0, m),
            right_square=True,
            rim_alpha=rim_alpha,
            extra_glow_alpha=glow_alpha,
        )

        # Draw opaque 12px CHEVRON_RIGHT rotated 180 deg (pointing left)
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        icon = FluentIcon.CHEVRON_RIGHT.icon(color=QColor(PALETTE["fg"]))
        pm = icon.pixmap(QSize(12, 12))
        pm_rot = pm.transformed(QTransform().rotate(180), Qt.TransformationMode.SmoothTransformation)
        ix = int(round(pill.center().x() - 6))
        iy = int(round(pill.center().y() - 6))
        p.drawPixmap(ix, iy, 12, 12, pm_rot)
        p.restore()


class EdgeDockWindow(QWidget):
    """Sleek compact 70x248 Liquid-Glass Vertical Pill Dock with ONLY 4 non-duplicate buttons."""

    CAPSULE_W = CAPSULE_WIDTH
    CAPSULE_H = CAPSULE_HEIGHT
    BAR_W = CAPSULE_WIDTH
    BAR_H = CAPSULE_HEIGHT

    mic_toggled = Signal()
    ask_mia_requested = Signal()
    open_studio_requested = Signal()
    hide_requested = Signal()
    quit_requested = Signal()
    # Backward-compatible signal aliases
    camera_toggled = Signal()
    magic_fx_toggled = Signal()
    quick_chat_submitted = Signal(str)
    vision_mode_cycled = Signal()
    character_cycled = Signal()
    behavior_toggled = Signal()
    dodge_toggled = Signal(bool)
    _outside_click_sig = Signal(int, int)

    def __init__(
        self,
        state_bus: CompanionStateBus | None = None,
        *,
        dock_screen: str = "",
        enable_global_mouse_listener: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.state_bus = state_bus or CompanionStateBus()
        self._dock_screen_name = dock_screen
        self._enable_mouse_listener = enable_global_mouse_listener

        self.setWindowFlags(
            Qt.WindowType.Tool
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.NoDropShadowWindowHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)

        self.expanded = False
        self._anim_group: QParallelAnimationGroup | None = None
        self._last_anim_duration: int = 0
        self._last_anim_curve: QEasingCurve.Type | None = None
        self._mouse_listener: Any = None
        self._pulse_phase = 0.0

        self._pulse_timer = QTimer(self)
        self._pulse_timer.setInterval(33)
        self._pulse_timer.timeout.connect(self._on_pulse_tick)

        self.handle_window = EdgeHandleWindow(dock_screen=dock_screen)
        self.handle_window.clicked.connect(lambda: self.set_expanded(True))

        self.chat_card = QuickChatCard(speaker_name=self._speaker_for_id(self.state_bus.active_character))
        self.chat_card.chat_submitted.connect(self.quick_chat_submitted.emit)
        self.character_flyout = CharacterSwitcherFlyout(self.state_bus)
        self.hud_toast = HudToast()

        self._geom = compute_dock_geometry(self._avail_rect())
        self._build_ui()
        self._wire_state_bus()
        self._outside_click_sig.connect(self._on_global_mouse_down)

        self.snap_to_geometry(expanded=False)

    def _target_screen(self):
        screens = QApplication.screens()
        if self._dock_screen_name:
            for s in screens:
                if s.name() == self._dock_screen_name:
                    return s
        return QApplication.primaryScreen() or (screens[0] if screens else None)

    def _avail_rect(self) -> QRect:
        scr = self._target_screen()
        return scr.availableGeometry() if scr else QRect(0, 0, 1366, 728)

    def _build_ui(self) -> None:
        g = self._geom
        self.setFixedSize(g.window_rect.size())

        outer = QVBoxLayout(self)
        m = g.shadow_margin
        outer.setContentsMargins(m, m + g.top_pad, m, m + g.bottom_pad)
        outer.setSpacing(0)
        outer.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)

        self.btn_collapse = _CollapseChevronButton(size=g.chevron_size, parent=self)
        self.btn_collapse.clicked.connect(lambda: self.set_expanded(False))
        outer.addWidget(self.btn_collapse, 0, Qt.AlignmentFlag.AlignHCenter)
        outer.addSpacing(g.chevron_gap)

        # Hairline spacer (painted cleanly in paintEvent at exact y)
        self._hairline_spacer = QWidget(self)
        self._hairline_spacer.setFixedSize(max(24, g.capsule_local_rect.width() - 24), 6)
        self._hairline_spacer.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        outer.addWidget(self._hairline_spacer, 0, Qt.AlignmentFlag.AlignHCenter)

        d = g.button_diameter
        self.btn_mic = DockIconButton(FluentIcon.MICROPHONE, "Listen / Mic (Gemini Live)", diameter=d, parent=self)
        self.btn_ask = DockIconButton(FluentIcon.CHAT, "Ask Mia (Ctrl+Space)", diameter=d, parent=self)
        self.btn_studio = DockIconButton(FluentIcon.APPLICATION, "Open Studio", diameter=d, parent=self)

        quit_icon = getattr(FluentIcon, "POWER_BUTTON", FluentIcon.CLOSE)
        self.btn_power = DockIconButton(
            quit_icon,
            "Quit Mia",
            diameter=d,
            parent=self,
            hover_accent_hex="#FF453A",
        )
        # Backward-compatible aliases
        self.btn_chat = self.btn_ask
        self.btn_quit = self.btn_power

        self.dock_buttons: list[DockIconButton] = [
            self.btn_mic,
            self.btn_ask,
            self.btn_studio,
            self.btn_power,
        ]

        main_buttons = self.dock_buttons[:-1]
        for idx, btn in enumerate(main_buttons):
            outer.addWidget(btn, 0, Qt.AlignmentFlag.AlignHCenter)
            if idx < len(main_buttons) - 1:
                outer.addSpacing(g.button_spacing)

        # Subtle glass hairline above the Quit button
        sep_h = max(6, int(round(10 * g.scale)))
        self._quit_hairline_spacer = QWidget(self)
        self._quit_hairline_spacer.setFixedSize(max(24, g.capsule_local_rect.width() - 24), sep_h)
        self._quit_hairline_spacer.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        outer.addWidget(self._quit_hairline_spacer, 0, Qt.AlignmentFlag.AlignHCenter)
        outer.addWidget(self.btn_power, 0, Qt.AlignmentFlag.AlignHCenter)

        self.btn_mic.clicked.connect(self._on_mic_clicked)
        self.btn_mic.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.btn_mic.customContextMenuRequested.connect(self._open_mic_mode_menu)
        self.btn_ask.clicked.connect(self._on_ask_clicked)
        self.btn_studio.clicked.connect(self.open_studio_requested.emit)
        self.btn_power.clicked.connect(self.quit_requested.emit)

    def _wire_state_bus(self) -> None:
        self.state_bus.voice_on_changed.connect(lambda _v: self._sync_mic_visual())
        self.state_bus.voice_activity_changed.connect(lambda _v: self._sync_mic_visual())
        self.state_bus.active_character_changed.connect(
            lambda cid: self.chat_card.set_character_name(self._speaker_for_id(cid))
        )
        self._sync_mic_visual()

    # -- Button handlers --
    def _on_mic_clicked(self) -> None:
        self.state_bus.set_voice_on(not self.state_bus.voice_on)
        self.mic_toggled.emit()

    def _open_mic_mode_menu(self, local_pos: QPoint) -> None:
        from qfluentwidgets import Action, RoundMenu

        menu = RoundMenu(parent=self)
        for mode_key, label in (
            ("always_listening", "Live / Direct Listen"),
            ("push_to_talk", "Push-to-Talk (Ctrl+Space)"),
            ("hands_free_named", "Named ('Mia ...')"),
        ):
            mark = "● " if self.state_bus.voice_mode == mode_key else "   "
            menu.addAction(
                Action(
                    f"{mark}{label}",
                    triggered=lambda _chk=False, mk=mode_key, lbl=label: (
                        self.state_bus.set_voice_mode(mk),
                        self.show_toast(f"Voice Mode: {lbl}", anchor_btn=self.btn_mic),
                    ),
                )
            )
        menu.exec(self.btn_mic.mapToGlobal(local_pos))

    def _on_ask_clicked(self) -> None:
        self.ask_mia_requested.emit()

    def build_power_menu(self):
        from qfluentwidgets import Action, RoundMenu

        menu = RoundMenu(parent=self)
        menu.addAction(Action(FluentIcon.CLOSE, "Quit Mia", triggered=lambda _chk=False: self.quit_requested.emit()))
        return menu

    def open_chat_card(self, *, large: bool | None = None) -> None:
        """Open QuickChatCard beside the Ask Mia button, optionally toggling large 520x640 mode."""
        self.character_flyout.close_flyout()
        if large is not None:
            self.chat_card.set_expanded_mode(bool(large))
        anchor = self.btn_ask.mapToGlobal(QPoint(0, self.btn_ask.height() // 2))
        self.chat_card.open_beside(QPoint(self.x() + self._geom.capsule_local_rect.x(), anchor.y()), self._avail_rect())

    def set_camera_state(self, _camera_state: str) -> None:
        pass

    def set_camera_badge(self, _color: str) -> None:
        pass

    @staticmethod
    def _speaker_for_id(char_id: str) -> str:
        from jimmy_desktop.characters.manager import clean_speaker_name

        return clean_speaker_name("", char_id or "cutiepie")

    # -- State syncing --
    def _sync_mic_visual(self) -> None:
        act = self.state_bus.voice_activity
        if not self.state_bus.voice_on or act == "off":
            self.btn_mic.set_active_style(False)
            self.btn_mic.set_pulse(False)
            self._pulse_timer.stop()
        elif act == "listening":
            self.btn_mic.set_active_style(True, PALETTE["cyan"])
            self.btn_mic.set_pulse(True, PALETTE["cyan"])
            if not self._pulse_timer.isActive():
                self._pulse_timer.start()
        elif act == "thinking":
            self.btn_mic.set_active_style(True, PALETTE["amber"])
            self.btn_mic.set_pulse(True, PALETTE["amber"])
            if not self._pulse_timer.isActive():
                self._pulse_timer.start()
        elif act == "speaking":
            self.btn_mic.set_active_style(True, PALETTE["violet"])
            self.btn_mic.set_pulse(True, PALETTE["violet"])
            if not self._pulse_timer.isActive():
                self._pulse_timer.start()
        else:  # on-idle
            self.btn_mic.set_active_style(True, PALETTE["cyan"])
            self.btn_mic.set_pulse(False)
            self._pulse_timer.stop()
        self.update(self._mic_dirty_rect())

    def _mic_dirty_rect(self) -> QRect:
        return self.btn_mic.geometry().adjusted(-14, -14, 14, 14)

    def _on_pulse_tick(self) -> None:
        if self.state_bus.voice_activity not in ("listening", "thinking", "speaking"):
            self._pulse_timer.stop()
            return
        self._pulse_phase = (self._pulse_phase + (33.0 / 1200.0)) % 1.0
        self.btn_mic.advance_pulse(self._pulse_phase)
        self.update(self._mic_dirty_rect())

    def set_mic_active(self, active: bool) -> None:
        self.state_bus.set_voice_on(active)

    def show_toast(self, text: str, anchor_btn: DockIconButton | None = None) -> None:
        ref = anchor_btn or self.btn_studio
        anchor = ref.mapToGlobal(QPoint(0, ref.height() // 2))
        cap_left = self.x() + self._geom.capsule_local_rect.x()
        self.hud_toast.show_toast(text, QPoint(cap_left, anchor.y()), self._avail_rect())

    def close_flyouts(self) -> None:
        self.chat_card.close_card()
        self.character_flyout.close_flyout()

    # -- Geometry & animations --
    def target_geometry(self, expanded: bool) -> QRect:
        avail = self._avail_rect()
        if expanded:
            return compute_dock_geometry(avail).window_rect
        return compute_handle_geometry(avail).window_rect

    def snap_to_geometry(self, expanded: bool) -> None:
        self._stop_animations()
        self._geom = compute_dock_geometry(self._avail_rect())
        self.expanded = bool(expanded)
        if expanded:
            self.setGeometry(self._geom.window_rect)
            self.setWindowOpacity(1.0)
            self.show()
            self.handle_window.hide()
        else:
            self.close_flyouts()
            self.move(self._geom.offscreen_window_pos)
            self.hide()
            self.handle_window.reanchor()
            self.handle_window.setWindowOpacity(1.0)
            self.handle_window.show()

    def toggle_expand(self) -> None:
        self.set_expanded(not self.expanded)

    def set_expanded(self, expanded: bool, *, animate: bool = True) -> None:
        want = bool(expanded)
        if self.expanded == want and (not want or self.isVisible()):
            return
        self._stop_animations()
        self._geom = compute_dock_geometry(self._avail_rect())
        self.expanded = want

        if not animate:
            self.snap_to_geometry(want)
            return

        if want:
            self.handle_window.fade_out()
            start_pos = self._geom.offscreen_window_pos
            end_pos = self._geom.window_rect.topLeft()
            self.resize(self._geom.window_rect.size())
            self.move(start_pos)
            self.setWindowOpacity(0.0)
            self.show()
            self.raise_()
            self.activateWindow()

            pos_anim = QPropertyAnimation(self, b"pos", self)
            pos_anim.setDuration(220)
            pos_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
            pos_anim.setStartValue(start_pos)
            pos_anim.setEndValue(end_pos)

            op_anim = QPropertyAnimation(self, b"windowOpacity", self)
            op_anim.setDuration(220)
            op_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
            op_anim.setStartValue(0.0)
            op_anim.setEndValue(1.0)

            self._last_anim_duration = 220
            self._last_anim_curve = QEasingCurve.Type.OutCubic

            grp = QParallelAnimationGroup(self)
            grp.addAnimation(pos_anim)
            grp.addAnimation(op_anim)
            grp.finished.connect(self._on_expand_finished)
            self._anim_group = grp
            grp.start()
            self._start_mouse_listener()
        else:
            self._stop_mouse_listener()
            self.close_flyouts()
            start_pos = self.pos()
            end_pos = self._geom.offscreen_window_pos

            pos_anim = QPropertyAnimation(self, b"pos", self)
            pos_anim.setDuration(180)
            pos_anim.setEasingCurve(QEasingCurve.Type.InCubic)
            pos_anim.setStartValue(start_pos)
            pos_anim.setEndValue(end_pos)

            op_anim = QPropertyAnimation(self, b"windowOpacity", self)
            op_anim.setDuration(180)
            op_anim.setEasingCurve(QEasingCurve.Type.InCubic)
            op_anim.setStartValue(self.windowOpacity())
            op_anim.setEndValue(0.0)

            self._last_anim_duration = 180
            self._last_anim_curve = QEasingCurve.Type.InCubic

            grp = QParallelAnimationGroup(self)
            grp.addAnimation(pos_anim)
            grp.addAnimation(op_anim)
            grp.finished.connect(self._on_collapse_finished)
            self._anim_group = grp
            grp.start()
            self.handle_window.fade_in()

    def _on_expand_finished(self) -> None:
        self._anim_group = None

    def _on_collapse_finished(self) -> None:
        self._anim_group = None
        self.hide()

    def _stop_animations(self) -> None:
        if self._anim_group is not None:
            self._anim_group.stop()
            self._anim_group.deleteLater()
            self._anim_group = None

    # -- Outside click + Esc handling --
    def _is_own_window(self, widget: QWidget | None) -> bool:
        if widget is None:
            return False
        top = widget.window()
        return top in (self, self.chat_card, self.character_flyout, self.hud_toast)

    def _start_mouse_listener(self) -> None:
        if not self._enable_mouse_listener or self._mouse_listener is not None:
            return
        try:
            from pynput import mouse

            def on_click(x: int, y: int, _button, pressed: bool) -> None:
                if pressed:
                    self._outside_click_sig.emit(int(x), int(y))

            listener = mouse.Listener(on_click=on_click)
            listener.daemon = True
            listener.start()
            self._mouse_listener = listener
        except Exception as exc:
            log.debug("Fallback mouse listener not started: %s", exc)

    def _stop_mouse_listener(self) -> None:
        if self._mouse_listener is not None:
            try:
                self._mouse_listener.stop()
            except Exception:
                pass
            self._mouse_listener = None

    def _on_global_mouse_down(self, gx: int, gy: int) -> None:
        if not self.expanded:
            return
        pt = QPoint(gx, gy)
        for w in (self, self.chat_card, self.character_flyout):
            if w.isVisible() and w.geometry().contains(pt):
                return
        self.set_expanded(False)

    def changeEvent(self, event) -> None:
        if event.type() == QEvent.Type.ActivationChange and self.expanded:
            if not self.isActiveWindow():
                active = QApplication.activeWindow()
                if not self._is_own_window(active):
                    self.set_expanded(False)
        super().changeEvent(event)

    def event(self, ev) -> bool:
        if ev.type() == QEvent.Type.WindowDeactivate and self.expanded:
            active = QApplication.activeWindow()
            if not self._is_own_window(active):
                self.set_expanded(False)
        return super().event(ev)

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Escape and self.expanded:
            self.set_expanded(False)
            event.accept()
            return
        super().keyPressEvent(event)

    def closeEvent(self, event) -> None:
        self._stop_mouse_listener()
        self._pulse_timer.stop()
        self._stop_animations()
        self.handle_window.stop_animations()
        self.handle_window.close()
        self.close_flyouts()
        super().closeEvent(event)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        dpr = self.devicePixelRatioF() or 1.0
        g = self._geom
        cap = QRectF(g.capsule_local_rect)
        m = g.shadow_margin
        GlassPainter.paint_surface(
            p,
            cap,
            g.corner_radius,
            dpr=dpr,
            margins=(m, m, m, m),
        )

        # 1px hairline below collapse chevron & above Quit button
        hy = float(self._hairline_spacer.y() + self._hairline_spacer.height() // 2)
        p.setPen(QPen(QColor(255, 255, 255, 26), 1.0))  # rgba(255,255,255,0.10)
        p.drawLine(QPointF(cap.x() + 14.0, hy), QPointF(cap.right() - 14.0, hy))

        qy = float(self._quit_hairline_spacer.y() + self._quit_hairline_spacer.height() // 2)
        p.drawLine(QPointF(cap.x() + 14.0, qy), QPointF(cap.right() - 14.0, qy))

        # Mic listening / speaking staggered pulse rings (radius 21 -> 29, alpha 0.6 -> 0)
        act = self.state_bus.voice_activity
        if self.state_bus.voice_on and act in ("listening", "speaking"):
            base_col = QColor(PALETTE["cyan"] if act == "listening" else PALETTE["violet"])
            center = QPointF(self.btn_mic.geometry().center())
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            p.setBrush(Qt.BrushStyle.NoBrush)
            for offset in (0.0, 0.5):
                t = (self._pulse_phase + offset) % 1.0
                radius = 21.0 + 8.0 * t
                alpha = max(0, min(255, int(round(0.6 * (1.0 - t) * 255))))
                c = QColor(base_col)
                c.setAlpha(alpha)
                p.setPen(QPen(c, 1.8))
                p.drawEllipse(center, radius, radius)
