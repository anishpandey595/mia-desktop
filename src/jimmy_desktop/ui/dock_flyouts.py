"""Liquid-Glass flyouts for EdgeDockWindow: QuickChatCard, CharacterSwitcherFlyout, HudToast."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from PySide6.QtCore import (
    QEasingCurve,
    QObject,
    QParallelAnimationGroup,
    QPoint,
    QPropertyAnimation,
    QRect,
    QRectF,
    QRunnable,
    QSize,
    Qt,
    QThreadPool,
    QTimer,
    Signal,
)
from PySide6.QtGui import QColor, QFont, QImage, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QApplication, QFrame, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget
from qfluentwidgets import FluentIcon, LineEdit, ScrollArea, TransparentToolButton

from jimmy_desktop.config import CHARACTER_ORDER, AppPaths
from jimmy_desktop.core.state_bus import CompanionStateBus
from jimmy_desktop.ui.glass import PALETTE, UI_FONT_FAMILY, GlassPainter, rounded_rect_path

CHARACTER_DISPLAY_ITEMS: tuple[tuple[str, str], ...] = (
    ("cutiepie", "Mia"),
)

_THUMB_CACHE: dict[tuple[str, int], QPixmap] = {}


class _ThumbSignals(QObject):
    loaded = Signal(str, QImage)


class _ThumbLoadWorker(QRunnable):
    def __init__(self, char_id: str, path: Path, px_size: int, signals: _ThumbSignals) -> None:
        super().__init__()
        self.char_id = char_id
        self.path = path
        self.px_size = px_size
        self.signals = signals

    def run(self) -> None:
        try:
            if self.path.exists():
                img = QImage(str(self.path))
                if not img.isNull():
                    scaled = img.scaled(
                        self.px_size,
                        self.px_size,
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                    self.signals.loaded.emit(self.char_id, scaled)
        except Exception:
            pass


class _ChatBubbleItem(QFrame):
    """Single You/Jimmy message bubble with inline Copy button inside QuickChatCard."""

    def __init__(self, role: str, text: str, parent: QWidget | None = None, *, speaker_name: str = "Companion") -> None:
        super().__init__(parent)
        self.role = role
        self.raw_text = text
        self.speaker_name = speaker_name or "Companion"
        is_user = role == "user"
        bg = "rgba(90, 200, 250, 38)" if is_user else "rgba(255, 255, 255, 18)"
        border = "rgba(90, 200, 250, 95)" if is_user else "rgba(255, 255, 255, 40)"
        self.setStyleSheet(
            f"QFrame {{ background-color: {bg}; border: 1px solid {border}; border-radius: 12px; }}"
        )
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 6, 6, 6)
        lay.setSpacing(6)

        prefix = "You" if is_user else self.speaker_name
        self.lbl = QLabel(f"<b>{prefix}:</b> {text}", self)
        self.lbl.setWordWrap(True)
        self.lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.lbl.setStyleSheet(
            "QLabel { background: transparent; border: none; color: #F5F7FA; font-family: 'Segoe UI'; font-size: 9pt; }"
        )
        self.lbl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

        self.copy_btn = TransparentToolButton(FluentIcon.COPY.icon(color=QColor(PALETTE["fg_inactive"])), self)
        self.copy_btn.setFixedSize(24, 24)
        self.copy_btn.setToolTip("Copy message")
        self.copy_btn.clicked.connect(self._copy_text)

        lay.addWidget(self.lbl, 1)
        lay.addWidget(self.copy_btn, 0, Qt.AlignmentFlag.AlignTop)

    def _copy_text(self) -> None:
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(self.raw_text)


class _ResizeGripHandle(QWidget):
    """Subtle bottom-left corner drag-resize grip for frameless QuickChatCard."""

    resized = Signal(int, int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(16, 16)
        self.setCursor(Qt.CursorShape.SizeBDiagCursor)
        self.setToolTip("Drag to resize chat")
        self._dragging = False
        self._start_pos = QPoint()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._start_pos = event.globalPosition().toPoint()
            event.accept()

    def mouseMoveEvent(self, event) -> None:
        if self._dragging:
            cur = event.globalPosition().toPoint()
            delta = cur - self._start_pos
            self._start_pos = cur
            # Dragging bottom-left handle left increases width (-dx), down increases height (+dy)
            self.resized.emit(-delta.x(), delta.y())
            event.accept()

    def mouseReleaseEvent(self, event) -> None:
        self._dragging = False
        event.accept()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setPen(QPen(QColor(255, 255, 255, 95), 1.4))
        p.drawLine(4, 12, 12, 4)
        p.drawLine(8, 12, 12, 8)


class QuickChatCard(QWidget):
    """Large sliding Apple-Glass chat card (default 420x300, expandable to 520x640, scrollable You/Jimmy bubbles, copy buttons, drag-resize)."""

    chat_submitted = Signal(str)
    closed = Signal()

    DEFAULT_SURFACE_W = 420
    DEFAULT_SURFACE_H = 300
    EXPANDED_SURFACE_W = 520
    EXPANDED_SURFACE_H = 640
    MIN_SURFACE_W = 340
    MIN_SURFACE_H = 220
    SURFACE_W = DEFAULT_SURFACE_W
    MIN_SURFACE_H_LEGACY = DEFAULT_SURFACE_H
    MAX_SURFACE_H = 640
    MARGIN = 20
    RADIUS = 18.0

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        auto_phase1_note: bool = True,
        speaker_name: str = "Mia",
    ) -> None:
        super().__init__(parent)
        self._auto_phase1_note = auto_phase1_note
        self._speaker_name = (speaker_name or "Mia").strip() or "Mia"
        self.setWindowTitle(f"{self._speaker_name} Chat")
        self.setWindowFlags(
            Qt.WindowType.Tool
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.NoDropShadowWindowHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)

        self._surface_w = self.DEFAULT_SURFACE_W
        self._surface_h = self.DEFAULT_SURFACE_H
        self._expanded_mode = False
        self._last_anchor: QPoint | None = None
        self._last_avail: QRect = QRect(0, 0, 1366, 728)
        self._anim: QParallelAnimationGroup | None = None
        self._privacy_masked = False
        self._saved_reply = ""
        self._messages: list[tuple[str, str, str]] = []
        self._bubble_widgets: list[_ChatBubbleItem] = []

        self._root = QVBoxLayout(self)
        self._root.setContentsMargins(self.MARGIN + 12, self.MARGIN + 10, self.MARGIN + 12, self.MARGIN + 10)
        self._root.setSpacing(8)

        # Header row: title + expand toggle + close
        hdr = QHBoxLayout()
        hdr.setContentsMargins(2, 0, 0, 0)
        hdr.setSpacing(6)
        self.title_lbl = QLabel(f"{self._speaker_name} Chat", self)
        self.title_lbl.setStyleSheet(
            "QLabel { color: #F5F7FA; font-family: 'Segoe UI'; font-size: 10pt; font-weight: 600; background: transparent; }"
        )
        self.btn_expand = TransparentToolButton(FluentIcon.FULL_SCREEN.icon(color=QColor(PALETTE["fg"])), self)
        self.btn_expand.setFixedSize(28, 28)
        self.btn_expand.setToolTip("Expand / Compact Chat (520x640)")
        self.btn_expand.clicked.connect(self.toggle_expand_mode)

        self.btn_close = TransparentToolButton(FluentIcon.CLOSE.icon(color=QColor(PALETTE["fg_inactive"])), self)
        self.btn_close.setFixedSize(28, 28)
        self.btn_close.setToolTip("Close Chat (Esc)")
        self.btn_close.clicked.connect(self.close_card)

        hdr.addWidget(self.title_lbl, 1)
        hdr.addWidget(self.btn_expand, 0)
        hdr.addWidget(self.btn_close, 0)
        self._root.addLayout(hdr)

        # Scrollable transcript area (qfluentwidgets ScrollArea)
        self.scroll_area = ScrollArea(self)
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setStyleSheet("ScrollArea { background: transparent; border: none; }")
        self.transcript_container = QWidget(self.scroll_area)
        self.transcript_container.setStyleSheet("background: transparent;")
        self.transcript_layout = QVBoxLayout(self.transcript_container)
        self.transcript_layout.setContentsMargins(2, 2, 4, 2)
        self.transcript_layout.setSpacing(6)
        self.transcript_layout.addStretch(1)
        self.scroll_area.setWidget(self.transcript_container)
        self._root.addWidget(self.scroll_area, 1)

        # Backward-compatible hidden reply_label reference (tracks latest reply text)
        self.reply_label = QLabel("", self)
        self.reply_label.hide()

        # Pinned bottom input bar + drag-resize grip
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)

        self.resize_grip = _ResizeGripHandle(self)
        self.resize_grip.resized.connect(self._on_drag_resize)

        self.input = LineEdit(self)
        self.input.setPlaceholderText(f"{self._speaker_name} se kuch bhi poocho (Enter to send)...")
        self.input.setStyleSheet(
            "LineEdit { background-color: rgba(255,255,255,14); border: 1px solid rgba(255,255,255,36); "
            "border-radius: 10px; color: #F5F7FA; padding: 5px 10px; font-family: 'Segoe UI'; font-size: 9pt; }"
        )
        self.input.returnPressed.connect(self._on_submit)

        self.send_btn = TransparentToolButton(FluentIcon.SEND.icon(color=QColor(PALETTE["cyan"])), self)
        self.send_btn.setFixedSize(34, 34)
        self.send_btn.setToolTip("Send")
        self.send_btn.clicked.connect(self._on_submit)

        row.addWidget(self.resize_grip, 0, Qt.AlignmentFlag.AlignBottom)
        row.addWidget(self.input, 1)
        row.addWidget(self.send_btn, 0)
        self._root.addLayout(row)

        self._sync_window_size()

    @property
    def is_large_mode(self) -> bool:
        return self._expanded_mode

    @property
    def speaker_name(self) -> str:
        return self._speaker_name

    def set_character_name(self, name: str) -> None:
        clean = (name or "").strip() or "Companion"
        if clean.endswith(" (Live2D)"):
            clean = clean[: -len(" (Live2D)")].strip() or "Companion"
        self._speaker_name = clean
        self.setWindowTitle(f"{clean} Chat")
        self.title_lbl.setText(f"{clean} Chat")
        self.input.setPlaceholderText(f"{clean} se kuch bhi poocho (Enter to send)...")

    @property
    def messages(self) -> list[tuple[str, str]]:
        return [(r, t) for r, t, _sp in self._messages]

    def _max_allowed_height(self) -> int:
        scr = QApplication.primaryScreen()
        avail = self._last_avail if self._last_avail.isValid() else (scr.availableGeometry() if scr else QRect(0, 0, 1366, 728))
        return max(300, int(round(avail.height() * 0.70)))

    def _sync_window_size(self) -> None:
        max_h = max(self.EXPANDED_SURFACE_H if self._expanded_mode else self._max_allowed_height(), self.MIN_SURFACE_H)
        scr = QApplication.primaryScreen()
        avail = self._last_avail if self._last_avail.isValid() else (scr.availableGeometry() if scr else QRect(0, 0, 1366, 728))
        cap_w = min(680, max(self.MIN_SURFACE_W, avail.width() - 96))
        cap_h = min(max_h, max(self.MIN_SURFACE_H, avail.height() - 24))
        self._surface_w = max(self.MIN_SURFACE_W, min(cap_w, int(self._surface_w)))
        self._surface_h = max(self.MIN_SURFACE_H, min(cap_h, int(self._surface_h)))
        self.SURFACE_W = self._surface_w
        self.setFixedSize(self._surface_w + 2 * self.MARGIN, self._surface_h + 2 * self.MARGIN)
        self.update()

    def set_expanded_mode(self, large: bool) -> None:
        self._expanded_mode = bool(large)
        if self._expanded_mode:
            self._surface_w = self.EXPANDED_SURFACE_W
            self._surface_h = self.EXPANDED_SURFACE_H
        else:
            self._surface_w = self.DEFAULT_SURFACE_W
            self._surface_h = self.DEFAULT_SURFACE_H
        old_right = self.x() + self.width()
        self._sync_window_size()
        if self.isVisible():
            nx = max(self._last_avail.x() + 8, old_right - self.width())
            ny = max(self._last_avail.y() + 8, min(self._last_avail.bottom() - self.height() - 4, self.y()))
            self.move(QPoint(nx, ny))

    set_large_mode = set_expanded_mode

    def toggle_expand_mode(self) -> None:
        self.set_expanded_mode(not self._expanded_mode)

    def _on_drag_resize(self, dw: int, dh: int) -> None:
        old_right = self.x() + self.width()
        self._surface_w = max(self.MIN_SURFACE_W, min(680, self._surface_w + int(dw)))
        self._surface_h = max(self.MIN_SURFACE_H, min(self._max_allowed_height(), self._surface_h + int(dh)))
        self._sync_window_size()
        nx = max(self._last_avail.x() + 8, old_right - self.width())
        self.move(nx, self.y())

    def _scroll_to_bottom(self) -> None:
        sb = self.scroll_area.verticalScrollBar()
        if sb is not None:
            sb.setValue(sb.maximum())

    def append_message(self, role: str, text: str, *, speaker_name: str | None = None) -> None:
        clean = (text or "").strip()
        if not clean:
            return
        sp = speaker_name or self._speaker_name
        self._messages.append((role, clean, sp))
        if len(self._messages) > 80:
            self._messages = self._messages[-80:]
        if not self._privacy_masked:
            self._add_bubble_widget(role, clean, speaker_name=sp)
            if not self._expanded_mode:
                est_h = min(self._max_allowed_height(), max(self.DEFAULT_SURFACE_H, 130 + len(self._bubble_widgets) * 58))
                if est_h > self._surface_h:
                    self._surface_h = est_h
                    self._sync_window_size()
            QTimer.singleShot(0, self._scroll_to_bottom)

    def _add_bubble_widget(self, role: str, text: str, *, speaker_name: str | None = None) -> None:
        item = _ChatBubbleItem(role, text, self.transcript_container, speaker_name=speaker_name or self._speaker_name)
        self._bubble_widgets.append(item)
        # Insert just above the bottom stretch item
        idx = max(0, self.transcript_layout.count() - 1)
        self.transcript_layout.insertWidget(idx, item)

    def _rebuild_bubbles(self) -> None:
        for w in self._bubble_widgets:
            w.setParent(None)
            w.deleteLater()
        self._bubble_widgets.clear()
        if self._privacy_masked:
            if self._messages or self._saved_reply:
                self._add_bubble_widget("assistant", "[Locked by Privacy Shield — Master verification required]")
        else:
            for r, t, sp in self._messages:
                self._add_bubble_widget(r, t, speaker_name=sp)
        QTimer.singleShot(0, self._scroll_to_bottom)

    def _on_submit(self) -> None:
        txt = self.input.text().strip()
        if not txt:
            return
        self.input.clear()
        self.append_message("user", txt)
        self.chat_submitted.emit(txt)
        if self._auto_phase1_note:
            self.set_reply("Chat engine arrives in Phase 4")

    def set_reply(self, text: str) -> None:
        clean = (text or "").strip()
        self._saved_reply = clean
        if self._privacy_masked and clean:
            self.reply_label.setText("[Locked by Privacy Shield — Master verification required]")
            self._rebuild_bubbles()
            return
        self.reply_label.setText(clean)
        if clean:
            self.append_message("assistant", clean)

    def set_privacy_masked(self, masked: bool) -> None:
        self._privacy_masked = bool(masked)
        if self._privacy_masked and self._saved_reply:
            self.reply_label.setText("[Locked by Privacy Shield — Master verification required]")
        else:
            self.reply_label.setText(self._saved_reply)
        self._rebuild_bubbles()

    def open_beside(self, anchor_global: QPoint, avail_rect: QRect, animate: bool = True) -> None:
        self._stop_anim()
        self._last_anchor = QPoint(anchor_global)
        self._last_avail = QRect(avail_rect)
        self._sync_window_size()
        target_x = max(avail_rect.x() + 8, anchor_global.x() - 12 - self._surface_w - self.MARGIN)
        target_y = max(
            avail_rect.y() + 8,
            min(avail_rect.bottom() - self.height() - 4, anchor_global.y() - self.height() // 2),
        )
        end_pos = QPoint(target_x, target_y)

        if not animate:
            self.move(end_pos)
            self.setWindowOpacity(1.0)
            self.show()
            self.input.setFocus()
            return

        start_pos = QPoint(end_pos.x() + 18, end_pos.y())
        self.move(start_pos)
        self.setWindowOpacity(0.0)
        self.show()

        pos_anim = QPropertyAnimation(self, b"pos", self)
        pos_anim.setDuration(160)
        pos_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        pos_anim.setStartValue(start_pos)
        pos_anim.setEndValue(end_pos)

        op_anim = QPropertyAnimation(self, b"windowOpacity", self)
        op_anim.setDuration(160)
        op_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        op_anim.setStartValue(0.0)
        op_anim.setEndValue(1.0)

        grp = QParallelAnimationGroup(self)
        grp.addAnimation(pos_anim)
        grp.addAnimation(op_anim)
        grp.finished.connect(self._on_anim_finished)
        self._anim = grp
        grp.start()
        self.input.setFocus()

    def _on_anim_finished(self) -> None:
        self._anim = None

    def _stop_anim(self) -> None:
        if self._anim is not None:
            self._anim.stop()
            self._anim.deleteLater()
            self._anim = None

    def close_card(self) -> None:
        self._stop_anim()
        if self.isVisible():
            self.hide()
            self.closed.emit()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.close_card()
            event.accept()
            return
        super().keyPressEvent(event)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        dpr = self.devicePixelRatioF() or 1.0
        surf = QRectF(self.MARGIN, self.MARGIN, self._surface_w, self._surface_h)
        GlassPainter.paint_surface(
            p,
            surf,
            self.RADIUS,
            dpr=dpr,
            margins=(self.MARGIN, self.MARGIN, self.MARGIN, self.MARGIN),
        )


class _CharacterTile(QWidget):
    clicked = Signal(str)

    def __init__(self, char_id: str, label: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.char_id = char_id
        self.label = label
        self.active = False
        self.hovered = False
        self.thumb: QPixmap | None = None
        self.setFixedSize(82, 78)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set_active(self, active: bool) -> None:
        if self.active != bool(active):
            self.active = bool(active)
            self.update()

    def set_thumb(self, pix: QPixmap) -> None:
        self.thumb = pix
        self.update()

    def enterEvent(self, event) -> None:
        self.hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self.hovered = False
        self.update()
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit(self.char_id)
        super().mouseReleaseEvent(event)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        tile_rect = QRectF(13.0, 2.0, 56.0, 56.0)
        clip = rounded_rect_path(tile_rect, 14.0)

        p.save()
        p.setClipPath(clip)
        grad = QLinearGradient(tile_rect.topLeft(), tile_rect.bottomRight())
        grad.setColorAt(0.0, QColor(90, 200, 250, 42 if self.active else 22))
        grad.setColorAt(1.0, QColor(175, 82, 222, 42 if self.active else 22))
        p.fillPath(clip, QColor(255, 255, 255, 28 if self.hovered else 16))
        p.fillPath(clip, grad)

        if self.thumb is not None and not self.thumb.isNull():
            tw = self.thumb.width() / (self.thumb.devicePixelRatio() or 1.0)
            th = self.thumb.height() / (self.thumb.devicePixelRatio() or 1.0)
            tx = tile_rect.x() + (tile_rect.width() - tw) / 2.0
            ty = tile_rect.y() + (tile_rect.height() - th) / 2.0
            p.drawPixmap(QPoint(int(round(tx)), int(round(ty))), self.thumb)
        else:
            icon = FluentIcon.PEOPLE.icon(color=QColor(PALETTE["fg"]))
            pm = icon.pixmap(QSize(24, 24))
            p.drawPixmap(
                int(round(tile_rect.center().x() - 12)),
                int(round(tile_rect.center().y() - 12)),
                pm,
            )
        p.restore()

        if self.active:
            p.setPen(QPen(QColor(PALETTE["cyan"]), 2.0))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(rounded_rect_path(tile_rect.adjusted(1.0, 1.0, -1.0, -1.0), 13.0))
        else:
            p.setPen(QPen(QColor(255, 255, 255, 56 if self.hovered else 36), 1.0))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(rounded_rect_path(tile_rect.adjusted(0.5, 0.5, -0.5, -0.5), 13.5))

        p.setPen(QColor(PALETTE["fg"] if self.active else PALETTE["fg_inactive"]))
        font = QFont(UI_FONT_FAMILY, 9)
        font.setWeight(QFont.Weight.DemiBold if self.active else QFont.Weight.Normal)
        p.setFont(font)
        lbl_rect = QRectF(0.0, 60.0, float(self.width()), 18.0)
        p.drawText(lbl_rect, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter, self.label)


class CharacterSwitcherFlyout(QWidget):
    """Glass card with 4 ordered 56x56 character tiles aligned beside Switcher button."""

    character_selected = Signal(str)
    closed = Signal()

    MARGIN = 20
    RADIUS = 16.0

    def __init__(
        self,
        state_bus: CompanionStateBus,
        custom_sprites_dir: Path | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.state_bus = state_bus
        self.custom_sprites_dir = custom_sprites_dir or AppPaths.from_root().custom_sprites_dir

        self.setWindowFlags(
            Qt.WindowType.Tool
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.NoDropShadowWindowHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)

        self.tiles: dict[str, _CharacterTile] = {}
        self.tile_order: list[str] = [cid for cid, _ in CHARACTER_DISPLAY_ITEMS]

        outer = QVBoxLayout(self)
        outer.setContentsMargins(self.MARGIN + 12, self.MARGIN + 10, self.MARGIN + 12, self.MARGIN + 10)
        outer.setSpacing(6)

        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        mia_tile = _CharacterTile("cutiepie", "Mia", self)
        mia_tile.clicked.connect(self._on_tile_clicked)
        try:
            from jimmy_desktop.ui.yuki_companion import render_cutiepie_preview_pixmap

            cp_pix = render_cutiepie_preview_pixmap(48, 48, dpr=1.0, mood="happy", prefer_portrait=True)
            if cp_pix is not None and not cp_pix.isNull():
                mia_tile.set_thumb(cp_pix)
        except Exception:
            pass
        self.tiles["cutiepie"] = mia_tile
        row.addWidget(mia_tile)
        row.addStretch(1)
        outer.addLayout(row)

        self._surface_w = 12 * 2 + 82 + 24
        self._surface_h = 10 + 78 + 10
        self.setFixedSize(self._surface_w + 2 * self.MARGIN, self._surface_h + 2 * self.MARGIN)

        self._thumb_signals = _ThumbSignals()
        self._thumb_signals.loaded.connect(self._on_thumb_loaded)
        self._anim: QPropertyAnimation | None = None

        self.state_bus.active_character_changed.connect(self._sync_active)
        self._sync_active(self.state_bus.active_character)
        self._load_thumbnails_async()

    def _sync_active(self, char_id: str) -> None:
        for cid, tile in self.tiles.items():
            tile.set_active(cid == char_id)

    def _load_thumbnails_async(self) -> None:
        dpr = max(1.0, float(self.devicePixelRatioF() or 1.0))
        px = int(round(48 * dpr))
        pool = QThreadPool.globalInstance()
        for cid in self.tiles:
            if cid == "cutiepie":
                continue
            cache_key = (cid, px)
            if cache_key in _THUMB_CACHE:
                self.tiles[cid].set_thumb(_THUMB_CACHE[cache_key])
                continue
            idle_path = self.custom_sprites_dir / cid / "idle.png"
            if idle_path.exists():
                pool.start(_ThumbLoadWorker(cid, idle_path, px, self._thumb_signals))

    def _on_thumb_loaded(self, char_id: str, qimg: QImage) -> None:
        dpr = max(1.0, float(self.devicePixelRatioF() or 1.0))
        pix = QPixmap.fromImage(qimg)
        pix.setDevicePixelRatio(dpr)
        _THUMB_CACHE[(char_id, qimg.width())] = pix
        tile = self.tiles.get(char_id)
        if tile is not None:
            tile.set_thumb(pix)

    def _on_tile_clicked(self, char_id: str) -> None:
        self.state_bus.set_active_character(char_id)
        self.character_selected.emit(char_id)
        self.close_flyout()

    def open_beside(self, anchor_global: QPoint, avail_rect: QRect, animate: bool = True) -> None:
        self._stop_anim()
        self._sync_active(self.state_bus.active_character)
        target_x = max(avail_rect.x() + 8, anchor_global.x() - 12 - self._surface_w - self.MARGIN)
        target_y = max(
            avail_rect.y() + 8,
            min(avail_rect.bottom() - self.height() - 4, anchor_global.y() - self.height() // 2),
        )
        end_pos = QPoint(target_x, target_y)
        self.move(end_pos)
        if not animate:
            self.setWindowOpacity(1.0)
            self.show()
            return
        self.setWindowOpacity(0.0)
        self.show()
        anim = QPropertyAnimation(self, b"windowOpacity", self)
        anim.setDuration(140)
        anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        anim.setStartValue(0.0)
        anim.setEndValue(1.0)
        anim.finished.connect(self._on_anim_done)
        self._anim = anim
        anim.start()

    def _on_anim_done(self) -> None:
        self._anim = None

    def _stop_anim(self) -> None:
        if self._anim is not None:
            self._anim.stop()
            self._anim.deleteLater()
            self._anim = None

    def close_flyout(self) -> None:
        self._stop_anim()
        if self.isVisible():
            self.hide()
            self.closed.emit()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.close_flyout()
            event.accept()
            return
        super().keyPressEvent(event)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        dpr = self.devicePixelRatioF() or 1.0
        surf = QRectF(self.MARGIN, self.MARGIN, self._surface_w, self._surface_h)
        GlassPainter.paint_surface(
            p,
            surf,
            self.RADIUS,
            dpr=dpr,
            margins=(self.MARGIN, self.MARGIN, self.MARGIN, self.MARGIN),
        )


class HudToast(QWidget):
    """Glass HUD toast pill left of dock: fade in 120ms, hold 1200ms, fade out 200ms, then stops."""

    MARGIN = 18

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowFlags(
            Qt.WindowType.Tool
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.NoDropShadowWindowHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

        self._text = ""
        self._surface_w = 140
        self._surface_h = 34
        self._hold_timer = QTimer(self)
        self._hold_timer.setSingleShot(True)
        self._hold_timer.timeout.connect(self._fade_out)
        self._anim: QPropertyAnimation | None = None

    def show_toast(self, text: str, anchor_global: QPoint, avail_rect: QRect) -> None:
        self._stop_timers()
        self._text = (text or "").strip()
        font = QFont(UI_FONT_FAMILY, 9, QFont.Weight.DemiBold)
        fm = self.fontMetrics()
        tw = max(72, self.fontMetrics().horizontalAdvance(self._text) if self._text else 72)
        # Recompute with exact 9pt semibold font metrics
        from PySide6.QtGui import QFontMetrics

        fm2 = QFontMetrics(font)
        tw = max(60, fm2.horizontalAdvance(self._text))
        self._surface_w = min(320, tw + 28)
        self._surface_h = 34
        self.setFixedSize(self._surface_w + 2 * self.MARGIN, self._surface_h + 2 * self.MARGIN)

        tx = max(avail_rect.x() + 8, anchor_global.x() - 12 - self._surface_w - self.MARGIN)
        ty = max(avail_rect.y() + 8, min(avail_rect.bottom() - self.height() - 4, anchor_global.y() - self.height() // 2))
        self.move(tx, ty)
        self.setWindowOpacity(0.0)
        self.show()

        anim = QPropertyAnimation(self, b"windowOpacity", self)
        anim.setDuration(120)
        anim.setStartValue(0.0)
        anim.setEndValue(1.0)
        anim.finished.connect(self._on_fade_in_done)
        self._anim = anim
        anim.start()

    def _on_fade_in_done(self) -> None:
        self._anim = None
        self._hold_timer.start(1200)

    def _fade_out(self) -> None:
        self._stop_anim()
        anim = QPropertyAnimation(self, b"windowOpacity", self)
        anim.setDuration(200)
        anim.setStartValue(self.windowOpacity())
        anim.setEndValue(0.0)
        anim.finished.connect(self._on_fade_out_done)
        self._anim = anim
        anim.start()

    def _on_fade_out_done(self) -> None:
        self._stop_timers()
        self.hide()

    def _stop_anim(self) -> None:
        if self._anim is not None:
            self._anim.stop()
            self._anim.deleteLater()
            self._anim = None

    def _stop_timers(self) -> None:
        self._hold_timer.stop()
        self._stop_anim()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        dpr = self.devicePixelRatioF() or 1.0
        surf = QRectF(self.MARGIN, self.MARGIN, self._surface_w, self._surface_h)
        GlassPainter.paint_surface(
            p,
            surf,
            17.0,
            dpr=dpr,
            margins=(self.MARGIN, self.MARGIN, self.MARGIN, self.MARGIN),
        )
        p.setPen(QColor(PALETTE["fg"]))
        p.setFont(QFont(UI_FONT_FAMILY, 9, QFont.Weight.DemiBold))
        p.drawText(surf, Qt.AlignmentFlag.AlignCenter, self._text)
