"""Lazy click-through virtual-desktop GuideAnnotationCanvas (ZERO Win32 blur)."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRect, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QApplication, QWidget

from jimmy_desktop.platform.win32_policy import set_click_through_exstyle
from jimmy_desktop.ui.glass import PALETTE, UI_FONT_FAMILY


class GuideAnnotationCanvas(QWidget):
    """Created lazily on demand over the virtual desktop; auto-hides and deletes after duration_ms."""

    finished = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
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
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)

        screen = QApplication.primaryScreen()
        vrect = screen.virtualGeometry() if screen else QRect(0, 0, 1366, 768)
        self.setGeometry(vrect)

        self._target_rect: QRect | None = None
        self._caption: str = ""
        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(self._on_timeout)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        set_click_through_exstyle(int(self.winId()))

    def show_highlight(
        self,
        rect: QRect | tuple[int, int, int, int],
        duration_ms: int = 2500,
        caption: str | None = None,
    ) -> None:
        if isinstance(rect, QRect):
            r = QRect(rect)
        else:
            x, y, w, h = rect
            # Accept either (x, y, w, h) or (l, t, r, b)? Standard Qt QRect/tuple is (x, y, w, h)
            r = QRect(int(x), int(y), max(8, int(w)), max(8, int(h)))
        self._target_rect = r
        self._caption = (caption or "").strip()
        self.show()
        self.raise_()
        self.update()
        self._hide_timer.start(max(100, int(duration_ms)))

    def _on_timeout(self) -> None:
        self._hide_timer.stop()
        self.hide()
        self.finished.emit()
        self.close()
        self.destroy(True, True)
        self.deleteLater()

    def paintEvent(self, _event) -> None:
        if self._target_rect is None:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        # Map global screen rect into canvas-local coordinates
        origin = self.geometry().topLeft()
        local = QRectF(
            self._target_rect.x() - origin.x(),
            self._target_rect.y() - origin.y(),
            self._target_rect.width(),
            self._target_rect.height(),
        )

        # Soft outer cyan glow rings
        cyan = QColor(PALETTE["cyan"])
        for width, alpha in ((10.0, 32), (6.0, 72)):
            gc = QColor(cyan)
            gc.setAlpha(alpha)
            p.setPen(QPen(gc, width))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(local, 10.0, 10.0)

        # Crisp 2px cyan rounded rect
        p.setPen(QPen(cyan, 2.0))
        p.drawRoundedRect(local, 8.0, 8.0)

        # Pointer arrow pointing to top-center of target
        tip = QPointF(local.center().x(), max(12.0, local.top() - 6.0))
        tail = QPointF(tip.x() - 26.0, max(6.0, tip.y() - 28.0))
        p.setPen(QPen(cyan, 2.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(tail, tip)
        head = QPolygonF([
            tip,
            QPointF(tip.x() - 9.0, tip.y() - 3.0),
            QPointF(tip.x() - 3.0, tip.y() - 9.0),
        ])
        p.setBrush(cyan)
        p.setPen(Qt.PenStyle.NoPen)
        p.drawPolygon(head)

        if self._caption:
            font = QFont(UI_FONT_FAMILY, 9, QFont.Weight.DemiBold)
            p.setFont(font)
            tw = p.fontMetrics().horizontalAdvance(self._caption) + 20
            th = 28
            bx = max(8.0, min(float(self.width() - tw - 8), local.center().x() - tw / 2.0))
            by = local.bottom() + 10.0 if local.bottom() + th + 14 < self.height() else max(8.0, local.top() - th - 14.0)
            pill = QRectF(bx, by, tw, th)
            path = QPainterPath()
            path.addRoundedRect(pill, 12.0, 12.0)
            p.fillPath(path, QColor(20, 22, 32, 230))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(90, 200, 250, 210), 1.4))
            p.drawPath(path)
            p.setPen(QColor(PALETTE["fg"]))
            p.drawText(pill, Qt.AlignmentFlag.AlignCenter, self._caption)
