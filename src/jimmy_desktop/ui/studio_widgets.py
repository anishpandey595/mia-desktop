"""Reusable Phase 3 Studio glass widgets: GlassCard, LazyStudioPage (Privacy Lock), LandmarkSnipperOverlay."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from PIL import Image, ImageFilter
from PySide6.QtCore import QPoint, QRect, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QApplication, QLabel, QVBoxLayout, QWidget
from qfluentwidgets import BodyLabel, FluentIcon, PrimaryPushButton, SimpleCardWidget, TitleLabel

from jimmy_desktop.config import AppPaths
from jimmy_desktop.ui.glass import PALETTE, GlassPainter


class GlassCard(SimpleCardWidget):
    """Jiwa-grade matte card: #1C1F26 dark / #FFFFFF light fill, 1px subtle border, 14px radius."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setBorderRadius(14)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

    def paintEvent(self, _event) -> None:
        from qfluentwidgets import isDarkTheme

        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        if isDarkTheme():
            p.setBrush(QColor("#1C1F26"))
            p.setPen(QPen(QColor("#2A2E37"), 1.0))
        else:
            p.setBrush(QColor("#FFFFFF"))
            p.setPen(QPen(QColor("#E2E6EE"), 1.0))
        p.drawRoundedRect(rect, 14.0, 14.0)


class _PrivacyLockOverlay(QWidget):
    """Glass lock overlay displaying a Qt-blurred grab of the page (zero Win32 blur) + lock card."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._blurred_bg: QPixmap | None = None
        lay = QVBoxLayout(self)
        lay.setAlignment(Qt.AlignmentFlag.AlignCenter)

        card = GlassCard(self)
        card.setFixedWidth(380)
        cl = QVBoxLayout(card)
        cl.setContentsMargins(24, 24, 24, 24)
        cl.setSpacing(10)
        cl.setAlignment(Qt.AlignmentFlag.AlignCenter)

        icon_lbl = QLabel(card)
        icon_lbl.setPixmap(FluentIcon.VPN.icon(color=QColor(PALETTE["cyan"])).pixmap(36, 36))
        icon_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title = TitleLabel("Privacy Shield Active", card)
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sub = BodyLabel("Stranger detected or Master verification pending.\nSensitive content is hidden until Master returns.", card)
        sub.setWordWrap(True)
        sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        cl.addWidget(icon_lbl)
        cl.addWidget(title)
        cl.addWidget(sub)
        lay.addWidget(card)

    def set_blurred_snapshot(self, pix: QPixmap | None) -> None:
        self._blurred_bg = pix
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        if self._blurred_bg is not None and not self._blurred_bg.isNull():
            p.drawPixmap(self.rect(), self._blurred_bg)
        p.fillRect(self.rect(), QColor(14, 17, 26, 175))


class LazyStudioPage(QWidget):
    """Lazy-constructed Studio page wrapper stopping timers on hide and supporting Privacy Shield."""

    def __init__(
        self,
        object_name: str,
        builder_fn: Callable[[], QWidget],
        *,
        supports_lock: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName(object_name)
        self._builder_fn = builder_fn
        self._supports_lock = supports_lock
        self._inner: QWidget | None = None
        self._locked = False

        self._lay = QVBoxLayout(self)
        self._lay.setContentsMargins(0, 0, 0, 0)
        self._lay.setSpacing(0)

        self._lock_overlay: _PrivacyLockOverlay | None = None

    @property
    def is_built(self) -> bool:
        return self._inner is not None

    @property
    def is_locked(self) -> bool:
        return self._locked

    def ensure_built(self) -> QWidget:
        if self._inner is None:
            self._inner = self._builder_fn()
            self._lay.addWidget(self._inner)
            if self._locked and self._supports_lock:
                self._apply_lock_visual(True)
        return self._inner

    def ensure_loaded(self) -> QWidget:
        """Backward/forward-compatible alias for ensure_built()."""
        return self.ensure_built()

    def inner_page(self) -> QWidget | None:
        return self._inner

    def set_locked(self, locked: bool) -> None:
        want = bool(locked)
        if not self._supports_lock:
            return
        self._locked = want
        self.setEnabled(not want)
        self._apply_lock_visual(want)

    def _apply_lock_visual(self, locked: bool) -> None:
        if locked:
            blurred_pix = None
            if self._inner is not None and self.width() > 8 and self.height() > 8:
                # Capture Qt-side blurred grab BEFORE hiding inner content (zero Win32 blur)
                grab_img = self._inner.grab().toImage().convertToFormat(QImage.Format.Format_RGBA8888)
                if not grab_img.isNull():
                    pil = Image.frombuffer(
                        "RGBA",
                        (grab_img.width(), grab_img.height()),
                        bytes(grab_img.bits()),
                        "raw",
                        "RGBA",
                        0,
                        1,
                    ).copy()
                    pil = pil.filter(ImageFilter.GaussianBlur(radius=16))
                    raw = pil.tobytes("raw", "RGBA")
                    qimg = QImage(raw, pil.width, pil.height, pil.width * 4, QImage.Format.Format_RGBA8888).copy()
                    blurred_pix = QPixmap.fromImage(qimg)
            if self._inner is not None:
                self._inner.setVisible(False)
            if self._lock_overlay is None:
                self._lock_overlay = _PrivacyLockOverlay(self)
                self._lay.addWidget(self._lock_overlay)
            self._lock_overlay.set_blurred_snapshot(blurred_pix)
            self._lock_overlay.setVisible(True)
            self._lock_overlay.raise_()
        else:
            if self._lock_overlay is not None:
                self._lock_overlay.setVisible(False)
            if self._inner is not None:
                self._inner.setVisible(True)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        inner = self.ensure_built()
        if hasattr(inner, "on_activated"):
            inner.on_activated()

    def hideEvent(self, event) -> None:
        if self._inner is not None and hasattr(self._inner, "on_deactivated"):
            self._inner.on_deactivated()
        super().hideEvent(event)

    def release_resources(self) -> None:
        if self._inner is not None:
            if hasattr(self._inner, "release_resources"):
                self._inner.release_resources()
            self._lay.removeWidget(self._inner)
            self._inner.deleteLater()
            self._inner = None
        if self._lock_overlay is not None:
            self._lay.removeWidget(self._lock_overlay)
            self._lock_overlay.deleteLater()
            self._lock_overlay = None


class LandmarkSnipperOverlay(QWidget):
    """On-demand full-screen dim snip overlay to capture a landmark PNG + title keyword."""

    snipped = Signal(QRect, object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        scr = QApplication.primaryScreen()
        self.setGeometry(scr.geometry() if scr else QRect(0, 0, 1366, 768))
        self._origin: QPoint | None = None
        self._current: QPoint | None = None

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._origin = event.position().toPoint()
            self._current = self._origin
            self.update()
        elif event.button() == Qt.MouseButton.RightButton:
            self.close()

    def mouseMoveEvent(self, event) -> None:
        if self._origin is not None:
            self._current = event.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._origin and self._current:
            rect = QRect(self._origin, self._current).normalized()
            self.hide()
            if rect.width() >= 12 and rect.height() >= 12:
                scr = QApplication.primaryScreen()
                pix = scr.grabWindow(0, rect.x(), rect.y(), rect.width(), rect.height()) if scr else None
                self.snipped.emit(rect, pix)
            self.close()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.close()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(10, 14, 24, 130))
        if self._origin and self._current:
            sel = QRect(self._origin, self._current).normalized()
            p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
            p.fillRect(sel, Qt.GlobalColor.transparent)
            p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
            p.setPen(QPen(QColor(PALETTE["cyan"]), 2.0))
            p.drawRect(sel)


def save_landmark_snip(
    pix: QPixmap,
    name: str,
    title_keyword: str,
    landmarks_dir: Path | None = None,
) -> Path:
    ldir = landmarks_dir or AppPaths.from_root().landmarks_dir
    ldir.mkdir(parents=True, exist_ok=True)
    safe_name = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in (name or "landmark").strip())
    if not safe_name.endswith(".png"):
        fname = f"{safe_name}.png"
    else:
        fname = safe_name
    out_png = ldir / fname
    pix.save(str(out_png), "PNG")

    manifest_path = ldir / "manifest.json"
    rules = []
    if manifest_path.exists():
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                rules = loaded
        except Exception:
            rules = []
    rules = [r for r in rules if not (isinstance(r, dict) and r.get("png") == fname)]
    rules.append({"title_contains": title_keyword.strip() or safe_name, "png": fname})
    manifest_path.write_text(json.dumps(rules, indent=2), encoding="utf-8")
    return out_png
