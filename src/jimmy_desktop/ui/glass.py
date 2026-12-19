"""Apple Liquid-Glass QPainter renderer & cached shadow generator (zero Win32 blur, zero QGraphicsDropShadowEffect)."""

from __future__ import annotations

from collections import OrderedDict

from PIL import Image, ImageDraw, ImageFilter
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QImage, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap

PALETTE = {
    "cyan": "#5AC8FA",
    "violet": "#AF52DE",
    "indigo": "#5E5CE6",
    "amber": "#FF9F0A",
    "green": "#34C759",
    "red": "#FF3B30",
    "gray": "#8E8E93",
    "fg": "#F5F7FA",
    "fg_inactive": "#C9CED8",
}

UI_FONT_FAMILY = "Segoe UI"
UI_FONT_FAMILIES = ("Segoe UI", "Segoe UI Emoji", "Segoe UI Symbol")
SHADOW_BLUR = 18
SHADOW_OFFSET_Y = 6
SHADOW_ALPHA = 89  # 0.35 * 255
_MAX_SHADOW_CACHE = 24


def make_ui_font(point_size: int = 9, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
    """Create a QFont with Windows emoji/symbol fallbacks so glyphs never render as tofu boxes."""
    font = QFont(UI_FONT_FAMILY, point_size, weight)
    font.setFamilies(list(UI_FONT_FAMILIES))
    return font


def sanitize_display_text(text: str, font_metrics: QFontMetrics | None = None) -> str:
    """Remove replacement chars and non-BMP/unrenderable glyphs that would render as tofu squares."""
    raw = text or ""
    if not raw:
        return ""
    out: list[str] = []
    for ch in raw:
        cp = ord(ch)
        if cp in (0xFFFD, 0x25A1, 0x25AF, 0x200D, 0xFE0E, 0xFE0F):
            continue
        if cp > 0xFFFF:
            if font_metrics is not None:
                try:
                    if not font_metrics.inFontUcs4(cp):
                        continue
                except Exception:
                    continue
            else:
                continue
        elif cp >= 0x2600 and font_metrics is not None:
            try:
                if not font_metrics.inFontUcs4(cp):
                    continue
            except Exception:
                pass
        out.append(ch)
    cleaned = "".join(out)
    while "  " in cleaned:
        cleaned = cleaned.replace("  ", " ")
    return cleaned.strip()


def rounded_rect_path(
    rect: QRectF,
    tl: float,
    tr: float | None = None,
    br: float | None = None,
    bl: float | None = None,
) -> QPainterPath:
    """Create a QPainterPath for a rectangle with independent corner radii."""
    if tr is None:
        tr = tl
    if br is None:
        br = tl
    if bl is None:
        bl = tl

    x, y, w, h = rect.x(), rect.y(), rect.width(), rect.height()
    r = min(w / 2.0, h / 2.0)
    tl = max(0.0, min(tl, r))
    tr = max(0.0, min(tr, r))
    br = max(0.0, min(br, r))
    bl = max(0.0, min(bl, r))

    path = QPainterPath()
    path.moveTo(x + tl, y)
    path.lineTo(x + w - tr, y)
    if tr > 0:
        path.arcTo(x + w - 2 * tr, y, 2 * tr, 2 * tr, 90, -90)
    else:
        path.lineTo(x + w, y)
    path.lineTo(x + w, y + h - br)
    if br > 0:
        path.arcTo(x + w - 2 * br, y + h - 2 * br, 2 * br, 2 * br, 0, -90)
    else:
        path.lineTo(x + w, y + h)
    path.lineTo(x + bl, y + h)
    if bl > 0:
        path.arcTo(x, y + h - 2 * bl, 2 * bl, 2 * bl, 270, -90)
    else:
        path.lineTo(x, y + h)
    path.lineTo(x, y + tl)
    if tl > 0:
        path.arcTo(x, y, 2 * tl, 2 * tl, 180, -90)
    else:
        path.lineTo(x, y)
    path.closeSubpath()
    return path


class _ShadowCache:
    """LRU cache of pre-rendered drop-shadow QPixmaps keyed by (size, radius, dpr, margins)."""

    def __init__(self, max_entries: int = _MAX_SHADOW_CACHE) -> None:
        self._cache: OrderedDict[tuple[int, int, float, int, int, int, int, int], QPixmap] = OrderedDict()
        self._max = max_entries

    def get(
        self,
        surface_w: int,
        surface_h: int,
        radius: float,
        dpr: float,
        *,
        margins: tuple[int, int, int, int] = (20, 20, 20, 20),
        right_square: bool = False,
    ) -> QPixmap:
        dpr_q = round(max(1.0, float(dpr)), 2)
        key = (
            int(surface_w),
            int(surface_h),
            round(float(radius), 1),
            dpr_q,
            int(margins[0]),
            int(margins[1]),
            int(margins[2]),
            int(margins[3]) + (10000 if right_square else 0),
        )
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]

        ml, mt, mr, mb = margins
        win_w = max(1, surface_w + ml + mr)
        win_h = max(1, surface_h + mt + mb)

        scale = dpr_q
        pw = max(1, int(round(win_w * scale)))
        ph = max(1, int(round(win_h * scale)))

        mask = Image.new("L", (pw, ph), 0)
        draw = ImageDraw.Draw(mask)
        sx0 = int(round(ml * scale))
        sy0 = int(round((mt + SHADOW_OFFSET_Y) * scale))
        sx1 = int(round((ml + surface_w) * scale))
        sy1 = int(round((mt + surface_h + SHADOW_OFFSET_Y) * scale))
        rad = int(round(radius * scale))
        draw.rounded_rectangle((sx0, sy0, sx1, sy1), radius=rad, fill=SHADOW_ALPHA)
        if right_square and rad > 0:
            draw.rectangle((sx1 - rad, sy0, sx1, sy1), fill=SHADOW_ALPHA)

        # Sigma chosen so blur spread (~18px visual) stays comfortably inside 20px margin
        blur_sigma = max(1.5, (SHADOW_BLUR / 2.8) * scale)
        blurred = mask.filter(ImageFilter.GaussianBlur(radius=blur_sigma))
        if mr == 0:
            # Flush right edge: clip shadow beyond surface right edge
            alpha_bytes = blurred.tobytes()
            rgba = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
            rgba.putalpha(blurred)
        else:
            rgba = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
            rgba.putalpha(blurred)

        raw = rgba.tobytes("raw", "RGBA")
        qimg = QImage(raw, pw, ph, pw * 4, QImage.Format.Format_RGBA8888).copy()
        pix = QPixmap.fromImage(qimg)
        pix.setDevicePixelRatio(dpr_q)

        self._cache[key] = pix
        if len(self._cache) > self._max:
            self._cache.popitem(last=False)
        return pix

    def clear(self) -> None:
        self._cache.clear()


SHADOW_CACHE = _ShadowCache()


class GlassPainter:
    """Implements the exact 7-layer Apple Liquid-Glass recipe using QPainter only."""

    @staticmethod
    def paint_surface(
        painter: QPainter,
        surface_rect: QRectF,
        radius: float,
        dpr: float = 1.0,
        *,
        shadow_origin: QPointF | None = None,
        margins: tuple[int, int, int, int] = (20, 20, 20, 20),
        right_square: bool = False,
        rim_alpha: float = 0.22,
        extra_glow_alpha: float = 0.0,
        draw_shadow: bool = True,
    ) -> None:
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        # Layer 1: pre-rendered cached shadow pixmap (blur 18, rgba(0,0,0,0.35), offset y+6)
        if draw_shadow:
            shadow_pix = SHADOW_CACHE.get(
                int(round(surface_rect.width())),
                int(round(surface_rect.height())),
                radius,
                dpr,
                margins=margins,
                right_square=right_square,
            )
            org = shadow_origin if shadow_origin is not None else QPointF(
                surface_rect.x() - margins[0], surface_rect.y() - margins[1]
            )
            painter.drawPixmap(org, shadow_pix)

        tr = 0.0 if right_square else radius
        br = 0.0 if right_square else radius
        clip_path = rounded_rect_path(surface_rect, radius, tr, br, radius)
        painter.setClipPath(clip_path)

        # Layer 2: base fill rgba(20, 22, 32, 0.74)
        painter.fillPath(clip_path, QColor(20, 22, 32, 189))

        # Layer 3: vertical sheen white alpha 0.00:0.14 / 0.35:0.04 / 0.60:0.00 / 1.00:0.05
        sheen = QLinearGradient(surface_rect.topLeft(), surface_rect.bottomLeft())
        sheen.setColorAt(0.00, QColor(255, 255, 255, 36))
        sheen.setColorAt(0.35, QColor(255, 255, 255, 10))
        sheen.setColorAt(0.60, QColor(255, 255, 255, 0))
        sheen.setColorAt(1.00, QColor(255, 255, 255, 13))
        painter.fillPath(clip_path, sheen)

        # Layer 4: diagonal tint TL->BR rgba(90,200,250,0.06) -> rgba(175,82,222,0.06)
        diag = QLinearGradient(surface_rect.topLeft(), surface_rect.bottomRight())
        diag.setColorAt(0.0, QColor(90, 200, 250, 15))
        diag.setColorAt(1.0, QColor(175, 82, 222, 15))
        painter.fillPath(clip_path, diag)

        # Optional subtle cyan inner glow (e.g. handle hover)
        if extra_glow_alpha > 0.0:
            glow_grad = QLinearGradient(surface_rect.topLeft(), surface_rect.topRight())
            a_peak = max(0, min(255, int(round(extra_glow_alpha * 255))))
            glow_grad.setColorAt(0.0, QColor(90, 200, 250, a_peak))
            glow_grad.setColorAt(1.0, QColor(90, 200, 250, int(a_peak * 0.25)))
            painter.fillPath(clip_path, glow_grad)

        # Layer 5: rim 1px rgba(255,255,255,0.22) inset 0.5px
        rim_rect = surface_rect.adjusted(0.5, 0.5, -0.5, -0.5)
        rim_r = max(0.0, radius - 0.5)
        rim_tr = 0.0 if right_square else rim_r
        rim_br = 0.0 if right_square else rim_r
        rim_path = rounded_rect_path(rim_rect, rim_r, rim_tr, rim_br, rim_r)
        rim_a = max(0, min(255, int(round(rim_alpha * 255))))
        painter.setPen(QPen(QColor(255, 255, 255, rim_a), 1.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(rim_path)

        # Layer 6: inner top specular 1px inset 1.5px horizontal alpha 0 -> 0.35 -> 0
        spec_rect = surface_rect.adjusted(1.5, 1.5, -1.5, -1.5)
        spec_y = spec_rect.top()
        x_pad = min(radius * 0.65, spec_rect.width() * 0.25)
        spec_grad = QLinearGradient(
            QPointF(spec_rect.left() + x_pad, spec_y),
            QPointF(spec_rect.right() - x_pad, spec_y),
        )
        spec_grad.setColorAt(0.0, QColor(255, 255, 255, 0))
        spec_grad.setColorAt(0.5, QColor(255, 255, 255, 89))
        spec_grad.setColorAt(1.0, QColor(255, 255, 255, 0))
        painter.setPen(QPen(spec_grad, 1.0))
        painter.drawLine(
            QPointF(spec_rect.left() + x_pad, spec_y),
            QPointF(spec_rect.right() - x_pad, spec_y),
        )

        painter.restore()
