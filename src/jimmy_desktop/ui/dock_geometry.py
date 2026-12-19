"""Pure geometry functions for bounded overlay clamping, EdgeHandleWindow, and EdgeDockWindow."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from PySide6.QtCore import QPoint, QRect, QSize

OVERLAY_FOOTPRINTS: dict[str, tuple[int, int]] = {
    "yuki": (240, 320),
    "yuki_mini": (180, 220),
    "aqua_slime": (140, 140),
    "cosmic_slime": (140, 140),
}

HANDLE_WIDTH = 18
HANDLE_HEIGHT = 64
HANDLE_RADIUS = 9.0
HANDLE_SHADOW_MARGIN = 20

CAPSULE_WIDTH = 70
CAPSULE_HEIGHT = 248
CAPSULE_RADIUS = 35.0
CAPSULE_INSET_RIGHT = 10
CAPSULE_SHADOW_MARGIN = 20
DOCK_BUTTON_DIAMETER = 42
DOCK_BUTTON_SPACING = 6
DOCK_TOP_PAD = 10
DOCK_BOTTOM_PAD = 10
DOCK_CHEVRON_SIZE = 20
DOCK_CHEVRON_GAP = 6


def _to_qrect(item: QRect | tuple[int, int, int, int]) -> QRect:
    if isinstance(item, QRect):
        return QRect(item)
    x, y, w, h = item
    return QRect(int(x), int(y), int(w), int(h))


def _dist_sq_point_to_rect(px: float, py: float, rect: QRect) -> float:
    rx0 = float(rect.x())
    ry0 = float(rect.y())
    rx1 = float(rect.x() + rect.width())
    ry1 = float(rect.y() + rect.height())
    dx = max(rx0 - px, 0.0, px - rx1)
    dy = max(ry0 - py, 0.0, py - ry1)
    return dx * dx + dy * dy


def get_overlay_footprint(character_id: str) -> tuple[int, int]:
    return OVERLAY_FOOTPRINTS.get(character_id, (240, 320))


def clamp_overlay_pos(
    pos: QPoint | tuple[int, int],
    size: QSize | tuple[int, int],
    screen_rects: Sequence[QRect | tuple[int, int, int, int]],
) -> QPoint:
    """Clamp overlay top-left position to the union of screens' availableGeometry, y>=0, fully on-screen."""
    px = pos.x() if isinstance(pos, QPoint) else int(round(pos[0]))
    py = pos.y() if isinstance(pos, QPoint) else int(round(pos[1]))
    w = max(1, size.width() if isinstance(size, QSize) else int(size[0]))
    h = max(1, size.height() if isinstance(size, QSize) else int(size[1]))

    rects = [_to_qrect(r) for r in screen_rects if _to_qrect(r).isValid()]
    if not rects:
        rects = [QRect(0, 0, 1366, 728)]

    cx = px + w / 2.0
    cy = py + h / 2.0

    chosen = min(rects, key=lambda r: _dist_sq_point_to_rect(cx, cy, r))
    min_x = chosen.x()
    max_x = max(min_x, chosen.x() + chosen.width() - w)
    min_y = max(0, chosen.y())
    max_y = max(min_y, chosen.y() + chosen.height() - h)

    clamped_x = max(min_x, min(max_x, px))
    clamped_y = max(min_y, min(max_y, py))
    return QPoint(clamped_x, clamped_y)


def compute_resized_overlay_pos(
    old_pos: QPoint,
    old_size: QSize | tuple[int, int],
    new_size: QSize | tuple[int, int],
    screen_rects: Sequence[QRect | tuple[int, int, int, int]],
) -> QPoint:
    """Resize overlay keeping the bottom-center anchor stable, then clamp to screens."""
    ow = old_size.width() if isinstance(old_size, QSize) else int(old_size[0])
    oh = old_size.height() if isinstance(old_size, QSize) else int(old_size[1])
    nw = new_size.width() if isinstance(new_size, QSize) else int(new_size[0])
    nh = new_size.height() if isinstance(new_size, QSize) else int(new_size[1])

    anchor_x = old_pos.x() + ow / 2.0
    anchor_y = old_pos.y() + oh
    new_x = int(round(anchor_x - nw / 2.0))
    new_y = int(round(anchor_y - nh))
    return clamp_overlay_pos(QPoint(new_x, new_y), QSize(nw, nh), screen_rects)


@dataclass(frozen=True)
class HandleGeometry:
    pill_screen_rect: QRect
    window_rect: QRect
    pill_local_rect: QRect
    shadow_margin: int
    corner_radius: float


def compute_handle_geometry(
    avail_rect: QRect | tuple[int, int, int, int],
    dpr: float = 1.0,
    shadow_margin: int = HANDLE_SHADOW_MARGIN,
) -> HandleGeometry:
    """Compute exact logical geometry for EdgeHandleWindow flush to right edge of avail_rect."""
    _ = dpr  # Logical coordinates; pixmaps scale internally by dpr
    avail = _to_qrect(avail_rect)
    pill_w = HANDLE_WIDTH
    pill_h = min(HANDLE_HEIGHT, max(32, avail.height() - 16))
    pill_x = avail.x() + avail.width() - pill_w
    pill_y = avail.y() + (avail.height() - pill_h) // 2

    pill_screen = QRect(pill_x, pill_y, pill_w, pill_h)
    margin = max(0, min(shadow_margin, pill_y - avail.y(), avail.bottom() - pill_screen.bottom()))
    win_rect = QRect(
        pill_x - margin,
        pill_y - margin,
        pill_w + margin,  # No right shadow margin -> flush with right edge
        pill_h + 2 * margin,
    )
    pill_local = QRect(margin, margin, pill_w, pill_h)
    return HandleGeometry(
        pill_screen_rect=pill_screen,
        window_rect=win_rect,
        pill_local_rect=pill_local,
        shadow_margin=margin,
        corner_radius=HANDLE_RADIUS,
    )


@dataclass(frozen=True)
class DockGeometry:
    scale: float
    capsule_screen_rect: QRect
    window_rect: QRect
    capsule_local_rect: QRect
    shadow_margin: int
    corner_radius: float
    button_diameter: int
    button_spacing: int
    top_pad: int
    bottom_pad: int
    chevron_size: int
    chevron_gap: int
    offscreen_window_pos: QPoint


def compute_dock_geometry(
    avail_rect: QRect | tuple[int, int, int, int],
    dpr: float = 1.0,
) -> DockGeometry:
    """Compute exact logical geometry for the expanded 70x468 EdgeDockWindow capsule (9 icon buttons)."""
    _ = dpr
    avail = _to_qrect(avail_rect)
    base_total_h = CAPSULE_HEIGHT + 2 * CAPSULE_SHADOW_MARGIN  # 508
    scale = 1.0 if avail.height() >= base_total_h else max(0.35, avail.height() / float(base_total_h))

    cap_w = max(36, int(round(CAPSULE_WIDTH * scale)))
    cap_h = max(140, int(round(CAPSULE_HEIGHT * scale)))
    margin = max(6, int(round(CAPSULE_SHADOW_MARGIN * scale)))
    inset = max(4, int(round(CAPSULE_INSET_RIGHT * scale)))

    # Ensure total window height strictly fits inside avail_rect height
    if cap_h + 2 * margin > avail.height():
        cap_h = max(120, avail.height() - 2 * margin)

    cap_x = avail.x() + avail.width() - inset - cap_w
    cap_y = avail.y() + (avail.height() - cap_h) // 2

    cap_screen = QRect(cap_x, cap_y, cap_w, cap_h)
    win_rect = QRect(cap_x - margin, cap_y - margin, cap_w + 2 * margin, cap_h + 2 * margin)
    cap_local = QRect(margin, margin, cap_w, cap_h)

    btn_d = max(18, int(round(DOCK_BUTTON_DIAMETER * scale)))
    btn_sp = max(2, int(round(DOCK_BUTTON_SPACING * scale)))
    top_pad = max(4, int(round(DOCK_TOP_PAD * scale)))
    bot_pad = max(4, int(round(DOCK_BOTTOM_PAD * scale)))
    chev = max(10, int(round(DOCK_CHEVRON_SIZE * scale)))
    chev_gap = max(2, int(round(DOCK_CHEVRON_GAP * scale)))

    offscreen_pos = QPoint(avail.x() + avail.width() + 2, win_rect.y())

    return DockGeometry(
        scale=scale,
        capsule_screen_rect=cap_screen,
        window_rect=win_rect,
        capsule_local_rect=cap_local,
        shadow_margin=margin,
        corner_radius=cap_w / 2.0,
        button_diameter=btn_d,
        button_spacing=btn_sp,
        top_pad=top_pad,
        bottom_pad=bot_pad,
        chevron_size=chev,
        chevron_gap=chev_gap,
        offscreen_window_pos=offscreen_pos,
    )
