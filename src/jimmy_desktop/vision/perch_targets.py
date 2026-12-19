"""3-Tier Smart Perching (SetWinEventHook+UIA Chrome Tabs/Taskbar + 3-Scale cv2 Landmark + Tier-3) & Mixed-DPI Mapping."""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import json
import logging
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image
from PySide6.QtCore import QObject, QPoint, QRect, QSize, Qt, QThread, Signal

from jimmy_desktop.config import AppPaths
from jimmy_desktop.ui.dock_geometry import clamp_overlay_pos

log = logging.getLogger(__name__)

EVENT_SYSTEM_FOREGROUND = 0x0003
EVENT_OBJECT_LOCATIONCHANGE = 0x800B
EVENT_OBJECT_NAMECHANGE = 0x800C
WINEVENT_OUTOFCONTEXT = 0x0000
WINEVENT_SKIPOWNPROCESS = 0x0002


@dataclass(frozen=True)
class PerchTarget:
    tier: int
    label: str
    x: int
    y: int
    confidence: float = 1.0
    width: int = 0
    height: int = 0
    selected: bool = False


def physical_rect_to_logical(
    phys_rect: tuple[int, int, int, int],
    dpr: float = 1.0,
    screen_phys_origin: tuple[int, int] = (0, 0),
    screen_logical_origin: tuple[int, int] = (0, 0),
) -> QRect:
    """Map a Win32 physical (left, top, right, bottom) rect into Qt logical coordinates."""
    s = max(0.5, float(dpr))
    l, t, r, b = phys_rect
    ox_p, oy_p = screen_phys_origin
    ox_l, oy_l = screen_logical_origin
    lx = int(round(ox_l + (l - ox_p) / s))
    ly = int(round(oy_l + (t - oy_p) / s))
    lw = max(1, int(round((r - l) / s)))
    lh = max(1, int(round((b - t) / s)))
    return QRect(lx, ly, lw, lh)


CAPTION_BUTTON_ZONE_W = 170
CAPTION_BUTTON_ZONE_H = 40


def caption_button_exclusion_rect(
    window_rect: QRect | tuple[int, int, int, int],
    *,
    caption_width: int = CAPTION_BUTTON_ZONE_W,
    caption_height: int = CAPTION_BUTTON_ZONE_H,
) -> QRect:
    """Return the rightmost 170x40 caption-button rect (min/max/close) of a window."""
    wr = QRect(*window_rect) if not isinstance(window_rect, QRect) else QRect(window_rect)
    cw = min(max(1, int(caption_width)), max(1, wr.width()))
    ch = min(max(1, int(caption_height)), max(1, wr.height()))
    return QRect(wr.x() + wr.width() - cw, wr.y(), cw, ch)


def avoid_caption_buttons(
    pos: QPoint,
    overlay_size: QSize | tuple[int, int],
    window_rects: Sequence[QRect | tuple[int, int, int, int]],
    screen_rects: Sequence[QRect | tuple[int, int, int, int]],
    *,
    caption_width: int = CAPTION_BUTTON_ZONE_W,
    caption_height: int = CAPTION_BUTTON_ZONE_H,
) -> QPoint:
    """Ensure the companion NEVER covers any window's rightmost 170x40 caption controls (min/max/close)."""
    sz = overlay_size if isinstance(overlay_size, QSize) else QSize(int(overlay_size[0]), int(overlay_size[1]))
    cur = QPoint(pos)
    for raw_w in window_rects:
        wr = QRect(*raw_w) if not isinstance(raw_w, QRect) else QRect(raw_w)
        if not wr.isValid() or wr.width() < 80 or wr.height() < 40:
            continue
        cap_zone = caption_button_exclusion_rect(wr, caption_width=caption_width, caption_height=caption_height)
        cand = QRect(cur, sz)
        if not cand.intersects(cap_zone):
            continue
        # Move safely to the left/center of that window's title bar (strictly left of cap_zone)
        safe_x = min(cap_zone.left() - sz.width() - 8, wr.x() + max(16, (wr.width() - caption_width - sz.width()) // 2))
        shifted = clamp_overlay_pos(QPoint(safe_x, cur.y()), sz, screen_rects)
        if QRect(shifted, sz).intersects(cap_zone):
            # If window is too narrow horizontally, move strictly below the caption strip
            shifted = clamp_overlay_pos(QPoint(cur.x(), cap_zone.bottom() + 8), sz, screen_rects)
        cur = shifted
    return cur


def compute_perch_anchor_pos(
    target_rect: QRect | tuple[int, int, int, int],
    overlay_size: QSize | tuple[int, int],
    seat_norm: tuple[float, float] = (0.5, 0.88),
    screen_rects: Sequence[QRect | tuple[int, int, int, int]] = (),
    dock_rect: QRect | None = None,
    avoid_window_rects: Sequence[QRect | tuple[int, int, int, int]] = (),
) -> QPoint:
    """Align character's seat point onto target's top edge, avoiding dock rect & caption controls, clamping on-screen."""
    tr = QRect(*target_rect) if not isinstance(target_rect, QRect) else target_rect
    ow = overlay_size.width() if isinstance(overlay_size, QSize) else int(overlay_size[0])
    oh = overlay_size.height() if isinstance(overlay_size, QSize) else int(overlay_size[1])

    seat_x = ow * float(seat_norm[0])
    seat_y = oh * float(seat_norm[1])
    raw_x = int(round(tr.center().x() - seat_x))
    raw_y = int(round(tr.top() - seat_y))

    rects = list(screen_rects) if screen_rects else [QRect(0, 0, 1366, 728)]
    pos = clamp_overlay_pos(QPoint(raw_x, raw_y), QSize(ow, oh), rects)
    if dock_rect is not None and not dock_rect.isEmpty():
        pos = avoid_dock_rect(pos, QSize(ow, oh), dock_rect, rects)
    if avoid_window_rects:
        pos = avoid_caption_buttons(pos, QSize(ow, oh), avoid_window_rects, rects)
    return pos


def avoid_dock_rect(
    pos: QPoint,
    overlay_size: QSize | tuple[int, int],
    dock_rect: QRect,
    screen_rects: Sequence[QRect | tuple[int, int, int, int]],
) -> QPoint:
    """Push overlay left of dock_rect if overlapping, keeping it clamped on-screen."""
    sz = overlay_size if isinstance(overlay_size, QSize) else QSize(int(overlay_size[0]), int(overlay_size[1]))
    cand = QRect(pos, sz)
    if not cand.intersects(dock_rect):
        return pos
    shifted = QPoint(dock_rect.left() - sz.width() - 8, pos.y())
    return clamp_overlay_pos(shifted, sz, screen_rects)


def clamp_screen_position(
    x: float,
    y: float,
    sprite_w: int,
    sprite_h: int,
    screen_rect: tuple[int, int, int, int],
    dpi_scale: float = 1.0,
) -> tuple[int, int]:
    """Clamp (x, y) inside virtual screen bounds with y=0 anti-clipping even on maximized/F11 Chrome."""
    _ = dpi_scale
    left, top, right, bottom = screen_rect
    min_x = int(left)
    max_x = max(min_x, int(right - sprite_w))
    min_y = max(0, int(top))
    max_y = max(min_y, int(bottom - sprite_h))
    cx = max(min_x, min(max_x, int(round(x))))
    cy = max(min_y, min(max_y, int(round(y))))
    return (cx, cy)


def dodge_cursor(
    char_x: int,
    char_y: int,
    sprite_w: int,
    sprite_h: int,
    cursor_x: int,
    cursor_y: int,
    screen_rect: tuple[int, int, int, int],
    hover_radius_px: int = 35,
    dodge_step_px: int = 115,
    is_dragging: bool = False,
) -> tuple[bool, int, int]:
    """Scoot 90-140px aside if cursor approaches within 35px while non-dragging."""
    if is_dragging:
        return (False, char_x, char_y)

    dx = max(char_x - cursor_x, 0, cursor_x - (char_x + sprite_w))
    dy = max(char_y - cursor_y, 0, cursor_y - (char_y + sprite_h))
    if dx * dx + dy * dy > hover_radius_px * hover_radius_px:
        return (False, char_x, char_y)

    step = max(90, min(140, int(dodge_step_px)))
    center_x = char_x + sprite_w // 2
    direction = -1 if cursor_x >= center_x else 1
    new_x = char_x + direction * step
    left, _top, right, _bottom = screen_rect
    if new_x < left or new_x + sprite_w > right:
        new_x = char_x - direction * step

    clamped_x, clamped_y = clamp_screen_position(new_x, char_y, sprite_w, sprite_h, screen_rect)
    return (True, clamped_x, clamped_y)


def parse_chrome_tab_rects(
    raw_items: list[dict[str, Any]],
    sprite_w: int,
    sprite_h: int,
    screen_rect: tuple[int, int, int, int],
) -> list[PerchTarget]:
    """Parse UIA Chrome TabItemControl rects into valid clamped PerchTargets (selected tab first)."""
    targets: list[PerchTarget] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        rect = item.get("rect")
        name = str(item.get("name") or "").strip()
        if not name or not isinstance(rect, (list, tuple)) or len(rect) != 4:
            continue
        try:
            l, t, r, b = int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3])
        except (TypeError, ValueError):
            continue
        if r - l < 24 or b - t < 12:
            continue
        tx = l + (r - l - sprite_w) // 2
        ty = max(0, t - sprite_h // 3)
        cx, cy = clamp_screen_position(tx, ty, sprite_w, sprite_h, screen_rect)
        selected = bool(item.get("selected", False))
        targets.append(
            PerchTarget(
                tier=1,
                label=name,
                x=cx,
                y=cy,
                confidence=1.0,
                width=r - l,
                height=b - t,
                selected=selected,
            )
        )
    targets.sort(key=lambda tg: (0 if tg.selected else 1))
    return targets


SITTING_RIG_IDS: frozenset[str] = frozenset({"yuki", "yuki_mini", "cutiepie", "wanko"})


@dataclass(frozen=True)
class TaskbarInfo:
    side: str  # "bottom" | "top" | "left" | "right" | "autohide"
    rect: QRect
    thickness_px: int
    is_autohide: bool


def detect_taskbar_info(
    monitor_full: QRect | tuple[int, int, int, int],
    monitor_avail: QRect | tuple[int, int, int, int],
) -> TaskbarInfo:
    """Infer exact Windows taskbar edge & rect from monitor geometry minus work area (supports all 4 sides + auto-hide + multi-monitor)."""
    full = QRect(*monitor_full) if not isinstance(monitor_full, QRect) else QRect(monitor_full)
    avail = QRect(*monitor_avail) if not isinstance(monitor_avail, QRect) else QRect(monitor_avail)

    bottom_gap = (full.y() + full.height()) - (avail.y() + avail.height())
    top_gap = avail.y() - full.y()
    left_gap = avail.x() - full.x()
    right_gap = (full.x() + full.width()) - (avail.x() + avail.width())

    if bottom_gap >= 8:
        return TaskbarInfo("bottom", QRect(full.x(), avail.y() + avail.height(), full.width(), bottom_gap), bottom_gap, False)
    if top_gap >= 8:
        return TaskbarInfo("top", QRect(full.x(), full.y(), full.width(), top_gap), top_gap, False)
    if left_gap >= 8:
        return TaskbarInfo("left", QRect(full.x(), full.y(), left_gap, full.height()), left_gap, False)
    if right_gap >= 8:
        return TaskbarInfo("right", QRect(avail.x() + avail.width(), full.y(), right_gap, full.height()), right_gap, False)
    # Auto-hide taskbar (work area == full monitor rect): thin 2px virtual strip at monitor bottom
    return TaskbarInfo("autohide", QRect(full.x(), full.y() + full.height() - 2, full.width(), 2), 0, True)


def ease_out_cubic(t: float) -> float:
    """Smooth OutCubic easing curve for 600ms posture transitions (t in [0, 1])."""
    u = max(0.0, min(1.0, float(t)))
    inv = 1.0 - u
    return 1.0 - inv * inv * inv


@dataclass(frozen=True)
class TaskbarHalfSitGeometry:
    window_pos: QPoint
    taskbar_top_y: int
    clip_offset_y: int
    visible_height: int
    is_sitting_rig: bool
    taskbar_side: str = "bottom"
    foot_offset_px: int = 0
    paint_clip_height: int = 0


@dataclass(frozen=True)
class SideSwingState:
    window_pos: QPoint
    pendulum_angle_deg: float
    pivot_norm: tuple[float, float]
    side: str
    peek_offset_x: int


def compute_taskbar_half_sit_geometry(
    overlay_size: QSize | tuple[int, int],
    avail_rect: QRect | tuple[int, int, int, int],
    *,
    char_id: str = "hiyori",
    dpr: float = 1.0,
    taskbar_top_y: int | None = None,
    full_rect: QRect | tuple[int, int, int, int] | None = None,
    foot_offset_px: int = 0,
    dock_rect: QRect | None = None,
    preferred_x: int | None = None,
    clip_ratio: float = 0.34,
) -> TaskbarHalfSitGeometry:
    """Compute exact taskbar-flush half-sit geometry across bottom/top/left/right/auto-hide taskbars, DPI 1.0/1.25/1.5 & multi-monitor."""
    _ = max(0.5, float(dpr))  # Qt geometry operates in logical DIPs across DPI 1.0/1.25/1.5
    avail = QRect(*avail_rect) if not isinstance(avail_rect, QRect) else QRect(avail_rect)
    full = (
        (QRect(*full_rect) if not isinstance(full_rect, QRect) else QRect(full_rect))
        if full_rect is not None
        else QRect(avail.x(), avail.y(), avail.width(), avail.height() + 40)
    )
    tb_info = detect_taskbar_info(full, avail)
    ow = max(1, overlay_size.width() if isinstance(overlay_size, QSize) else int(overlay_size[0]))
    oh = max(1, overlay_size.height() if isinstance(overlay_size, QSize) else int(overlay_size[1]))

    # Exact sit-line Y in logical coordinates:
    # - bottom / autohide / left / right -> sit flush along avail bottom edge
    # - top taskbar -> still perch flush on bottom edge of work area (never cover top taskbar or flip upside down)
    tb_top = int(taskbar_top_y) if taskbar_top_y is not None else (avail.y() + avail.height())
    tb_top = max(avail.y() + 1, min(avail.y() + avail.height(), tb_top))

    is_sitting = (char_id or "").strip().lower() in SITTING_RIG_IDS
    ratio = max(0.0, min(0.55, float(clip_ratio)))
    base_clip = 0 if is_sitting else int(round(oh * ratio))
    foot_off = max(-80, min(80, int(foot_offset_px)))
    # Positive foot_offset shifts character downward (deeper behind taskbar); negative lifts feet higher
    clip_offset_y = max(-min(40, oh // 4), min(int(oh * 0.58), base_clip + foot_off))
    visible_h = max(1, oh - max(0, clip_offset_y))

    # When taskbar is on left/right, avoid overlapping the taskbar edge & keep clear of right dock
    if preferred_x is not None:
        raw_x = int(preferred_x)
    elif tb_info.side == "left":
        raw_x = avail.x() + 24
    else:
        raw_x = avail.x() + avail.width() - ow - 110
    raw_y = max(avail.y(), tb_top - oh)
    pos = clamp_overlay_pos(QPoint(raw_x, raw_y), QSize(ow, oh), [avail])
    if dock_rect is not None and not dock_rect.isEmpty():
        pos = avoid_dock_rect(pos, QSize(ow, oh), dock_rect, [avail])

    return TaskbarHalfSitGeometry(
        window_pos=pos,
        taskbar_top_y=tb_top,
        clip_offset_y=clip_offset_y,
        visible_height=visible_h,
        is_sitting_rig=is_sitting,
        taskbar_side=tb_info.side,
        foot_offset_px=foot_off,
        paint_clip_height=oh,
    )


def compute_side_swing_state(
    t_sec: float,
    side: str,
    overlay_size: QSize | tuple[int, int],
    avail_rect: QRect | tuple[int, int, int, int],
    *,
    max_angle_deg: float = 11.0,
    freq_hz: float = 0.45,
    peek_ratio: float = 0.78,
    dock_rect: QRect | None = None,
) -> SideSwingState:
    """Compute monitor-edge peek anchor and bounded gentle pendulum swing angle."""
    avail = QRect(*avail_rect) if not isinstance(avail_rect, QRect) else QRect(avail_rect)
    ow = max(1, overlay_size.width() if isinstance(overlay_size, QSize) else int(overlay_size[0]))
    oh = max(1, overlay_size.height() if isinstance(overlay_size, QSize) else int(overlay_size[1]))

    norm_side = "right" if str(side or "left").strip().lower() == "right" else "left"
    bound = max(1.0, min(25.0, float(max_angle_deg)))
    t_val = float(t_sec) if math.isfinite(float(t_sec)) else 0.0
    omega = 2.0 * math.pi * max(0.05, float(freq_hz))
    raw_angle = bound * (0.88 * math.sin(omega * t_val) + 0.12 * math.sin(2.0 * omega * t_val))
    angle = max(-bound, min(bound, round(raw_angle, 4)))

    # Anchor vertically at comfortable 36% screen height, flush to chosen monitor edge
    raw_y = avail.y() + int(round((avail.height() - oh) * 0.36))
    if norm_side == "left":
        raw_x = avail.x()
        pivot_norm = (0.0, 0.25)
        peek_offset_x = -int(round(ow * max(0.0, min(0.4, 1.0 - float(peek_ratio)))))
    else:
        raw_x = avail.x() + avail.width() - ow
        pivot_norm = (1.0, 0.25)
        peek_offset_x = int(round(ow * max(0.0, min(0.4, 1.0 - float(peek_ratio)))))

    pos = clamp_overlay_pos(QPoint(raw_x, raw_y), QSize(ow, oh), [avail])
    if dock_rect is not None and not dock_rect.isEmpty():
        pos = avoid_dock_rect(pos, QSize(ow, oh), dock_rect, [avail])

    return SideSwingState(
        window_pos=pos,
        pendulum_angle_deg=angle,
        pivot_norm=pivot_norm,
        side=norm_side,
        peek_offset_x=peek_offset_x,
    )


def get_taskbar_perch_target(
    sprite_w: int,
    sprite_h: int,
    screen_rect: tuple[int, int, int, int],
    taskbar_rect: tuple[int, int, int, int] | None = None,
) -> PerchTarget:
    """Return a perch target along the Windows taskbar top edge."""
    if taskbar_rect is None and sys.platform == "win32":
        try:
            hwnd = ctypes.windll.user32.FindWindowW("Shell_TrayWnd", None)
            if hwnd:
                r = ctypes.wintypes.RECT()
                if ctypes.windll.user32.GetWindowRect(hwnd, ctypes.byref(r)):
                    taskbar_rect = (r.left, r.top, r.right, r.bottom)
        except Exception:
            taskbar_rect = None
    if taskbar_rect is None:
        _l, _t, sr, sb = screen_rect
        taskbar_rect = (0, max(0, sb - 40), sr, sb)

    tl, tt, tr, _tb = taskbar_rect
    tx = tl + max(24, (tr - tl - sprite_w) // 2)
    ty = max(0, tt - sprite_h + int(round(sprite_h * 0.12)))
    cx, cy = clamp_screen_position(tx, ty, sprite_w, sprite_h, screen_rect)
    return PerchTarget(tier=1, label="Taskbar", x=cx, y=cy, confidence=1.0, width=tr - tl, height=40)


class DebouncedChromeScanner:
    """Tier 1 (0 API Cost): Scans Chrome TabItemControl rects ONLY on fg/title change, debounced >= 4s."""

    def __init__(
        self,
        debounce_sec: float = 4.0,
        timeout_sec: float = 0.8,
        clock_fn: Callable[[], float] | None = None,
    ) -> None:
        self.debounce_sec = max(4.0, float(debounce_sec))
        self.timeout_sec = max(0.1, float(timeout_sec))
        self._clock = clock_fn or time.monotonic
        self._last_scan_at = -999.0
        self._last_key: tuple[int, str] | None = None
        self.cached_tabs: list[PerchTarget] = []
        self._cache_by_key: dict[tuple[int, str], list[PerchTarget]] = {}

    def should_scan(self, hwnd: int, title: str) -> bool:
        now = self._clock()
        if (now - self._last_scan_at) < self.debounce_sec:
            return False
        return True

    def scan_if_needed(
        self,
        hwnd: int,
        title: str,
        sprite_w: int,
        sprite_h: int,
        screen_rect: tuple[int, int, int, int],
        uia_fetcher: Callable[[int], list[dict[str, Any]]] | None = None,
        *,
        busy_background: bool = False,
    ) -> list[PerchTarget]:
        if busy_background:
            return self.cached_tabs

        key = (hwnd, title)
        if not self.should_scan(hwnd, title):
            return self.cached_tabs

        self._last_scan_at = self._clock()
        self._last_key = key
        if "chrome" not in (title or "").lower():
            self.cached_tabs = []
            return self.cached_tabs

        if key in self._cache_by_key:
            self.cached_tabs = self._cache_by_key[key]
            return self.cached_tabs

        fetcher = uia_fetcher or (lambda h: self._default_uia_chrome_tabs(h, timeout_sec=self.timeout_sec))
        try:
            raw = fetcher(hwnd)
            self.cached_tabs = parse_chrome_tab_rects(raw, sprite_w, sprite_h, screen_rect)
            self._cache_by_key[key] = self.cached_tabs
        except Exception:
            self.cached_tabs = []
        return self.cached_tabs

    @staticmethod
    def _default_uia_chrome_tabs(hwnd: int, timeout_sec: float = 0.8) -> list[dict[str, Any]]:
        if sys.platform != "win32":
            return []
        import uiautomation as auto  # Lazy import

        start = time.monotonic()
        ctrl = auto.ControlFromHandle(hwnd)
        if ctrl is None:
            return []
        tabs: list[dict[str, Any]] = []
        tab_list = ctrl.TabControl(searchDepth=8)
        if tab_list.Exists(min(0.25, timeout_sec)):
            for child in tab_list.GetChildren():
                if (time.monotonic() - start) > timeout_sec:
                    break
                if child.ControlTypeName == "TabItemControl":
                    r = child.BoundingRectangle
                    sel = False
                    try:
                        pat = child.GetSelectionItemPattern()
                        if pat is not None:
                            sel = bool(pat.IsSelected)
                    except Exception:
                        pass
                    tabs.append({"name": child.Name, "rect": [r.left, r.top, r.right, r.bottom], "selected": sel})
        return tabs


def normalized_cross_correlation(haystack: np.ndarray, needle: np.ndarray) -> tuple[float, int, int]:
    """Grayscale NCC returning (score, x, y)."""
    hh, hw = haystack.shape
    nh, nw = needle.shape
    if nh > hh or nw > hw or nh < 4 or nw < 4:
        return (0.0, 0, 0)
    if float(np.std(needle)) < 1e-3:
        return (0.0, 0, 0)

    import cv2  # Lazy import

    res = cv2.matchTemplate(haystack.astype(np.uint8), needle.astype(np.uint8), cv2.TM_CCOEFF_NORMED)
    _min_val, max_val, _min_loc, max_loc = cv2.minMaxLoc(res)
    return (float(max_val), int(max_loc[0]), int(max_loc[1]))


class LandmarkMatcher:
    """Tier 2 (0 API Cost): Title-gated local PNG landmark matcher using 3-scale cv2.matchTemplate."""

    SCALES = (0.85, 1.0, 1.15)

    def __init__(self, landmarks_dir: Path | None = None, confidence_threshold: float = 0.85) -> None:
        paths = AppPaths.from_root()
        self.landmarks_dir = landmarks_dir or paths.landmarks_dir
        self.manifest_path = self.landmarks_dir / "manifest.json"
        self.confidence_threshold = float(confidence_threshold)
        self._last_title: str = ""

    def load_rules(self) -> list[dict[str, str]]:
        if not self.manifest_path.exists():
            return []
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return [r for r in data if isinstance(r, dict) and "title_contains" in r and "png" in r]
            if isinstance(data, dict):
                return [{"title_contains": str(k), "png": str(v)} for k, v in data.items()]
        except Exception:
            pass
        return []

    def matching_rules_for_title(self, window_title: str) -> list[dict[str, str]]:
        wt = (window_title or "").lower()
        if not wt:
            return []
        return [r for r in self.load_rules() if str(r["title_contains"]).lower() in wt]

    def find_landmark_on_title_change(
        self,
        window_title: str,
        fg_rect: tuple[int, int, int, int] | None = None,
        screenshot: Image.Image | None = None,
    ) -> PerchTarget | None:
        """Run ONLY after a title change; captures only the foreground window rect via mss if screenshot omitted."""
        if not window_title or window_title == self._last_title:
            return None
        self._last_title = window_title
        if not self.matching_rules_for_title(window_title):
            return None
        if screenshot is None and fg_rect is not None:
            l, t, r, b = fg_rect
            if r - l > 16 and b - t > 16:
                import mss  # Lazy import

                with mss.mss() as sct:
                    raw = sct.grab({"left": int(l), "top": int(t), "width": int(r - l), "height": int(b - t)})
                    arr = np.asarray(raw)[:, :, [2, 1, 0]]
                    screenshot = Image.fromarray(arr)
        if screenshot is None:
            return None
        hit = self.find_landmark(window_title, screenshot)
        if hit is not None and fg_rect is not None:
            return PerchTarget(
                tier=hit.tier,
                label=hit.label,
                x=fg_rect[0] + hit.x,
                y=fg_rect[1] + hit.y,
                confidence=hit.confidence,
                width=hit.width,
                height=hit.height,
            )
        return hit

    def find_landmark(
        self,
        window_title: str,
        screenshot: Image.Image,
        downscale: int = 2,
    ) -> PerchTarget | None:
        """Run 3-scale cv2.matchTemplate TM_CCOEFF_NORMED ONLY if window_title matches a rule."""
        rules = self.matching_rules_for_title(window_title)
        if not rules:
            return None

        import cv2  # Lazy import

        ds = max(1, int(downscale))
        gray_full = np.asarray(screenshot.convert("L"), dtype=np.uint8)
        if ds > 1:
            gray_hay = cv2.resize(
                gray_full,
                (max(8, gray_full.shape[1] // ds), max(8, gray_full.shape[0] // ds)),
                interpolation=cv2.INTER_AREA,
            )
        else:
            gray_hay = gray_full

        best: PerchTarget | None = None
        for rule in rules:
            png_name = Path(rule["png"]).name  # Prevent path traversal
            tpl_path = self.landmarks_dir / png_name
            if not tpl_path.exists():
                continue
            try:
                tpl_full = np.asarray(Image.open(tpl_path).convert("L"), dtype=np.uint8)
                for sc in self.SCALES:
                    tw = max(4, int(round((tpl_full.shape[1] / ds) * sc)))
                    th = max(4, int(round((tpl_full.shape[0] / ds) * sc)))
                    if tw >= gray_hay.shape[1] or th >= gray_hay.shape[0]:
                        continue
                    tpl = cv2.resize(tpl_full, (tw, th), interpolation=cv2.INTER_AREA)
                    score, bx, by = normalized_cross_correlation(gray_hay, tpl)
                    if score >= self.confidence_threshold:
                        if best is None or score > best.confidence:
                            best = PerchTarget(
                                tier=2,
                                label=rule["title_contains"],
                                x=int(bx * ds),
                                y=int(by * ds),
                                confidence=round(score, 4),
                                width=int(round(tpl_full.shape[1] * sc)),
                                height=int(round(tpl_full.shape[0] * sc)),
                            )
            except Exception:
                continue
        return best


class WinEventPerchMonitor(QThread):
    """Event-driven SetWinEventHook worker (no polling) emitting foreground/title/location changes."""

    window_event = Signal(int, str, tuple)  # (hwnd, title, (l, t, r, b))

    def __init__(self, debounce_sec: float = 4.0, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.debounce_sec = max(4.0, float(debounce_sec))
        self._stop_flag = False
        self._tid: int = 0

    def stop(self) -> None:
        self._stop_flag = True
        if sys.platform == "win32" and self._tid:
            try:
                ctypes.windll.user32.PostThreadMessageW(self._tid, 0x0012, 0, 0)  # WM_QUIT
            except Exception:
                pass
        self.wait(800)

    def run(self) -> None:
        if sys.platform != "win32":
            return
        self._tid = int(ctypes.windll.kernel32.GetCurrentThreadId())
        user32 = ctypes.windll.user32
        last_emit = -999.0

        WinEventProcType = ctypes.WINFUNCTYPE(
            None,
            ctypes.wintypes.HANDLE,
            ctypes.wintypes.DWORD,
            ctypes.wintypes.HWND,
            ctypes.wintypes.LONG,
            ctypes.wintypes.LONG,
            ctypes.wintypes.DWORD,
            ctypes.wintypes.DWORD,
        )

        def _callback(_hook, event, hwnd, _id_obj, _id_child, _ev_tid, _time_ms) -> None:
            nonlocal last_emit
            if self._stop_flag or not hwnd:
                return
            now = time.monotonic()
            if event != EVENT_SYSTEM_FOREGROUND and (now - last_emit) < self.debounce_sec:
                return
            fg = user32.GetForegroundWindow()
            if not fg:
                return
            buf = ctypes.create_unicode_buffer(256)
            user32.GetWindowTextW(fg, buf, 256)
            title = buf.value
            rect = ctypes.wintypes.RECT()
            if not user32.GetWindowRect(fg, ctypes.byref(rect)):
                return
            last_emit = now
            self.window_event.emit(int(fg), title, (rect.left, rect.top, rect.right, rect.bottom))

        cb = WinEventProcType(_callback)
        hooks = []
        for ev in (EVENT_SYSTEM_FOREGROUND, EVENT_OBJECT_LOCATIONCHANGE, EVENT_OBJECT_NAMECHANGE):
            hk = user32.SetWinEventHook(ev, ev, 0, cb, 0, 0, WINEVENT_OUTOFCONTEXT | WINEVENT_SKIPOWNPROCESS)
            if hk:
                hooks.append(hk)

        msg = ctypes.wintypes.MSG()
        while not self._stop_flag and user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            user32.TranslateMessage(ctypes.byref(msg))
            user32.DispatchMessageW(ctypes.byref(msg))

        for hk in hooks:
            try:
                user32.UnhookWinEvent(hk)
            except Exception:
                pass
