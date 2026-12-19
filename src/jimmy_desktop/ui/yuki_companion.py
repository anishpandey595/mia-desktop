"""Modular PySide6 Frameless Transparent Desktop Overlay & 3-Layer Hybrid Renderer for CutiePie / Yuki.

Designed for low-spec hardware (Intel i3-5005U / 8 GB RAM / Intel HD 5500):
- Pre-scales all QPixmaps once on load to target display height (~300px) — never keeps raw 2K/4K bitmaps in RAM.
- Shares a single `YukiSpriteBank` instance across OverlayWindow, CharacterManager, Dock, and Studio.
- Capped animation timer (~28 FPS / 36ms) with QPainter SmoothPixmapTransform.
- 3-Layer Organic Motion System driven by `jimmy_desktop.core.motion_engine.YukiMotionEngine`.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PySide6.QtCore import QPoint, QPointF, QRect, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (
    QAction,
    QColor,
    QGuiApplication,
    QImage,
    QImageReader,
    QPainter,
    QPixmap,
    QRadialGradient,
    QTransform,
)
from PySide6.QtWidgets import QApplication, QMenu, QWidget

from jimmy_desktop.core.motion_engine import YukiMotionEngine, YukiMotionSnapshot, get_hair_hitbox_norm

import sys as _sys

PROJECT_ROOT = (
    Path(getattr(_sys, "_MEIPASS"))
    if getattr(_sys, "frozen", False) and hasattr(_sys, "_MEIPASS")
    else Path(__file__).resolve().parent.parent.parent.parent
)
DEFAULT_ASSETS_DIR = PROJECT_ROOT / "assets" / "yuki"

_SHARED_BANKS: dict[tuple[str, int, int], "YukiSpriteBank"] = {}


@dataclass
class ScaledSprite:
    pixmap: QPixmap
    logical_w: float
    logical_h: float


class YukiSpriteBank:
    """Loads `assets/yuki/manifest.json` and pre-scales every sprite to display height (~300px)."""

    def __init__(
        self,
        assets_dir: Path | None = None,
        *,
        display_height: int = 300,
        dpr: float = 1.0,
    ) -> None:
        self.assets_dir = Path(assets_dir or DEFAULT_ASSETS_DIR)
        self.display_height = max(240, min(360, int(display_height)))
        self.dpr = max(1.0, min(2.0, float(dpr)))
        self.manifest: dict[str, Any] = {}

        self.base_full: dict[str, ScaledSprite] = {}
        self.base_notail: dict[str, ScaledSprite] = {}
        self.base_meta: dict[str, dict[str, Any]] = {}

        self.tails: dict[str, ScaledSprite] = {}
        self.tail_meta: dict[str, dict[str, Any]] = {}

        self.wave_frames: list[ScaledSprite] = []
        self.wave_meta: list[dict[str, Any]] = []
        self.walk_frames: list[ScaledSprite] = []
        self.walk_meta: list[dict[str, Any]] = []
        self.idle_poses: dict[str, ScaledSprite] = {}
        self.idle_meta: dict[str, dict[str, Any]] = {}

        self.blink_lashes: ScaledSprite | None = None
        self.lash_dist_norm: float = 0.624
        self.eyes: dict[str, ScaledSprite] = {}
        self.mouths: dict[str, ScaledSprite] = {}
        self.emotes: dict[str, ScaledSprite] = {}
        self.portraits: dict[str, ScaledSprite] = {}

        self.props: dict[str, ScaledSprite] = {}
        self.loaded: bool = False

        self._load()

    def _load_scaled(
        self,
        rel_path: str,
        target_logical_h: float,
        *,
        crop_norm: tuple[float, float, float, float] | None = None,
    ) -> ScaledSprite | None:
        full_path = self.assets_dir / rel_path
        if not full_path.exists():
            return None
        phys_h = max(8, int(round(target_logical_h * self.dpr)))
        if crop_norm is None:
            reader = QImageReader(str(full_path))
            orig_sz = reader.size()
            if orig_sz.isValid() and orig_sz.height() > 0:
                scaled_w = max(8, int(round(orig_sz.width() * (phys_h / float(orig_sz.height())))))
                reader.setScaledSize(QSize(scaled_w, phys_h))
                scaled = reader.read()
                if not scaled.isNull():
                    pix = QPixmap.fromImage(scaled)
                    pix.setDevicePixelRatio(self.dpr)
                    return ScaledSprite(
                        pixmap=pix,
                        logical_w=pix.width() / self.dpr,
                        logical_h=pix.height() / self.dpr,
                    )
        img = QImage(str(full_path))
        if img.isNull():
            return None
        if crop_norm is not None:
            cx0, cy0, cx1, cy1 = crop_norm
            iw, ih = img.width(), img.height()
            rx = max(0, int(round(iw * cx0)))
            ry = max(0, int(round(ih * cy0)))
            rw = max(4, int(round(iw * (cx1 - cx0))))
            rh = max(4, int(round(ih * (cy1 - cy0))))
            img = img.copy(rx, ry, min(rw, iw - rx), min(rh, ih - ry))
        scaled = img.scaledToHeight(phys_h, Qt.TransformationMode.SmoothTransformation)
        pix = QPixmap.fromImage(scaled)
        pix.setDevicePixelRatio(self.dpr)
        return ScaledSprite(
            pixmap=pix,
            logical_w=pix.width() / self.dpr,
            logical_h=pix.height() / self.dpr,
        )

    def _load(self) -> None:
        manifest_path = self.assets_dir / "manifest.json"
        if not manifest_path.exists():
            return
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        dh = float(self.display_height)

        # 1. Base poses + *_notail variants
        for key, entry in (self.manifest.get("base") or {}).items():
            self.base_meta[key] = entry
            sp = self._load_scaled(entry["path"], dh)
            if sp is not None:
                self.base_full[key] = sp
            nt_path = entry.get("notail_path")
            if nt_path:
                nt_sp = self._load_scaled(nt_path, dh)
                if nt_sp is not None:
                    self.base_notail[key] = nt_sp

        # 2. Isolated tails (~24% of display height for natural proportion)
        for entry in self.manifest.get("tail") or []:
            tid = entry["id"]
            self.tail_meta[tid] = entry
            scale_h = dh * (0.28 if tid == "tail_01" else 0.23)
            sp = self._load_scaled(entry["path"], scale_h)
            if sp is not None:
                self.tails[tid] = sp

        # 3. Face sprites (eyes, mouths, emotes, portraits)
        face = self.manifest.get("face") or {}
        for entry in face.get("eyes") or []:
            eid = entry.get("id", "")
            # Crop lower 58% of eye sheet (excluding duplicate eyebrows above bangs)
            sp = self._load_scaled(entry["path"], 28.0, crop_norm=(0.0, 0.42, 1.0, 1.0))
            if sp is not None:
                self.eyes[eid] = sp
            if eid == "closed":
                lash_rel = entry.get("lash_only_path") or entry["path"]
                self.lash_dist_norm = float(entry.get("lash_dist_norm") or 0.624)
                lsp = self._load_scaled(lash_rel, 28.0)
                if lsp is not None:
                    self.blink_lashes = lsp

        for entry in face.get("mouths") or []:
            mid = entry.get("id", "")
            # Crop central lip/mouth region (excluding outer dark jawline/chin edge)
            sp = self._load_scaled(entry["path"], 22.0, crop_norm=(0.24, 0.24, 0.76, 0.78))
            if sp is not None:
                self.mouths[mid] = sp

        for entry in face.get("emotes") or []:
            em_id = entry.get("id", "")
            sp = self._load_scaled(entry["path"], dh * 0.14)
            if sp is not None:
                self.emotes[em_id] = sp

        for entry in face.get("portraits") or []:
            pid = entry.get("id", "")
            sp = self._load_scaled(entry["path"], 180.0)
            if sp is not None:
                self.portraits[pid] = sp

        # 4. Animations (wave_01..05, walk_01..06, idle actions)
        for entry in (self.manifest.get("animations") or {}).get("wave") or []:
            sp = self._load_scaled(entry["path"], dh * 0.96)
            if sp is not None:
                self.wave_frames.append(sp)
                self.wave_meta.append(entry)

        for entry in (self.manifest.get("animations") or {}).get("walk") or []:
            sp = self._load_scaled(entry["path"], dh * 0.97)
            if sp is not None:
                self.walk_frames.append(sp)
                self.walk_meta.append(entry)

        for entry in (self.manifest.get("animations") or {}).get("idle") or []:
            iid = entry["id"]
            self.idle_meta[iid] = entry
            h_scale = dh * (0.93 if iid == "sit_glance" else 0.97)
            sp = self._load_scaled(entry["path"], h_scale)
            if sp is not None:
                self.idle_poses[iid] = sp

        # 5. Sleep, interaction & AR Magic FX props (pre-scaled compactly: <3 MB total)
        prop_heights = {
            "pillow": dh * 0.19,
            "blanket": dh * 0.19,
            "zzz": dh * 0.14,
            "emote_caught": dh * 0.18,
            "emote_surprise_bubble": dh * 0.18,
            "magic_sparkle_trail": dh * 0.16,
            "star_burst": dh * 0.22,
            "magic_ball": dh * 0.22,
            "magic_ball_trail": dh * 0.22,
            "magic_ball_hands": dh * 0.24,
            "magic_burst": dh * 0.30,
            "wand_ribbon": dh * 0.22,
            "wand_cast": dh * 0.22,
        }
        for entry in self.manifest.get("fx_props") or []:
            pid = entry["id"]
            if pid in prop_heights:
                sp = self._load_scaled(entry["path"], prop_heights[pid])
                if sp is not None:
                    self.props[pid] = sp

        self.loaded = bool(self.base_full)


def get_shared_yuki_bank(
    assets_dir: Path | None = None,
    *,
    display_height: int = 300,
    dpr: float = 1.0,
) -> YukiSpriteBank:
    """Return a cached `YukiSpriteBank` (single active scale entry) so Overlay, Dock, Manager, and Studio share one bitmap cache."""
    resolved = Path(assets_dir or DEFAULT_ASSETS_DIR).resolve()
    capped_dpr = max(1.0, min(1.25, float(dpr)))
    key = (str(resolved), int(display_height), int(round(capped_dpr * 100)))
    bank = _SHARED_BANKS.get(key)
    if bank is None or not bank.loaded:
        # Keep at most 1 shared bank per assets_dir to prevent multi-DPI heap bloat
        stale = [k for k in _SHARED_BANKS if k[0] == str(resolved) and k != key]
        for sk in stale:
            _SHARED_BANKS.pop(sk, None)
        bank = YukiSpriteBank(resolved, display_height=display_height, dpr=capped_dpr)
        if bank.loaded:
            _SHARED_BANKS[key] = bank
    return bank


class YukiHybridRenderer:
    """Renders Yuki/CutiePie's 3-layer composited sprite (spring tail + body/anim + eyes/mouth/emotes/props)."""

    def __init__(self, bank: YukiSpriteBank) -> None:
        self.bank = bank

    def _select_body_sprite(self, snap: YukiMotionSnapshot) -> tuple[ScaledSprite | None, dict[str, Any], bool]:
        """Return `(sprite, meta, use_notail_tail_layer)`."""
        pk = snap.pose_key
        if pk == "wave" and self.bank.wave_frames:
            idx = snap.frame_index % len(self.bank.wave_frames)
            meta = self.bank.wave_meta[idx] if idx < len(self.bank.wave_meta) else {}
            return self.bank.wave_frames[idx], meta, False
        if pk == "walk" and self.bank.walk_frames:
            idx = snap.frame_index % len(self.bank.walk_frames)
            meta = self.bank.walk_meta[idx] if idx < len(self.bank.walk_meta) else {}
            return self.bank.walk_frames[idx], meta, False
        if pk in self.bank.idle_poses:
            return self.bank.idle_poses[pk], self.bank.idle_meta.get(pk, {}), False

        base_key = {
            "stand": "standing",
            "sit_left": "sitting_left",
            "sit_right": "sitting_right",
            "sleep": "sleeping",
        }.get(pk, "sitting_left")

        meta = self.bank.base_meta.get(base_key, {})
        if meta.get("notail_clean") and base_key in self.bank.base_notail:
            return self.bank.base_notail[base_key], meta, True
        return self.bank.base_full.get(base_key), meta, False

    def compute_hair_hitbox(self, target_rect: QRectF, snap: YukiMotionSnapshot) -> QRectF:
        """Compute clickable hair/crown hitbox in target_rect coordinates matching the active pose & mirror."""
        sprite, meta, _ = self._select_body_sprite(snap)
        if sprite is None:
            w = max(24.0, target_rect.width() * 0.36)
            h = max(20.0, target_rect.height() * 0.16)
            return QRectF(target_rect.center().x() - w / 2.0, target_rect.top() + 8.0, w, h)
        bw = sprite.logical_w
        bh = sprite.logical_h
        avail_h = max(64.0, target_rect.height() - 12.0)
        avail_w = max(64.0, target_rect.width() - 8.0)
        fit_scale = min(2.0, avail_h / max(1.0, bh), avail_w / max(1.0, bw))
        anchor_x = target_rect.center().x()
        anchor_y = target_rect.bottom() - 4.0 + snap.breath_offset_y
        nx0, ny0, nx1, ny1 = get_hair_hitbox_norm(snap.pose_key, meta.get("eye_meta"))
        mirror_x = -1.0 if (snap.pose_key == "walk" and snap.facing < 0) else 1.0
        lx0 = (-bw / 2.0 + nx0 * bw) * fit_scale * mirror_x
        lx1 = (-bw / 2.0 + nx1 * bw) * fit_scale * mirror_x
        rx0 = anchor_x + min(lx0, lx1)
        rx1 = anchor_x + max(lx0, lx1)
        ry0 = anchor_y + (-bh + ny0 * bh) * fit_scale
        ry1 = anchor_y + (-bh + ny1 * bh) * fit_scale
        return QRectF(rx0, ry0, max(18.0, rx1 - rx0), max(16.0, ry1 - ry0))

    def render(
        self,
        painter: QPainter,
        target_rect: QRectF,
        snap: YukiMotionSnapshot,
        *,
        clip_bottom_px: int = 0,
    ) -> None:
        if not self.bank.loaded:
            return

        sprite, meta, use_tail_layer = self._select_body_sprite(snap)
        if sprite is None:
            return

        bw = sprite.logical_w
        bh = sprite.logical_h

        # Enforce exact leg visibility: clip_bottom_px > 0 ONLY shifts sitting poses down behind taskbar edge;
        # full-leg poses (stand/walk/wave/actions) strictly clamp clip to 0!
        effective_clip = max(0, int(clip_bottom_px)) if snap.is_sitting_pose else 0

        # Reserve safe horizontal/bottom/top canvas padding so wide poses (sit, sleep, feet, tail, pillow, blanket)
        # never clip against x=0, x=width-1, or y=height-1 across 0.60..1.50 scale.
        pad_x = max(14.0, target_rect.width() * 0.08)
        pad_top = max(8.0, target_rect.height() * 0.025)
        pad_bottom = max(10.0, target_rect.height() * 0.035)

        anchor_x = target_rect.center().x()
        anchor_y = target_rect.bottom() - pad_bottom + float(effective_clip) + snap.breath_offset_y

        avail_h = max(48.0, target_rect.height() - pad_top - pad_bottom)
        avail_w = max(48.0, target_rect.width() - 2.0 * pad_x)
        # Scale smoothly across 0.60..1.50 to fill target_rect without 100% ceiling
        fit_scale = min(2.0, avail_h / max(1.0, bh), avail_w / max(1.0, bw))

        painter.save()
        painter.setClipRect(target_rect)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        # Sleep cozy pillow behind her on the taskbar (clamped safely inside target_rect)
        if snap.is_sleeping and "pillow" in self.bank.props:
            pil = self.bank.props["pillow"]
            pw_s = pil.logical_w * fit_scale
            ph_s = pil.logical_h * fit_scale
            px = max(target_rect.left() + 4.0, min(target_rect.right() - pw_s - 4.0, anchor_x + bw * fit_scale * 0.14))
            py = target_rect.bottom() - pad_bottom - ph_s * 0.92
            painter.save()
            painter.setOpacity(0.95)
            painter.drawPixmap(
                QRectF(px, py, pw_s, ph_s),
                pil.pixmap,
                QRectF(pil.pixmap.rect()),
            )
            painter.restore()

        # Body coordinate transform (bottom-center pivot for breathing + squash + tilt + walk flip)
        mirror_x = -1.0 if (snap.pose_key == "walk" and snap.facing < 0) else 1.0
        body_xf = QTransform()
        body_xf.translate(anchor_x, anchor_y)
        body_xf.rotate(snap.body_tilt_deg)
        body_xf.scale(
            fit_scale * mirror_x * snap.body_squash_x,
            fit_scale * snap.breath_scale_y * snap.body_squash_y,
        )

        # Layer 3: Isolated procedural spring tail BEHIND *_notail body
        if use_tail_layer:
            tail_id = snap.tail_variant
            base_ang = 0.0
            if snap.pose_key in ("sit_left", "sleep") and tail_id == "tail_01":
                tail_id = "tail_05"
                base_ang = -18.0
            tail_sp = self.bank.tails.get(tail_id) or next(iter(self.bank.tails.values()), None)
            tail_meta = self.bank.tail_meta.get(tail_id, {})
            if tail_sp is not None:
                hip_norm = meta.get("hip_anchor_norm", [0.55, 0.55])
                piv_norm = tail_meta.get("pivot_norm", [0.2, 0.05])
                hip_lx = -bw / 2.0 + float(hip_norm[0]) * bw
                hip_ly = -bh + float(hip_norm[1]) * bh
                piv_lx = float(piv_norm[0]) * tail_sp.logical_w
                piv_ly = float(piv_norm[1]) * tail_sp.logical_h

                painter.save()
                tail_xf = QTransform(body_xf)
                tail_xf.translate(hip_lx, hip_ly)
                tail_xf.rotate(base_ang + snap.tail_angle_deg)
                tail_xf.translate(-piv_lx, -piv_ly)
                painter.setTransform(tail_xf, combine=True)
                painter.drawPixmap(QPointF(0.0, 0.0), tail_sp.pixmap)
                painter.restore()
        elif snap.pose_key == "sit_right":
            # Refined lively sway fallback for sitting_right (preserves right hand overlapping tail base)
            sway_norm = max(-1.0, min(1.0, snap.tail_angle_deg / 18.0))
            body_xf.translate(sway_norm * 1.4, abs(sway_norm) * -0.8)
            body_xf.rotate(snap.tail_angle_deg * 0.14)
            body_xf.scale(1.0 + sway_norm * 0.008, 1.0 - abs(sway_norm) * 0.005)

        # Layer 1: Main character body / animation frame
        painter.save()
        painter.setTransform(body_xf, combine=True)
        painter.drawPixmap(QPointF(-bw / 2.0, -bh), sprite.pixmap)

        # Layer 2: Natural eye-blink / mood eye overlay + live RMS lip-sync mouth overlay
        eye_meta = meta.get("eye_meta")
        if eye_meta:
            if snap.is_blinking and self.bank.blink_lashes is not None:
                self._draw_eye_overlay(painter, bw, bh, eye_meta, self.bank.blink_lashes, self.bank.lash_dist_norm)
            elif snap.eye_key != "normal" and snap.eye_key in self.bank.eyes:
                # Mood eye swap (sleepy / happy / wink / surprised)
                self._draw_eye_overlay(painter, bw, bh, eye_meta, self.bank.eyes[snap.eye_key], 0.56)

            # Real-time lip-sync mouth or expressive mood mouth
            if (snap.mouth_open >= 0.08 or snap.mouth_key in ("pout", "yawn", "happy", "surprised")) and (
                snap.mouth_key in self.bank.mouths
            ):
                self._draw_mouth_overlay(painter, bw, bh, eye_meta, self.bank.mouths[snap.mouth_key], snap.mouth_open)

        painter.restore()

        # Mood emote badges (sparkles / sweat / heart / surprise bubble)
        if not snap.is_sleeping and snap.emote_key:
            em_sp = self.bank.emotes.get(snap.emote_key) or self.bank.props.get(snap.emote_key)
            if em_sp is not None:
                ex = anchor_x + bw * fit_scale * 0.24
                ey = anchor_y - bh * fit_scale * 0.88 + snap.breath_offset_y * 2.0
                painter.save()
                painter.setOpacity(0.92)
                painter.drawPixmap(
                    QRectF(ex, ey, em_sp.logical_w * fit_scale * 0.85, em_sp.logical_h * fit_scale * 0.85),
                    em_sp.pixmap,
                    QRectF(em_sp.pixmap.rect()),
                )
                painter.restore()

        # Hair-pat sparkle overlay over crown/hair
        if not snap.is_sleeping and snap.pat_fx_active:
            fx_key = snap.fx_prop_key or "magic_sparkle_trail"
            fx_sp = self.bank.props.get(fx_key) or self.bank.props.get("star_burst")
            if fx_sp is not None:
                hair_box = self.compute_hair_hitbox(target_rect, snap)
                fw = fx_sp.logical_w * fit_scale * 0.72
                fh = fx_sp.logical_h * fit_scale * 0.72
                fx_x = hair_box.center().x() - fw * 0.5
                fx_y = max(target_rect.top() + 2.0, hair_box.top() - fh * 0.35)
                painter.save()
                painter.setOpacity(0.94)
                painter.drawPixmap(
                    QRectF(fx_x, fx_y, fw, fh),
                    fx_sp.pixmap,
                    QRectF(fx_sp.pixmap.rect()),
                )
                painter.restore()

        # Sleep cozy blanket & floating Zzz props in front (clamped safely inside target_rect)
        if snap.is_sleeping:
            if "blanket" in self.bank.props:
                blk = self.bank.props["blanket"]
                bw_s = blk.logical_w * fit_scale
                bh_s = blk.logical_h * fit_scale
                bx = max(target_rect.left() + 4.0, min(target_rect.right() - bw_s - 4.0, anchor_x - bw * fit_scale * 0.36))
                by = target_rect.bottom() - pad_bottom - bh_s * 0.98
                painter.save()
                painter.setOpacity(0.95)
                painter.drawPixmap(
                    QRectF(bx, by, bw_s, bh_s),
                    blk.pixmap,
                    QRectF(blk.pixmap.rect()),
                )
                painter.restore()

            zzz = self.bank.props.get("zzz") or self.bank.emotes.get("zzz")
            if zzz is not None:
                ph = snap.sleep_zzz_phase
                alpha = max(0.0, min(1.0, math.sin(math.pi * ph) * 1.2))
                zx = anchor_x + bw * fit_scale * 0.14 + ph * 10.0
                zy = anchor_y - bh * fit_scale * 0.94 - ph * 26.0
                zscale = (0.85 + 0.25 * ph) * fit_scale
                painter.save()
                painter.setOpacity(alpha)
                painter.drawPixmap(
                    QRectF(zx, zy, zzz.logical_w * zscale, zzz.logical_h * zscale),
                    zzz.pixmap,
                    QRectF(zzz.pixmap.rect()),
                )
                painter.restore()

        painter.restore()

    def _draw_eye_overlay(
        self,
        painter: QPainter,
        bw: float,
        bh: float,
        eye_meta: dict[str, Any],
        eye_sprite: ScaledSprite,
        dist_norm: float,
    ) -> None:
        lx_n, ly_n = eye_meta["left_eye_norm"]
        rx_n, ry_n = eye_meta["right_eye_norm"]
        cx_n, cy_n = eye_meta["center_norm"]
        eye_dist = float(eye_meta["eye_dist_norm"]) * bw
        tilt_deg = float(eye_meta.get("tilt_deg", 0.0))
        skin = eye_meta.get("skin_rgb", [248, 224, 200])

        lx = -bw / 2.0 + lx_n * bw
        ly = -bh + ly_n * bh
        rx = -bw / 2.0 + rx_n * bw
        ry = -bh + ry_n * bh
        cx = -bw / 2.0 + cx_n * bw
        cy = -bh + cy_n * bh

        rad_x = eye_dist * 0.29
        rad_y = eye_dist * 0.21
        painter.setPen(Qt.PenStyle.NoPen)
        for ex, ey in ((lx, ly), (rx, ry)):
            painter.save()
            painter.translate(ex, ey)
            painter.rotate(tilt_deg)
            grad = QRadialGradient(QPointF(0.0, 0.0), max(rad_x, rad_y))
            grad.setColorAt(0.0, QColor(int(skin[0]), int(skin[1]), int(skin[2]), 255))
            grad.setColorAt(0.72, QColor(int(skin[0]), int(skin[1]), int(skin[2]), 250))
            grad.setColorAt(1.0, QColor(int(skin[0]), int(skin[1]), int(skin[2]), 0))
            painter.setBrush(grad)
            painter.drawEllipse(QPointF(0.0, 0.0), rad_x, rad_y)
            painter.restore()

        target_w = eye_dist / max(0.25, dist_norm)
        scale = target_w / max(1.0, eye_sprite.logical_w)
        target_h = eye_sprite.logical_h * scale
        painter.save()
        painter.translate(cx, cy + eye_dist * 0.03)
        painter.rotate(tilt_deg)
        painter.drawPixmap(
            QRectF(-target_w / 2.0, -target_h / 2.0, target_w, target_h),
            eye_sprite.pixmap,
            QRectF(eye_sprite.pixmap.rect()),
        )
        painter.restore()

    def _draw_mouth_overlay(
        self,
        painter: QPainter,
        bw: float,
        bh: float,
        eye_meta: dict[str, Any],
        mouth_sprite: ScaledSprite,
        mouth_open: float,
    ) -> None:
        cx_n, cy_n = eye_meta["center_norm"]
        eye_dist = float(eye_meta["eye_dist_norm"]) * bw
        tilt_deg = float(eye_meta.get("tilt_deg", 0.0))
        skin = eye_meta.get("skin_rgb", [248, 224, 200])

        cx = -bw / 2.0 + cx_n * bw
        cy = -bh + cy_n * bh
        rad_t = math.radians(tilt_deg)
        # Mouth sits below eye midpoint along the tilted face normal
        mx = cx - math.sin(rad_t) * (eye_dist * 0.48)
        my = cy + math.cos(rad_t) * (eye_dist * 0.48)

        painter.save()
        painter.translate(mx, my)
        painter.rotate(tilt_deg)

        # Soft skin cover over the base smile line
        rx = eye_dist * 0.24
        ry = eye_dist * (0.14 + 0.06 * mouth_open)
        painter.setPen(Qt.PenStyle.NoPen)
        grad = QRadialGradient(QPointF(0.0, 0.0), max(rx, ry))
        grad.setColorAt(0.0, QColor(int(skin[0]), int(skin[1]), int(skin[2]), 255))
        grad.setColorAt(0.75, QColor(int(skin[0]), int(skin[1]), int(skin[2]), 245))
        grad.setColorAt(1.0, QColor(int(skin[0]), int(skin[1]), int(skin[2]), 0))
        painter.setBrush(grad)
        painter.drawEllipse(QPointF(0.0, 0.0), rx, ry)

        # Scale mouth sprite naturally with eye separation & live speech energy
        mw = eye_dist * 0.44
        mh = mw * (mouth_sprite.logical_h / max(1.0, mouth_sprite.logical_w)) * (0.90 + 0.22 * mouth_open)
        painter.drawPixmap(
            QRectF(-mw / 2.0, -mh / 2.0, mw, mh),
            mouth_sprite.pixmap,
            QRectF(mouth_sprite.pixmap.rect()),
        )
        painter.restore()


def render_cutiepie_preview_pixmap(
    width: int,
    height: int,
    *,
    dpr: float = 1.0,
    mood: str = "idle",
    prefer_portrait: bool = False,
    assets_dir: Path | None = None,
) -> QPixmap | None:
    """Render crisp CutiePie anime preview for Studio cards, HUD Preview, and Edge Dock tiles."""
    bank = get_shared_yuki_bank(assets_dir, display_height=300, dpr=dpr)
    if not bank.loaded:
        return None

    w = max(16, int(width))
    h = max(16, int(height))
    d = max(1.0, min(2.0, float(dpr)))
    pix = QPixmap(int(round(w * d)), int(round(h * d)))
    pix.setDevicePixelRatio(d)
    pix.fill(Qt.GlobalColor.transparent)

    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

    norm_mood = (mood or "idle").strip().lower()
    if prefer_portrait and bank.portraits:
        port_key = {
            "sleepy": "sleepy",
            "annoyed": "annoyed",
            "thinking": "curious",
            "speaking": "happy",
            "happy": "happy",
            "listening": "happy",
        }.get(norm_mood, "happy")
        sp = bank.portraits.get(port_key) or next(iter(bank.portraits.values()))
        scale = min((w - 2.0) / max(1.0, sp.logical_w), (h - 2.0) / max(1.0, sp.logical_h))
        dw, dh = sp.logical_w * scale, sp.logical_h * scale
        p.drawPixmap(
            QRectF((w - dw) / 2.0, (h - dh) / 2.0, dw, dh),
            sp.pixmap,
            QRectF(sp.pixmap.rect()),
        )
    else:
        eng = YukiMotionEngine(seed=7, auto_idle=False)
        eng.set_pose("stand")
        eng.set_mood(norm_mood)
        if norm_mood == "speaking":
            eng.set_audio_rms(0.55, is_speaking=True)
        snap = eng.step(0.036)
        renderer = YukiHybridRenderer(bank)
        renderer.render(p, QRectF(2.0, 2.0, float(w - 4), float(h - 4)), snap, clip_bottom_px=0)

    p.end()
    return pix


class YukiCompanionWindow(QWidget):
    """Frameless, transparent, always-on-top standalone PySide6 desktop overlay."""

    quit_requested = Signal()
    gestures_toggled = Signal(bool)
    magic_fx_test_requested = Signal(str)

    def __init__(
        self,
        *,
        assets_dir: Path | None = None,
        display_height: int = 300,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Yuki Companion")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setMouseTracking(True)

        self.display_height = max(260, min(340, int(display_height)))
        self.setFixedSize(360, self.display_height + 56)

        dpr = self.devicePixelRatioF() or 1.0
        self.bank = get_shared_yuki_bank(assets_dir, display_height=self.display_height, dpr=dpr)
        self.engine = YukiMotionEngine(auto_idle=True)
        self.renderer = YukiHybridRenderer(self.bank)
        self._last_snapshot = self.engine.step(0.016)

        self._dragging = False
        self._drag_moved = False
        self._drag_offset = QPoint(0, 0)
        self._press_global = QPoint(0, 0)
        self._last_drag_global = QPoint(0, 0)
        self._last_tick_ts = time.monotonic()

        self._sync_screen_bounds()
        self.perch_on_taskbar(side="right", pose="sit_left")

        # Capped ~28 FPS loop (gentle on Intel i3-5005U CPU & RAM)
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.CoarseTimer)
        self._timer.setInterval(YukiMotionEngine.TICK_MS)
        self._timer.timeout.connect(self._on_tick)
        self._timer.start()

    @staticmethod
    def _avail_rect() -> QRect:
        scr = QGuiApplication.primaryScreen()
        return scr.availableGeometry() if scr else QRect(0, 0, 1366, 728)

    def _sync_screen_bounds(self) -> None:
        avail = self._avail_rect()
        min_x = float(avail.left() + 8)
        max_x = float(max(avail.left() + 48, avail.right() - self.width() - 8))
        self.engine.set_screen_bounds(min_x, max_x, float(self.x()))

    def taskbar_y(self) -> int:
        avail = self._avail_rect()
        return avail.bottom() - self.height() + 10

    def perch_on_taskbar(self, *, side: str = "right", pose: str | None = None) -> None:
        avail = self._avail_rect()
        if side == "left":
            x = avail.left() + 48
            default_pose = "sit_right"
        else:
            x = max(avail.left() + 48, avail.right() - self.width() - 56)
            default_pose = "sit_left"
        y = self.taskbar_y()
        self.move(int(x), int(y))
        self._sync_screen_bounds()
        self.engine.set_pose(pose or default_pose)
        self.update()

    def _on_tick(self) -> None:
        now = time.monotonic()
        dt = max(0.005, min(0.08, now - self._last_tick_ts))
        self._last_tick_ts = now

        snap = self.engine.step(dt)
        self._last_snapshot = snap

        walk_dx = self.engine.consume_walk_dx()
        if abs(walk_dx) > 0.01 and not self._dragging:
            avail = self._avail_rect()
            min_x = avail.left() + 4
            max_x = max(min_x + 40, avail.right() - self.width() - 4)
            new_x = max(min_x, min(max_x, int(round(self.x() + walk_dx))))
            self.move(new_x, self.y())
            self.engine.handle_screen_edge_clamp(float(new_x), float(min_x), float(max_x))

        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        self.renderer.render(
            painter,
            QRectF(0.0, 0.0, float(self.width()), float(self.height())),
            self._last_snapshot,
            clip_bottom_px=0,
        )

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._drag_moved = False
            gpos = event.globalPosition().toPoint()
            self._press_global = gpos
            self._last_drag_global = gpos
            self._drag_offset = gpos - self.pos()
            self.engine.on_drag_start()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._dragging:
            gpos = event.globalPosition().toPoint()
            if (gpos - self._press_global).manhattanLength() > 6:
                self._drag_moved = True
            delta = gpos - self._last_drag_global
            self._last_drag_global = gpos
            self.move(gpos - self._drag_offset)
            self.engine.on_drag_delta(float(delta.x()), float(delta.y()))
            self._sync_screen_bounds()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._dragging:
            self._dragging = False
            if not self._drag_moved:
                hair_rect = self.renderer.compute_hair_hitbox(
                    QRectF(0.0, 0.0, float(self.width()), float(self.height())),
                    self._last_snapshot,
                )
                if hair_rect.contains(event.position()):
                    self.engine.on_hair_pat()
                else:
                    self.engine.on_poke()
            else:
                ty = self.taskbar_y()
                if abs(self.y() - ty) <= 55:
                    self.move(self.x(), ty)
                self._sync_screen_bounds()
                self.engine.on_drag_end()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def contextMenuEvent(self, event) -> None:
        menu = QMenu(self)
        menu.setStyleSheet(
            """
            QMenu {
                background-color: rgba(24, 27, 34, 240);
                color: #F2F5FA;
                border: 1px solid rgba(255, 255, 255, 45);
                border-radius: 8px;
                padding: 6px;
                font-size: 12px;
            }
            QMenu::item {
                padding: 5px 18px;
                border-radius: 5px;
            }
            QMenu::item:selected {
                background-color: rgba(255, 168, 120, 90);
            }
            QMenu::separator {
                height: 1px;
                background: rgba(255, 255, 255, 30);
                margin: 4px 8px;
            }
            """
        )

        poses_hdr = menu.addAction("Poses")
        poses_hdr.setEnabled(False)
        for label, key in (
            ("Stand", "stand"),
            ("Sit Left", "sit_left"),
            ("Sit Right", "sit_right"),
            ("Sleep Mode", "sleep"),
        ):
            act = menu.addAction(label)
            act.triggered.connect(lambda _=False, k=key: self.engine.set_pose(k))

        menu.addSeparator()

        act_hdr = menu.addAction("Actions")
        act_hdr.setEnabled(False)
        menu.addAction("Wave Hi/Bye", lambda: self.engine.trigger_wave())
        menu.addAction("Walk Roam", lambda: self.engine.trigger_walk_roam(float(self.x())))
        menu.addAction("Hair Touch", lambda: self.engine.set_pose("hair_touch"))
        menu.addAction("Catch / Reach", lambda: self.engine.set_pose("catch"))
        menu.addAction("Shy Hands", lambda: self.engine.set_pose("shy_hands"))
        menu.addAction("Tail Wag Burst", lambda: self.engine.trigger_tail_wag(bursts=3))

        menu.addSeparator()

        auto_act = QAction("Auto Idle Life ON/OFF", menu)
        auto_act.setCheckable(True)
        auto_act.setChecked(self.engine.auto_idle_enabled)
        auto_act.toggled.connect(self.engine.set_auto_idle)
        menu.addAction(auto_act)

        gest_act = QAction("Camera Gestures (Magic FX)", menu)
        gest_act.setCheckable(True)
        gest_act.setChecked(bool(getattr(self, "_gestures_enabled", False)))
        gest_act.toggled.connect(self._on_gestures_toggled)
        menu.addAction(gest_act)

        fx_sub = menu.addMenu("Magic FX Test")
        fx_sub.addAction("Throw Magic Ball", lambda: self.magic_fx_test_requested.emit("throw_ball"))
        fx_sub.addAction("Poke with Magic Wand", lambda: self.magic_fx_test_requested.emit("wand_poke"))
        fx_sub.addAction("Simulate Wave Hi", lambda: self.magic_fx_test_requested.emit("wave_hi"))

        menu.addAction("Reset to Taskbar", lambda: self.perch_on_taskbar(side="right", pose="sit_left"))
        menu.addSeparator()
        menu.addAction("Quit", self._quit)

        menu.exec(event.globalPos())

    def _on_gestures_toggled(self, checked: bool) -> None:
        self._gestures_enabled = bool(checked)
        self.gestures_toggled.emit(bool(checked))

    def _quit(self) -> None:
        self._timer.stop()
        self.quit_requested.emit()
        self.close()
        app = QApplication.instance()
        if app is not None:
            app.quit()


def run_standalone(argv: list[str] | None = None) -> int:
    app = QApplication.instance() or QApplication(argv or [])
    win = YukiCompanionWindow()
    win.show()
    return int(app.exec())
