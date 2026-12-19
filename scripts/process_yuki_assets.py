"""Automated inspection, slicing, background cleanup, and frame-alignment pipeline for Yuki 2D assets.

Reads raw downloaded sheets and single poses from `%USERPROFILE%\\Downloads\\Yuki all emotion`
(or `--input`), classifies every image by dimensions and layout/pixel geometry, cleans borders
using border-seeded flood-fill + edge de-fringing (preserving internal whites like Yuki's blouse
and eye sclera), slices multi-sprite sheets, normalizes walk/wave frame alignment, isolates
`*_notail` base variants for procedural spring-tail rendering, and writes `assets/yuki/manifest.json`
plus `assets/yuki/_debug_preview.png`.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_DIR = Path(os.path.expandvars(r"%USERPROFILE%\Downloads\Yuki all emotion"))
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "assets" / "yuki"

SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


@dataclass
class ClassifiedAsset:
    path: Path
    kind: str
    width: int
    height: int
    notes: str = ""


# ---------------------------------------------------------------------------
# Background cleanup, watermark stripping & edge de-fringing (NO global white cut!)
# ---------------------------------------------------------------------------

def strip_corner_watermark(rgba: np.ndarray, *, protect_body: bool = False) -> np.ndarray:
    """Remove the ~48x48 bottom-right Gemini sparkle watermark without hurting character art."""
    out = rgba.copy()
    h, w = out.shape[:2]
    # Standard watermark sits around (w-144, h-144) inside bottom-right 180x180 box
    rx0 = max(0, w - 180)
    ry0 = max(0, h - 180)
    roi = out[ry0:h, rx0:w]
    alpha_mask = (roi[:, :, 3] > 10).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(alpha_mask)

    removed = False
    for idx in range(1, num):
        cx, cy, cw, ch, area = stats[idx]
        # Isolated ~48x48 diamond watermark in bottom-right region
        if 200 <= area <= 2600 and 24 <= cw <= 72 and 24 <= ch <= 72:
            # Verify it is near the bottom-right corner (not part of a big prop)
            gx0, gy0 = rx0 + cx, ry0 + cy
            if gx0 > w - 180 and gy0 > h - 180:
                comp_mask = labels == idx
                roi[comp_mask] = 0
                removed = True

    if not removed and protect_body:
        # In walk_sheet, the watermark at ~(w-144, h-144, 48x48) touches Frame 6's dark boot.
        # Only clear bright neutral pixels inside that exact 54x54 watermark box!
        wx0, wy0 = max(0, w - 148), max(0, h - 148)
        wx1, wy1 = min(w, wx0 + 54), min(h, wy0 + 54)
        wbox = out[wy0:wy1, wx0:wx1]
        rgb = wbox[:, :, :3].astype(np.int16)
        cmax = rgb.max(axis=2)
        cmin = rgb.min(axis=2)
        bright_neutral = (wbox[:, :, 3] > 10) & (cmin > 145) & ((cmax - cmin) < 35)
        # If surrounded on all sides by dark boot, inpaint; otherwise make transparent
        if bright_neutral.any():
            dark_boot = (wbox[:, :, 3] > 180) & (cmax < 95)
            dilated_boot = cv2.dilate(dark_boot.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            inside_boot = bright_neutral & dilated_boot
            outside_boot = bright_neutral & (~dilated_boot)
            wbox[outside_boot] = 0
            if inside_boot.any():
                # Fill interior watermark pixels over boot with median dark boot color
                boot_pixels = wbox[dark_boot][:, :3]
                fill_rgb = np.median(boot_pixels, axis=0).astype(np.uint8) if len(boot_pixels) else np.array([36, 35, 40], dtype=np.uint8)
                wbox[inside_boot, :3] = fill_rgb
                wbox[inside_boot, 3] = 255
    return out


def clean_background_and_defringe(rgba: np.ndarray, *, preserve_soft_glow: bool = False) -> np.ndarray:
    """Border-seeded flood-fill + semi-transparent edge de-fringing (preserves ALL internal whites)."""
    out = rgba.copy()
    h, w = out.shape[:2]

    # 1. Border-seeded flood-fill on exterior near-white or near-transparent pixels
    rgb = out[:, :, :3].astype(np.int16)
    alpha = out[:, :, 3]
    cmin = rgb.min(axis=2)
    cmax = rgb.max(axis=2)
    bg_candidate = ((alpha <= 12) | ((cmin > 242) & ((cmax - cmin) <= 18))).astype(np.uint8)

    # Seed from 1px border of image
    flood = bg_candidate.copy()
    ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    # Mark border pixels that are candidates
    seed_pts = []
    for x in range(0, w, max(1, w // 64)):
        if flood[0, x]:
            seed_pts.append((x, 0))
        if flood[h - 1, x]:
            seed_pts.append((x, h - 1))
    for y in range(0, h, max(1, h // 64)):
        if flood[y, 0]:
            seed_pts.append((0, y))
        if flood[y, w - 1]:
            seed_pts.append((w - 1, y))

    # Connected component from border is O(N) and much faster than repeated floodFill
    num, labels = cv2.connectedComponents(bg_candidate, connectivity=4)
    border_labels = set(np.unique(np.concatenate([
        labels[0, :], labels[h - 1, :], labels[:, 0], labels[:, w - 1]
    ])))
    border_labels.discard(0)
    if border_labels:
        ext_bg = np.isin(labels, list(border_labels))
        out[ext_bg] = 0

    # 2. Gentle edge de-fringing ONLY on semi-transparent edge pixels (1 <= alpha < 230)
    # Never touches opaque interior pixels (white blouse, sclera, ear fluff stay 100% opaque).
    if not preserve_soft_glow:
        a = out[:, :, 3]
        tiny = (a > 0) & (a <= 10)
        out[tiny] = 0

        a = out[:, :, 3]
        opaque = a >= 235
        semi = (a > 0) & (a < 235)
        if opaque.any() and semi.any():
            # Find nearest opaque pixel color for semi-transparent edge pixels that are white-tinted
            _, idx = cv2.distanceTransformWithLabels((~opaque).astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
            # Dilate RGB from opaque pixels cleanly onto 2px rim
            kernel = np.ones((3, 3), np.uint8)
            dil_r = cv2.dilate(np.where(opaque, out[:, :, 0], 0), kernel)
            dil_g = cv2.dilate(np.where(opaque, out[:, :, 1], 0), kernel)
            dil_b = cv2.dilate(np.where(opaque, out[:, :, 2], 0), kernel)
            # Only replace semi-transparent pixels that look washed-out white/gray compared to opaque neighbor
            bright_fringe = semi & (out[:, :, 0] > 210) & (out[:, :, 1] > 210) & (out[:, :, 2] > 210)
            has_neighbor = cv2.dilate(opaque.astype(np.uint8), kernel) > 0
            fix_mask = bright_fringe & has_neighbor
            out[fix_mask, 0] = dil_r[fix_mask]
            out[fix_mask, 1] = dil_g[fix_mask]
            out[fix_mask, 2] = dil_b[fix_mask]
    return out


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

def _is_concept_blueprint_sheet(rgba: np.ndarray) -> bool:
    """Detect full-page concept/blueprint sheets with large top title banners to ignore."""
    h, w = rgba.shape[:2]
    a = rgba[:, :, 3] > 20
    # Check if top 12% has a wide filled banner or dense dark text spanning > 68% width
    top = a[: max(1, int(h * 0.12)), :]
    row_cov = top.mean(axis=1)
    if (row_cov > 0.72).sum() >= max(8, int(h * 0.03)):
        return True
    return False


def _count_horizontal_bands(mask: np.ndarray, min_band_px: int = 12) -> list[tuple[int, int]]:
    row_sum = mask.sum(axis=1)
    bands: list[tuple[int, int]] = []
    in_band = False
    start = 0
    gap = 0
    for y in range(len(row_sum)):
        if row_sum[y] > 8:
            if not in_band:
                in_band = True
                start = y
            gap = 0
        elif in_band:
            gap += 1
            if gap >= min_band_px:
                end = y - gap
                if end - start >= 10:
                    bands.append((start, end))
                in_band = False
    if in_band:
        bands.append((start, len(row_sum)))
    return [b for b in bands if (b[1] - b[0]) >= 10]


def _count_pose_columns(rgba: np.ndarray) -> int:
    """Estimate number of full-body character columns using the non-overlapping head band."""
    a = (rgba[:, :, 3] > 20).astype(np.uint8)
    h, w = a.shape
    # Heads in 10%..36% height never touch across adjacent poses; gap between poses is >=130px
    upper = a[int(h * 0.10): int(h * 0.36), :]
    col = upper.sum(axis=0)
    in_seg = False
    segs = []
    gap = 0
    s = 0
    for x in range(w):
        if col[x] > 10:
            if not in_seg:
                in_seg = True
                s = x
            gap = 0
        elif in_seg:
            gap += 1
            if gap >= 80:
                if (x - gap) - s >= 80:
                    segs.append((s, x - gap))
                in_seg = False
    if in_seg and w - s >= 80:
        segs.append((s, w))
    return len(segs)


def classify_image(path: Path) -> ClassifiedAsset:
    """Inspect dimensions, color distribution, and layout geometry to classify an input asset."""
    rgba = np.array(Image.open(path).convert("RGBA"))
    h, w = rgba.shape[:2]

    if _is_concept_blueprint_sheet(rgba):
        return ClassifiedAsset(path, "ignore_blueprint", w, h, "Large top banner blueprint detected")

    ratio = w / max(1, h)
    # 1. Square sheet -> tails
    if 0.88 <= ratio <= 1.12:
        return ClassifiedAsset(path, "tails", w, h, "Square multi-tail sheet")

    # 2. Portrait single pose
    if ratio < 0.85:
        cleaned = strip_corner_watermark(rgba)
        a = cleaned[:, :, 3] > 20
        ys, xs = np.where(a)
        if len(ys) == 0:
            return ClassifiedAsset(path, "ignore_empty", w, h)
        y0, y1 = int(ys.min()), int(ys.max())
        x0, x1 = int(xs.min()), int(xs.max())
        bw, bh = x1 - x0, y1 - y0
        top_cx = float(xs[ys < y0 + 0.25 * bh].mean())
        bot_cx = float(xs[ys > y0 + 0.75 * bh].mean())
        dx = bot_cx - top_cx

        if bw / max(1, bh) < 0.48 and abs(dx) < 0.08 * w:
            return ClassifiedAsset(path, "standing", w, h, f"bw={bw}, dx={dx:.0f}")
        if dx > 0.08 * w:
            return ClassifiedAsset(path, "sitting_right", w, h, f"bw={bw}, dx={dx:.0f}")

        # Differentiate sitting_left vs sleeping via red irises in eye band (13%..22% of body height)
        eye_band = cleaned[y0 + int(0.13 * bh): y0 + int(0.22 * bh), :]
        red_irises = int((
            (eye_band[:, :, 3] > 200)
            & (eye_band[:, :, 0] > 150)
            & (eye_band[:, :, 1] < 85)
            & (eye_band[:, :, 2] < 85)
        ).sum())
        if red_irises < 150:
            return ClassifiedAsset(path, "sleeping", w, h, f"dx={dx:.0f}, red_irises={red_irises}")
        return ClassifiedAsset(path, "sitting_left", w, h, f"dx={dx:.0f}, red_irises={red_irises}")

    # 3. Landscape multi-sprite sheet
    cleaned = strip_corner_watermark(rgba)
    mask = cleaned[:, :, 3] > 15
    bands = _count_horizontal_bands(mask, min_band_px=4)

    # FX/Props sheet has 3 dark text header bands (thin rows < 65px) alternating with 3 object rows (>= 5 bands total)
    thin_bands = [b for b in bands if (b[1] - b[0]) < 65]
    if len(bands) >= 5 and len(thin_bands) >= 3:
        return ClassifiedAsset(path, "fx_props", w, h, f"{len(bands)} row bands ({len(thin_bands)} headers)")

    # Expressions sheet has 4-5 row bands (portraits, [faint text], eyebrows+eyes, mouths, emotes)
    # where the top band height is < 45% of image height
    if len(bands) >= 4 and (bands[0][1] - bands[0][0]) < h * 0.45:
        return ClassifiedAsset(path, "expressions", w, h, f"{len(bands)} expression bands")

    # Full-body horizontal action sheets
    n_cols = _count_pose_columns(cleaned)
    if n_cols == 4:
        return ClassifiedAsset(path, "idle_actions", w, h, "4 pose columns")
    if n_cols == 5:
        return ClassifiedAsset(path, "wave_sheet", w, h, "5 wave columns")
    if n_cols >= 6:
        return ClassifiedAsset(path, "walk_sheet", w, h, f"{n_cols} walk columns")

    return ClassifiedAsset(path, "unknown", w, h, f"bands={len(bands)}, cols={n_cols}")


# ---------------------------------------------------------------------------
# Cropping, Alignment & Tail Isolation Helpers
# ---------------------------------------------------------------------------

def extract_eye_meta(rgba: np.ndarray) -> dict[str, Any] | None:
    """Detect left/right iris centers, eye separation, head tilt, and cheek skin tone for blink overlay."""
    h, w = rgba.shape[:2]
    y0, y1 = int(h * 0.12), int(h * 0.205)
    band = rgba[y0:y1, :]
    irises = (band[:, :, 3] > 200) & (band[:, :, 0] > 150) & (band[:, :, 1] < 85) & (band[:, :, 2] < 85)
    ys, xs = np.where(irises)
    if len(xs) < 25:
        return None
    mx = float(np.median(xs))
    lx, ly = xs[xs < mx - 10], ys[xs < mx - 10]
    rx, ry = xs[xs > mx + 10], ys[xs > mx + 10]
    if len(lx) < 8 or len(rx) < 8:
        return None
    lc = (float(lx.mean()), float(y0 + ly.mean()))
    rc = (float(rx.mean()), float(y0 + ry.mean()))
    cx = (lc[0] + rc[0]) / 2.0
    cy = (lc[1] + rc[1]) / 2.0
    dist = float(np.hypot(rc[0] - lc[0], rc[1] - lc[1]))
    tilt_deg = float(np.degrees(np.arctan2(rc[1] - lc[1], rc[0] - lc[0])))

    # Sample skin tone just below the eye midpoint (upper cheek / nose bridge)
    sy0 = min(h - 10, int(cy + dist * 0.16))
    sy1 = min(h, int(cy + dist * 0.34))
    sx0 = max(0, int(cx - dist * 0.20))
    sx1 = min(w, int(cx + dist * 0.20))
    patch = rgba[sy0:sy1, sx0:sx1]
    skin_px = patch[(patch[:, :, 3] > 220) & (patch[:, :, 0] > 190)]
    skin_rgb = np.median(skin_px[:, :3], axis=0).astype(int).tolist() if len(skin_px) else [244, 210, 180]

    return {
        "left_eye_norm": [round(lc[0] / w, 4), round(lc[1] / h, 4)],
        "right_eye_norm": [round(rc[0] / w, 4), round(rc[1] / h, 4)],
        "center_norm": [round(cx / w, 4), round(cy / h, 4)],
        "eye_dist_norm": round(dist / w, 4),
        "tilt_deg": round(tilt_deg, 2),
        "skin_rgb": skin_rgb,
    }


def tight_crop(rgba: np.ndarray, pad: int = 8, alpha_thresh: int = 8) -> np.ndarray:
    ys, xs = np.where(rgba[:, :, 3] > alpha_thresh)
    if len(ys) == 0:
        return rgba
    h, w = rgba.shape[:2]
    x0 = max(0, int(xs.min()) - pad)
    y0 = max(0, int(ys.min()) - pad)
    x1 = min(w, int(xs.max()) + 1 + pad)
    y1 = min(h, int(ys.max()) + 1 + pad)
    return rgba[y0:y1, x0:x1].copy()


def normalize_frames_bottom_center(
    frames: list[np.ndarray],
    *,
    anchor_mode: str = "head_bottom",
    pad: int = 12,
) -> list[np.ndarray]:
    """Align a sequence of frames to identical canvas size anchored at bottom-center (feet/torso)."""
    metas: list[tuple[np.ndarray, float, int]] = []
    for fr in frames:
        cropped = tight_crop(fr, pad=0, alpha_thresh=10)
        ys, xs = np.where(cropped[:, :, 3] > 15)
        fh, fw = cropped.shape[:2]
        if anchor_mode == "head_bottom":
            # Use upper 22% (head) X-median so swinging arms/legs don't shift horizontal center
            top_mask = ys < int(fh * 0.22)
            cx = float(np.median(xs[top_mask])) if top_mask.any() else fw / 2.0
        elif anchor_mode == "skirt_bottom":
            # Use torso/skirt X-median (y = 35%..65%)
            mid_mask = (ys >= int(fh * 0.35)) & (ys <= int(fh * 0.65))
            cx = float(np.median(xs[mid_mask])) if mid_mask.any() else fw / 2.0
        else:
            cx = fw / 2.0
        bottom_y = int(ys.max()) if len(ys) else fh - 1
        metas.append((cropped, cx, bottom_y))

    max_left = max(int(round(cx)) for _, cx, _ in metas) + pad
    max_right = max(int(round(m.shape[1] - cx)) for m, cx, _ in metas) + pad
    max_above = max(by for _, _, by in metas) + pad
    max_below = max((m.shape[0] - by) for m, _, by in metas) + pad

    canvas_w = max_left + max_right
    canvas_h = max_above + max_below

    aligned: list[np.ndarray] = []
    for cropped, cx, by in metas:
        canvas = np.zeros((canvas_h, canvas_w, 4), dtype=np.uint8)
        ox = max_left - int(round(cx))
        oy = max_above - by
        ch, cw = cropped.shape[:2]
        canvas[oy: oy + ch, ox: ox + cw] = cropped
        aligned.append(canvas)
    return aligned


def remove_static_tail(rgba: np.ndarray, pose_name: str) -> tuple[np.ndarray, dict[str, Any]]:
    """Cleanly isolate and remove the static tail on base poses for procedural spring tail layering.

    Returns `(notail_rgba, metadata)` where `metadata` records `notail_clean`, `hip_anchor_norm`,
    and any fallback notes.
    """
    h, w = rgba.shape[:2]
    out = rgba.copy()
    rgb = out[:, :, :3].astype(np.int16)
    a = out[:, :, 3] > 20

    ys, xs = np.where(a)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    bw, bh = x1 - x0, y1 - y0

    # Tail fur is warm golden-tan/cream (brighter than dark charcoal tights/skirt)
    brightness = rgb.mean(axis=2)

    if pose_name == "standing":
        # Skirt ends around y0 + 0.56*bh (~1320 on 2336); hands end by x < x0+0.12*bw or x > x1-0.12*bw.
        # Below the skirt (y > y0 + 0.57*bh), inside legs/tail column (x0+0.30*bw .. x1),
        # only dark tights (brightness < 125) and bright golden/cream tail exist.
        skirt_y = y0 + int(0.56 * bh)
        tail_zone = np.zeros((h, w), dtype=bool)
        tail_zone[skirt_y: y0 + int(0.84 * bh), x0 + int(0.32 * bw): x1 + 5] = True

        # Tail candidate: opaque pixels in tail_zone that are warm-bright (not dark tights)
        warm_fur = a & tail_zone & (rgb[:, :, 0] > 142) & (brightness > 118)
        # Keep significant connected fur components (>= 800 px) — handles both right tail & thigh gap fur
        num, labels, stats, _ = cv2.connectedComponentsWithStats(warm_fur.astype(np.uint8))
        tail_mask = np.zeros((h, w), dtype=bool)
        for i in range(1, num):
            if stats[i, cv2.CC_STAT_AREA] >= 600:
                tail_mask |= (labels == i)

        # Expand 3px into the tail's dark brown outline ONLY where not touching dark tights/skirt
        dark_clothes = a & (brightness < 115) & (rgb[:, :, 0] < 130)
        dil = cv2.dilate(tail_mask.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        outline_rim = a & dil & (~dark_clothes) & tail_zone
        final_mask = tail_mask | outline_rim
        out[final_mask] = 0

        # Estimate hip anchor at upper-left of removed tail behind skirt
        tys, txs = np.where(tail_mask)
        hip_x = (float(txs.min()) + 0.05 * bw) / w if len(txs) else 0.53
        hip_y = (skirt_y - 0.03 * bh) / h
        return out, {
            "notail_clean": True,
            "hip_anchor_norm": [round(hip_x, 4), round(hip_y, 4)],
            "removed_pixels": int(final_mask.sum()),
        }

    if pose_name in ("sitting_left", "sleeping"):
        # Tail emerges cleanly on the right side behind skirt (x > x0 + 0.68*bw, y > y0 + 0.45*bh)
        # On sitting_left, her waving arm is ABOVE y0 + 0.46*bh!
        # Find skirt right-edge barrier (dark charcoal pixels) and flood from rightmost tail pixels.
        min_tail_y = y0 + int(0.49 * bh)
        min_tail_x = x0 + int(0.66 * bw)
        tail_zone = np.zeros((h, w), dtype=bool)
        tail_zone[min_tail_y: y0 + int(0.82 * bh), min_tail_x: w] = True

        # Dark skirt barrier stops flood from entering skirt
        dark_skirt = a & (brightness < 115) & (rgb[:, :, 0] < 130)
        fur_cand = a & tail_zone & (~dark_skirt)
        num, labels, stats, _ = cv2.connectedComponentsWithStats(fur_cand.astype(np.uint8))
        tail_mask = np.zeros((h, w), dtype=bool)
        for i in range(1, num):
            if stats[i, cv2.CC_STAT_AREA] >= 5000:
                tail_mask |= (labels == i)

        # Clean 3px outline around tail without biting into skirt
        dil = cv2.dilate(tail_mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        outline_rim = a & dil & (~dark_skirt) & tail_zone
        final_mask = tail_mask | outline_rim
        out[final_mask] = 0

        # Drop any disconnected floating tail-tip outline islands left behind
        rem = (out[:, :, 3] > 20).astype(np.uint8)
        r_num, r_labels, r_stats, _ = cv2.connectedComponentsWithStats(rem)
        if r_num > 2:
            main_id = 1 + int(np.argmax(r_stats[1:, cv2.CC_STAT_AREA]))
            for ri in range(1, r_num):
                if ri != main_id and r_stats[ri, cv2.CC_STAT_AREA] < 20000:
                    out[r_labels == ri] = 0

        tys, txs = np.where(tail_mask)
        hip_x = (float(txs.min()) - 0.03 * bw) / w if len(txs) else 0.62
        hip_y = (float(tys.min()) + 0.05 * bh) / h if len(tys) else 0.56
        return out, {
            "notail_clean": True,
            "hip_anchor_norm": [round(hip_x, 4), round(hip_y, 4)],
            "removed_pixels": int(final_mask.sum()),
        }

    if pose_name == "sitting_right":
        # On sitting_right, her right hand rests directly in front of the tail base (around x~410..560, y~1330..1520).
        # Removing the tail leaves her hand floating over a cut gap if not careful — fall back cleanly
        # to subtle deformation / sprite-swapping for sitting_right and record it in manifest.json!
        hip_x = (x0 + 0.28 * bw) / w
        hip_y = (y0 + 0.58 * bh) / h
        return rgba.copy(), {
            "notail_clean": False,
            "fallback": "subtle_deformation_or_sprite_swap",
            "reason": "Right hand overlaps static tail base on sitting_right; preserving original art cleanly.",
            "hip_anchor_norm": [round(hip_x, 4), round(hip_y, 4)],
            "removed_pixels": 0,
        }

    return rgba.copy(), {"notail_clean": False, "hip_anchor_norm": [0.5, 0.58]}


# ---------------------------------------------------------------------------
# Sheet Slicers
# ---------------------------------------------------------------------------

def slice_tails(rgba: np.ndarray, out_dir: Path) -> list[dict[str, Any]]:
    """Slice the 5 tails from the square tail sheet and record hip root pivots."""
    cleaned = clean_background_and_defringe(strip_corner_watermark(rgba))
    mask = (cleaned[:, :, 3] > 15).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask)

    comps = []
    for i in range(1, num):
        x, y, cw, ch, area = stats[i]
        if area >= 20000:
            comps.append((int(x), int(y), int(cw), int(ch), i))

    # Order cleanly: top row (y < h*0.45) left-to-right, then middle-right, then bottom row left-to-right
    h = cleaned.shape[0]
    comps.sort(key=lambda c: (0 if c[1] < h * 0.30 else (1 if c[1] < h * 0.45 else 2), c[0]))

    results: list[dict[str, Any]] = []
    tail_dir = out_dir / "tail"
    tail_dir.mkdir(parents=True, exist_ok=True)

    for idx, (x, y, cw, ch, label_id) in enumerate(comps, start=1):
        sub = np.zeros((ch, cw, 4), dtype=np.uint8)
        comp_mask = labels[y: y + ch, x: x + cw] == label_id
        sub[comp_mask] = cleaned[y: y + ch, x: x + cw][comp_mask]
        sub = tight_crop(sub, pad=8)

        # Find tail root/hip pivot (topmost-left or topmost center edge of the tail)
        sa = sub[:, :, 3] > 20
        sys_, sxs = np.where(sa)
        sh, sw = sub.shape[:2]
        top_band = sys_ <= int(sys_.min() + sh * 0.14)
        # For tail_02 (curled upward), root is on the left edge rather than top tip!
        left_band = sxs <= int(sxs.min() + sw * 0.14)
        if idx == 2:
            pivot_x = float(sxs[left_band].min() + 0.05 * sw)
            pivot_y = float(np.median(sys_[left_band]))
        else:
            pivot_x = float(np.median(sxs[top_band]))
            pivot_y = float(sys_.min() + 0.04 * sh)

        fname = f"tail_{idx:02d}.png"
        Image.fromarray(sub).save(tail_dir / fname)
        results.append({
            "id": f"tail_{idx:02d}",
            "path": f"tail/{fname}",
            "size": [int(sw), int(sh)],
            "pivot_px": [round(pivot_x, 1), round(pivot_y, 1)],
            "pivot_norm": [round(pivot_x / sw, 4), round(pivot_y / sh, 4)],
        })
    return results


def slice_wave_sheet(rgba: np.ndarray, out_dir: Path) -> list[dict[str, Any]]:
    cleaned = clean_background_and_defringe(strip_corner_watermark(rgba))
    mask = (cleaned[:, :, 3] > 15).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    comps = []
    for i in range(1, num):
        x, y, cw, ch, area = stats[i]
        if area >= 50000:
            comps.append((int(x), int(y), int(cw), int(ch), i))
    comps.sort(key=lambda c: c[0])

    raw_frames: list[np.ndarray] = []
    for x, y, cw, ch, label_id in comps:
        sub = np.zeros((ch, cw, 4), dtype=np.uint8)
        cm = labels[y: y + ch, x: x + cw] == label_id
        sub[cm] = cleaned[y: y + ch, x: x + cw][cm]
        raw_frames.append(sub)

    aligned = normalize_frames_bottom_center(raw_frames, anchor_mode="head_bottom", pad=12)
    wave_dir = out_dir / "animations" / "wave"
    wave_dir.mkdir(parents=True, exist_ok=True)
    out_meta = []
    for idx, fr in enumerate(aligned, start=1):
        fname = f"wave_{idx:02d}.png"
        Image.fromarray(fr).save(wave_dir / fname)
        out_meta.append({
            "id": f"wave_{idx:02d}",
            "path": f"animations/wave/{fname}",
            "size": [int(fr.shape[1]), int(fr.shape[0])],
        })
    return out_meta


def slice_walk_sheet(rgba: np.ndarray, out_dir: Path) -> list[dict[str, Any]]:
    """Slice all 6 walk frames, cleanly separating the 2px hand/tail touch between Frame 1 & Frame 2."""
    cleaned = clean_background_and_defringe(strip_corner_watermark(rgba, protect_body=True))
    h, w = cleaned.shape[:2]

    # Separate Frame 1 and Frame 2 where Frame 1's pinky touches Frame 2's tail (~x=553, y=800..830)
    # Find the exact column in x=500..580 inside y=780..860 where Frame 1 & 2 connect minimally.
    band = (cleaned[780:860, 500:580, 3] > 20).astype(np.uint8)
    col_counts = band.sum(axis=0)
    # Check if frames 1 and 2 are merged into one large component
    mask = (cleaned[:, :, 3] > 15).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    big_comps = [stats[i] for i in range(1, num) if stats[i, cv2.CC_STAT_AREA] >= 50000]

    working = cleaned.copy()
    if len(big_comps) == 5:
        # Locate the widest component (> 650px wide) that holds 2 merged poses
        for i in range(1, num):
            x, y, cw, ch, area = stats[i]
            if area >= 50000 and cw > 650:
                # Find narrowest vertical slice in the middle 30%..70% of this merged component
                sx0 = x + int(cw * 0.45)
                sx1 = x + int(cw * 0.68)
                sub_alpha = (working[y: y + ch, sx0: sx1, 3] > 20).astype(np.uint8)
                # Look at row-wise touching bridge (rows where active run spans across middle)
                col_sum = sub_alpha.sum(axis=0)
                cut_x = sx0 + int(np.argmin(col_sum))
                # Cut ONLY the thin bridge rows (where total opaque pixels along cut_x column are narrow)
                # Actually zeroing a 1px vertical line at cut_x in the bridge y-range cleanly splits them!
                bridge_ys = np.where(working[:, cut_x, 3] > 20)[0]
                # Only cut the thin bridge cluster (< 25px tall) or full cut_x if gap is minimal
                if len(bridge_ys) <= 20:
                    working[bridge_ys, cut_x] = 0
                else:
                    # Find shortest contiguous vertical run on cut_x
                    splits = np.where(np.diff(bridge_ys) > 2)[0] + 1
                    runs = np.split(bridge_ys, splits)
                    shortest = min(runs, key=len)
                    working[shortest, cut_x] = 0
                    # If still connected, cut along the minimal column in the overlap band
                    mask2 = (working[:, :, 3] > 15).astype(np.uint8)
                    n2, _, st2, _ = cv2.connectedComponentsWithStats(mask2)
                    if sum(1 for k in range(1, n2) if st2[k, cv2.CC_STAT_AREA] >= 50000) < 6:
                        working[:, cut_x] = 0

    mask = (working[:, :, 3] > 15).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    comps = []
    for i in range(1, num):
        x, y, cw, ch, area = stats[i]
        if area >= 50000:
            comps.append((int(x), int(y), int(cw), int(ch), i))
    comps.sort(key=lambda c: c[0])

    raw_frames: list[np.ndarray] = []
    for x, y, cw, ch, label_id in comps:
        sub = np.zeros((ch, cw, 4), dtype=np.uint8)
        cm = labels[y: y + ch, x: x + cw] == label_id
        sub[cm] = working[y: y + ch, x: x + cw][cm]
        raw_frames.append(sub)

    aligned = normalize_frames_bottom_center(raw_frames, anchor_mode="head_bottom", pad=12)
    walk_dir = out_dir / "animations" / "walk"
    walk_dir.mkdir(parents=True, exist_ok=True)
    out_meta = []
    for idx, fr in enumerate(aligned, start=1):
        fname = f"walk_{idx:02d}.png"
        Image.fromarray(fr).save(walk_dir / fname)
        out_meta.append({
            "id": f"walk_{idx:02d}",
            "path": f"animations/walk/{fname}",
            "size": [int(fr.shape[1]), int(fr.shape[0])],
        })
    return out_meta


def slice_idle_actions(rgba: np.ndarray, out_dir: Path) -> list[dict[str, Any]]:
    cleaned = clean_background_and_defringe(strip_corner_watermark(rgba))
    h, w = cleaned.shape[:2]
    mask = (cleaned[:, :, 3] > 15).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask)

    main_comps = []
    small_comps = []
    for i in range(1, num):
        x, y, cw, ch, area = stats[i]
        if area >= 50000:
            main_comps.append((int(x), int(y), int(cw), int(ch), i))
        elif area >= 25:
            small_comps.append((int(x), int(y), int(cw), int(ch), i))

    main_comps.sort(key=lambda c: c[0])
    names = ["hair_touch", "catch", "sit_glance", "shy_hands"]

    idle_dir = out_dir / "animations" / "idle"
    idle_dir.mkdir(parents=True, exist_ok=True)
    out_meta = []

    for idx, (x, y, cw, ch, label_id) in enumerate(main_comps):
        name = names[idx] if idx < len(names) else f"idle_{idx + 1:02d}"
        # Expand box slightly to capture nearby motion lines (e.g. hair_touch arcs)
        x0, y0 = max(0, x - 35), max(0, y - 20)
        x1, y1 = min(w, x + cw + 20), min(h, y + ch + 20)
        # Build mask containing main pose + nearby small intentional lines (not neighboring poses)
        sub_mask = labels[y0:y1, x0:x1] == label_id
        for sx, sy, scw, sch, s_id in small_comps:
            scx = sx + scw / 2.0
            # Belongs to this pose if inside its expanded x-span and near upper half (motion lines)
            if x0 <= scx <= x + cw and sy < y + ch * 0.5:
                sub_mask |= (labels[y0:y1, x0:x1] == s_id)

        sub = np.zeros((y1 - y0, x1 - x0, 4), dtype=np.uint8)
        sub[sub_mask] = cleaned[y0:y1, x0:x1][sub_mask]
        sub = tight_crop(sub, pad=10)
        fname = f"{name}.png"
        Image.fromarray(sub).save(idle_dir / fname)
        entry: dict[str, Any] = {
            "id": name,
            "path": f"animations/idle/{fname}",
            "size": [int(sub.shape[1]), int(sub.shape[0])],
        }
        eye_meta = extract_eye_meta(sub)
        if eye_meta is not None:
            entry["eye_meta"] = eye_meta
        out_meta.append(entry)
    return out_meta


def _segment_x_clusters(mask_2d: np.ndarray, min_gap: int = 35, min_area: int = 120) -> list[tuple[int, int]]:
    col = mask_2d.sum(axis=0) > 0
    segs: list[tuple[int, int]] = []
    in_seg = False
    start = 0
    gap = 0
    for x in range(len(col)):
        if col[x]:
            if not in_seg:
                in_seg = True
                start = x
            gap = 0
        elif in_seg:
            gap += 1
            if gap >= min_gap:
                end = x - gap
                if mask_2d[:, start:end].sum() >= min_area:
                    segs.append((start, end))
                in_seg = False
    if in_seg:
        end = len(col)
        if mask_2d[:, start:end].sum() >= min_area:
            segs.append((start, end))
    return segs


def slice_expressions(rgba: np.ndarray, out_dir: Path) -> dict[str, list[dict[str, Any]]]:
    cleaned = clean_background_and_defringe(strip_corner_watermark(rgba), preserve_soft_glow=True)
    h, w = cleaned.shape[:2]

    # Strip faint erased label band between Row 1 (portraits) and Row 2 (eyes)
    # Detect gap below Row 1 (< 45% height) and strip thin label band (~650..725)
    bands = _count_horizontal_bands(cleaned[:, :, 3] > 15, min_band_px=15)
    # Row 1: top band; strip any thin label band between y=645 and y=735
    if len(bands) >= 5:
        for b0, b1 in bands:
            if int(h * 0.40) <= b0 <= int(h * 0.50) and (b1 - b0) < 55:
                cleaned[max(0, b0 - 5): min(h, b1 + 5), :] = 0

    face_dir = out_dir / "face"
    face_dir.mkdir(parents=True, exist_ok=True)
    meta: dict[str, list[dict[str, Any]]] = {"portraits": [], "eyes": [], "mouths": [], "emotes": []}

    expr_names = ["happy", "sleepy", "yawn", "annoyed", "curious", "surprised"]
    eye_names = ["normal", "sleepy", "closed", "happy", "wink", "surprised"]
    mouth_names = ["smile", "open_small", "yawn", "happy", "pout", "surprised"]

    # Row 1: Portraits (y = 0 .. int(h*0.44))
    r1_y1 = int(h * 0.44)
    # Use small min_gap=6 because portrait shoulders are ~12-16px apart
    r1_segs = _segment_x_clusters(cleaned[:r1_y1, :, 3] > 25, min_gap=6, min_area=5000)
    # Fallback to 6 columns if shoulders still touch by a couple semi-transparent pixels
    if len(r1_segs) < 6:
        col1 = (cleaned[:r1_y1, :, 3] > 40).sum(axis=0)
        bounds1 = [0]
        step = w / 6.0
        for bi in range(1, 6):
            cx = int(bi * step)
            win = col1[max(0, cx - 50): min(w, cx + 50)]
            bounds1.append(max(0, cx - 50) + int(np.argmin(win)))
        bounds1.append(w)
        r1_segs = [(bounds1[i], bounds1[i + 1]) for i in range(6)]
    for idx, (x0, x1) in enumerate(r1_segs):
        name = expr_names[idx] if idx < len(expr_names) else f"{idx + 1:02d}"
        sub = tight_crop(cleaned[:r1_y1, x0:x1], pad=6)
        fname = f"portrait_{name}.png"
        Image.fromarray(sub).save(face_dir / fname)
        meta["portraits"].append({"id": name, "path": f"face/{fname}", "size": [int(sub.shape[1]), int(sub.shape[0])]})

    # Row 3: Mouths (y = int(h*0.64) .. int(h*0.83)) - find exact column centers first!
    r3_y0, r3_y1 = int(h * 0.64), int(h * 0.83)
    r3_segs = _segment_x_clusters(cleaned[r3_y0:r3_y1, :, 3] > 15, min_gap=40, min_area=2000)
    mouth_raw = [tight_crop(cleaned[r3_y0:r3_y1, x0:x1], pad=6) for x0, x1 in r3_segs]
    # Normalize mouth canvas sizes
    if mouth_raw:
        mw = max(m.shape[1] for m in mouth_raw)
        mh = max(m.shape[0] for m in mouth_raw)
        for idx, m in enumerate(mouth_raw):
            canvas = np.zeros((mh, mw, 4), dtype=np.uint8)
            oy = (mh - m.shape[0]) // 2
            ox = (mw - m.shape[1]) // 2
            canvas[oy: oy + m.shape[0], ox: ox + m.shape[1]] = m
            name = mouth_names[idx] if idx < len(mouth_names) else f"{idx + 1:02d}"
            fname = f"mouth_{name}.png"
            Image.fromarray(canvas).save(face_dir / fname)
            meta["mouths"].append({"id": name, "path": f"face/{fname}", "size": [int(mw), int(mh)]})

    # Row 2: Eyes (y = int(h*0.47) .. int(h*0.63))
    # Partition using column midpoints derived from mouth centers so wink+sparkle never merges with next eye!
    r2_y0, r2_y1 = int(h * 0.47), int(h * 0.63)
    if len(r3_segs) == 6:
        centers = [(a + b) / 2.0 for a, b in r3_segs]
        bounds = [0] + [int((centers[i] + centers[i + 1]) / 2.0) for i in range(5)] + [w]
        # Refine each internal boundary to the nearest empty column in Row 2
        r2_col = (cleaned[r2_y0:r2_y1, :, 3] > 15).sum(axis=0)
        for bi in range(1, 6):
            bx = bounds[bi]
            win = r2_col[max(0, bx - 40): min(w, bx + 40)]
            if len(win) and win.min() == 0:
                zeros = np.where(win == 0)[0]
                bounds[bi] = max(0, bx - 40) + int(zeros[len(zeros) // 2])
        r2_slices = [(bounds[i], bounds[i + 1]) for i in range(6)]
    else:
        r2_slices = _segment_x_clusters(cleaned[r2_y0:r2_y1, :, 3] > 15, min_gap=110, min_area=1500)

    eye_raw = [tight_crop(cleaned[r2_y0:r2_y1, x0:x1], pad=6) for x0, x1 in r2_slices]
    if eye_raw:
        ew = max(e.shape[1] for e in eye_raw)
        eh = max(e.shape[0] for e in eye_raw)
        for idx, e in enumerate(eye_raw):
            canvas = np.zeros((eh, ew, 4), dtype=np.uint8)
            oy = (eh - e.shape[0]) // 2
            ox = (ew - e.shape[1]) // 2
            canvas[oy: oy + e.shape[0], ox: ox + e.shape[1]] = e
            name = eye_names[idx] if idx < len(eye_names) else f"{idx + 1:02d}"
            fname = f"eyes_{name}.png"
            Image.fromarray(canvas).save(face_dir / fname)
            entry_eye: dict[str, Any] = {"id": name, "path": f"face/{fname}", "size": [int(ew), int(eh)]}
            if name == "closed":
                # Also save lash-only blink overlay (cropping top eyebrows so pose bangs/brows stay natural)
                lash_y0 = int(eh * 0.45)
                lash_crop = tight_crop(canvas[lash_y0:, :], pad=4)
                lh, lw = lash_crop.shape[:2]
                lmx = lw / 2.0
                la = lash_crop[:, :, 3] > 80
                lys, lxs = np.where(la)
                llx = lxs[lxs < lmx]
                lrx = lxs[lxs > lmx]
                lash_dist_norm = round(float(lrx.mean() - llx.mean()) / max(1, lw), 4) if (len(llx) and len(lrx)) else 0.55
                lash_name = "eyes_blink_lashes.png"
                Image.fromarray(lash_crop).save(face_dir / lash_name)
                entry_eye["lash_only_path"] = f"face/{lash_name}"
                entry_eye["lash_only_size"] = [int(lw), int(lh)]
                entry_eye["lash_dist_norm"] = lash_dist_norm
            meta["eyes"].append(entry_eye)

    # Row 4: Emotes (y = int(h*0.83) .. h)
    r4_y0 = int(h * 0.83)
    r4_segs = _segment_x_clusters(cleaned[r4_y0:, :, 3] > 15, min_gap=30, min_area=150)
    emote_names = ["blush_left", "blush_right", "zzz", "sweat", "sparkles_01", "sparkles_02", "heart"]
    for idx, (x0, x1) in enumerate(r4_segs):
        name = emote_names[idx] if idx < len(emote_names) else f"emote_{idx + 1:02d}"
        sub = tight_crop(cleaned[r4_y0:, x0:x1], pad=6)
        fname = f"emote_{name}.png"
        Image.fromarray(sub).save(face_dir / fname)
        meta["emotes"].append({"id": name, "path": f"face/{fname}", "size": [int(sub.shape[1]), int(sub.shape[0])]})

    return meta


def slice_fx_props(rgba: np.ndarray, out_dir: Path) -> list[dict[str, Any]]:
    """Strip section text headers & watermark, then slice glowing FX and cozy sleep props cleanly."""
    cleaned = clean_background_and_defringe(strip_corner_watermark(rgba), preserve_soft_glow=True)
    h, w = cleaned.shape[:2]

    # Identify thin dark text header bands (< 65px tall) using alpha > 45 so soft glow doesn't bridge them!
    solid_mask = cleaned[:, :, 3] > 45
    bands = _count_horizontal_bands(solid_mask, min_band_px=4)
    object_bands: list[tuple[int, int]] = []
    for y0, y1 in bands:
        if (y1 - y0) < 65:
            # Strip dark/neutral text pixels inside header band without erasing lower glow
            hy0, hy1 = max(0, y0 - 4), min(h, y1 + 4)
            cleaned[hy0:hy1, :] = 0
        else:
            object_bands.append((y0, y1))

    fx_dir = out_dir / "fx_props"
    fx_dir.mkdir(parents=True, exist_ok=True)
    row_names = [
        ["magic_ball", "magic_ball_trail", "magic_ball_hands", "magic_burst"],
        ["wand_ribbon", "wand_cast", "star_burst"],
        ["pillow", "blanket", "zzz", "emote_caught", "emote_surprise_bubble", "magic_sparkle_trail"],
    ]

    results: list[dict[str, Any]] = []
    for r_idx, (y0, y1) in enumerate(object_bands):
        ry0, ry1 = max(0, y0 - 16), min(h, y1 + 12)
        segs = _segment_x_clusters(cleaned[ry0:ry1, :, 3] > 12, min_gap=65, min_area=400)
        names = row_names[r_idx] if r_idx < len(row_names) else []
        for c_idx, (x0, x1) in enumerate(segs):
            name = names[c_idx] if c_idx < len(names) else f"prop_r{r_idx + 1}_{c_idx + 1}"
            sub = tight_crop(cleaned[ry0:ry1, x0:x1], pad=8, alpha_thresh=4)
            fname = f"{name}.png"
            Image.fromarray(sub).save(fx_dir / fname)
            results.append({
                "id": name,
                "path": f"fx_props/{fname}",
                "size": [int(sub.shape[1]), int(sub.shape[0])],
            })
    return results


# ---------------------------------------------------------------------------
# Debug Preview Sheet
# ---------------------------------------------------------------------------

def build_debug_preview(out_dir: Path, manifest: dict[str, Any]) -> Path:
    """Create a dark-checkerboard contact sheet with red pivot crosshairs for visual verification."""
    items: list[tuple[str, Path, tuple[float, float] | None]] = []

    for b in manifest.get("base", {}).values():
        items.append((f"base/{b['id']}", out_dir / b["path"], tuple(b["hip_anchor_px"]) if "hip_anchor_px" in b else None))
        if b.get("notail_path"):
            items.append((f"base/{b['id']}_notail", out_dir / b["notail_path"], tuple(b["hip_anchor_px"]) if "hip_anchor_px" in b else None))

    for t in manifest.get("tail", []):
        items.append((t["id"], out_dir / t["path"], tuple(t["pivot_px"])))

    for cat in ("portraits", "eyes", "mouths", "emotes"):
        for it in manifest.get("face", {}).get(cat, []):
            items.append((f"{cat}/{it['id']}", out_dir / it["path"], None))

    for grp in ("wave", "walk", "idle"):
        for it in manifest.get("animations", {}).get(grp, []):
            items.append((f"{grp}/{it['id']}", out_dir / it["path"], None))

    for it in manifest.get("fx_props", []):
        items.append((f"fx/{it['id']}", out_dir / it["path"], None))

    cols = 6
    cell_w, cell_h = 240, 240
    label_h = 26
    rows = max(1, (len(items) + cols - 1) // cols)
    sheet_w = cols * cell_w
    sheet_h = rows * (cell_h + label_h)

    # Dark checkerboard background
    tile = 16
    yy, xx = np.indices((sheet_h, sheet_w))
    chk = ((xx // tile + yy // tile) % 2) == 0
    bg = np.zeros((sheet_h, sheet_w, 4), dtype=np.uint8)
    bg[chk] = [34, 38, 46, 255]
    bg[~chk] = [48, 53, 64, 255]
    canvas = Image.fromarray(bg, "RGBA")
    draw = ImageDraw.Draw(canvas)

    for idx, (label, path, pivot) in enumerate(items):
        if not path.exists():
            continue
        r, c = divmod(idx, cols)
        cx0, cy0 = c * cell_w, r * (cell_h + label_h)
        draw.rectangle([cx0, cy0, cx0 + cell_w - 1, cy0 + cell_h + label_h - 1], outline=(78, 86, 102, 255))

        im = Image.open(path).convert("RGBA")
        iw, ih = im.size
        pad = 10
        scale = min((cell_w - 2 * pad) / max(1, iw), (cell_h - 2 * pad) / max(1, ih))
        nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
        resized = im.resize((nw, nh), Image.Resampling.LANCZOS)
        ox = cx0 + (cell_w - nw) // 2
        oy = cy0 + (cell_h - nh) // 2
        canvas.alpha_composite(resized, (ox, oy))

        if pivot is not None:
            px = ox + int(round(pivot[0] * scale))
            py = oy + int(round(pivot[1] * scale))
            draw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=(255, 60, 80, 255), outline=(255, 255, 255, 255))

        draw.rectangle([cx0 + 1, cy0 + cell_h, cx0 + cell_w - 2, cy0 + cell_h + label_h - 2], fill=(20, 23, 29, 235))
        draw.text((cx0 + 6, cy0 + cell_h + 6), label[:30], fill=(230, 238, 248, 255))

    preview_path = out_dir / "_debug_preview.png"
    canvas.save(preview_path)
    return preview_path


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def process_assets(input_dir: Path, out_dir: Path) -> dict[str, Any]:
    if not input_dir.exists():
        raise FileNotFoundError(f"Input folder not found: {input_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    classified = [
        classify_image(p)
        for p in sorted(input_dir.iterdir())
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
    ]

    for c in classified:
        print(f"[CLASSIFY] {c.path.name} ({c.width}x{c.height}) -> {c.kind} | {c.notes}")

    manifest: dict[str, Any] = {
        "version": 1,
        "character": "yuki",
        "recommended_display_height_px": 310,
        "source_classification": [
            {"file": c.path.name, "kind": c.kind, "size": [c.width, c.height], "notes": c.notes}
            for c in classified
        ],
        "base": {},
        "tail": [],
        "face": {},
        "animations": {},
        "fx_props": [],
    }

    base_dir = out_dir / "base"
    base_dir.mkdir(parents=True, exist_ok=True)

    for c in classified:
        if c.kind.startswith("ignore") or c.kind == "unknown":
            continue
        rgba = np.array(Image.open(c.path).convert("RGBA"))

        if c.kind in ("standing", "sitting_left", "sitting_right", "sleeping"):
            cleaned = clean_background_and_defringe(strip_corner_watermark(rgba))
            cleaned = tight_crop(cleaned, pad=10)
            bh, bw = cleaned.shape[:2]
            fname = f"{c.kind}.png"
            Image.fromarray(cleaned).save(base_dir / fname)

            notail_img, tail_meta = remove_static_tail(cleaned, c.kind)
            entry: dict[str, Any] = {
                "id": c.kind,
                "path": f"base/{fname}",
                "size": [int(bw), int(bh)],
                "notail_clean": bool(tail_meta.get("notail_clean", False)),
                "hip_anchor_norm": tail_meta.get("hip_anchor_norm", [0.5, 0.58]),
                "hip_anchor_px": [
                    round(tail_meta["hip_anchor_norm"][0] * bw, 1),
                    round(tail_meta["hip_anchor_norm"][1] * bh, 1),
                ],
            }
            if tail_meta.get("notail_clean"):
                nt_name = f"{c.kind}_notail.png"
                Image.fromarray(notail_img).save(base_dir / nt_name)
                entry["notail_path"] = f"base/{nt_name}"
            else:
                entry["notail_path"] = None
                if "fallback" in tail_meta:
                    entry["fallback"] = tail_meta["fallback"]
                    entry["fallback_reason"] = tail_meta.get("reason", "")
            eye_meta = extract_eye_meta(cleaned)
            if eye_meta is not None:
                entry["eye_meta"] = eye_meta
            manifest["base"][c.kind] = entry

        elif c.kind == "tails":
            manifest["tail"] = slice_tails(rgba, out_dir)
        elif c.kind == "wave_sheet":
            manifest["animations"]["wave"] = slice_wave_sheet(rgba, out_dir)
        elif c.kind == "walk_sheet":
            manifest["animations"]["walk"] = slice_walk_sheet(rgba, out_dir)
        elif c.kind == "idle_actions":
            manifest["animations"]["idle"] = slice_idle_actions(rgba, out_dir)
        elif c.kind == "expressions":
            manifest["face"] = slice_expressions(rgba, out_dir)
        elif c.kind == "fx_props":
            manifest["fx_props"] = slice_fx_props(rgba, out_dir)

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    preview_path = build_debug_preview(out_dir, manifest)
    print(f"[DONE] Manifest written: {manifest_path}")
    print(f"[DONE] Debug preview written: {preview_path}")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Process Yuki sprite sheets and base poses into assets/yuki/")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_DIR, help="Source folder containing Yuki images")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output folder (default: assets/yuki)")
    args = parser.parse_args()
    process_assets(args.input, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
