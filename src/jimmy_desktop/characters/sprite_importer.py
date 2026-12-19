"""1-Click Sprite Importer: Edge-aware Lab+Sobel BG removal, halo defringe, shared-baseline tight crop, & CLI."""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
from PIL import Image
from PySide6.QtCore import QObject, QRunnable, Signal

from jimmy_desktop.characters.registry import CHARACTER_STATES, get_character_spec
from jimmy_desktop.config import AppPaths


def _try_rembg(img: Image.Image) -> Image.Image | None:
    try:
        import rembg  # type: ignore[import-not-found]

        return rembg.remove(img)
    except Exception:
        return None


def _srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert float32 sRGB [0..255] image (H,W,3) to CIE Lab (L* 0..100, a*, b*)."""
    s = np.clip(rgb / 255.0, 0.0, 1.0)
    lin = np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)

    # sRGB D65 -> XYZ
    r, g, b = lin[:, :, 0], lin[:, :, 1], lin[:, :, 2]
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    eps = 0.008856
    kappa = 903.3
    fx = np.where(x > eps, np.cbrt(x), (kappa * x + 16.0) / 116.0)
    fy = np.where(y > eps, np.cbrt(y), (kappa * y + 16.0) / 116.0)
    fz = np.where(z > eps, np.cbrt(z), (kappa * z + 16.0) / 116.0)

    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b_ch = 200.0 * (fy - fz)
    return np.stack([L, a, b_ch], axis=-1).astype(np.float32)


def _sobel_magnitude(channel: np.ndarray) -> np.ndarray:
    """3x3 Sobel gradient magnitude on a 2D float32 array."""
    p = np.pad(channel, 1, mode="edge")
    gx = (
        -p[:-2, :-2] + p[:-2, 2:]
        - 2.0 * p[1:-1, :-2] + 2.0 * p[1:-1, 2:]
        - p[2:, :-2] + p[2:, 2:]
    )
    gy = (
        -p[:-2, :-2] - 2.0 * p[:-2, 1:-1] - p[:-2, 2:]
        + p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]
    )
    return np.hypot(gx, gy)


def infer_state_from_filename(path: Path) -> str:
    stem = path.stem.lower()
    for st in CHARACTER_STATES:
        if st in stem:
            return st
    return "idle"


def remove_background_auto(
    img: Image.Image,
    color_tolerance: float = 24.0,
    feather_edge: bool = True,
    use_rembg: bool = False,
) -> Image.Image:
    """Edge-aware Lab-space border flood-fill with Sobel stop, morphological cleanup, feather & defringe."""
    rgba = img.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.uint8).copy()
    alpha = arr[:, :, 3]

    # Preserve meaningful existing alpha (transparent borders or >=5% non-opaque pixels)
    border_alpha = np.concatenate([alpha[0, :], alpha[-1, :], alpha[:, 0], alpha[:, -1]])
    if float((border_alpha < 200).mean()) > 0.20 or float((alpha < 240).mean()) > 0.05:
        return rgba

    if use_rembg:
        rembg_out = _try_rembg(rgba)
        if rembg_out is not None:
            return rembg_out.convert("RGBA")

    h, w = arr.shape[:2]
    rgb = arr[:, :, :3].astype(np.float32)
    lab = _srgb_to_lab(rgb)
    grad = _sobel_magnitude(lab[:, :, 0])

    # Estimate background color(s) from 4 edge/corner medians in Lab + RGB
    border_lab = np.concatenate([lab[0, :, :], lab[-1, :, :], lab[:, 0, :], lab[:, -1, :]], axis=0)
    border_rgb = np.concatenate([rgb[0, :, :], rgb[-1, :, :], rgb[:, 0, :], rgb[:, -1, :]], axis=0)
    bg_lab_median = np.median(border_lab, axis=0)
    bg_rgb_median = np.median(border_rgb, axis=0)

    # Also keep corner medians to handle soft multi-tone gradient backgrounds
    ch = max(1, min(8, h // 8))
    cw = max(1, min(8, w // 8))
    refs_lab = [
        bg_lab_median,
        np.median(lab[:ch, :cw, :].reshape(-1, 3), axis=0),
        np.median(lab[:ch, -cw:, :].reshape(-1, 3), axis=0),
        np.median(lab[-ch:, :cw, :].reshape(-1, 3), axis=0),
        np.median(lab[-ch:, -cw:, :].reshape(-1, 3), axis=0),
    ]
    dist_stack = [np.linalg.norm(lab - ref, axis=2) for ref in refs_lab]
    min_dist = np.min(np.stack(dist_stack, axis=0), axis=0)

    # Adaptive gradient stop threshold so sharp outlines block flood-fill
    grad_stop = max(38.0, float(np.percentile(grad, 88)) * 0.85)
    step_tol = 6.5
    max_grad_dist = color_tolerance * 2.2

    visited = np.zeros((h, w), dtype=bool)
    queue: deque[tuple[int, int]] = deque()

    for x in range(w):
        for y in (0, h - 1):
            if min_dist[y, x] <= color_tolerance and not visited[y, x]:
                visited[y, x] = True
                queue.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if min_dist[y, x] <= color_tolerance and not visited[y, x]:
                visited[y, x] = True
                queue.append((y, x))

    while queue:
        cy, cx = queue.popleft()
        cur_lab = lab[cy, cx]
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if not (0 <= ny < h and 0 <= nx < w) or visited[ny, nx]:
                continue
            d_bg = min_dist[ny, nx]
            if d_bg <= color_tolerance:
                visited[ny, nx] = True
                queue.append((ny, nx))
            elif d_bg <= max_grad_dist and grad[ny, nx] <= grad_stop:
                step_d = float(np.linalg.norm(lab[ny, nx] - cur_lab))
                if step_d <= step_tol:
                    visited[ny, nx] = True
                    queue.append((ny, nx))

    # Morphological cleanup: remove isolated 1px foreground specks in background
    fg = ~visited
    pad_fg = np.pad(fg, 1, mode="constant", constant_values=False)
    nbr_fg = (
        pad_fg[:-2, 1:-1].astype(np.int32)
        + pad_fg[2:, 1:-1].astype(np.int32)
        + pad_fg[1:-1, :-2].astype(np.int32)
        + pad_fg[1:-1, 2:].astype(np.int32)
    )
    fg = fg & (nbr_fg >= 1)
    visited = ~fg

    arr[visited, 3] = 0

    if feather_edge:
        pad_v = np.pad(visited, 1, mode="constant", constant_values=False)
        adjacent = (pad_v[:-2, 1:-1] | pad_v[2:, 1:-1] | pad_v[1:-1, :-2] | pad_v[1:-1, 2:]) & (~visited)
        # 1-2px feathered alpha edge + color decontamination (defringe white halo)
        edge_ratio = np.clip(min_dist[adjacent] / max(1.0, color_tolerance * 1.35), 0.35, 1.0)
        new_a = np.clip(edge_ratio * 255.0, 70.0, 255.0)
        arr[adjacent, 3] = np.minimum(arr[adjacent, 3], new_a.astype(np.uint8))

        # Decontaminate RGB toward foreground color (remove background color bleed on edge pixels)
        a_norm = (arr[adjacent, 3].astype(np.float32) / 255.0)[:, None]
        adj_rgb = rgb[adjacent]
        defringed = (adj_rgb - (1.0 - a_norm) * bg_rgb_median[None, :]) / np.maximum(a_norm, 0.25)
        arr[adjacent, :3] = np.clip(defringed, 0.0, 255.0).astype(np.uint8)

    return Image.fromarray(arr, mode="RGBA")


def _compute_tight_bbox(img: Image.Image, padding_px: int = 4) -> tuple[int, int, int, int]:
    bbox = img.getbbox()
    w, h = img.size
    if bbox is None:
        return (0, 0, w, h)
    x0, y0, x1, y1 = bbox
    return (
        max(0, x0 - padding_px),
        max(0, y0 - padding_px),
        min(w, x1 + padding_px),
        min(h, y1 + padding_px),
    )


def crop_and_downscale_with_bbox(
    img: Image.Image,
    bbox: tuple[int, int, int, int],
    max_w: int,
    max_h: int,
) -> Image.Image:
    """Crop to shared bbox across character states and downscale uniformly to max 2x display size."""
    cropped = img.convert("RGBA").crop(bbox)
    cw, ch = cropped.size
    if cw <= max_w and ch <= max_h:
        return cropped
    scale = min(max_w / float(cw), max_h / float(ch))
    nw = max(1, int(round(cw * scale)))
    nh = max(1, int(round(ch * scale)))
    return cropped.resize((nw, nh), Image.Resampling.LANCZOS)


def tight_crop_and_square(img: Image.Image, target_size: int = 128, padding_px: int = 4) -> Image.Image:
    """Backward-compatible helper: tight-crop to non-transparent bbox onto square RGBA canvas."""
    rgba = img.convert("RGBA")
    bbox = rgba.getbbox()
    if bbox is None:
        return rgba.resize((target_size, target_size), Image.Resampling.LANCZOS)
    cropped = rgba.crop(bbox)
    cw, ch = cropped.size
    inner = max(16, target_size - padding_px * 2)
    scale = min(inner / float(cw), inner / float(ch))
    nw = max(1, int(round(cw * scale)))
    nh = max(1, int(round(ch * scale)))
    resized = cropped.resize((nw, nh), Image.Resampling.LANCZOS)
    out = Image.new("RGBA", (target_size, target_size), (0, 0, 0, 0))
    ox = (target_size - nw) // 2
    oy = target_size - padding_px - nh
    out.paste(resized, (ox, max(0, oy)), resized)
    return out


def import_character_sprites(
    files_by_state: Mapping[str, Path],
    character_id: str = "yuki",
    *,
    output_dir: Path | None = None,
    use_rembg: bool = False,
    padding_px: int = 4,
) -> dict[str, Path]:
    """Import 1 or more state PNGs for a character using a SHARED bounding box & baseline."""
    if not files_by_state:
        return {}
    spec = get_character_spec(character_id)
    max_w = spec.footprint[0] * 2
    max_h = spec.footprint[1] * 2

    dest_dir = output_dir or (AppPaths.from_root().custom_sprites_dir / character_id)
    dest_dir.mkdir(parents=True, exist_ok=True)

    matted_map: dict[str, Image.Image] = {}
    bboxes: list[tuple[int, int, int, int]] = []
    sizes: set[tuple[int, int]] = set()

    for state, src in files_by_state.items():
        if not src.exists():
            raise FileNotFoundError(f"Sprite file not found: {src}")
        raw = Image.open(src)
        matted = remove_background_auto(raw, use_rembg=use_rembg)
        matted_map[state] = matted
        sizes.add(matted.size)
        bboxes.append(_compute_tight_bbox(matted, padding_px=padding_px))

    if len(sizes) == 1:
        # Identical source dimensions -> exact shared bounding box & baseline
        shared_bbox = (
            min(b[0] for b in bboxes),
            min(b[1] for b in bboxes),
            max(b[2] for b in bboxes),
            max(b[3] for b in bboxes),
        )
        out_paths: dict[str, Path] = {}
        for state, matted in matted_map.items():
            final = crop_and_downscale_with_bbox(matted, shared_bbox, max_w, max_h)
            out_path = dest_dir / f"{state}.png"
            final.save(out_path, format="PNG")
            out_paths[state] = out_path
        return out_paths

    # Varying source dimensions -> tight crop each and align to shared bottom-center canvas
    cropped_list: dict[str, Image.Image] = {}
    max_cw = 1
    max_ch = 1
    for state, matted in matted_map.items():
        bb = _compute_tight_bbox(matted, padding_px=padding_px)
        cr = matted.crop(bb)
        cropped_list[state] = cr
        max_cw = max(max_cw, cr.width)
        max_ch = max(max_ch, cr.height)

    out_paths = {}
    for state, cr in cropped_list.items():
        canvas = Image.new("RGBA", (max_cw, max_ch), (0, 0, 0, 0))
        ox = (max_cw - cr.width) // 2
        oy = max_ch - cr.height  # Shared bottom baseline
        canvas.paste(cr, (ox, oy), cr)
        final = crop_and_downscale_with_bbox(canvas, (0, 0, max_cw, max_ch), max_w, max_h)
        out_path = dest_dir / f"{state}.png"
        final.save(out_path, format="PNG")
        out_paths[state] = out_path
    return out_paths


def import_custom_sprite(
    source_path: Path,
    sprite_name: str = "yuki",
    state: str = "idle",
    output_dir: Path | None = None,
    target_size: int | None = None,
    use_rembg: bool = False,
) -> Path:
    """1-click sprite import for a single state PNG."""
    if target_size is not None:
        if not source_path.exists():
            raise FileNotFoundError(f"Sprite file not found: {source_path}")
        dest_dir = output_dir or (AppPaths.from_root().custom_sprites_dir / sprite_name)
        dest_dir.mkdir(parents=True, exist_ok=True)
        matted = remove_background_auto(Image.open(source_path), use_rembg=use_rembg)
        final = tight_crop_and_square(matted, target_size=target_size)
        out_path = dest_dir / f"{state}.png"
        final.save(out_path, format="PNG")
        return out_path

    res = import_character_sprites(
        {state: source_path},
        character_id=sprite_name,
        output_dir=output_dir,
        use_rembg=use_rembg,
    )
    return res[state]


class _ImportSignals(QObject):
    finished = Signal(dict)
    failed = Signal(str)


class SpriteImportWorker(QRunnable):
    """QThreadPool worker for non-blocking 1-click PNG background removal & import."""

    def __init__(
        self,
        files_by_state: Mapping[str, Path],
        character_id: str,
        *,
        output_dir: Path | None = None,
        use_rembg: bool = False,
    ) -> None:
        super().__init__()
        self.files_by_state = dict(files_by_state)
        self.character_id = character_id
        self.output_dir = output_dir
        self.use_rembg = use_rembg
        self.signals = _ImportSignals()

    def run(self) -> None:
        try:
            res = import_character_sprites(
                self.files_by_state,
                character_id=self.character_id,
                output_dir=self.output_dir,
                use_rembg=self.use_rembg,
            )
            self.signals.finished.emit({k: str(v) for k, v in res.items()})
        except Exception as exc:
            self.signals.failed.emit(str(exc))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Yuki Desktop 1-Click Sprite Importer")
    parser.add_argument("--character", required=True, help="Character ID (yuki, yuki_mini, aqua_slime, cosmic_slime)")
    parser.add_argument("--state", action="append", default=[], help="Expression state (e.g. idle, happy, speaking)")
    parser.add_argument("--file", action="append", required=True, help="Input PNG/JPG path")
    parser.add_argument("--rembg", action="store_true", help="Use optional AI matting (rembg) if installed")
    args = parser.parse_args(argv)

    mapping: dict[str, Path] = {}
    for idx, fstr in enumerate(args.file):
        p = Path(fstr)
        st = args.state[idx] if idx < len(args.state) else infer_state_from_filename(p)
        mapping[st] = p

    out = import_character_sprites(mapping, character_id=args.character, use_rembg=args.rembg)
    for st, op in out.items():
        print(f"IMPORTED {args.character}/{st} -> {op}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
