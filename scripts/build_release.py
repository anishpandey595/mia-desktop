"""Prepare optimized release assets (build/assets_opt/yuki/) and optionally invoke PyInstaller.

NEVER modifies `assets/yuki/` in place: all sprite resizing writes strictly to `build/assets_opt/yuki/`.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SRC_ASSETS = REPO_ROOT / "assets" / "yuki"
DEFAULT_DST_ASSETS = REPO_ROOT / "build" / "assets_opt" / "yuki"
DEFAULT_SPEC = REPO_ROOT / "packaging" / "mia.spec"

DROPPED_FILENAMES: frozenset[str] = frozenset(
    {
        "_debug_preview.png",
        "_engine_verify.png",
    }
)


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def prepare_optimized_assets(
    src_dir: Path = DEFAULT_SRC_ASSETS,
    dst_dir: Path = DEFAULT_DST_ASSETS,
    *,
    max_height: int = 768,
) -> dict[str, float | int]:
    """Copy `assets/yuki/` into `build/assets_opt/yuki/`, resizing PNGs to max `max_height` px preserving alpha."""
    src = Path(src_dir).resolve()
    dst = Path(dst_dir).resolve()
    if not src.is_dir():
        raise FileNotFoundError(f"Source sprite directory not found: {src}")
    if src == dst or src in dst.parents:
        raise ValueError("Destination must never overwrite source assets/yuki/.")

    before_bytes = _dir_size_bytes(src)
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)

    cap_h = max(64, int(max_height))
    png_count = 0
    resized_count = 0
    dropped_count = 0

    for item in sorted(src.rglob("*")):
        rel = item.relative_to(src)
        if item.is_dir():
            (dst / rel).mkdir(parents=True, exist_ok=True)
            continue
        if item.name.lower() in DROPPED_FILENAMES:
            dropped_count += 1
            continue
        out_file = dst / rel
        out_file.parent.mkdir(parents=True, exist_ok=True)

        if item.suffix.lower() == ".png":
            png_count += 1
            with Image.open(item) as im:
                rgba = im.convert("RGBA")
                w, h = rgba.size
                if h > cap_h:
                    scale = cap_h / float(h)
                    new_w = max(1, int(round(w * scale)))
                    rgba = rgba.resize((new_w, cap_h), Image.Resampling.LANCZOS)
                    resized_count += 1
                rgba.save(out_file, format="PNG", optimize=True)
        else:
            shutil.copy2(item, out_file)

    after_bytes = _dir_size_bytes(dst)
    before_mb = before_bytes / (1024.0 * 1024.0)
    after_mb = after_bytes / (1024.0 * 1024.0)
    saved_pct = ((before_bytes - after_bytes) / float(before_bytes) * 100.0) if before_bytes > 0 else 0.0

    return {
        "before_bytes": before_bytes,
        "after_bytes": after_bytes,
        "before_mb": round(before_mb, 2),
        "after_mb": round(after_mb, 2),
        "saved_pct": round(saved_pct, 1),
        "png_count": png_count,
        "resized_count": resized_count,
        "dropped_count": dropped_count,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mia Desktop lightweight release asset optimizer & packager")
    parser.add_argument("--prepare-only", action="store_true", help="Only build build/assets_opt/yuki/ without running PyInstaller")
    parser.add_argument("--max-height", type=int, default=768, help="Max PNG sprite height in px (default 768)")
    parser.add_argument("--src", type=Path, default=DEFAULT_SRC_ASSETS)
    parser.add_argument("--dst", type=Path, default=DEFAULT_DST_ASSETS)
    args = parser.parse_args(argv)

    rep = prepare_optimized_assets(args.src, args.dst, max_height=args.max_height)
    print(
        f"ASSETS_OPT_OK | before={rep['before_mb']:.2f} MB | after={rep['after_mb']:.2f} MB | "
        f"saved={rep['saved_pct']:.1f}% | pngs={rep['png_count']} (resized={rep['resized_count']}, dropped={rep['dropped_count']})"
    )

    if args.prepare_only:
        return 0

    if not DEFAULT_SPEC.is_file():
        print(f"ERROR: PyInstaller spec not found at {DEFAULT_SPEC}", file=sys.stderr)
        return 1
    proc = subprocess.run([sys.executable, "-m", "PyInstaller", "--clean", "-y", str(DEFAULT_SPEC)], check=False)
    return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
