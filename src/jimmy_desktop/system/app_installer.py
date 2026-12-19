"""Windows 10 Desktop App Icon Builder (Yuki Anime Portrait Squircle) & Zero-Console Shortcut Installer."""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFilter

from jimmy_desktop.config import PROJECT_ROOT, AppPaths

APP_USER_MODEL_ID = "MiaDesktop.Companion.App"
SHORTCUT_NAME = "Jimmy Desktop.lnk"
SHORTCUT_DESCRIPTION = "Yuki Desktop — AI Companion & Yuki Studio"
ICO_SIZES: tuple[tuple[int, int], ...] = (
    (16, 16),
    (24, 24),
    (32, 32),
    (48, 48),
    (64, 64),
    (128, 128),
    (256, 256),
)


def set_windows_app_user_model_id(app_id: str = APP_USER_MODEL_ID) -> bool:
    """Bind process to explicit Windows AppUserModelID so Taskbar/Alt+Tab show the Jimmy anime icon."""
    if sys.platform != "win32":
        return False
    try:
        shell32 = ctypes.windll.shell32
        rc = shell32.SetCurrentProcessExplicitAppUserModelID(str(app_id))
        return int(rc) == 0
    except Exception:
        return False


def notify_windows_shell_icon_refresh() -> bool:
    """Ask Windows Explorer to refresh Desktop/Start Menu shortcut icons immediately."""
    if sys.platform != "win32":
        return False
    try:
        # SHCNE_ASSOCCHANGED = 0x08000000, SHCNF_IDLIST = 0x0000
        ctypes.windll.shell32.SHChangeNotify(0x08000000, 0x0000, None, None)
        return True
    except Exception:
        return False


def find_best_yuki_sprite(
    *,
    project_root: Path | None = None,
    app_paths: AppPaths | None = None,
) -> Path | None:
    """Locate Yuki's best available PNG sprite for tight upper-portrait icon cropping."""
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    paths = app_paths or AppPaths.from_root()

    candidates: list[Path] = [
        paths.custom_sprites_dir / "yuki" / "idle.png",
        paths.custom_sprites_dir / "yuki_mini" / "idle.png",
        root / "imported_downloads" / "yuki_sprites" / "Gemini_Generated_Image_19e8f1feeba96f81 (1).png",
        root / "imported_downloads" / "yuki_sprites" / "Gemini_Generated_Image_19e8f1feeba96f81.png",
        root / "characters" / "yuki" / "idle.png",
    ]
    for p in candidates:
        if p.exists() and p.is_file():
            return p

    yuki_dl = root / "imported_downloads" / "yuki_sprites"
    if yuki_dl.exists() and yuki_dl.is_dir():
        pngs = sorted(yuki_dl.glob("*.png"))
        if pngs:
            return pngs[0]
    return None


def _draw_dark_glass_squircle_bg(size: int = 512, radius: int = 112) -> tuple[Image.Image, Image.Image]:
    """Create a 512x512 Apple-style dark-glass rounded squircle background + alpha mask."""
    mask = Image.new("L", (size, size), 0)
    md = ImageDraw.Draw(mask)
    md.rounded_rectangle((12, 12, size - 13, size - 13), radius=radius, fill=255)

    # Smooth vertical dark slate-indigo gradient
    bg = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    grad = Image.new("RGBA", (1, size))
    for y in range(size):
        t = y / float(max(1, size - 1))
        r = int(round(18 + 14 * t))
        g = int(round(22 + 12 * t))
        b = int(round(36 + 22 * t))
        grad.putpixel((0, y), (r, g, b, 255))
    grad_full = grad.resize((size, size), Image.Resampling.BILINEAR)

    # Subtle cyan/violet ambient glow behind Yuki's head
    glow = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.ellipse((size * 0.14, size * 0.08, size * 0.86, size * 0.78), fill=(90, 200, 250, 52))
    gd.ellipse((size * 0.30, size * 0.34, size * 0.94, size * 0.96), fill=(175, 82, 222, 42))
    glow = glow.filter(ImageFilter.GaussianBlur(radius=46))
    composed = Image.alpha_composite(grad_full, glow)

    bg.paste(composed, (0, 0), mask)
    return bg, mask


def _crop_upper_portrait_square(sprite: Image.Image) -> Image.Image:
    """Tightly crop upper ~50% square around Yuki's face and fox ears from non-transparent bbox."""
    rgba = sprite.convert("RGBA")
    bbox = rgba.getbbox()
    if bbox is None:
        return rgba
    x0, y0, x1, y1 = bbox
    bw = max(1, x1 - x0)
    bh = max(1, y1 - y0)

    # Full-body anime sprites have head + fox ears in the upper ~42-50% of the figure
    aspect = bh / float(bw)
    if aspect >= 1.15:
        crop_side = int(round(min(bw * 0.96, bh * 0.46)))
        crop_side = max(32, crop_side)
        # Center horizontally on the upper torso/head region (avoid tail bias on one side)
        upper_slice = rgba.crop((x0, y0, x1, y0 + max(16, int(round(bh * 0.42)))))
        ub = upper_slice.getbbox()
        if ub is not None:
            cx = x0 + (ub[0] + ub[2]) / 2.0
        else:
            cx = (x0 + x1) / 2.0
        top = max(0, y0 - int(round(crop_side * 0.04)))
    else:
        crop_side = int(round(min(bw, bh) * 0.86))
        cx = (x0 + x1) / 2.0
        top = max(0, y0 - int(round(crop_side * 0.03)))

    left = int(round(cx - crop_side / 2.0))
    left = max(0, min(rgba.width - crop_side, left))
    top = max(0, min(rgba.height - crop_side, top))
    right = min(rgba.width, left + crop_side)
    bottom = min(rgba.height, top + crop_side)
    return rgba.crop((left, top, right, bottom))


def _render_fallback_yuki_portrait(size: int = 460) -> Image.Image:
    """Stylized clean anime fox-ear Yuki portrait fallback when no sprite PNG exists on disk."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    s = size / 512.0

    # Fox ears
    d.polygon([(122 * s, 210 * s), (105 * s, 56 * s), (218 * s, 146 * s)], fill=(242, 201, 134, 255), outline=(107, 68, 35, 255))
    d.polygon([(136 * s, 188 * s), (126 * s, 96 * s), (194 * s, 152 * s)], fill=(255, 241, 223, 255))
    d.polygon([(390 * s, 210 * s), (407 * s, 56 * s), (294 * s, 146 * s)], fill=(242, 201, 134, 255), outline=(107, 68, 35, 255))
    d.polygon([(376 * s, 188 * s), (386 * s, 96 * s), (318 * s, 152 * s)], fill=(255, 241, 223, 255))

    # Hair & face
    d.ellipse((106 * s, 128 * s, 406 * s, 434 * s), fill=(238, 194, 124, 255), outline=(107, 68, 35, 255), width=max(2, int(6 * s)))
    d.ellipse((134 * s, 166 * s, 378 * s, 412 * s), fill=(255, 233, 218, 255), outline=(138, 90, 68, 255), width=max(2, int(5 * s)))

    # Amber-orange eyes with specular dots
    for ex in (202 * s, 310 * s):
        d.ellipse((ex - 26 * s, 256 * s, ex + 26 * s, 316 * s), fill=(255, 255, 255, 255), outline=(59, 29, 20, 255), width=max(2, int(4 * s)))
        d.ellipse((ex - 17 * s, 266 * s, ex + 17 * s, 310 * s), fill=(238, 114, 34, 255))
        d.ellipse((ex - 8 * s, 278 * s, ex + 8 * s, 296 * s), fill=(58, 10, 10, 255))
        d.ellipse((ex - 13 * s, 269 * s, ex - 2 * s, 280 * s), fill=(255, 255, 255, 255))

    # Blush & happy smile
    d.ellipse((150 * s, 322 * s, 198 * s, 346 * s), fill=(255, 123, 156, 115))
    d.ellipse((314 * s, 322 * s, 362 * s, 346 * s), fill=(255, 123, 156, 115))
    d.arc((228 * s, 338 * s, 284 * s, 374 * s), start=15, end=165, fill=(124, 45, 18, 255), width=max(2, int(6 * s)))
    return img


def build_anime_app_icon(
    output_ico: Path | None = None,
    output_png: Path | None = None,
    *,
    source_sprite: Path | None = None,
    project_root: Path | None = None,
    app_paths: AppPaths | None = None,
    allow_default_sprite_lookup: bool = True,
) -> tuple[Path, Path]:
    """Build multi-resolution Yuki portrait .ico (16..256) and 256x256 .png inside a dark-glass squircle."""
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    ico_path = Path(output_ico) if output_ico is not None else (root / "assets" / "jimmy_desktop.ico")
    png_path = Path(output_png) if output_png is not None else (root / "assets" / "jimmy_desktop_icon.png")
    ico_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.parent.mkdir(parents=True, exist_ok=True)

    sprite_path = source_sprite
    if sprite_path is None and allow_default_sprite_lookup:
        sprite_path = find_best_yuki_sprite(project_root=root, app_paths=app_paths)

    size = 512
    radius = 112
    canvas, mask = _draw_dark_glass_squircle_bg(size=size, radius=radius)

    if sprite_path is not None and Path(sprite_path).exists():
        raw = Image.open(sprite_path).convert("RGBA")
        # If the image has an opaque solid background (e.g. direct from imported_downloads), remove it cleanly
        from jimmy_desktop.characters.sprite_importer import remove_background_auto

        matted = remove_background_auto(raw)
        portrait = _crop_upper_portrait_square(matted)
    else:
        portrait = _render_fallback_yuki_portrait(460)

    # Fit portrait cleanly inside the squircle (slight zoom so face & ears pop even at 32x32!)
    inner_box = int(round(size * 0.90))
    portrait_fit = portrait.resize((inner_box, inner_box), Image.Resampling.LANCZOS)
    layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    px = (size - inner_box) // 2
    py = int(round((size - inner_box) * 0.65))
    layer.paste(portrait_fit, (px, py), portrait_fit)

    # Clip portrait strictly inside squircle mask
    clipped = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    clipped.paste(layer, (0, 0), mask)
    final_512 = Image.alpha_composite(canvas, clipped)

    # Crisp specular cyan border (#5AC8FA) + subtle inner white rim
    rim = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    rd = ImageDraw.Draw(rim)
    rd.rounded_rectangle((14, 14, size - 15, size - 15), radius=radius - 2, outline=(90, 200, 250, 225), width=10)
    rd.rounded_rectangle((22, 22, size - 23, size - 23), radius=radius - 10, outline=(255, 255, 255, 64), width=3)
    final_512 = Image.alpha_composite(final_512, rim)

    # Export 256x256 PNG
    png_256 = final_512.resize((256, 256), Image.Resampling.LANCZOS)
    png_256.save(png_path, format="PNG")

    # Export multi-size Windows .ico (16, 24, 32, 48, 64, 128, 256)
    final_512.save(ico_path, format="ICO", sizes=list(ICO_SIZES))
    return ico_path, png_path


def _default_start_menu_programs_dir() -> Path:
    appdata = os.environ.get("APPDATA")
    if appdata:
        return Path(appdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs"
    return Path.home() / "AppData" / "Roaming" / "Microsoft" / "Windows" / "Start Menu" / "Programs"


def _create_lnk_shortcut(
    lnk_path: Path,
    *,
    target_path: Path,
    arguments: str,
    working_dir: Path,
    icon_location: str,
    description: str,
) -> Path:
    import win32com.client  # type: ignore[import-not-found]

    lnk_path.parent.mkdir(parents=True, exist_ok=True)
    shell = win32com.client.Dispatch("WScript.Shell")
    shortcut = shell.CreateShortcut(str(lnk_path))
    shortcut.TargetPath = str(target_path)
    shortcut.Arguments = arguments
    shortcut.WorkingDirectory = str(working_dir)
    shortcut.IconLocation = icon_location
    shortcut.Description = description
    shortcut.Save()
    return lnk_path


def install_windows_shortcuts(
    *,
    project_root: Path | None = None,
    desktop_dir: Path | None = None,
    start_menu_dir: Path | None = None,
    icon_path: Path | None = None,
    pythonw_path: Path | None = None,
    launcher_path: Path | None = None,
    notify_shell: bool = True,
) -> dict[str, Path]:
    """Create Desktop & Start Menu .lnk shortcuts targeting .venv\\Scripts\\pythonw.exe + run_jimmy.pyw."""
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    pyw = Path(pythonw_path) if pythonw_path is not None else (root / ".venv" / "Scripts" / "pythonw.exe")
    if not pyw.exists():
        alt = Path(sys.executable).with_name("pythonw.exe")
        if alt.exists():
            pyw = alt
    launcher = Path(launcher_path) if launcher_path is not None else (root / "run_jimmy.pyw")

    ico = Path(icon_path) if icon_path is not None else (root / "assets" / "jimmy_desktop.ico")
    if not ico.exists():
        ico, _png = build_anime_app_icon(output_ico=ico, project_root=root)

    desk = Path(desktop_dir) if desktop_dir is not None else (Path.home() / "Desktop")
    start_menu = Path(start_menu_dir) if start_menu_dir is not None else _default_start_menu_programs_dir()

    args = f'"{launcher.resolve()}"'
    icon_loc = f"{ico.resolve()},0"
    desk_lnk = _create_lnk_shortcut(
        desk / SHORTCUT_NAME,
        target_path=pyw.resolve(),
        arguments=args,
        working_dir=root.resolve(),
        icon_location=icon_loc,
        description=SHORTCUT_DESCRIPTION,
    )
    start_lnk = _create_lnk_shortcut(
        start_menu / SHORTCUT_NAME,
        target_path=pyw.resolve(),
        arguments=args,
        working_dir=root.resolve(),
        icon_location=icon_loc,
        description=SHORTCUT_DESCRIPTION,
    )
    if notify_shell:
        notify_windows_shell_icon_refresh()

    return {
        "desktop": desk_lnk,
        "start_menu": start_lnk,
        "icon": ico,
        "target": pyw,
        "launcher": launcher,
    }


def uninstall_windows_shortcuts(
    *,
    desktop_dir: Path | None = None,
    start_menu_dir: Path | None = None,
    notify_shell: bool = True,
) -> dict[str, bool]:
    """Remove Desktop and Start Menu Jimmy Desktop .lnk shortcuts if present."""
    desk = (Path(desktop_dir) if desktop_dir is not None else (Path.home() / "Desktop")) / SHORTCUT_NAME
    start = (Path(start_menu_dir) if start_menu_dir is not None else _default_start_menu_programs_dir()) / SHORTCUT_NAME
    removed = {"desktop": False, "start_menu": False}
    for key, fp in (("desktop", desk), ("start_menu", start)):
        if fp.exists():
            fp.unlink(missing_ok=True)
            removed[key] = True
    if notify_shell and any(removed.values()):
        notify_windows_shell_icon_refresh()
    return removed


def load_app_qicon(project_root: Path | None = None):
    """Load assets/jimmy_desktop.ico (fallback .png, fallback programmatic badge) as a PySide6 QIcon."""
    from PySide6.QtCore import QRectF, Qt
    from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap

    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    for cand in (root / "assets" / "jimmy_desktop.ico", root / "assets" / "jimmy_desktop_icon.png"):
        if cand.exists():
            ico = QIcon(str(cand))
            if not ico.isNull():
                return ico

    pix = QPixmap(32, 32)
    pix.fill(QColor(0, 0, 0, 0))
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setBrush(QColor(20, 22, 32, 235))
    p.setPen(QColor(90, 200, 250, 255))
    p.drawEllipse(QRectF(2, 2, 28, 28))
    p.setBrush(QColor(90, 200, 250, 255))
    p.setPen(Qt.PenStyle.NoPen)
    p.drawEllipse(QRectF(10, 10, 12, 12))
    p.end()
    return QIcon(pix)


__all__ = [
    "APP_USER_MODEL_ID",
    "ICO_SIZES",
    "SHORTCUT_DESCRIPTION",
    "SHORTCUT_NAME",
    "build_anime_app_icon",
    "find_best_yuki_sprite",
    "install_windows_shortcuts",
    "load_app_qicon",
    "notify_windows_shell_icon_refresh",
    "set_windows_app_user_model_id",
    "uninstall_windows_shortcuts",
]
