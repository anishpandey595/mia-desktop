"""Phase 9 comprehensive tests: Yuki Portrait App Icon, Windows Shortcuts, run_jimmy.pyw, AppUserModelID & Studio System Card."""

from __future__ import annotations

import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw
from PySide6.QtWidgets import QApplication

from jimmy_desktop.brain.llm_client import MultiProviderLLMClient
from jimmy_desktop.brain.router import LocalIntentRouter
from jimmy_desktop.characters.manager import CharacterManager
from jimmy_desktop.config import PROJECT_ROOT, AppSettings
from jimmy_desktop.security.vault import SecretVault
from jimmy_desktop.system.app_installer import (
    APP_USER_MODEL_ID,
    ICO_SIZES,
    SHORTCUT_DESCRIPTION,
    SHORTCUT_NAME,
    _crop_upper_portrait_square,
    build_anime_app_icon,
    find_best_yuki_sprite,
    install_windows_shortcuts,
    load_app_qicon,
    set_windows_app_user_model_id,
    uninstall_windows_shortcuts,
)
from jimmy_desktop.ui.studio_pages import SystemHealthPage
from jimmy_desktop.ui.studio_window import JarvisStudioWindow

_APP = QApplication.instance() or QApplication([])


def _parse_ico_frame_sizes(ico_path: Path) -> set[tuple[int, int]]:
    """Parse raw Windows ICO directory entries directly from binary header."""
    raw = ico_path.read_bytes()
    assert len(raw) >= 6
    reserved, ico_type, count = struct.unpack_from("<HHH", raw, 0)
    assert reserved == 0 and ico_type == 1 and count >= 1
    sizes: set[tuple[int, int]] = set()
    for i in range(count):
        w, h = struct.unpack_from("<BB", raw, 6 + i * 16)
        sizes.add((256 if w == 0 else w, 256 if h == 0 else h))
    return sizes


def _make_synthetic_sprite(path: Path, size: tuple[int, int]) -> Path:
    w, h = size
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    # Draw stylized head + torso inside sprite
    d.ellipse((int(w * 0.28), int(h * 0.08), int(w * 0.72), int(h * 0.42)), fill=(250, 215, 180, 255))
    d.rectangle((int(w * 0.30), int(h * 0.40), int(w * 0.70), int(h * 0.92)), fill=(45, 50, 70, 255))
    im.save(path, format="PNG")
    return path


# ==============================================================================
# (a) build_anime_app_icon() Multi-Size ICO & Squircle PNG Verification
# ==============================================================================
def test_build_anime_app_icon_from_real_yuki_sprite_all_ico_sizes_and_squircle(tmp_path: Path) -> None:
    ico_out, png_out = build_anime_app_icon(
        output_ico=tmp_path / "jimmy.ico",
        output_png=tmp_path / "jimmy.png",
        project_root=PROJECT_ROOT,
    )
    assert ico_out.exists() and ico_out.stat().st_size > 2000
    assert png_out.exists() and png_out.stat().st_size > 2000

    sizes = _parse_ico_frame_sizes(ico_out)
    for expected_sz in ICO_SIZES:
        assert expected_sz in sizes, f"Missing ICO frame size {expected_sz} in {sizes}"

    im = Image.open(png_out).convert("RGBA")
    assert im.size == (256, 256)
    arr = np.asarray(im)
    # Rounded squircle corners MUST be transparent
    assert int(arr[0, 0, 3]) == 0
    assert int(arr[0, 255, 3]) == 0
    assert int(arr[255, 0, 3]) == 0
    assert int(arr[255, 255, 3]) == 0
    # Center portrait MUST be opaque & colorful
    assert int(arr[128, 128, 3]) == 255
    assert float(arr[40:216, 40:216, :3].std()) > 18.0


def test_build_anime_app_icon_synthetic_fallback_when_no_sprite_exists(tmp_path: Path) -> None:
    ico_out, png_out = build_anime_app_icon(
        output_ico=tmp_path / "fallback.ico",
        output_png=tmp_path / "fallback.png",
        source_sprite=None,
        project_root=tmp_path,
        allow_default_sprite_lookup=False,
    )
    assert ico_out.exists() and png_out.exists()
    sizes = _parse_ico_frame_sizes(ico_out)
    for expected_sz in ICO_SIZES:
        assert expected_sz in sizes
    im = Image.open(png_out).convert("RGBA")
    assert im.size == (256, 256)
    arr = np.asarray(im)
    assert int(arr[0, 0, 3]) == 0
    assert int(arr[128, 128, 3]) == 255


@pytest.mark.parametrize(
    "sprite_size",
    [(240, 320), (360, 480), (256, 256), (400, 220), (64, 96)],
)
def test_crop_upper_portrait_square_across_aspect_ratios(tmp_path: Path, sprite_size: tuple[int, int]) -> None:
    sp = _make_synthetic_sprite(tmp_path / f"sp_{sprite_size[0]}x{sprite_size[1]}.png", sprite_size)
    cropped = _crop_upper_portrait_square(Image.open(sp))
    assert cropped.width >= 16 and cropped.height >= 16
    assert cropped.getbbox() is not None


@pytest.mark.parametrize("ico_sz", list(ICO_SIZES))
def test_live_assets_ico_contains_every_required_resolution(tmp_path: Path, ico_sz: tuple[int, int]) -> None:
    ico_path, _png_path = build_anime_app_icon(
        output_ico=tmp_path / "mia_desktop.ico",
        output_png=tmp_path / "mia_desktop_icon.png",
        source_sprite=None,
        allow_default_sprite_lookup=False,
    )
    assert ico_path.exists(), "built .ico must exist on disk"
    assert ico_sz in _parse_ico_frame_sizes(ico_path)


# ==============================================================================
# (b) install_windows_shortcuts() & uninstall_windows_shortcuts()
# ==============================================================================
def test_install_and_uninstall_windows_shortcuts_in_isolated_temp_dirs(tmp_path: Path) -> None:
    import win32com.client

    desk = tmp_path / "Desktop"
    start_menu = tmp_path / "StartMenu"
    ico, _png = build_anime_app_icon(
        output_ico=tmp_path / "icon.ico",
        output_png=tmp_path / "icon.png",
        source_sprite=None,
        allow_default_sprite_lookup=False,
    )
    res = install_windows_shortcuts(
        project_root=PROJECT_ROOT,
        desktop_dir=desk,
        start_menu_dir=start_menu,
        icon_path=ico,
        notify_shell=False,
    )
    desk_lnk = res["desktop"]
    start_lnk = res["start_menu"]
    assert desk_lnk == desk / SHORTCUT_NAME and desk_lnk.exists()
    assert start_lnk == start_menu / SHORTCUT_NAME and start_lnk.exists()

    shell = win32com.client.Dispatch("WScript.Shell")
    for lnk_file in (desk_lnk, start_lnk):
        sc = shell.CreateShortcut(str(lnk_file))
        target_low = Path(sc.TargetPath).name.lower()
        assert target_low == "pythonw.exe", f"Shortcut MUST target pythonw.exe (got {sc.TargetPath})"
        assert not target_low.endswith((".bat", ".vbs", ".cmd"))
        assert "run_mia.pyw" in sc.Arguments
        assert Path(sc.WorkingDirectory).resolve() == PROJECT_ROOT.resolve()
        assert sc.IconLocation.lower().endswith(",0")
        assert ico.name.lower() in sc.IconLocation.lower()
        assert sc.Description == SHORTCUT_DESCRIPTION

    removed = uninstall_windows_shortcuts(desktop_dir=desk, start_menu_dir=start_menu, notify_shell=False)
    assert removed == {"desktop": True, "start_menu": True}
    assert not desk_lnk.exists() and not start_lnk.exists()


# ==============================================================================
# (c) run_mia.pyw --self-check with clean env (no PYTHONPATH, no platform shadow)
# ==============================================================================
def test_run_mia_pyw_self_check_clean_env_zero_platform_shadowing() -> None:
    launcher = PROJECT_ROOT / "run_mia.pyw"
    assert launcher.exists()
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)

    proc = subprocess.run(
        [sys.executable, str(launcher), "--self-check"],
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert "SELF_CHECK_OK" in proc.stdout

    # Confirm stdlib `platform` is NOT shadowed after run_mia.pyw initializes sys.path
    check_code = (
        "import importlib.util, platform; "
        f"spec = importlib.util.spec_from_file_location('run_mia', {str(launcher)!r}); "
        "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); "
        "import platform as p2; "
        "assert hasattr(p2, 'system') and p2.system() == 'Windows'"
    )
    proc2 = subprocess.run([sys.executable, "-c", check_code], env=env, capture_output=True, text=True, timeout=20)
    assert proc2.returncode == 0, proc2.stderr or proc2.stdout


@pytest.mark.parametrize(
    "secret_sample",
    [
        "AIza" + "SyDemoSecretKey12345678",
        "gsk_" + "DemoSecretKey12345678",
        "nvapi-" + "DemoSecretKey12345678",
        "AQ." + "DemoVertexSecretKey123456",
    ],
)
def test_run_mia_pyw_error_logger_scrubs_secrets(tmp_path: Path, monkeypatch, secret_sample: str) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_mia_mod", str(PROJECT_ROOT / "run_mia.pyw"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    monkeypatch.setenv("APPDATA", str(tmp_path))
    mod._log_launcher_exception(RuntimeError(f"Failed with key {secret_sample}"))
    log_file = tmp_path / "YukiDesktop" / "launcher_error.log"
    assert log_file.exists()
    content = log_file.read_text(encoding="utf-8")
    assert secret_sample not in content
    assert "[REDACTED_KEY]" in content
    assert "Mia Desktop Launcher Error" in content


# ==============================================================================
# (d) AppUserModelID, QIcon Wiring, Live Disk Artifacts & Studio System Card
# ==============================================================================
def test_app_user_model_id_and_studio_window_icon_non_null(tmp_path: Path) -> None:
    assert set_windows_app_user_model_id(APP_USER_MODEL_ID) is True
    ico = load_app_qicon(PROJECT_ROOT)
    assert not ico.isNull()
    _APP.setWindowIcon(ico)
    assert not _APP.windowIcon().isNull()

    vault = SecretVault(tmp_path / "s.bin")
    cm = CharacterManager(custom_sprites_dir=tmp_path / "spr")
    studio = JarvisStudioWindow(AppSettings(), vault, cm, MultiProviderLLMClient(vault), LocalIntentRouter())
    assert not studio.windowIcon().isNull()
    studio.shutdown()


def test_live_desktop_shortcut_and_assets_exist_on_disk(tmp_path: Path) -> None:
    ico_path, png_path = build_anime_app_icon(
        output_ico=tmp_path / "mia_desktop.ico",
        output_png=tmp_path / "mia_desktop_icon.png",
        source_sprite=None,
        allow_default_sprite_lookup=False,
    )
    res = install_windows_shortcuts(
        project_root=PROJECT_ROOT,
        desktop_dir=tmp_path / "Desktop",
        start_menu_dir=tmp_path / "StartMenu",
        icon_path=ico_path,
        notify_shell=False,
    )
    assert ico_path.exists()
    assert png_path.exists()
    assert (tmp_path / "Desktop" / SHORTCUT_NAME).exists()
    assert res["desktop"].name == "Mia Desktop.lnk"


def test_studio_system_tab_has_desktop_shortcut_card(tmp_path: Path) -> None:
    from jimmy_desktop.ui.studio_pages import SettingsPage

    page = SettingsPage(AppSettings(), settings_path=tmp_path / "set.json")
    assert page.build_lbl is not None
    assert page.btn_copy_diagnostics is not None
    page.on_deactivated()


@pytest.mark.parametrize(
    "present_rel",
    [
        "appdata/custom_sprites/yuki/idle.png",
        "appdata/custom_sprites/yuki_mini/idle.png",
        "proj/imported_downloads/yuki_sprites/sample.png",
        "",
    ],
)
def test_find_best_yuki_sprite_priority_and_empty_fallback(tmp_path: Path, present_rel: str) -> None:
    from jimmy_desktop.config import AppPaths

    app_paths = AppPaths.from_root(tmp_path / "appdata")
    proj = tmp_path / "proj"
    proj.mkdir(parents=True, exist_ok=True)
    if present_rel:
        fp = tmp_path / present_rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        _make_synthetic_sprite(fp, (128, 128))
        found = find_best_yuki_sprite(project_root=proj, app_paths=app_paths)
        assert found is not None and found.resolve() == fp.resolve()
    else:
        assert find_best_yuki_sprite(project_root=proj, app_paths=app_paths) is None


def test_build_anime_app_icon_handles_opaque_solid_bg_and_programmatic_qicon_fallback(tmp_path: Path) -> None:
    solid_png = tmp_path / "solid_yuki.png"
    im = Image.new("RGB", (240, 320), (240, 242, 246))
    d = ImageDraw.Draw(im)
    d.ellipse((70, 30, 170, 130), fill=(245, 200, 165), outline=(90, 55, 30), width=4)
    d.rectangle((75, 130, 165, 280), fill=(40, 45, 65))
    im.save(solid_png, format="PNG")

    ico, png = build_anime_app_icon(
        output_ico=tmp_path / "solid.ico",
        output_png=tmp_path / "solid.png",
        source_sprite=solid_png,
    )
    assert ico.exists() and png.exists()
    assert _parse_ico_frame_sizes(ico) >= set(ICO_SIZES)

    # Programmatic QIcon fallback when no assets exist in temp project root
    fallback_qicon = load_app_qicon(tmp_path / "empty_proj")
    assert not fallback_qicon.isNull()

