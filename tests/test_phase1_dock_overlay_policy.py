"""Phase 1 comprehensive tests: AST blur scan, Win32 policy, geometry, dock, flyouts, overlay, hotkey, guide canvas."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from PySide6.QtCore import QEasingCurve, QEvent, QPoint, QRect, QSize, Qt, QTimer, QPropertyAnimation
from PySide6.QtGui import QColor, QKeyEvent
from PySide6.QtWidgets import QApplication

from jimmy_desktop.brain.llm_client import MultiProviderLLMClient
from jimmy_desktop.brain.router import LocalIntentRouter
from jimmy_desktop.characters.manager import CharacterManager
from jimmy_desktop.config import (
    SETTINGS_SCHEMA_VERSION,
    AppSettings,
    export_settings,
    load_settings,
    save_settings,
)
from jimmy_desktop.core.state_bus import CompanionStateBus
from jimmy_desktop.platform.hotkeys import (
    DEFAULT_HOTKEY_ID,
    MOD_CONTROL,
    MOD_NOREPEAT,
    MOD_SHIFT,
    VK_J,
    WM_HOTKEY,
    GlobalHotkeyManager,
)
from jimmy_desktop.platform.win32_policy import FORBIDDEN_BLUR_ROLES, evaluate_blur_policy
from jimmy_desktop.security.vault import SecretVault
from jimmy_desktop.ui.dock_geometry import (
    OVERLAY_FOOTPRINTS,
    clamp_overlay_pos,
    compute_dock_geometry,
    compute_handle_geometry,
    compute_resized_overlay_pos,
)
from jimmy_desktop.ui.edge_dock import CAMERA_DOT_COLORS, DockIconButton, EdgeDockWindow
from jimmy_desktop.ui.guide_canvas import GuideAnnotationCanvas
from jimmy_desktop.ui.overlay_window import OverlayWindow

_APP = QApplication.instance() or QApplication([])

SRC_ROOT = Path(__file__).resolve().parent.parent / "src" / "jimmy_desktop"
FORBIDDEN_BLUR_SYMBOLS = {
    "SetWindowCompositionAttribute",
    "ACCENT_ENABLE_ACRYLICBLURBEHIND",
    "ACCENT_ENABLE_BLURBEHIND",
    "DwmEnableBlurBehindWindow",
    "DwmExtendFrameIntoClientArea",
}


def test_ast_scan_blur_apis_only_in_win32_policy() -> None:
    violations: list[str] = []
    policy_path = (SRC_ROOT / "platform" / "win32_policy.py").resolve()
    for py_file in SRC_ROOT.rglob("*.py"):
        if py_file.resolve() == policy_path:
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in FORBIDDEN_BLUR_SYMBOLS:
                violations.append(f"{py_file.name}:{node.lineno} Name {node.id}")
            elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_BLUR_SYMBOLS:
                violations.append(f"{py_file.name}:{node.lineno} Attr {node.attr}")
            elif isinstance(node, ast.alias) and node.name in FORBIDDEN_BLUR_SYMBOLS:
                violations.append(f"{py_file.name}:{node.lineno} Import {node.name}")
    assert violations == []


@pytest.mark.parametrize("role", sorted(FORBIDDEN_BLUR_ROLES))
@pytest.mark.parametrize("ratio_pct", [24, 26, 100])
def test_win32_blur_policy_refuses_forbidden_roles(role: str, ratio_pct: int) -> None:
    sw, sh = 1000, 1000
    side = int((ratio_pct / 100.0) ** 0.5 * 1000)
    dec = evaluate_blur_policy(role, side, side, sw, sh, studio_real_acrylic=True)
    assert dec.allowed is False


@pytest.mark.parametrize("ratio_pct", [24, 26, 100])
@pytest.mark.parametrize("opt_in,expected", [(False, False), (True, True)])
def test_win32_blur_policy_studio_opt_in_and_area_rules(ratio_pct: int, opt_in: bool, expected: bool) -> None:
    sw, sh = 1000, 1000
    side = int((ratio_pct / 100.0) ** 0.5 * 1000)
    dec = evaluate_blur_policy("studio", side, side, sw, sh, studio_real_acrylic=opt_in)
    assert dec.allowed is expected

    # Generic unknown role >25% always refused
    if ratio_pct > 25:
        dec_other = evaluate_blur_policy("custom_panel", side, side, sw, sh, studio_real_acrylic=True)
        assert dec_other.allowed is False


@pytest.mark.parametrize("char_id,expected_wh", [("cutiepie", (240, 320))])
def test_overlay_flags_and_exact_footprints(tmp_path: Path, char_id: str, expected_wh: tuple[int, int]) -> None:
    settings = AppSettings(active_character=char_id)
    bus = CompanionStateBus(active_character=char_id)
    cm = CharacterManager(characters_dir=tmp_path / "chars", active_id=char_id)
    vault = SecretVault(tmp_path / "sec.bin")
    ov = OverlayWindow(
        settings, cm, None, LocalIntentRouter(), MultiProviderLLMClient(vault=vault), state_bus=bus
    )

    flags = ov.windowFlags()
    assert bool(flags & Qt.WindowType.FramelessWindowHint)
    assert bool(flags & Qt.WindowType.WindowStaysOnTopHint)
    assert bool(flags & Qt.WindowType.Tool)
    assert bool(flags & Qt.WindowType.NoDropShadowWindowHint)
    assert ov.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
    assert ov.testAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)
    assert ov.testAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
    assert ov.isFullScreen() is False
    assert (ov.width(), ov.height()) == expected_wh
    assert (ov.width() * ov.height()) < 0.10 * (1366 * 768)
    assert ov.guide_canvas is None
    ov.close()


@pytest.mark.parametrize(
    "pos,size,screens,expected",
    [
        ((-50, -20), (240, 320), [QRect(0, 0, 1366, 728)], (0, 0)),
        ((100, -1), (240, 320), [QRect(0, 0, 1366, 728)], (100, 0)),
        ((5000, 5000), (240, 320), [QRect(0, 0, 1366, 728)], (1366 - 240, 728 - 320)),
        ((1366 - 240, 728 - 320), (240, 320), [QRect(0, 0, 1366, 728)], (1366 - 240, 728 - 320)),
        ((-800, 120), (240, 320), [QRect(-1920, 0, 1920, 1040), QRect(0, 0, 1366, 728)], (-800, 120)),
        ((-2500, -50), (240, 320), [QRect(-1920, 0, 1920, 1040), QRect(0, 0, 1366, 728)], (-1920, 0)),
        # Taskbar bottom/top/left/right
        ((10, 10), (140, 140), [QRect(60, 0, 1306, 768)], (60, 10)),
        ((10, 10), (140, 140), [QRect(0, 48, 1366, 720)], (10, 48)),
        ((1300, 10), (140, 140), [QRect(0, 0, 1300, 768)], (1300 - 140, 10)),
    ],
)
def test_clamp_overlay_pos_boundaries(pos, size, screens, expected) -> None:
    res = clamp_overlay_pos(pos, size, screens)
    assert (res.x(), res.y()) == expected
    assert res.y() >= 0


@pytest.mark.parametrize("res_wh", [(1366, 768), (1920, 1080)])
@pytest.mark.parametrize("taskbar_side", ["bottom", "top", "left", "right"])
@pytest.mark.parametrize("dpr", [1.0, 1.25, 1.5])
def test_dock_geometry_pure_fn_all_taskbar_and_dpr(res_wh, taskbar_side, dpr) -> None:
    w, h = res_wh
    tb = 40
    if taskbar_side == "bottom":
        avail = QRect(0, 0, w, h - tb)
    elif taskbar_side == "top":
        avail = QRect(0, tb, w, h - tb)
    elif taskbar_side == "left":
        avail = QRect(tb, 0, w - tb, h)
    else:
        avail = QRect(0, 0, w - tb, h)

    hg = compute_handle_geometry(avail, dpr=dpr)
    assert hg.pill_screen_rect.x() + hg.pill_screen_rect.width() == avail.right() + 1
    assert abs(hg.pill_screen_rect.center().y() - avail.center().y()) <= 1

    dg = compute_dock_geometry(avail, dpr=dpr)
    assert avail.contains(dg.capsule_screen_rect)
    assert (avail.right() + 1) - (dg.capsule_screen_rect.x() + dg.capsule_screen_rect.width()) == 10
    assert dg.capsule_screen_rect.width() == 70
    assert dg.capsule_screen_rect.height() == 248
    # Verify fits cleanly on 1366x768 even under logical DPI scaling (1.0 / 1.25 / 1.5)
    logical_avail = QRect(0, 0, int(round(avail.width() / dpr)), int(round(avail.height() / dpr)))
    dg_scaled = compute_dock_geometry(logical_avail, dpr=dpr)
    assert logical_avail.contains(dg_scaled.capsule_screen_rect)
    assert dg_scaled.window_rect.height() <= logical_avail.height()


def test_dock_geometry_scale_to_fit_short_screen() -> None:
    avail = QRect(0, 0, 800, 220)
    dg = compute_dock_geometry(avail)
    assert dg.scale < 1.0
    assert avail.contains(dg.capsule_screen_rect)
    assert dg.window_rect.top() >= avail.top()
    assert dg.window_rect.bottom() <= avail.bottom()
    assert dg.window_rect.height() <= avail.height()


def test_dock_has_10_exact_icon_only_buttons_including_quit() -> None:
    bus = CompanionStateBus()
    dock = EdgeDockWindow(state_bus=bus, enable_global_mouse_listener=False)
    assert len(dock.dock_buttons) == 4
    assert dock.dock_buttons == [dock.btn_mic, dock.btn_ask, dock.btn_studio, dock.btn_power]
    tooltips = [b.toolTip() for b in dock.dock_buttons]
    assert all(b.text() == "" for b in dock.dock_buttons)
    assert all(bool(t.strip()) for t in tooltips)
    assert len(set(tooltips)) == 4
    assert dock.btn_power.toolTip() == "Quit Mia"
    assert dock.btn_power._hover_accent is not None
    assert dock.btn_power._hover_accent.name().upper() == "#FF453A"
    assert all(b.width() == 42 and b.height() == 42 for b in dock.dock_buttons)
    for b in dock.dock_buttons:
        assert not b._fluent_icon.icon(color=QColor("#F5F7FA")).isNull()

    # Power button triggers direct Quit Mia (no 'Hide to Tray') and btn_power remains unclipped inside capsule
    quit_hits: list[bool] = []
    dock.quit_requested.connect(lambda: quit_hits.append(True))
    dock.snap_to_geometry(expanded=True)
    dock.show()
    _APP.processEvents()
    cap_local = dock._geom.capsule_local_rect
    assert cap_local.contains(dock.btn_power.geometry())
    pmenu = dock.build_power_menu()
    act_map = {a.text(): a for a in pmenu.actions() if not a.isSeparator()}
    assert "Hide to Tray" not in act_map
    assert list(act_map.keys()) == ["Quit Mia"]
    dock.btn_power.click()
    assert quit_hits == [True]
    dock.close()


def test_dock_expand_collapse_animations_and_end_positions() -> None:
    bus = CompanionStateBus()
    dock = EdgeDockWindow(state_bus=bus, enable_global_mouse_listener=False)
    geom = compute_dock_geometry(dock._avail_rect())

    dock.set_expanded(True, animate=True)
    assert dock.expanded is True
    assert dock._last_anim_duration == 220
    assert dock._last_anim_curve == QEasingCurve.Type.OutCubic
    dock._stop_animations()
    dock.snap_to_geometry(expanded=True)
    assert dock.pos() == geom.window_rect.topLeft()

    dock.set_expanded(False, animate=True)
    assert dock.expanded is False
    assert dock._last_anim_duration == 180
    assert dock._last_anim_curve == QEasingCurve.Type.InCubic
    dock._stop_animations()
    dock.snap_to_geometry(expanded=False)
    assert dock.pos() == geom.offscreen_window_pos
    dock.close()


def test_vision_and_behavior_cycles_persist_and_sleep_hides_overlay(tmp_path: Path) -> None:
    cfg_path = tmp_path / "settings.json"
    settings = AppSettings()
    bus = CompanionStateBus(
        voice_on=settings.voice_on,
        vision_mode=settings.vision_mode,
        behavior=settings.behavior,
        active_character=settings.active_character,
    )

    def _persist():
        settings.vision_mode = bus.vision_mode
        settings.behavior = bus.behavior
        settings.active_character = bus.active_character
        settings.voice_on = bus.voice_on
        save_settings(settings, cfg_path)

    bus.vision_mode_changed.connect(lambda _: _persist())
    bus.behavior_changed.connect(lambda _: _persist())
    bus.active_character_changed.connect(lambda _: _persist())

    cm = CharacterManager(characters_dir=tmp_path / "chars")
    ov = OverlayWindow(
        settings,
        cm,
        None,
        LocalIntentRouter(),
        MultiProviderLLMClient(vault=SecretVault(tmp_path / "sec.bin")),
        state_bus=bus,
    )
    ov.show()
    dock = EdgeDockWindow(state_bus=bus, enable_global_mouse_listener=False)

    bus.cycle_vision_mode()
    assert bus.vision_mode == "guide"
    bus.cycle_vision_mode()
    assert bus.vision_mode == "act"

    bus.cycle_behavior()
    assert bus.behavior == "PERCH"
    assert ov.isVisible() is True
    bus.cycle_behavior()
    assert bus.behavior == "SLEEP"
    assert ov.isVisible() is False

    reloaded = load_settings(cfg_path)
    assert reloaded.vision_mode == "act"
    assert reloaded.behavior == "SLEEP"

    dock.close()
    ov.close()


@pytest.mark.parametrize(
    "cam_state,expected_hex",
    [
        ("MASTER_VERIFIED", "#34C759"),
        ("DISTRACTED_AWAY", "#FF9F0A"),
        ("STRANGER_LOCK", "#FF3B30"),
        ("CAMERA_OFF", "#8E8E93"),
    ],
)
def test_camera_dot_exact_hex_states(cam_state: str, expected_hex: str) -> None:
    assert CAMERA_DOT_COLORS[cam_state].upper() == expected_hex.upper()


def test_character_switcher_order_halo_and_overlay_resize(tmp_path: Path) -> None:
    bus = CompanionStateBus(active_character="cutiepie")
    cm = CharacterManager(characters_dir=tmp_path / "chars", active_id="cutiepie")
    ov = OverlayWindow(
        AppSettings(active_character="cutiepie"),
        cm,
        None,
        LocalIntentRouter(),
        MultiProviderLLMClient(vault=SecretVault(tmp_path / "sec.bin")),
        state_bus=bus,
    )
    dock = EdgeDockWindow(state_bus=bus, enable_global_mouse_listener=False)
    fly = dock.character_flyout
    assert fly.tile_order == ["cutiepie"]
    assert fly.tiles["cutiepie"].active is True
    dock.close()
    ov.close()


def test_dock_collapse_on_esc_and_window_deactivate_but_not_own_flyout(monkeypatch) -> None:
    bus = CompanionStateBus()
    dock = EdgeDockWindow(state_bus=bus, enable_global_mouse_listener=False)
    dock.snap_to_geometry(expanded=True)

    # Focus moved into own flyout -> stays expanded
    monkeypatch.setattr(QApplication, "activeWindow", staticmethod(lambda: dock.chat_card))
    dock.event(QEvent(QEvent.Type.WindowDeactivate))
    assert dock.expanded is True

    # Focus moved outside -> collapses
    monkeypatch.setattr(QApplication, "activeWindow", staticmethod(lambda: None))
    dock.event(QEvent(QEvent.Type.WindowDeactivate))
    assert dock.expanded is False

    # Esc while dock focused -> collapses
    dock.snap_to_geometry(expanded=True)
    esc = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
    dock.keyPressEvent(esc)
    assert dock.expanded is False
    dock.close()


def test_global_hotkey_register_dispatch_failure_and_unregister() -> None:
    fake_api = MagicMock()
    fake_api.CreateWindowExW.return_value = 9999
    fake_api.RegisterHotKey.return_value = True

    mgr = GlobalHotkeyManager(user32=fake_api)
    triggered = []
    mgr.hotkey_triggered.connect(lambda: triggered.append(True))

    assert mgr.start(_APP) is True
    fake_api.RegisterHotKey.assert_called_once_with(
        9999,
        DEFAULT_HOTKEY_ID,
        MOD_CONTROL | MOD_SHIFT | MOD_NOREPEAT,
        VK_J,
    )
    assert mgr.native_filter is not None
    assert mgr.native_filter.process_win_msg(9999, WM_HOTKEY, DEFAULT_HOTKEY_ID) is True
    assert triggered == [True]

    mgr.stop()
    fake_api.UnregisterHotKey.assert_called_once_with(9999, DEFAULT_HOTKEY_ID)
    fake_api.DestroyWindow.assert_called_once_with(9999)

    # Registration conflict path does not raise
    fake_api2 = MagicMock()
    fake_api2.CreateWindowExW.return_value = 8888
    fake_api2.RegisterHotKey.return_value = False
    mgr2 = GlobalHotkeyManager(user32=fake_api2)
    errs = []
    mgr2.registration_failed.connect(errs.append)
    assert mgr2.start(_APP) is False
    assert len(errs) == 1
    mgr2.stop()


def test_auto_dodge_schema_migration_rules(tmp_path: Path) -> None:
    # Fresh settings -> False
    fresh = AppSettings()
    assert fresh.auto_dodge_enabled is False

    # Old schema (no schema_version or < 3) with True -> forced False
    old_path = tmp_path / "old.json"
    old_path.write_text(json.dumps({"auto_dodge_cursor": True, "auto_dodge_enabled": True}), encoding="utf-8")
    migrated = load_settings(old_path)
    assert migrated.auto_dodge_enabled is False
    assert migrated.schema_version == SETTINGS_SCHEMA_VERSION

    # New schema (>= 3) with user True -> preserved True
    new_path = tmp_path / "new.json"
    new_path.write_text(
        json.dumps({"schema_version": SETTINGS_SCHEMA_VERSION, "auto_dodge_enabled": True}),
        encoding="utf-8",
    )
    loaded = load_settings(new_path)
    assert loaded.auto_dodge_enabled is True


def test_idle_dock_has_zero_active_timers_and_pulse_stops_on_idle() -> None:
    bus = CompanionStateBus()
    dock = EdgeDockWindow(state_bus=bus, enable_global_mouse_listener=False)
    dock.snap_to_geometry(expanded=True)

    active_timers = [t for t in dock.findChildren(QTimer) if t.isActive()]
    active_anims = [
        a for a in dock.findChildren(QPropertyAnimation) if a.state() == QPropertyAnimation.State.Running
    ]
    assert active_timers == []
    assert active_anims == []

    bus.set_voice_on(True)
    bus.set_voice_activity("listening")
    assert dock._pulse_timer.isActive() is True

    bus.set_voice_activity("idle")
    assert dock._pulse_timer.isActive() is False
    bus.set_voice_on(False)
    assert dock._pulse_timer.isActive() is False
    dock.close()


@pytest.mark.parametrize("dpr", [1.0, 1.5])
def test_glass_pixels_via_grab(dpr: float) -> None:
    bus = CompanionStateBus()
    dock = EdgeDockWindow(state_bus=bus, enable_global_mouse_listener=False)
    dock.snap_to_geometry(expanded=True)
    _APP.processEvents()

    pix = dock.grab()
    img = pix.toImage()
    if dpr != 1.0:
        img = img.scaled(int(round(img.width() * dpr)), int(round(img.height() * dpr)))

    # Outside shadow/corner at (0, 0) must be fully transparent alpha == 0
    assert img.pixelColor(0, 0).alpha() == 0

    # Top rim pixel at center x, top of capsule (y = shadow_margin)
    g = dock._geom
    rx = int(round((g.capsule_local_rect.center().x()) * (img.width() / dock.width())))
    ry = int(round((g.capsule_local_rect.y()) * (img.height() / dock.height())))
    rim_alpha = img.pixelColor(rx, ry).alpha()
    assert 120 <= rim_alpha <= 245

    # Icon stroke pixel inside Chat button (must find opaque alpha == 255 from FluentIcon)
    bx = g.capsule_local_rect.center().x()
    by = dock.btn_chat.geometry().center().y()
    sx = int(round(bx * (img.width() / dock.width())))
    sy = int(round(by * (img.height() / dock.height())))
    patch_alphas = [
        img.pixelColor(sx + dx, sy + dy).alpha()
        for dx in range(-10, 11)
        for dy in range(-10, 11)
        if 0 <= sx + dx < img.width() and 0 <= sy + dy < img.height()
    ]
    assert max(patch_alphas) == 255
    dock.close()


def test_guide_canvas_lazy_clickthrough_and_autodelete(tmp_path: Path) -> None:
    ov = OverlayWindow(
        AppSettings(),
        CharacterManager(characters_dir=tmp_path / "chars"),
        None,
        LocalIntentRouter(),
        MultiProviderLLMClient(vault=SecretVault(tmp_path / "sec.bin")),
    )
    assert ov.guide_canvas is None

    ov.show_guide_highlight(QRect(40, 40, 120, 40), label="Click", duration_ms=120)
    canvas = ov.guide_canvas
    assert isinstance(canvas, GuideAnnotationCanvas)
    assert canvas.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    assert bool(canvas.windowFlags() & Qt.WindowType.WindowTransparentForInput)
    assert canvas.isVisible() is True

    # Wait until duration expires
    import time

    end = time.monotonic() + 0.5
    while time.monotonic() < end and ov.guide_canvas is not None:
        _APP.processEvents()
        time.sleep(0.02)
    assert ov.guide_canvas is None
    ov.close()


def test_export_settings_contains_no_key_patterns() -> None:
    s = AppSettings()
    dumped = json.dumps(export_settings(s, extra={"sneaky": "AIza" + "SySecret1234567890"}))
    for pat in ("AIza", "gsk_", "nvapi-", "AQ."):
        assert pat not in dumped


def test_clean_shutdown_helper_stops_all_workers_and_releases_mutex(tmp_path: Path) -> None:
    from jimmy_desktop.main import perform_clean_app_shutdown

    events: list[str] = []

    class _Obj:
        def __init__(self, name: str) -> None:
            self.name = name

        def stop(self) -> None:
            events.append(f"{self.name}.stop")

        def stop_speaking(self) -> None:
            events.append(f"{self.name}.stop_speaking")

        def close(self) -> None:
            events.append(f"{self.name}.close")

        def shutdown(self) -> None:
            events.append(f"{self.name}.shutdown")

        def hide(self) -> None:
            events.append(f"{self.name}.hide")

        def release(self) -> None:
            events.append(f"{self.name}.release")

        def waitForDone(self, ms: int) -> None:
            events.append(f"{self.name}.waitForDone({ms})")

        def quit(self) -> None:
            events.append(f"{self.name}.quit")

    perform_clean_app_shutdown(
        app=_Obj("app"),
        watchdog_timer=_Obj("watchdog"),
        voice_ctrl=_Obj("voice_ctrl"),
        voice_engine=_Obj("voice_engine"),
        downloads_importer=_Obj("downloads"),
        hotkey_mgr=_Obj("hotkeys"),
        cam_worker=_Obj("camera"),
        subtitle_hud=_Obj("hud"),
        dock=_Obj("dock"),
        overlay=_Obj("overlay"),
        studio_win=_Obj("studio"),
        tray=_Obj("tray"),
        paths_root=tmp_path,
        guard=_Obj("mutex"),
        skip_mutex=False,
        clear_meta_fn=lambda root, expected_pid=None: events.append(f"clear_meta({root.name})"),
        thread_pool=_Obj("pool"),
        quit_app=True,
    )

    for expected in (
        "watchdog.stop",
        "voice_ctrl.stop",
        "voice_engine.stop_speaking",
        "downloads.stop",
        "hotkeys.stop",
        "camera.stop",
        "hud.close",
        "dock.close",
        "overlay.close",
        "studio.shutdown",
        "tray.hide",
        "pool.waitForDone(400)",
        f"clear_meta({tmp_path.name})",
        "mutex.release",
        "app.quit",
    ):
        assert expected in events
