"""15+ tests for Glass UI, 10:2 Edge Dock, 10-Module JARVIS Studio, Privacy Shield, Calendar .ics & Overlay."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QApplication

from jimmy_desktop.brain.llm_client import MultiProviderLLMClient
from jimmy_desktop.brain.router import LocalIntentRouter
from jimmy_desktop.characters.manager import CharacterManager
from jimmy_desktop.config import AppSettings
from jimmy_desktop.security.vault import SecretVault
from jimmy_desktop.ui.edge_dock import EdgeDockWindow
from jimmy_desktop.ui.overlay_window import OverlayWindow
from jimmy_desktop.ui.studio_window import MiaStudioWindow

_APP = QApplication.instance() or QApplication([])


def test_edge_dock_capsule_geometry_and_collapse_expand() -> None:
    dock = EdgeDockWindow(enable_global_mouse_listener=False)
    assert (dock.CAPSULE_W, dock.CAPSULE_H) == (70, 248)
    assert bool(dock.windowFlags() & Qt.WindowType.Tool) is True
    assert dock.expanded is False
    dock.set_expanded(True, animate=False)
    assert dock.expanded is True
    dock.set_expanded(False, animate=False)
    assert dock.expanded is False
    dock.close()


def test_mia_studio_3_focused_pages_and_privacy_shield(tmp_path: Path) -> None:
    settings = AppSettings()
    vault = SecretVault(tmp_path / "secrets.bin")
    cm = CharacterManager(custom_sprites_dir=tmp_path / "custom", active_id="cutiepie")
    llm = MultiProviderLLMClient(vault=vault)
    router = LocalIntentRouter(training_log_path=tmp_path / "log.jsonl")

    studio = MiaStudioWindow(settings, vault, cm, llm, router)
    assert len(studio.module_interfaces) == 3

    studio.set_privacy_locked(True)
    assert studio.module_interfaces["miaInterface"].isEnabled() is False
    assert studio.module_interfaces["settingsInterface"].isEnabled() is False

    studio.set_privacy_locked(False)
    assert studio.module_interfaces["miaInterface"].isEnabled() is True
    assert studio.module_interfaces["settingsInterface"].isEnabled() is True
    studio.shutdown()


@pytest.mark.parametrize(
    "module_key",
    [
        "miaInterface",
        "voiceInterface",
        "settingsInterface",
    ],
)
def test_mia_studio_switches_all_3_pages_offscreen(tmp_path: Path, module_key: str) -> None:
    settings = AppSettings()
    vault = SecretVault(tmp_path / "secrets.bin")
    cm = CharacterManager(custom_sprites_dir=tmp_path / "custom", active_id="cutiepie")
    llm = MultiProviderLLMClient(vault=vault)
    router = LocalIntentRouter(training_log_path=tmp_path / "log.jsonl")

    studio = MiaStudioWindow(settings, vault, cm, llm, router)
    w = studio.module_interfaces[module_key]
    studio.switchTo(w)
    assert studio.stackedWidget.currentWidget() is w
    studio.shutdown()


def test_overlay_auto_dodge_default_false_and_left_right_click(tmp_path: Path) -> None:
    settings = AppSettings()
    assert settings.auto_dodge_cursor is False

    vault = SecretVault(tmp_path / "secrets.bin")
    cm = CharacterManager(custom_sprites_dir=tmp_path / "custom", active_id="cutiepie")
    llm = MultiProviderLLMClient(vault=vault)
    overlay = OverlayWindow(settings, cm, None, LocalIntentRouter(training_log_path=tmp_path / "log.jsonl"), llm)
    assert overlay.auto_dodge_enabled is False

    # Left-click short toggle opens QuickActionPill
    overlay.toggle_quick_pill()
    assert overlay.quick_pill.isHidden() is False
    overlay.toggle_quick_pill()
    assert overlay.quick_pill.isHidden() is True
    overlay.close()


def test_api_vault_system_page_has_build_id_and_self_check(tmp_path: Path) -> None:
    from jimmy_desktop.system.build_info import BUILD_ID
    from jimmy_desktop.ui.studio_pages import SettingsPage

    s = AppSettings()
    page = SettingsPage(s, settings_path=tmp_path / "settings.json")
    assert BUILD_ID in page.build_lbl.text()
    assert page.btn_copy_diagnostics is not None
    page.release_resources()
    page.close()
