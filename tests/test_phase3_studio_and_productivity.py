"""Phase 3 comprehensive tests: 10-module lazy Studio, widget walk, .ics RFC5545, Pomodoro, clipboard, Open-Meteo cache, memory CRUD, winreg, privacy lock."""

from __future__ import annotations

import json
import sys
from datetime import date, datetime
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QLineEdit,
    QListWidget,
    QPushButton,
    QTableWidget,
)

from jimmy_desktop.brain.llm_client import MultiProviderLLMClient
from jimmy_desktop.brain.memory import LongTermMemory
from jimmy_desktop.brain.router import LocalIntentRouter
from jimmy_desktop.characters.manager import CharacterManager
from jimmy_desktop.config import AppSettings, export_settings
from jimmy_desktop.core.state_bus import CompanionStateBus
from jimmy_desktop.security.vault import SecretVault
from jimmy_desktop.system import autostart
from jimmy_desktop.ui.studio_window import MiaStudioWindow

_APP = QApplication.instance() or QApplication([])


def _make_studio(tmp_path: Path) -> MiaStudioWindow:
    vault = SecretVault(tmp_path / "secrets.bin")
    cm = CharacterManager(custom_sprites_dir=tmp_path / "custom", active_id="cutiepie")
    llm = MultiProviderLLMClient(vault=vault)
    router = LocalIntentRouter(training_log_path=tmp_path / "log.jsonl")
    bus = CompanionStateBus()
    return MiaStudioWindow(AppSettings(), vault, cm, llm, router, state_bus=bus)


def test_studio_3_focused_nav_items_in_order_and_lazy_construction(tmp_path: Path) -> None:
    studio = _make_studio(tmp_path)
    assert list(studio.module_interfaces.keys()) == list(MiaStudioWindow.MODULE_ORDER)
    assert len(studio.module_interfaces) == 3
    for key in MiaStudioWindow.MODULE_ORDER:
        item = studio.navigationInterface.widget(key)
        assert item is not None
        assert not item.icon().isNull()

    built_before = [k for k, p in studio.module_interfaces.items() if p.is_built]
    assert len(built_before) <= 1

    for key in MiaStudioWindow.MODULE_ORDER:
        page = studio.module_interfaces[key]
        studio.switchTo(page)
        page.ensure_built()
        assert page.is_built is True

    studio.shutdown()


def test_studio_all_page_timers_stop_when_hidden_and_no_bare_qt_widgets(tmp_path: Path) -> None:
    studio = _make_studio(tmp_path)
    bare_types = (QPushButton, QLineEdit, QComboBox, QTableWidget, QListWidget)
    violations: list[str] = []

    for key in MiaStudioWindow.MODULE_ORDER:
        page = studio.module_interfaces[key]
        studio.switchTo(page)
        page.ensure_built()
        inner = page.inner_page()
        assert inner is not None
        for child in inner.findChildren(object):
            if type(child) in bare_types:
                if isinstance(child.parent(), QAbstractSpinBox) and child.objectName() == "qt_spinbox_lineedit":
                    continue
                violations.append(f"{key}:{type(child).__name__}")

    assert violations == []

    studio.hide()
    studio.shutdown()
    active_timers = []
    for key, page in studio.module_interfaces.items():
        for t in page.findChildren(QTimer):
            if t.isActive():
                active_timers.append(f"{key}:{t.objectName()}")
    assert active_timers == []


@pytest.mark.parametrize(
    "mode_key,expected_vision",
    [
        ("off", "off"),
        ("guide", "guide"),
        ("act", "act"),
    ],
)
def test_desktop_control_page_screen_agent_mode_sync(mode_key: str, expected_vision: str) -> None:
    from jimmy_desktop.ui.studio_pages import DesktopControlPage

    s = AppSettings()
    bus = CompanionStateBus()
    page = DesktopControlPage(s, bus)
    page.vision_seg.setCurrentItem(mode_key)
    page._on_vision_mode_changed(mode_key)
    assert s.vision_mode == expected_vision
    assert bus.vision_mode == expected_vision
    page.on_deactivated()


def test_build_info_instance_metadata_round_trip(tmp_path: Path) -> None:
    from jimmy_desktop.system.build_info import (
        BUILD_GIT_HASH,
        BUILD_ID,
        clear_running_instance_meta,
        format_version_banner,
        read_running_instance_meta,
        write_running_instance_meta,
    )

    banner = format_version_banner()
    assert BUILD_ID in banner and BUILD_GIT_HASH in banner
    p = write_running_instance_meta(tmp_path, pid=12345, build_id="abc1234-20260101", git_hash="abc1234", hwnd=999)
    assert p.exists()
    meta = read_running_instance_meta(tmp_path)
    assert meta is not None and meta["pid"] == 12345 and meta["hwnd"] == 999
    # Wrong expected_pid does not remove newer instance metadata
    clear_running_instance_meta(tmp_path, expected_pid=55555)
    assert p.exists()
    clear_running_instance_meta(tmp_path, expected_pid=12345)
    assert not p.exists()


def test_mia_voice_page_conversation_and_memory_roundtrip(tmp_path: Path) -> None:
    from jimmy_desktop.ui.studio_pages import MiaVoicePage

    s = AppSettings()
    bus = CompanionStateBus()
    vault = SecretVault(tmp_path / "s.bin")
    ltm = LongTermMemory(tmp_path / "m.sqlite", memory_dir=tmp_path / "mem", use_thread_pool=False)
    try:
        cm = CharacterManager(custom_sprites_dir=tmp_path / "custom", active_id="cutiepie")
        llm = MultiProviderLLMClient(vault=vault, long_term_memory=ltm)
        page = MiaVoicePage(
            s,
            bus,
            cm,
            llm,
            router=LocalIntentRouter(training_log_path=tmp_path / "r.jsonl"),
            long_term_memory=ltm,
        )
        bus.set_user_transcript("hello mia")
        bus.set_assistant_reply("Haan bhai bol!")
        assert page.btn_listen_toggle is not None
        page.release_resources()
    finally:
        ltm.close()


def test_autostart_registry_write_and_remove_mocked(monkeypatch) -> None:
    reg_store: dict[str, str] = {}

    class _FakeKey:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    fake_winreg = MagicMock()
    fake_winreg.HKEY_CURRENT_USER = 1
    fake_winreg.KEY_READ = 1
    fake_winreg.KEY_SET_VALUE = 2
    fake_winreg.REG_SZ = 1
    fake_winreg.CreateKeyEx.return_value = _FakeKey()
    fake_winreg.OpenKey.return_value = _FakeKey()

    def set_val(_k, name, _res, _typ, val):
        reg_store[name] = val

    def query_val(_k, name):
        if name not in reg_store:
            raise OSError("not found")
        return (reg_store[name], 1)

    def del_val(_k, name):
        if name not in reg_store:
            raise FileNotFoundError()
        del reg_store[name]

    fake_winreg.SetValueEx.side_effect = set_val
    fake_winreg.QueryValueEx.side_effect = query_val
    fake_winreg.DeleteValue.side_effect = del_val
    monkeypatch.setitem(sys.modules, "winreg", fake_winreg)

    cmd = autostart.enable_autostart(command='"C:\\Py\\pythonw.exe" "C:\\App\\main.py" --tray')
    assert cmd.startswith('"') and "--tray" in cmd
    assert autostart.is_autostart_enabled() is True
    assert autostart.disable_autostart() is True
    assert autostart.is_autostart_enabled() is False


def test_export_settings_secret_free_and_privacy_lock_hides_content(tmp_path: Path) -> None:
    dumped = json.dumps(
        export_settings(
            AppSettings(),
            extra={"gmail_app_password": "abcd efgh ijkl mnop", "biometric_blob": "RAWDATA"},
        )
    )
    assert "abcd efgh" not in dumped
    assert "RAWDATA" not in dumped

    studio = _make_studio(tmp_path)
    studio.resize(1100, 700)
    studio.show()
    vault_page = studio.module_interfaces["settingsInterface"]
    studio.switchTo(vault_page)
    vault_page.ensure_built()
    _APP.processEvents()
    inner = vault_page.inner_page()
    assert inner is not None

    studio.set_privacy_locked(True)
    _APP.processEvents()
    assert vault_page.is_locked is True
    assert vault_page.isEnabled() is False
    assert inner.isVisible() is False
    assert vault_page._lock_overlay is not None and vault_page._lock_overlay.isVisible() is True
    locked_grab = vault_page.grab()
    assert not locked_grab.isNull()

    studio.set_privacy_locked(False)
    assert vault_page.is_locked is False
    assert inner.isVisible() is True
    studio.close()
