"""Hardware-safe unit tests for TaskFiles, #32770 dialogs, file tracking & Gmail compose."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jimmy_desktop.vision.desktop_tool import validate_steps
from jimmy_desktop.vision.task_files import (
    DialogInfo,
    TaskFiles,
    Win32DialogBackend,
    file_identity_stamp,
    sanitize_basename,
    validate_email,
)


def test_task_files_screenshot_select_rename_and_stamp(tmp_path: Path) -> None:
    home = tmp_path / "home"
    (home / "Desktop").mkdir(parents=True)
    (home / "Documents").mkdir(parents=True)
    (home / "Downloads").mkdir(parents=True)
    (home / "Pictures" / "Mia").mkdir(parents=True)

    tf = TaskFiles(home_dir=home)

    # 1. save_screenshot verifies PNG magic and updates current_file + stamp
    img = Image.new("RGB", (64, 64), color=(10, 20, 30))
    saved = tf.save_screenshot(img, folder="desktop", filename="shot1.png")
    assert saved.is_file()
    assert saved.parent == (home / "Desktop")
    assert tf.current_file == saved.resolve()
    assert tf.current_stamp == file_identity_stamp(saved)
    assert tf.verify_current_file()[0] is True

    # Reject non-PNG bytes
    with pytest.raises(ValueError, match="PNG magic"):
        tf.save_screenshot(b"NOT_A_PNG_FILE", folder="desktop")

    # 2. select_file rejects path traversal / subdirectories
    with pytest.raises(ValueError):
        tf.select_file("../secret.txt")
    with pytest.raises(ValueError):
        tf.select_file("sub/file.txt")
    with pytest.raises(ValueError):
        sanitize_basename("CON.txt")

    # 3. rename_file safely renames inside user folder & refuses overwrite
    aneesh = home / "Documents" / "Aneesh.txt"
    aneesh.write_text("hello", encoding="utf-8")
    selected = tf.select_file("Aneesh.txt")
    assert selected.resolve() == aneesh.resolve()

    renamed = tf.rename_file("Anish.txt")
    assert renamed.name == "Anish.txt"
    assert renamed.is_file()
    assert not aneesh.exists()
    assert tf.current_filename == "Anish.txt"

    # Refuse overwrite
    other = home / "Documents" / "existing.txt"
    other.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        tf.rename_file("existing.txt")


def test_gmail_compose_validates_email_and_encodes_url() -> None:
    opened: list[str] = []
    url = TaskFiles.gmail_compose(
        "anish@example.com",
        subject="Hello Mia",
        body="Test body",
        opener=opened.append,
    )
    assert opened == [url]
    assert url.startswith("https://mail.google.com/mail/?view=cm&fs=1&to=anish%40example.com")
    assert "&su=Hello%20Mia" in url
    assert "&body=Test%20body" in url

    with pytest.raises(ValueError):
        validate_email("not-an-email")
    with pytest.raises(ValueError):
        validate_email("bad\nemail@example.com")

    # Tool schema validation accepts new actions
    steps = validate_steps([{"action": "gmail_compose", "email": "anish@example.com", "effect": "send"}])
    assert steps[0]["email"] == "anish@example.com"


def test_attach_file_and_save_dialog_32770_automation(tmp_path: Path) -> None:
    home = tmp_path / "home"
    docs = home / "Documents"
    docs.mkdir(parents=True)
    target = docs / "Anish.txt"
    target.write_text("notes", encoding="utf-8")

    # Mock #32770 browser Open dialog
    edit_box = {"text": ""}
    is_open = [True]
    clicked: list[int] = []
    now = [0.0]

    def _click(_hwnd: int, btn_id: int) -> bool:
        clicked.append(btn_id)
        is_open[0] = False
        return True

    def _tick_sleep(dt: float) -> None:
        now[0] += dt

    be_chrome = Win32DialogBackend(
        get_dialog_fn=lambda: DialogInfo(hwnd=101, class_name="#32770", title="Open", owner_pid=55, owner_exe="chrome.exe"),
        find_edit_fn=lambda _h: 202,
        set_text_fn=lambda _h, t: (edit_box.__setitem__("text", t), True)[1],
        get_text_fn=lambda _h: edit_box["text"],
        click_button_fn=_click,
        is_open_fn=lambda _h: is_open[0],
        sleep_fn=_tick_sleep,
        clock_fn=lambda: now[0],
    )
    tf = TaskFiles(home_dir=home, dialog_backend=be_chrome)
    tf.select_file("Anish.txt")

    ok, msg = tf.attach_file()
    assert ok is True
    assert "Anish.txt" in msg
    assert edit_box["text"] == str(target.resolve())
    assert clicked == [1]

    # Non-browser owner is refused for attach_file
    be_notepad = Win32DialogBackend(
        get_dialog_fn=lambda: DialogInfo(hwnd=101, class_name="#32770", title="Open", owner_pid=66, owner_exe="notepad.exe"),
    )
    ok_bad, msg_bad = tf.attach_file(dialog_backend=be_notepad)
    assert ok_bad is False
    assert "browser" in msg_bad.lower()

    # save_dialog succeeds on dismissal
    edit_box["text"] = ""
    is_open[0] = True
    clicked.clear()
    be_save = Win32DialogBackend(
        get_dialog_fn=lambda: DialogInfo(hwnd=303, class_name="#32770", title="Save As", owner_pid=66, owner_exe="notepad.exe"),
        find_edit_fn=lambda _h: 404,
        set_text_fn=lambda _h, t: (edit_box.__setitem__("text", t), True)[1],
        get_text_fn=lambda _h: edit_box["text"],
        click_button_fn=_click,
        is_open_fn=lambda _h: is_open[0],
        sleep_fn=_tick_sleep,
        clock_fn=lambda: now[0],
    )
    ok_s, msg_s = tf.save_dialog("Anish.txt", dialog_backend=be_save)
    assert ok_s is True
    assert edit_box["text"] == "Anish.txt"
    assert "Anish.txt" in msg_s

    # save_dialog detects overwrite confirmation prompt cleanly
    dialogs = [
        DialogInfo(hwnd=303, class_name="#32770", title="Save As", owner_pid=66, owner_exe="notepad.exe"),
        DialogInfo(hwnd=999, class_name="#32770", title="Confirm Save As", owner_pid=66, owner_exe="notepad.exe"),
    ]
    call_idx = [0]

    def _get_dlg() -> DialogInfo:
        d = dialogs[min(call_idx[0], len(dialogs) - 1)]
        call_idx[0] += 1
        return d

    be_overwrite = Win32DialogBackend(
        get_dialog_fn=_get_dlg,
        find_edit_fn=lambda _h: 404,
        set_text_fn=lambda _h, t: (edit_box.__setitem__("text", t), True)[1],
        get_text_fn=lambda _h: edit_box["text"],
        click_button_fn=lambda _h, _b: True,
        is_open_fn=lambda _h: True,
        sleep_fn=_tick_sleep,
        clock_fn=lambda: now[0],
    )
    ok_ow, msg_ow = tf.save_dialog("Anish.txt", dialog_backend=be_overwrite, timeout_sec=0.2)
    assert ok_ow is False
    assert "overwrite" in msg_ow.lower()
