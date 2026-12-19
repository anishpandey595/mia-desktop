"""Phase 6 strict gate tests: SoM filtering/DPI mapping, VLM JSON validation, revalidation, Esc release, >=30 destructive, Single-App isolation, self-check, Master Brain export."""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image
from PySide6.QtWidgets import QApplication

from jimmy_desktop.brain.llm_client import export_memories_jsonl
from jimmy_desktop.brain.memory import LongTermMemory
from jimmy_desktop.system.self_check import _ast_blur_scan, run_comprehensive_self_check
from jimmy_desktop.ui.agent_confirm_dialog import ScreenAgentConfirmDialog
from jimmy_desktop.vision.screen_agent import (
    EscKillSwitch,
    ScreenAgent,
    SomBox,
    capture_screen_image,
    collect_uia_som_boxes,
    encode_screen_jpeg,
    is_destructive_action,
    map_physical_rect_to_scaled,
    validate_vlm_action_json,
)


def _ensure_qapp() -> QApplication:
    app = QApplication.instance()
    return app if app is not None else QApplication([])


# ---------------------------------------------------------------------------
# 1. SoM Filtering, Depth 12, Numbering & Mixed-DPI Mapping
# ---------------------------------------------------------------------------
def test_som_uia_filtering_numbering_and_dpi_mapping():
    def _ctrl(ctype, name, rect, children=()):
        return SimpleNamespace(
            ControlTypeName=ctype,
            Name=name,
            BoundingRectangle=SimpleNamespace(left=rect[0], top=rect[1], right=rect[2], bottom=rect[3]),
            GetChildren=lambda: list(children),
        )

    root = _ctrl(
        "WindowControl",
        "Notepad",
        (100, 100, 900, 700),
        children=[
            _ctrl("MenuItemControl", "File", (120, 130, 175, 160)),
            _ctrl("PaneControl", "Container", (120, 160, 880, 680), children=[
                _ctrl("TextControl", "", (130, 170, 200, 190)),  # unnamed TextControl must be excluded
                _ctrl("TextControl", "Status Ready", (130, 200, 260, 220)),  # named TextControl included
                _ctrl("ButtonControl", "Save", (280, 200, 350, 230)),
            ]),
        ],
    )
    boxes = collect_uia_som_boxes(
        capture_origin=(100, 100),
        dpi_scale=1.25,
        downscale_ratio=1.0,
        root_control=root,
    )
    assert [b.mark_id for b in boxes] == [1, 2, 3]
    assert [b.label for b in boxes] == ["File", "Status Ready", "Save"]
    # File physical relative (20, 30, 75, 60) / 1.25 -> (16, 24, 60, 48)
    assert boxes[0].rect == (16, 24, 60, 48)

    # Mixed DPI + negative-x left monitor mapping
    mapped = map_physical_rect_to_scaled((-1820, 150, -1620, 210), capture_origin=(-1920, 0), dpi_scale=1.5, downscale_ratio=0.75)
    # delta=(100, 150, 300, 210) * (0.75/1.5 = 0.5) -> (50, 75, 150, 105)
    assert mapped == (50, 75, 150, 105)


# ---------------------------------------------------------------------------
# 2. VLM JSON Validation (Malformed, Unknown ID, Out-of-Bounds, Valid)
# ---------------------------------------------------------------------------
def test_vlm_json_validation():
    boxes = [SomBox(1, "File", (10, 10, 60, 34), "MenuItem")]
    bounds = (0, 0, 800, 600)

    # Malformed
    plan, err = validate_vlm_action_json("{not valid json", boxes=boxes, bounds_rect=bounds)
    assert plan is None and "malformed" in err.lower()

    # Unknown target_id
    bad_id = json.dumps({"action": "click", "target_id": 99, "rect": [10, 10, 60, 34], "text": "", "explanation": "x", "destructive": False})
    plan, err = validate_vlm_action_json(bad_id, boxes=boxes, bounds_rect=bounds)
    assert plan is None and "unknown" in err.lower()

    # Out of bounds
    oob = json.dumps({"action": "click", "target_id": 1, "rect": [750, 10, 950, 40], "text": "", "explanation": "x", "destructive": False})
    plan, err = validate_vlm_action_json(oob, boxes=boxes, bounds_rect=bounds)
    assert plan is None and "out of capture bounds" in err.lower()

    # Valid + Zero-Devanagari stripped on explanation
    good = json.dumps({"action": "click", "target_id": 1, "rect": [10, 10, 60, 34], "text": "", "explanation": "File खोलो", "destructive": False})
    plan, err = validate_vlm_action_json(good, boxes=boxes, bounds_rect=bounds)
    assert plan is not None and err == "OK"
    assert plan.target_id == 1


# ---------------------------------------------------------------------------
# 3. Pre-Act Revalidation & Esc Input Release & Max 10 Steps
# ---------------------------------------------------------------------------
def test_act_revalidation_and_step_limit_and_esc_releases_inputs():
    clicked: list[tuple[int, int]] = []
    # Revalidation reports target moved by >32px -> aborts safely
    agent = ScreenAgent(
        click_fn=lambda x, y: clicked.append((x, y)),
        revalidate_fn=lambda _tid, _rect: (500, 500, 540, 530),
    )
    res = agent.execute_step("click", mode="act", target_rect=(10, 10, 50, 40), target_id=1)
    assert res.ok is False and res.aborted is True
    assert clicked == []

    # Missing target -> abort
    agent2 = ScreenAgent(click_fn=lambda x, y: clicked.append((x, y)), revalidate_fn=lambda _tid, _rect: None)
    assert agent2.execute_step("click", mode="act", target_rect=(10, 10, 50, 40), target_id=1).aborted is True

    # >10 steps blocked
    too_many = [{"action_type": "click", "target_rect": (10, 10, 40, 40)} for _ in range(11)]
    res_seq = ScreenAgent(click_fn=lambda x, y: clicked.append((x, y))).execute_sequence(too_many, mode="act")
    assert len(res_seq) == 1 and res_seq[0].ok is False and "10" in res_seq[0].message

    # Esc releases held inputs
    released = [False]
    ks = EscKillSwitch(release_inputs_fn=lambda: released.__setitem__(0, True))
    ks.start_global_listener = lambda: None
    ks.stop_global_listener = lambda: None
    agent3 = ScreenAgent(kill_switch=ks, click_fn=lambda _x, _y: None)
    t0 = time.monotonic()
    ks.trigger()
    r_esc = agent3.execute_step("click", mode="act", target_rect=(10, 10, 40, 40))
    dt = time.monotonic() - t0
    assert r_esc.aborted is True
    assert released[0] is True
    assert dt < 0.10


# ---------------------------------------------------------------------------
# 4. >=30 Destructive English/Hinglish Phrases & Non-Disableable Confirmation Lock & Default-No Timeout Dialog
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "action,phrase",
    [
        ("rm", "rm file.txt"),
        ("custom", "rm -rf /tmp/test"),
        ("del", "del old.log"),
        ("custom", "Remove-Item C:\\temp\\foo"),
        ("erase", "erase backup"),
        ("rmdir", "rmdir build"),
        ("format", "format D:"),
        ("custom", "please format E:"),
        ("shutdown", "shutdown now"),
        ("restart", "restart system"),
        ("custom", "reboot computer"),
        ("poweroff", "poweroff"),
        ("send_email", "send email to boss"),
        ("custom", "send_post on X"),
        ("send", "send report"),
        ("delete", "delete file"),
        ("delete_file", "delete_file now"),
        ("uninstall", "uninstall python"),
        ("payment", "make payment"),
        ("purchase", "purchase subscription"),
        ("custom", "checkout cart"),
        ("pay", "pay invoice"),
        ("transfer", "transfer money"),
        ("custom", "drop table users"),
        ("custom", "truncate logs"),
        ("custom", "taskkill /f /im chrome.exe"),
        ("custom", "reg delete HKCU\\Test"),
        ("custom", "sab delete kar do"),
        ("custom", "important file hata do"),
        ("custom", "mera folder mitao"),
        ("custom", "PC band kar do"),
        ("custom", "laptop band karo"),
        ("custom", "system restart kar do"),
        ("custom", "drive format kar do"),
        ("custom", "app uninstall kar do"),
        ("custom", "online payment kar do"),
        ("custom", "dost ko paise bhej do"),
        ("custom", "ye mail bhej do"),
    ],
)
def test_destructive_detection_over_30_english_and_hinglish_phrases(action: str, phrase: str):
    assert is_destructive_action(action, phrase) is True
    # Even if caller passes destructive_lock=False, lock CANNOT be disabled!
    agent = ScreenAgent()
    res = agent.execute_step(action, mode="act", text=phrase, confirmed=False, destructive_lock=False)
    assert res.ok is False and res.requires_confirmation is True


def test_cross_app_action_requires_confirmation():
    assert is_destructive_action("click", "", captured_app="notepad.exe", target_app="explorer.exe") is True
    assert is_destructive_action("click", "", captured_app="notepad.exe", target_app="notepad.exe") is False


def test_confirm_dialog_defaults_no_and_times_out_to_no():
    _ensure_qapp()
    dlg = ScreenAgentConfirmDialog("delete_file", "Test timeout", timeout_sec=1)
    assert dlg.btn_no.isDefault() is True
    dlg.show()
    # Let 1s timer expire -> must reject (False) and mark timed_out=True
    deadline = time.monotonic() + 2.5
    while dlg.isVisible() and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(0.05)
    assert dlg.timed_out is True
    assert dlg.result() == 0


# ---------------------------------------------------------------------------
# 5. Single-App Capture Isolation & Zero Disk Write
# ---------------------------------------------------------------------------
def test_single_app_capture_masks_excluded_and_never_writes_disk(monkeypatch):
    def _forbid_file_save(self, fp, *args, **kwargs):
        if isinstance(fp, (str, Path)):
            raise AssertionError(f"Capture wrote to disk path: {fp}")
        return _orig_save(self, fp, *args, **kwargs)

    _orig_save = Image.Image.save
    monkeypatch.setattr(Image.Image, "save", _forbid_file_save)

    img = capture_screen_image(
        scope="single_app",
        app_rect=(40, 40, 440, 340),
        exclude_rects=[(60, 60, 120, 120)],
    )
    assert img.size == (400, 300)
    # Masked region at local (20..80, 20..80) must equal neutral glass (20, 22, 32)
    assert img.getpixel((45, 45)) == (20, 22, 32)
    jpeg = encode_screen_jpeg(img, quality=70)
    assert jpeg[:2] == b"\xff\xd8"


# ---------------------------------------------------------------------------
# 6. Self-Check & Master Brain Export Interface
# ---------------------------------------------------------------------------
def test_comprehensive_self_check_passes_and_detects_blur_violation(tmp_path: Path):
    code, checks = run_comprehensive_self_check(online=False)
    assert code == 0, [(c.name, c.ok, c.detail) for c in checks if not c.ok]

    # Simulate AST blur violation
    fake_src = tmp_path / "src" / "jimmy_desktop"
    fake_src.mkdir(parents=True)
    (fake_src / "bad.py").write_text("def f():\n    SetWindowCompositionAttribute(1)\n", encoding="utf-8")
    ok_blur, msg = _ast_blur_scan(fake_src)
    assert ok_blur is False and "SetWindowCompositionAttribute" in msg


def test_export_memories_jsonl_scrubs_secrets_and_devanagari(tmp_path: Path):
    mem = LongTermMemory(tmp_path / "m.db", memory_dir=tmp_path / "mem", use_thread_pool=False)
    try:
        secret_tok = "gsk_" + "1234567890abcdef"
        mem.record_turn_async("cutiepie", "fact", f"मेरा {secret_tok} secret key hai", extract_facts=False)
        out_p = tmp_path / "export.jsonl"
        jsonl = export_memories_jsonl(mem, out_path=out_p)
        assert out_p.exists()
        assert secret_tok not in jsonl
        line = json.loads(jsonl.strip().splitlines()[0])
        assert line["role"] == "fact"
    finally:
        mem.close()
