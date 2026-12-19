"""Hardware-safe unit tests for FloatingCommandBar, WorkflowStore & Lightweight Release Packaging."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from build_release import prepare_optimized_assets
from jimmy_desktop.system.workflows import WorkflowStore
from jimmy_desktop.ui.floating_bar import (
    FLOATING_BAR_HEIGHT,
    FLOATING_BAR_WIDTH,
    DoubleEscController,
    dispatch_floating_command,
)


def test_floating_bar_double_esc_and_dispatch() -> None:
    assert FLOATING_BAR_WIDTH == 320
    assert FLOATING_BAR_HEIGHT == 44

    now = [10.0]
    esc = DoubleEscController(window_sec=1.0, clock_fn=lambda: now[0])
    # 1st Esc -> stop
    assert esc.on_escape() == "stop"
    # 2nd Esc within 1.0 s -> hide
    now[0] = 10.6
    assert esc.on_escape() == "hide"
    # After hide reset, next Esc -> stop again
    now[0] = 11.0
    assert esc.on_escape() == "stop"
    # Esc after >1.0 s -> stop (not hide)
    now[0] = 12.5
    assert esc.on_escape() == "stop"

    # Dispatch routes to Gemini Live when active, else fallback router/LLM
    sent_live: list[tuple[str, bytes | None]] = []
    live_ctrl = SimpleNamespace(
        running=True,
        send_text_command=lambda txt, jpeg_bytes=None: (sent_live.append((txt, jpeg_bytes)), True)[1],
    )
    route = dispatch_floating_command(
        "Notepad kholo",
        gemini_live_ctrl=live_ctrl,
        capture_jpeg_fn=lambda: b"\xff\xd8fake",
    )
    assert route == "gemini_live"
    assert sent_live == [("Notepad kholo", b"\xff\xd8fake")]

    fb_seen: list[str] = []
    route2 = dispatch_floating_command(
        "Chrome kholo",
        gemini_live_ctrl=SimpleNamespace(running=False),
        fallback_submit=fb_seen.append,
    )
    assert route2 == "router_llm"
    assert fb_seen == ["Chrome kholo"]


def test_workflow_store_atomic_secret_free_and_risk_policy_replay(tmp_path: Path) -> None:
    wf_path = tmp_path / "workflows.json"
    store = WorkflowStore(path=wf_path)

    wf = store.save_workflow(
        "Morning Setup",
        [
            {"action": "open", "text": "chrome", "effect": "none"},
            {"action": "type", "text": "hello AIzaSySuperSecre", "effect": "none"},
        ],
        description="Open Chrome with key AIzaSySuperSecre",
    )
    assert wf_path.is_file()
    raw_disk = wf_path.read_text(encoding="utf-8")
    assert "AIza" + "SySuperSecretKey123456" not in raw_disk
    assert "[REDACTED]" in raw_disk

    listed = store.list_workflows()
    assert len(listed) == 1
    assert listed[0].name == "Morning Setup"

    replayed: list[list[dict[str, Any]]] = []
    fake_exec = SimpleNamespace(
        execute_steps=lambda steps, include_fresh_jpeg=True: (replayed.append(steps), SimpleNamespace(ok=True))[1]
    )
    store.replay_workflow(wf.id, desktop_executor=fake_exec)
    assert len(replayed) == 1
    assert replayed[0][0]["action"] == "open"

    assert store.delete_workflow(wf.id) is True
    assert store.list_workflows() == []


def test_build_release_prepare_only_resizes_and_preserves_alpha(tmp_path: Path) -> None:
    src = tmp_path / "assets_src"
    dst = tmp_path / "assets_opt"
    src.mkdir()

    # Large 1200x1600 RGBA sprite + manifest.json + debug preview that should be dropped
    big = Image.new("RGBA", (1200, 1600), color=(255, 100, 150, 128))
    big.save(src / "idle.png", format="PNG")
    big.save(src / "_debug_preview.png", format="PNG")
    (src / "manifest.json").write_text(json.dumps({"sprites": ["idle.png"]}), encoding="utf-8")

    rep = prepare_optimized_assets(src, dst, max_height=768)
    assert rep["png_count"] == 1
    assert rep["resized_count"] == 1
    assert rep["dropped_count"] == 1
    assert not (dst / "_debug_preview.png").exists()
    assert (dst / "manifest.json").is_file()

    with Image.open(dst / "idle.png") as opt_im:
        assert opt_im.mode == "RGBA"
        assert opt_im.height == 768
        assert opt_im.width == 576
        assert opt_im.getpixel((0, 0))[3] == 128

    # Original source file untouched
    with Image.open(src / "idle.png") as orig_im:
        assert orig_im.size == (1200, 1600)

    # Verify packaging/mia.spec & pyproject.toml storage diet
    repo = Path(__file__).resolve().parents[1]
    spec_txt = (repo / "packaging" / "mia.spec").read_text(encoding="utf-8")
    for excl in ("PySide6.QtWebEngineCore", "PySide6.Qt3DCore", "PySide6.QtQml", "cv2", "pyautogui", "live2d", "OpenGL"):
        assert excl in spec_txt
    pyproj = (repo / "pyproject.toml").read_text(encoding="utf-8")
    assert "[project.optional-dependencies]" in pyproj
    assert "dev-assets" in pyproj
    assert "pyautogui" not in pyproj.lower()
    assert "live2d-py" not in pyproj.lower()
