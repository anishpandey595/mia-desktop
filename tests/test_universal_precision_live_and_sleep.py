"""Comprehensive regression tests (145+ cases) for:
1. Unbiased Button/Hotkey Integrity & Clean Removal of Show Numbers ONLY
2. Typed-Input Auto-Wake for Gemini Live
3. Universal 3-Layer Precision Engine (Save As + Browsers + UIA + zoom_region + DPI Math + 2-Miss Anti-Loop)
4. Embodied Sleep Persona, Side-Edge Park & Locked Sleep
"""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from jimmy_desktop.brain.command_router import AudioOutputCoordinator, UnifiedCommandRouter
from jimmy_desktop.brain.llm_client import MultiProviderLLMClient
from jimmy_desktop.brain.local_replies import LocalReplyEngine
from jimmy_desktop.brain.router import LocalIntentRouter
from jimmy_desktop.core.motion_engine import YukiMotionEngine, compute_side_edge_park_pos
from jimmy_desktop.security.vault import SecretVault
from jimmy_desktop.ui import vision_overlay as vo_mod
from jimmy_desktop.ui.vision_overlay import CLICK_PULSE_DURATION_MS, VisionOverlayController
from jimmy_desktop.vision.browser_tabs import (
    BROWSER_ACTION_TYPES,
    build_google_search_url,
    execute_browser_action,
    normalize_browser_url,
)
from jimmy_desktop.vision.desktop_executor import DesktopExecutor
from jimmy_desktop.vision.desktop_guard import MAX_CONSECUTIVE_CLICK_MISSES, DesktopGuard
from jimmy_desktop.vision.desktop_tool import (
    DESKTOP_ACTIONS,
    DesktopToolValidationError,
    build_zoom_region_crop,
    validate_steps,
)
from jimmy_desktop.vision.task_files import (
    DialogInfo,
    TaskFiles,
    Win32DialogBackend,
    resolve_known_folder,
    sanitize_save_filename,
)
from jimmy_desktop.vision.uia_windows import BrowserTabInfo, UIAControl, UIASnapshot
from jimmy_desktop.vision.win_input import norm_to_physical, physical_to_norm
from jimmy_desktop.voice.gemini_live import (
    GeminiLiveController,
    build_mia_live_system_instruction,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ==============================================================================
# 1. Show Numbers Removal, VisionOverlay Pulse & Zero Hardcoded User Data (6 tests)
# ==============================================================================
def test_show_numbers_removed_from_vision_overlay_and_desktop_tool() -> None:
    assert not hasattr(vo_mod, "NumberOverlayController")
    assert not hasattr(vo_mod, "is_show_numbers_phrase")
    assert not hasattr(vo_mod, "parse_click_number_phrase")
    assert "show_numbers" not in DESKTOP_ACTIONS
    assert "click_number" not in DESKTOP_ACTIONS
    prompt = build_mia_live_system_instruction()
    assert "show_numbers" not in prompt.lower()
    assert "click_number" not in prompt.lower()


def test_vision_overlay_click_pulse_240ms_preserved() -> None:
    assert CLICK_PULSE_DURATION_MS == 240
    ov = VisionOverlayController(bounds_fn=lambda: (0, 0, 1920, 1080))
    ov.show_click_pulse(640, 360)
    assert ov.last_pulse == (640, 360, 240)
    ov.add_box(100, 100, 120, 40, text="Target")
    assert len(ov.annotations) == 1
    ov.clear_overlay()
    assert len(ov.annotations) == 0


def test_studio_quick_chips_have_no_show_numbers_and_keep_core_controls() -> None:
    src_txt = (PROJECT_ROOT / "src" / "jimmy_desktop" / "ui" / "studio_pages.py").read_text(encoding="utf-8")
    assert "Show numbers" not in src_txt
    assert '"show numbers"' not in src_txt
    assert "Open Notepad" in src_txt
    assert "Search YouTube" in src_txt


def test_edge_dock_and_floating_bar_core_signals_intact() -> None:
    dock_src = (PROJECT_ROOT / "src" / "jimmy_desktop" / "ui" / "edge_dock.py").read_text(encoding="utf-8")
    for sig in ("mic_toggled", "ask_mia_requested", "open_studio_requested", "quit_requested", "quick_chat_submitted"):
        assert sig in dock_src
    bar_src = (PROJECT_ROOT / "src" / "jimmy_desktop" / "ui" / "floating_bar.py").read_text(encoding="utf-8")
    for token in ("btn_stop", "btn_mic", "DoubleEscController", "dispatch_floating_command"):
        assert token in bar_src


def test_desktop_executor_rejects_removed_show_numbers_action() -> None:
    with pytest.raises(DesktopToolValidationError):
        validate_steps([{"action": "show_numbers", "effect": "none"}])


def test_zero_hardcoded_usernames_or_home_paths_in_src() -> None:
    src_dir = PROJECT_ROOT / "src" / "jimmy_desktop"
    bad_re = re.compile(r"C:\\\\?Users\\\\?anish|\bAnish\s+Pandey\b", re.IGNORECASE)
    hits: list[str] = []
    for py_file in src_dir.rglob("*.py"):
        txt = py_file.read_text(encoding="utf-8", errors="ignore")
        if bad_re.search(txt):
            hits.append(str(py_file.relative_to(PROJECT_ROOT)))
    assert hits == [], f"Hardcoded user path/name found in src/: {hits}"


# ==============================================================================
# 2. Typed-Input Gemini Live Auto-Wake Matrix (45 + 2 = 47 tests)
# ==============================================================================
class _AutoWakeFakeLive:
    def __init__(self, state_mode: str) -> None:
        self.running = state_mode in ("connecting", "connected")
        self.connected = state_mode == "connected"
        self.playback_queue = SimpleNamespace(is_playing=False)
        self.start_calls = 0
        self.sent_direct: list[str] = []
        self.queued: list[str] = []

    def start(self) -> bool:
        self.start_calls += 1
        self.running = True
        return True

    def send_text_command(self, text: str, *, jpeg_bytes: bytes | None = None, auto_start: bool = False) -> bool:
        if self.connected and self.running:
            self.sent_direct.append(text)
            return True
        if self.running or auto_start:
            if not self.running:
                self.start()
            self.queued.append(text)
            return True
        return False


@pytest.mark.parametrize("phrase", ["hello", "hi", "hey mia", "namaste", "kaise ho"])
@pytest.mark.parametrize("entrypoint", ["floating_bar", "quick_chat", "studio_chat"])
@pytest.mark.parametrize("live_state", ["idle_standby", "connecting", "connected"])
def test_typed_input_auto_wakes_gemini_live_and_never_fires_canned_greeting(
    tmp_path: Path,
    phrase: str,
    entrypoint: str,
    live_state: str,
) -> None:
    live = _AutoWakeFakeLive(live_state)
    hud_state = {"voice_on": live_state != "idle_standby", "activity": "idle" if live_state == "idle_standby" else "listening"}
    std_spoken: list[str] = []
    std_cancelled = [0]

    coord = AudioOutputCoordinator(
        voice_engine_mode_getter=lambda: "gemini_live",
        has_gemini_key_getter=lambda: True,
        gemini_live_ctrl=live,
        voice_engine=SimpleNamespace(stop_speaking=lambda: std_cancelled.__setitem__(0, std_cancelled[0] + 1)),
        standard_speak_fn=lambda txt, r=None: std_spoken.append(txt),
    )
    ur = UnifiedCommandRouter(
        router=LocalIntentRouter(training_log_path=tmp_path / "r.jsonl"),
        llm_client=None,
        local_engine=LocalReplyEngine(),
        audio_coordinator=coord,
        gemini_live_ctrl=live,
        voice_engine_mode_getter=lambda: "gemini_live",
        has_gemini_key_getter=lambda: True,
        has_any_api_key_getter=lambda: True,
        on_gemini_live_waking=lambda: hud_state.update({"voice_on": True, "activity": "listening"}),
    )

    out = ur.route_text(phrase, entrypoint=entrypoint)
    assert out.route == "gemini_live"
    assert out.used_local_reply_engine is False
    assert out.spoke_standard_tts is False
    assert std_spoken == []
    assert std_cancelled[0] >= 1
    assert hud_state["voice_on"] is True
    assert hud_state["activity"] == "listening"
    assert live.running is True
    if live_state == "idle_standby":
        assert live.start_calls == 1
        assert len(live.queued) == 1
    elif live_state == "connecting":
        assert len(live.queued) == 1
    else:
        assert len(live.sent_direct) == 1


def test_open_chrome_local_action_never_spams_edge_tts_in_gemini_live(tmp_path: Path) -> None:
    live = _AutoWakeFakeLive("connected")
    actions: list[tuple[str, bool]] = []
    ur = UnifiedCommandRouter(
        router=LocalIntentRouter(training_log_path=tmp_path / "r.jsonl"),
        gemini_live_ctrl=live,
        voice_engine_mode_getter=lambda: "gemini_live",
        has_gemini_key_getter=lambda: True,
        on_local_action=lambda intent, _p, _raw, speak_local, _ep: (actions.append((intent, speak_local)), "ok")[1],
    )
    out = ur.route_text("open chrome", entrypoint="floating_bar")
    assert out.route == "local_action"
    assert actions == [("open_app", False)]
    assert out.spoke_standard_tts is False


def test_typed_input_wakes_locked_sleep_and_starts_gemini_live(tmp_path: Path) -> None:
    mot = YukiMotionEngine(seed=1, auto_idle=True)
    mot.enter_locked_sleep()
    assert mot.manual_sleep_locked is True

    live = _AutoWakeFakeLive("idle_standby")
    ur = UnifiedCommandRouter(
        router=LocalIntentRouter(training_log_path=tmp_path / "r.jsonl"),
        gemini_live_ctrl=live,
        voice_engine_mode_getter=lambda: "gemini_live",
        has_gemini_key_getter=lambda: True,
        on_wake_from_sleep=lambda: mot.wake_from_sleep("stand"),
    )
    out = ur.route_text("hello", entrypoint="quick_chat")
    assert out.route == "gemini_live"
    assert mot.manual_sleep_locked is False
    assert mot.pose_key == "stand"


# ==============================================================================
# 3. Universal 3-Layer Precision Engine (75 tests)
# ==============================================================================
@pytest.mark.parametrize(
    "folder_key,expected_tail",
    [
        ("desktop", "Desktop"),
        ("documents", "Documents"),
        ("downloads", "Downloads"),
        ("pictures", "Pictures"),
        ("music", "Music"),
        ("videos", "Videos"),
        ("home", "UserHome"),
    ],
)
def test_resolve_known_folder_fallback_for_any_user(tmp_path: Path, folder_key: str, expected_tail: str) -> None:
    fake_home = tmp_path / "UserHome"
    p = resolve_known_folder(folder_key, sh_get_known_folder_fn=lambda _g: None, home=fake_home)
    assert p.name == expected_tail


def test_resolve_known_folder_supports_onedrive_redirect_and_non_c_drive() -> None:
    p1 = resolve_known_folder(
        "desktop",
        sh_get_known_folder_fn=lambda _g: r"C:\Users\OtherUser\OneDrive\Desktop",
    )
    assert str(p1) == r"C:\Users\OtherUser\OneDrive\Desktop"
    p2 = resolve_known_folder(
        "desktop",
        sh_get_known_folder_fn=lambda _g: r"D:\Users\Priya\Desktop",
    )
    assert str(p2) == r"D:\Users\Priya\Desktop"


def test_resolve_known_folder_handles_win32_exception_gracefully(tmp_path: Path) -> None:
    def _boom(_guid: str) -> str | None:
        raise OSError("SHGetKnownFolderPath unavailable")

    p = resolve_known_folder("documents", sh_get_known_folder_fn=_boom, home=tmp_path / "Alice")
    assert p == (tmp_path / "Alice" / "Documents")


@pytest.mark.parametrize(
    "raw_name,expected",
    [
        ("Miya Cutie.txt", "Miya Cutie.txt"),
        ("report 2026.docx", "report 2026.docx"),
        ('notes<bad>:*"?.txt', "notesbad.txt"),
        ("  hello world . ", "hello world"),
    ],
)
def test_sanitize_save_filename_valid_cases(raw_name: str, expected: str) -> None:
    assert sanitize_save_filename(raw_name) == expected


@pytest.mark.parametrize("bad_name", ["", "   ", "../evil.txt", "sub/file.txt", "a\\b.txt", "CON.txt", "NUL", "COM1"])
def test_sanitize_save_filename_rejects_traversal_and_reserved(bad_name: str) -> None:
    with pytest.raises(ValueError):
        sanitize_save_filename(bad_name)


def test_save_dialog_fast_path_writes_dynamic_full_path_under_1500ms(tmp_path: Path) -> None:
    written: list[str] = []
    closed = [False]
    now = [0.0]

    be = Win32DialogBackend(
        get_dialog_fn=lambda: DialogInfo(hwnd=100, class_name="#32770", title="Save As", owner_pid=1, owner_exe="notepad.exe"),
        find_edit_fn=lambda _h: 200,
        set_text_fn=lambda _e, txt: (written.append(txt), True)[1],
        get_text_fn=lambda _e: written[-1] if written else "",
        click_button_fn=lambda _d, _b: (closed.__setitem__(0, True), True)[1],
        is_open_fn=lambda _d: not closed[0],
        sleep_fn=lambda s: now.__setitem__(0, now[0] + s),
        clock_fn=lambda: now[0],
    )
    tf = TaskFiles(home_dir=tmp_path / "GuestUser", dialog_backend=be)
    ok, msg = tf.save_dialog(
        "Miya Cutie.txt",
        folder="desktop",
        sh_get_known_folder_fn=lambda _g: str(tmp_path / "GuestUser" / "OneDrive" / "Desktop"),
    )
    assert ok is True
    assert "Miya Cutie.txt" in msg
    assert written == [str(tmp_path / "GuestUser" / "OneDrive" / "Desktop" / "Miya Cutie.txt")]
    assert now[0] < 1.5


@pytest.mark.parametrize(
    "raw_url,expected",
    [
        ("github.com/openai", "https://github.com/openai"),
        ("https://google.com", "https://google.com"),
        ("http://example.org/test", "http://example.org/test"),
    ],
)
def test_normalize_browser_url_valid(raw_url: str, expected: str) -> None:
    assert normalize_browser_url(raw_url) == expected


@pytest.mark.parametrize("bad_url", ["javascript:alert(1)", "file:///C:/Windows/win.ini", "data:text/html,hi", "", "not a domain"])
def test_normalize_browser_url_blocks_unsafe(bad_url: str) -> None:
    with pytest.raises(ValueError):
        normalize_browser_url(bad_url)


@pytest.mark.parametrize(
    "query,expected_sub",
    [
        ("lofi music", "q=lofi+music"),
        ("aaj ka mausam Delhi", "q=aaj+ka+mausam+Delhi"),
    ],
)
def test_build_google_search_url(query: str, expected_sub: str) -> None:
    url = build_google_search_url(query)
    assert url.startswith("https://www.google.com/search?")
    assert expected_sub in url


class _FakeDriver:
    def __init__(self) -> None:
        self.pressed: list[str] = []
        self.typed: list[str] = []
        self.moves: list[tuple[int, int]] = []
        self.clicks: list[tuple[str, int]] = []

    def press(self, chord: str) -> None:
        self.pressed.append(chord)

    def type_text(self, txt: str) -> None:
        self.typed.append(txt)

    def move(self, x: int, y: int) -> None:
        self.moves.append((x, y))

    def click(self, btn: str, count: int) -> None:
        self.clicks.append((btn, count))


@pytest.mark.parametrize(
    "sub_action,kwargs,expected_key",
    [
        ("new_tab", {}, "primary+t"),
        ("new_tab", {"url": "openai.com"}, "primary+t"),
        ("new_tab", {"query": "weather today"}, "primary+t"),
        ("open_url", {"url": "python.org", "new_tab": False}, "primary+l"),
        ("open_url", {"url": "python.org", "new_tab": True}, "primary+t"),
        ("google_search", {"query": "best anime", "new_tab": True}, "primary+t"),
        ("close_tab", {}, "primary+w"),
        ("back", {}, "alt+left"),
        ("forward", {}, "alt+right"),
        ("refresh", {}, "primary+r"),
        ("reopen_tab", {}, "primary+shift+t"),
        ("find_on_page", {"query": "pricing"}, "primary+f"),
    ],
)
def test_execute_browser_action_keyboard_fast_paths(sub_action: str, kwargs: dict[str, Any], expected_key: str) -> None:
    drv = _FakeDriver()
    ok, _msg = execute_browser_action(
        sub_action,
        driver=drv,
        focus_browser_fn=lambda: True,
        sleep_fn=lambda _s: None,
        **kwargs,
    )
    assert ok is True
    assert expected_key in drv.pressed


def test_execute_browser_action_switch_tab_and_list_tabs_via_uia() -> None:
    drv = _FakeDriver()
    tabs = [
        BrowserTabInfo(id="t1", name="GitHub - Mia Desktop", selected=True, header=(120, 20), close=(210, 20)),
        BrowserTabInfo(id="t2", name="YouTube - Lofi", selected=False, header=(320, 20), close=(410, 20)),
    ]
    reader = SimpleNamespace(read_tabs=lambda header_only=True: ("w1", tabs))

    ok_list, msg_list = execute_browser_action("list_tabs", tab_reader=reader)
    assert ok_list is True and "YouTube - Lofi" in msg_list

    ok_sw, msg_sw = execute_browser_action(
        "switch_tab",
        title_contains="youtube",
        driver=drv,
        tab_reader=reader,
        focus_browser_fn=lambda: True,
    )
    assert ok_sw is True
    assert "YouTube" in msg_sw
    assert drv.moves == [(320, 20)]
    assert drv.clicks == [("left", 1)]


@pytest.mark.parametrize(
    "monitor_rect",
    [
        (0, 0, 1280, 720),
        (0, 0, 1366, 768),
        (0, 0, 1920, 1080),
        (0, 0, 2560, 1440),
        (0, 0, 3840, 2160),
        (-1920, 0, 1920, 1080),
    ],
)
@pytest.mark.parametrize("coord", [(-10, -10), (0, 0), (500, 500), (1000, 1000), (1200, 1200)])
def test_norm_to_physical_and_clamping_across_resolutions_and_origins(
    monitor_rect: tuple[int, int, int, int],
    coord: tuple[int, int],
) -> None:
    left, top, width, height = monitor_rect
    px, py = norm_to_physical(coord[0], coord[1], monitor_rect)
    assert left <= px <= left + width - 1
    assert top <= py <= top + height - 1
    if coord == (500, 500):
        nx, ny = physical_to_norm(px, py, monitor_rect)
        assert abs(nx - 500.0) <= 1.5
        assert abs(ny - 500.0) <= 1.5


@pytest.mark.parametrize("dpi_scale", [1.0, 1.25, 1.5, 2.0])
def test_norm_to_physical_with_dpi_scales(dpi_scale: float) -> None:
    px, py = norm_to_physical(500, 500, (0, 0, 1000, 600), dpi_scale=dpi_scale)
    assert px == int(round(500 * dpi_scale))
    assert py == int(round(300 * dpi_scale))


@pytest.mark.parametrize("cx,cy", [(500, 500), (0, 0), (1000, 1000)])
def test_zoom_region_crop_native_resolution_and_global_ruler(cx: int, cy: int) -> None:
    frame = Image.new("RGB", (1920, 1080), (30, 40, 60))
    canvas, meta, jpeg_bytes = build_zoom_region_crop(frame, cx, cy, span_norm=250.0, monitor_rect=(0, 0, 1920, 1080))
    assert 0.0 <= meta["x_norm_min"] < meta["x_norm_max"] <= 1000.0
    assert 0.0 <= meta["y_norm_min"] < meta["y_norm_max"] <= 1000.0
    assert canvas.width > 400 and canvas.height > 200
    assert jpeg_bytes.startswith(b"\xff\xd8")


def test_desktop_executor_zoom_region_and_click_element_and_anti_loop() -> None:
    frame = Image.new("RGB", (1280, 720), (20, 25, 35))
    snap = UIASnapshot(
        window="w1",
        app="chrome.exe",
        controls=(
            UIAControl(id="btn_save", role="button", name="Save", x=600, y=400, width=80, height=30),
        ),
    )
    cur_pos = [(100, 100)]
    moved: list[tuple[int, int]] = []
    clicked: list[tuple[str, int]] = []
    drv = SimpleNamespace(
        get_cursor_pos=lambda: cur_pos[0],
        move=lambda x, y: (cur_pos.__setitem__(0, (x, y)), moved.append((x, y))),
        click=lambda b, c: clicked.append((b, c)),
        release_modifiers=lambda: None,
    )
    ov = VisionOverlayController(bounds_fn=lambda: (0, 0, 1280, 720))
    ex = DesktopExecutor(
        driver=drv,
        approval_mode_getter=lambda: "hands_free",
        capture_fn=lambda: frame,
        snapshot_fn=lambda: snap,
        vision_overlay=ov,
        bounds_fn=lambda: (0, 0, 1280, 720),
        slow_motion=False,
        sleep_fn=lambda _s: None,
        enable_esc_hook=False,
    )
    res_zoom = ex.execute_steps([{"action": "zoom_region", "x": 500, "y": 500, "span": 200, "effect": "none"}])
    assert res_zoom.ok is True
    assert res_zoom.fresh_jpeg is not None and res_zoom.fresh_jpeg.startswith(b"\xff\xd8")

    res_el = ex.execute_steps([{"action": "click_element", "target": "Save", "effect": "none"}])
    assert res_el.ok is True
    assert len(clicked) == 1
    assert ov.last_pulse is not None

    # 2-miss anti-loop guard triggers recovery guidance listing UIA controls + Layer 0/1/2 options
    guard = DesktopGuard(sleep_fn=lambda _s: None)
    guard.after(frame, lambda: frame, {"action": "click", "x": 100, "y": 100}, retry_delay_ms=0)
    guard.after(frame, lambda: frame, {"action": "click", "x": 200, "y": 200}, retry_delay_ms=0)
    assert guard.consecutive_click_misses >= MAX_CONSECUTIVE_CLICK_MISSES
    guidance = guard.build_recovery_guidance(snap)
    assert "save_dialog" in guidance
    assert "browser_action" in guidance
    assert "zoom_region" in guidance
    assert "Save" in guidance


# ==============================================================================
# 4. Embodied Sleep Persona, Side-Edge Park & Locked Sleep Matrix (17 tests)
# ==============================================================================
def test_gemini_live_prompt_enforces_embodied_sleep_persona_and_3_layer_hierarchy() -> None:
    prompt = build_mia_live_system_instruction(char_name="Mia")
    assert "EMBODIED SLEEP PERSONA" in prompt
    assert "save_dialog" in prompt
    assert "browser_action" in prompt
    assert "click_element" in prompt
    assert "zoom_region" in prompt
    assert "show_numbers" not in prompt


def test_llm_client_prompt_enforces_embodied_sleep_persona(tmp_path: Path) -> None:
    vault = SecretVault(tmp_path / "s.bin")
    client = MultiProviderLLMClient(vault=vault)
    sys_prompt = client._build_system_prompt("go to sleep")
    assert "embodied animated desktop companion" in sys_prompt.lower()
    assert "never break character" in sys_prompt.lower()


def test_motion_engine_locked_sleep_survives_300_seconds_10000_ticks() -> None:
    mot = YukiMotionEngine(seed=42, auto_idle=True)
    mot.enter_locked_sleep()
    assert mot.manual_sleep_locked is True
    assert mot.pose_key == "sleep"

    for _ in range(10000):
        snap = mot.step(0.036)
        assert snap.pose_key == "sleep"
        assert mot.consume_walk_dx() == 0.0
    assert mot.manual_sleep_locked is True


@pytest.mark.parametrize("mood", ["idle", "listening", "speaking", "thinking", "happy", "playful", "bored", "annoyed"])
def test_motion_engine_locked_sleep_ignores_all_transient_moods(mood: str) -> None:
    mot = YukiMotionEngine(seed=7, auto_idle=True)
    mot.enter_locked_sleep()
    mot.set_mood(mood)
    snap = mot.step(0.036)
    assert mot.manual_sleep_locked is True
    assert mot.pose_key == "sleep"
    assert snap.pose_key == "sleep"


@pytest.mark.parametrize(
    "work_area",
    [
        (0, 0, 1280, 680),
        (0, 0, 1366, 728),
        (0, 0, 1920, 1040),
        (-1920, 0, 1920, 1040),
    ],
)
def test_side_edge_park_bounds_across_resolutions(work_area: tuple[int, int, int, int]) -> None:
    left, top, width, height = work_area
    px, py = compute_side_edge_park_pos(work_area, 220, 260)
    assert left <= px <= left + width - 220
    assert top <= py <= top + height - 260
    # Parked cleanly at the right edge
    assert px == left + width - 220 - 16


def test_gemini_live_check_sleep_phrase_variants() -> None:
    ctrl = GeminiLiveController(
        api_key_getter=lambda: "AIza" + "SyTestFakeKey12345",
        model_getter=lambda: "gemini-2.5-flash-native-audio-preview-12-2025",
        system_instruction_getter=lambda: "You are Mia.",
    )
    for phrase in ("go to sleep", "so jao", "so ja", "take a nap", "good night", "sleep now"):
        assert ctrl.check_sleep_phrase(phrase) is True
    for non_sleep in ("hello", "open chrome", "tell me a joke"):
        assert ctrl.check_sleep_phrase(non_sleep) is False


def test_explicit_wake_releases_manual_sleep_lock() -> None:
    mot = YukiMotionEngine(seed=3, auto_idle=True)
    mot.enter_locked_sleep()
    assert mot.manual_sleep_locked is True
    mot.wake_from_sleep("stand")
    assert mot.manual_sleep_locked is False
    assert mot.pose_key == "stand"


def test_silent_in_memory_som_excludes_containers_and_caches_centers() -> None:
    """build_som_annotated_jpeg draws [1]..[N] in-memory ONLY, skips giant containers, and returns exact centers."""
    from PIL import Image
    from jimmy_desktop.vision.desktop_tool import build_som_annotated_jpeg
    from jimmy_desktop.vision.uia_windows import UIAControl

    img = Image.new("RGB", (1280, 720), (30, 34, 42))
    controls = [
        UIAControl(id="p1", role="Pane", name="WholeWindow", x=0, y=0, width=1280, height=720),
        UIAControl(id="b1", role="button", name="Save", x=100, y=80, width=80, height=32),
        UIAControl(id="b2", role="button", name="Cancel", x=220, y=80, width=80, height=32),
        UIAControl(id="tiny", role="button", name="Dot", x=10, y=10, width=3, height=3),
    ]
    jpg, marks, table = build_som_annotated_jpeg(img, controls, (0, 0, 1280, 720))
    assert jpg[:2] == b"\xff\xd8"
    assert len(marks) == 2
    names = {m["name"] for m in marks.values()}
    assert names == {"Save", "Cancel"}
    for m in marks.values():
        if m["name"] == "Save":
            assert (m["cx"], m["cy"]) == (140, 96)
        elif m["name"] == "Cancel":
            assert (m["cx"], m["cy"]) == (260, 96)
    assert "WholeWindow" not in table


def test_scan_targets_click_mark_hits_exact_center_and_invalidates_stale_hwnd_or_ttl() -> None:
    from PIL import Image
    from jimmy_desktop.vision.desktop_executor import DesktopExecutor
    from jimmy_desktop.vision.uia_windows import UIAControl, UIASnapshot

    now = [100.0]
    cur_hwnd = [555]
    moved: list[tuple[int, int]] = []
    clicked: list[tuple[str, int]] = []

    class _MockDriver:
        def get_cursor_pos(self) -> tuple[int, int]:
            return moved[-1] if moved else (0, 0)

        def get_foreground_hwnd(self) -> int:
            return cur_hwnd[0]

        def move(self, x: int, y: int) -> None:
            moved.append((x, y))

        def click(self, btn: str, count: int) -> None:
            clicked.append((btn, count))

        def release_modifiers(self) -> None:
            pass

    img = Image.new("RGB", (1000, 600), (20, 24, 30))
    snap = UIASnapshot(
        window="w1",
        app="app.exe",
        controls=(
            UIAControl(id="b1", role="button", name="Alpha", x=100, y=100, width=80, height=40),
            UIAControl(id="b2", role="button", name="Beta", x=700, y=400, width=100, height=40),
        ),
    )
    ex = DesktopExecutor(
        driver=_MockDriver(),  # type: ignore[arg-type]
        approval_mode_getter=lambda: "hands_free",
        capture_fn=lambda: img,
        snapshot_fn=lambda: snap,
        bounds_fn=lambda: (0, 0, 1000, 600),
        slow_motion=False,
        sleep_fn=lambda _s: None,
        enable_esc_hook=False,
        som_ttl_sec=8.0,
        clock_fn=lambda: now[0],
    )
    res_scan = ex.execute_steps([{"action": "scan_targets", "effect": "none"}])
    assert res_scan.ok is True
    assert res_scan.fresh_jpeg is not None and res_scan.fresh_jpeg[:2] == b"\xff\xd8"
    beta_id = next(mid for mid, info in ex._som_cache_marks.items() if info["name"] == "Beta")

    # Click mark hits exact center of Beta (750, 420)
    res_click = ex.execute_steps([{"action": "click_mark", "mark_id": beta_id, "effect": "none"}])
    assert res_click.ok is True
    assert moved[-1] == (750, 420)
    assert clicked == [("left", 1)]

    # Changing foreground hwnd invalidates cache cleanly
    cur_hwnd[0] = 999
    res_stale = ex.execute_steps([{"action": "click_mark", "mark_id": beta_id, "effect": "none"}])
    assert res_stale.ok is False
    assert "scan_targets" in res_stale.summary

    # TTL expiry also invalidates cache cleanly
    cur_hwnd[0] = 555
    ex.execute_steps([{"action": "scan_targets", "effect": "none"}])
    now[0] += 10.0
    res_exp = ex.execute_steps([{"action": "click_mark", "mark_id": 1, "effect": "none"}])
    assert res_exp.ok is False


def test_auto_zoom_refine_gate_triggers_once_and_allows_zoom_verified_click() -> None:
    from PIL import Image
    from jimmy_desktop.vision.desktop_executor import DesktopExecutor
    from jimmy_desktop.vision.uia_windows import UIASnapshot

    clicked: list[tuple[str, int]] = []
    moved: list[tuple[int, int]] = []

    class _MockDriver:
        def get_cursor_pos(self) -> tuple[int, int]:
            return moved[-1] if moved else (0, 0)

        def get_foreground_hwnd(self) -> int:
            return 101

        def move(self, x: int, y: int) -> None:
            moved.append((x, y))

        def click(self, btn: str, count: int) -> None:
            clicked.append((btn, count))

        def release_modifiers(self) -> None:
            pass

    img1 = Image.new("RGB", (1000, 600), (20, 24, 30))
    img2 = Image.new("RGB", (1000, 600), (180, 190, 200))
    frames = [img1]

    ex = DesktopExecutor(
        driver=_MockDriver(),  # type: ignore[arg-type]
        approval_mode_getter=lambda: "hands_free",
        capture_fn=lambda: frames[0],
        snapshot_fn=lambda: UIASnapshot(window="YouTube - Google Chrome", app="chrome.exe", controls=()),
        bounds_fn=lambda: (0, 0, 1000, 600),
        slow_motion=False,
        sleep_fn=lambda _s: None,
        enable_esc_hook=False,
        auto_zoom_gate=True,
    )
    # 1. Raw unverified click on browser with no UIA hit -> returns 1:1 zoom crop without blind click
    r1 = ex.execute_steps([{"action": "click", "x": 350, "y": 420, "effect": "none"}])
    assert clicked == []
    assert r1.fresh_jpeg is not None and r1.fresh_jpeg[:2] == b"\xff\xd8"
    assert "zoom_verified=True" in r1.summary

    # 2. Re-issued with zoom_verified=True -> clicks immediately without looping
    frames[0] = img1
    def _cap_after_click():
        return img2 if clicked else img1
    ex._capture_fn = _cap_after_click
    r2 = ex.execute_steps([{"action": "click", "x": 350, "y": 420, "zoom_verified": True, "effect": "none"}])
    assert r2.ok is True
    assert clicked == [("left", 1)]


def test_zero_visible_show_numbers_ui_reintroduced() -> None:
    from pathlib import Path

    ui_dir = Path("src/jimmy_desktop/ui")
    for py_file in ui_dir.glob("*.py"):
        text = py_file.read_text(encoding="utf-8", errors="ignore")
        assert "Show Numbers" not in text, f"Show Numbers re-introduced in {py_file}"
        assert "NumberOverlay" not in text, f"NumberOverlay re-introduced in {py_file}"


def test_overlay_sleep_dispatch_sets_visible_sleep_pose_clears_speaking_and_parks_side() -> None:
    from PySide6.QtWidgets import QApplication
    from jimmy_desktop.characters.manager import CharacterManager
    from jimmy_desktop.config import AppSettings
    from jimmy_desktop.core.state_bus import CompanionStateBus
    from jimmy_desktop.ui.overlay_window import OverlayWindow

    _app = QApplication.instance() or QApplication([])
    bus = CompanionStateBus(active_character="cutiepie", behavior="FREE_ROAM", voice_on=True)
    ov = OverlayWindow(
        AppSettings(),
        CharacterManager(active_id="cutiepie"),
        None,
        None,
        None,
        state_bus=bus,
        enable_win_events=False,
    )
    try:
        ov.is_speaking = True
        ov.show()
        res = ov.actions.dispatch("sleep", speak_tts=False, show_feedback=False)
        assert res.ok is True
        assert bus.behavior == "SLEEP"
        assert ov.is_speaking is False
        assert ov.cutiepie_motion is not None
        assert ov.cutiepie_motion.manual_sleep_locked is True
        assert ov.cutiepie_motion.pose_key == "sleep"
        assert ov.cutiepie_snapshot is not None
        assert ov.cutiepie_snapshot.pose_key == "sleep"
        assert ov.cutiepie_snapshot.is_sleeping is True
        # Wake releases sleep lock and restores FREE_ROAM
        ov.actions.dispatch("wake", speak_tts=False, show_feedback=False)
        assert ov.cutiepie_motion.manual_sleep_locked is False
        assert bus.behavior == "FREE_ROAM"
        assert ov.cutiepie_motion.pose_key == "stand"
    finally:
        ov.close()


def test_hud_clears_speaking_state_and_hides_on_sleep_reset() -> None:
    from PySide6.QtWidgets import QApplication
    from jimmy_desktop.core.state_bus import CompanionStateBus
    from jimmy_desktop.ui.voice_subtitle_hud import VoiceSubtitleHUD

    _app = QApplication.instance() or QApplication([])
    bus = CompanionStateBus(voice_on=True)
    hud = VoiceSubtitleHUD(state_bus=bus)
    try:
        bus.set_voice_activity("speaking")
        hud.set_reply("Good night! So rahi hoon.")
        hud.show()
        assert hud._status_badge_spec()[0] == "SPEAKING"
        bus.set_voice_on(False)
        bus.set_voice_activity("off")
        hud.reset_and_hide()
        assert hud.isVisible() is False
        assert hud._status_badge_spec()[0] == "IDLE"
        assert hud.assistant_text == ""
    finally:
        hud.close()


def test_sleep_auto_wake_minutes_setting_default_and_clamping() -> None:
    from jimmy_desktop.config import AppSettings

    s_default = AppSettings()
    assert s_default.sleep_auto_wake_minutes == 0
    assert AppSettings(sleep_auto_wake_minutes=-5).clamp().sleep_auto_wake_minutes == 0
    assert AppSettings(sleep_auto_wake_minutes=15).clamp().sleep_auto_wake_minutes == 15
    assert AppSettings(sleep_auto_wake_minutes=999).clamp().sleep_auto_wake_minutes == 180
