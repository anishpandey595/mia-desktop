"""Comprehensive regression tests for Unified Command Routing, Audio Mutual Exclusion,
Mia Desktop v1.0.0 Branding Polish, Safe Pruning, and New-User Empty-APPDATA Onboarding.
"""

from __future__ import annotations

import importlib
import importlib.util
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from jimmy_desktop.brain.command_router import (
    NO_API_KEY_HINT,
    AudioOutputCoordinator,
    UnifiedCommandRouter,
)
from jimmy_desktop.brain.local_replies import LocalReplyEngine
from jimmy_desktop.brain.router import LocalIntentRouter
from jimmy_desktop.config import AppPaths, AppSettings, load_settings
from jimmy_desktop.security.vault import ENTROPY_BYTES, SecretVault
from jimmy_desktop.system.app_installer import (
    APP_USER_MODEL_ID as INSTALLER_AUMID,
    SHORTCUT_DESCRIPTION,
    SHORTCUT_NAME,
    install_windows_shortcuts,
)
from jimmy_desktop.system.build_info import APP_VERSION, format_version_banner
from jimmy_desktop.system.runtime_ops import build_diagnostics_bundle
from jimmy_desktop.ui.floating_bar import dispatch_floating_command
from jimmy_desktop.voice.gemini_live import GeminiLiveController

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class _FakeGeminiLiveCtrl:
    """Minimal hardware-safe fake mimicking GeminiLiveController connected / connecting / standby states."""

    def __init__(self, *, connected: bool, has_key: bool = True) -> None:
        self.running = connected
        self.has_key = has_key
        self.playback_queue = SimpleNamespace(is_playing=False)
        self.sent: list[tuple[str, bytes | None]] = []
        self.queued: list[tuple[str, bytes | None]] = []
        self.start_calls = 0

    def start(self) -> bool:
        self.start_calls += 1
        if not self.has_key:
            return False
        self.running = True
        return True

    def send_text_command(
        self,
        text: str,
        *,
        jpeg_bytes: bytes | None = None,
        auto_start: bool = False,
    ) -> bool:
        if self.running and self.start_calls == 0:
            self.sent.append((text, jpeg_bytes))
            return True
        if self.running or auto_start:
            if not self.running:
                if not self.start():
                    return False
            self.queued.append((text, jpeg_bytes))
            return True
        return False


class _FakeLLMClient:
    """Minimal LLM client with configurable availability (key present vs offline/keyless)."""

    def __init__(self, *, available: bool) -> None:
        self.provider_priority = ["gemini", "groq", "nvidia"]
        self.vault = SimpleNamespace(
            ordered_available_providers=lambda _prio=None: ["gemini"] if available else []
        )
        self.breaker = SimpleNamespace(is_open=lambda _p: False)


def _build_harness(mode: str, tmp_path: Path) -> tuple[UnifiedCommandRouter, dict[str, Any]]:
    """Build a fresh UnifiedCommandRouter + state trackers for one of the 4 engine modes."""
    state: dict[str, Any] = {
        "local_actions": [],
        "visual_waves": 0,
        "online_llm_calls": [],
        "offline_replies": [],
        "standard_tts_spoken": [],
        "standard_tts_cancelled": 0,
        "hints": [],
        "waking_calls": 0,
    }

    is_gemini_mode = mode in ("gemini_live_connected", "gemini_live_standby")
    has_gemini_key = is_gemini_mode
    has_any_key = mode != "offline_no_key"

    voice_engine = SimpleNamespace(
        stop_speaking=lambda: state.__setitem__("standard_tts_cancelled", state["standard_tts_cancelled"] + 1),
    )
    voice_ctrl = SimpleNamespace(
        cancel_playback=lambda: state.__setitem__("standard_tts_cancelled", state["standard_tts_cancelled"] + 1),
    )
    gemini_ctrl = _FakeGeminiLiveCtrl(
        connected=(mode == "gemini_live_connected"),
        has_key=has_gemini_key,
    )
    llm_client = _FakeLLMClient(available=has_any_key)

    coord = AudioOutputCoordinator(
        voice_engine_mode_getter=lambda: "gemini_live" if is_gemini_mode else "standard",
        has_gemini_key_getter=lambda: has_gemini_key,
        gemini_live_ctrl=gemini_ctrl,
        voice_engine=voice_engine,
        voice_ctrl=voice_ctrl,
        standard_speak_fn=lambda txt, reveal_fn=None: (
            state["standard_tts_spoken"].append(txt),
            reveal_fn() if callable(reveal_fn) else None,
        ),
    )

    def _on_local_action(intent: str, params: dict, raw: str, speak_local: bool, entrypoint: str) -> str:
        state["local_actions"].append((intent, params, raw, speak_local, entrypoint))
        if speak_local:
            coord.speak_standard(f"Done: {intent}")
        return f"Done: {intent}"

    def _on_offline_reply(reply_txt: str, user_text: str, entrypoint: str) -> None:
        state["offline_replies"].append((reply_txt, user_text, entrypoint))
        coord.speak_standard(reply_txt)

    ur = UnifiedCommandRouter(
        router=LocalIntentRouter(training_log_path=tmp_path / "router.jsonl"),
        llm_client=llm_client,
        local_engine=LocalReplyEngine(),
        audio_coordinator=coord,
        gemini_live_ctrl=gemini_ctrl,
        voice_engine_mode_getter=lambda: "gemini_live" if is_gemini_mode else "standard",
        has_gemini_key_getter=lambda: has_gemini_key,
        has_any_api_key_getter=lambda: has_any_key,
        smart_replies_online_getter=lambda: mode != "offline_no_key",
        vision_mode_getter=lambda: "off",
        char_name_getter=lambda: "Mia",
        char_id_getter=lambda: "cutiepie",
        on_local_action=_on_local_action,
        on_visual_wave=lambda: state.__setitem__("visual_waves", state["visual_waves"] + 1),
        on_online_llm=lambda txt, ep: state["online_llm_calls"].append((txt, ep)),
        on_offline_reply=_on_offline_reply,
        on_no_key_hint=lambda h: state["hints"].append(h),
        on_gemini_live_waking=lambda: state.__setitem__("waking_calls", state["waking_calls"] + 1),
    )
    state["gemini_ctrl"] = gemini_ctrl
    state["coord"] = coord
    return ur, state


# ==============================================================================
# 1. Conversational Greetings Matrix (5 greetings x 4 modes x 4 entrypoints = 80)
# ==============================================================================
@pytest.mark.parametrize("greeting", ["hello", "hi", "hey mia", "namaste", "नमस्ते"])
@pytest.mark.parametrize(
    "mode",
    ["gemini_live_connected", "gemini_live_standby", "standard_with_key", "offline_no_key"],
)
@pytest.mark.parametrize("entrypoint", ["floating_bar", "quick_chat", "studio_chat", "overlay"])
def test_greetings_routing_matrix_never_hijacks_active_ai(
    tmp_path: Path,
    greeting: str,
    mode: str,
    entrypoint: str,
) -> None:
    ur, st = _build_harness(mode, tmp_path)
    out = ur.route_text(greeting, entrypoint=entrypoint)

    assert out.entrypoint == entrypoint
    assert out.visual_wave_triggered is True
    assert st["visual_waves"] == 1
    assert st["local_actions"] == []

    if mode == "gemini_live_connected":
        assert out.route == "gemini_live"
        assert out.used_local_reply_engine is False
        assert out.spoke_standard_tts is False
        assert st["standard_tts_spoken"] == []
        assert st["standard_tts_cancelled"] >= 1
        assert len(st["gemini_ctrl"].sent) == 1
        assert st["online_llm_calls"] == []
        assert st["offline_replies"] == []
    elif mode == "gemini_live_standby":
        assert out.route == "gemini_live"
        assert out.used_local_reply_engine is False
        assert out.spoke_standard_tts is False
        assert st["standard_tts_spoken"] == []
        assert st["standard_tts_cancelled"] >= 1
        assert st["gemini_ctrl"].start_calls == 1
        assert len(st["gemini_ctrl"].queued) == 1
        assert st["waking_calls"] == 1
        assert st["offline_replies"] == []
    elif mode == "standard_with_key":
        assert out.route == "standard_llm"
        assert out.used_local_reply_engine is False
        assert len(st["online_llm_calls"]) == 1
        assert st["online_llm_calls"][0][1] == entrypoint
        assert st["offline_replies"] == []
        assert st["standard_tts_spoken"] == []
    else:
        assert out.route == "local_offline"
        assert out.used_local_reply_engine is True
        assert out.spoke_standard_tts is True
        assert len(st["offline_replies"]) == 1
        assert len(st["standard_tts_spoken"]) == 1
        assert out.hint_text == NO_API_KEY_HINT
        assert "Settings -> AI & Keys" in out.hint_text


# ==============================================================================
# 2. Free Conversational Chat Matrix (5 prompts x 4 modes = 20)
# ==============================================================================
@pytest.mark.parametrize(
    "prompt",
    ["kaise ho", "good morning", "tell me a joke", "what can you do", "कैसे हो"],
)
@pytest.mark.parametrize(
    "mode",
    ["gemini_live_connected", "gemini_live_standby", "standard_with_key", "offline_no_key"],
)
def test_free_chat_routes_to_active_ai_and_never_fires_canned_local_reply(
    tmp_path: Path,
    prompt: str,
    mode: str,
) -> None:
    ur, st = _build_harness(mode, tmp_path)
    out = ur.route_text(prompt, entrypoint="quick_chat")

    assert st["local_actions"] == []
    if mode in ("gemini_live_connected", "gemini_live_standby"):
        assert out.route == "gemini_live"
        assert out.used_local_reply_engine is False
        assert st["standard_tts_spoken"] == []
        assert st["offline_replies"] == []
        delivered = st["gemini_ctrl"].sent + st["gemini_ctrl"].queued
        assert len(delivered) == 1
    elif mode == "standard_with_key":
        assert out.route == "standard_llm"
        assert out.used_local_reply_engine is False
        assert len(st["online_llm_calls"]) == 1
        assert st["offline_replies"] == []
    else:
        assert out.route == "local_offline"
        assert out.used_local_reply_engine is True
        assert len(st["offline_replies"]) == 1
        assert out.reply_text.strip() != ""


# ==============================================================================
# 3. Explicit Local OS / Pose Commands Matrix (5 commands x 4 modes = 20)
# ==============================================================================
@pytest.mark.parametrize("cmd", ["sit", "stand", "walk", "wave", "volume kam kar"])
@pytest.mark.parametrize(
    "mode",
    ["gemini_live_connected", "gemini_live_standby", "standard_with_key", "offline_no_key"],
)
def test_explicit_local_actions_execute_locally_without_legacy_tts_spam_in_gemini_live(
    tmp_path: Path,
    cmd: str,
    mode: str,
) -> None:
    ur, st = _build_harness(mode, tmp_path)
    out = ur.route_text(cmd, entrypoint="floating_bar")

    assert out.route == "local_action"
    assert len(st["local_actions"]) == 1
    assert st["online_llm_calls"] == []
    assert st["offline_replies"] == []
    if mode in ("gemini_live_connected", "gemini_live_standby"):
        assert out.spoke_standard_tts is False
        assert st["standard_tts_spoken"] == []
    else:
        assert out.spoke_standard_tts is True
        assert len(st["standard_tts_spoken"]) == 1


# ==============================================================================
# 4. Empty / Whitespace Inputs Matrix (3 inputs x 4 entrypoints = 12)
# ==============================================================================
@pytest.mark.parametrize("raw", ["", "   ", "\t\n"])
@pytest.mark.parametrize("entrypoint", ["floating_bar", "quick_chat", "studio_chat", "overlay"])
def test_empty_and_whitespace_inputs_are_cleanly_ignored(
    tmp_path: Path,
    raw: str,
    entrypoint: str,
) -> None:
    ur, st = _build_harness("gemini_live_connected", tmp_path)
    out = ur.route_text(raw, entrypoint=entrypoint)
    assert out.route == "empty"
    assert st["local_actions"] == []
    assert st["visual_waves"] == 0
    assert st["online_llm_calls"] == []
    assert st["offline_replies"] == []
    assert st["gemini_ctrl"].sent == []


# ==============================================================================
# 5. Gemini Live Queuing, Auto-Wake & Pre-Audio Cancellation (3 tests)
# ==============================================================================
def test_gemini_live_queues_text_when_connecting_and_drains_on_ready() -> None:
    before_calls = [0]
    ctrl = GeminiLiveController(
        api_key_getter=lambda: "AIza" + "SyFakeLiveKey12345678",
        model_getter=lambda: "gemini-2.5-flash-native-audio-preview-12-2025",
        system_instruction_getter=lambda: "You are Mia.",
        on_before_audio=lambda: before_calls.__setitem__(0, before_calls[0] + 1),
    )
    # Simulate connecting state: running=True, _ws=None
    ctrl._running = True
    ctrl._ws = None
    assert ctrl.send_text_command("hello mia") is True
    assert before_calls[0] == 1
    drained = ctrl.drain_pending_text_commands()
    assert len(drained) == 1
    assert drained[0][0] == "hello mia"
    assert ctrl.drain_pending_text_commands() == []


def test_gemini_live_auto_starts_from_standby_and_queues_text(monkeypatch: pytest.MonkeyPatch) -> None:
    started = [0]
    ctrl = GeminiLiveController(
        api_key_getter=lambda: "AIza" + "SyFakeLiveKey12345678",
        model_getter=lambda: "gemini-2.5-flash-native-audio-preview-12-2025",
        system_instruction_getter=lambda: "You are Mia.",
    )

    def _fake_start() -> bool:
        started[0] += 1
        ctrl._running = True
        return True

    monkeypatch.setattr(ctrl, "start", _fake_start)
    # Without auto_start, stopped controller returns False (preserves legacy contract)
    assert ctrl.send_text_command("hello", auto_start=False) is False
    # With auto_start=True, wakes Gemini Live and queues text
    assert ctrl.send_text_command("hello", auto_start=True) is True
    assert started[0] == 1
    assert [t for t, _ in ctrl.drain_pending_text_commands()] == ["hello"]


def test_gemini_live_on_before_audio_aborts_standard_tts_on_send_and_pcm() -> None:
    aborted = [0]
    ctrl = GeminiLiveController(
        api_key_getter=lambda: "AIza" + "SyFakeLiveKey12345678",
        model_getter=lambda: "gemini-2.5-flash-native-audio-preview-12-2025",
        system_instruction_getter=lambda: "You are Mia.",
        on_before_audio=lambda: aborted.__setitem__(0, aborted[0] + 1),
    )
    ctrl._running = True
    ctrl.send_text_command("namaste")
    ctrl._notify_before_audio()
    assert aborted[0] == 2


# ==============================================================================
# 6. Audio Mutual-Exclusion Concurrency Tests (4 tests)
# ==============================================================================
def test_audio_coordinator_cancels_edge_tts_before_gemini_live_turn() -> None:
    events: list[str] = []
    ve = SimpleNamespace(stop_speaking=lambda: events.append("edge_stop"))
    vc = SimpleNamespace(cancel_playback=lambda: events.append("ctrl_cancel"))
    coord = AudioOutputCoordinator(
        voice_engine_mode_getter=lambda: "gemini_live",
        has_gemini_key_getter=lambda: True,
        voice_engine=ve,
        voice_ctrl=vc,
    )
    coord.prepare_for_gemini_live()
    assert "ctrl_cancel" in events
    assert "edge_stop" in events


def test_audio_coordinator_blocks_standard_tts_while_gemini_live_playing() -> None:
    spoken: list[str] = []
    revealed: list[bool] = []
    gl = SimpleNamespace(running=True, playback_queue=SimpleNamespace(is_playing=True))
    coord = AudioOutputCoordinator(
        voice_engine_mode_getter=lambda: "standard",
        has_gemini_key_getter=lambda: False,
        gemini_live_ctrl=gl,
        standard_speak_fn=lambda txt, r=None: spoken.append(txt),
    )
    assert coord.can_speak_standard() is False
    ok = coord.speak_standard("Hello", reveal_fn=lambda: revealed.append(True))
    assert ok is False
    assert spoken == []
    assert revealed == [True]


def test_audio_coordinator_blocks_standard_tts_when_gemini_live_selected() -> None:
    spoken: list[str] = []
    coord = AudioOutputCoordinator(
        voice_engine_mode_getter=lambda: "gemini_live",
        has_gemini_key_getter=lambda: True,
        gemini_live_ctrl=SimpleNamespace(running=False, playback_queue=SimpleNamespace(is_playing=False)),
        standard_speak_fn=lambda txt, r=None: spoken.append(txt),
    )
    assert coord.can_speak_standard() is False
    assert coord.speak_standard("Canned greeting") is False
    assert spoken == []


def test_audio_coordinator_multithreaded_exclusion_never_overlaps() -> None:
    """Stress concurrent Gemini Live audio start vs Standard TTS dispatch across threads."""
    overlap_detected = [False]
    state = {"gemini_playing": False, "std_playing": False}
    lock = threading.Lock()

    class _ConcurrentGL:
        running = True

        @property
        def playback_queue(self):
            with lock:
                return SimpleNamespace(is_playing=state["gemini_playing"])

    def _stop_std() -> None:
        with lock:
            state["std_playing"] = False

    def _speak_std(_txt: str, _reveal: Any = None) -> None:
        with lock:
            if state["gemini_playing"]:
                overlap_detected[0] = True
            state["std_playing"] = True
        time.sleep(0.001)
        with lock:
            state["std_playing"] = False

    coord = AudioOutputCoordinator(
        voice_engine_mode_getter=lambda: "standard",
        has_gemini_key_getter=lambda: False,
        gemini_live_ctrl=_ConcurrentGL(),
        voice_engine=SimpleNamespace(stop_speaking=_stop_std),
        standard_speak_fn=_speak_std,
    )

    def _gemini_worker() -> None:
        for _ in range(40):
            coord.prepare_for_gemini_live()
            with lock:
                state["gemini_playing"] = True
                if state["std_playing"]:
                    overlap_detected[0] = True
            time.sleep(0.001)
            with lock:
                state["gemini_playing"] = False

    def _std_worker() -> None:
        for _ in range(40):
            coord.speak_standard("test")

    t1 = threading.Thread(target=_gemini_worker)
    t2 = threading.Thread(target=_std_worker)
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)
    assert overlap_detected[0] is False


# ==============================================================================
# 7. Branding, Bloat, Empty-APPDATA Onboarding & DPAPI Entropy Tests (10 tests)
# ==============================================================================
def test_branding_zero_stale_strings_across_public_files() -> None:
    files = [
        PROJECT_ROOT / "pyproject.toml",
        PROJECT_ROOT / "run_mia.pyw",
        PROJECT_ROOT / "src" / "jimmy_desktop" / "system" / "app_installer.py",
        PROJECT_ROOT / "src" / "jimmy_desktop" / "system" / "build_info.py",
        PROJECT_ROOT / "src" / "jimmy_desktop" / "system" / "runtime_ops.py",
        PROJECT_ROOT / "README.md",
    ]
    forbidden = ("Jimmy Desktop", "Yuki Desktop", "5-Page Yuki Studio", "Face ID Guard")
    for fp in files:
        text = fp.read_text(encoding="utf-8")
        for bad in forbidden:
            assert bad not in text, f"Stale branding '{bad}' found in {fp.name}"


def test_app_user_model_id_matches_across_launcher_and_installer() -> None:
    spec = importlib.util.spec_from_file_location("run_mia_check", str(PROJECT_ROOT / "run_mia.pyw"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.APP_USER_MODEL_ID == "MiaDesktop.Companion.App"
    assert INSTALLER_AUMID == "MiaDesktop.Companion.App"
    assert mod.APP_USER_MODEL_ID == INSTALLER_AUMID


def test_installer_shortcut_targets_run_mia_pyw_and_mia_desktop_lnk(tmp_path: Path) -> None:
    assert SHORTCUT_NAME == "Mia Desktop.lnk"
    assert SHORTCUT_DESCRIPTION == "Mia Desktop — AI Desktop Companion"
    ico = tmp_path / "mia.ico"
    ico.write_bytes(b"")
    res = install_windows_shortcuts(
        project_root=PROJECT_ROOT,
        desktop_dir=tmp_path / "Desktop",
        start_menu_dir=tmp_path / "StartMenu",
        icon_path=ico,
        notify_shell=False,
    )
    assert res["desktop"].name == "Mia Desktop.lnk"
    assert res["launcher"].name == "run_mia.pyw"


def test_build_info_version_banner_is_mia_desktop_v1() -> None:
    assert APP_VERSION == "1.0.0"
    banner = format_version_banner()
    assert banner.startswith("Mia Desktop v1.0.0")


def test_diagnostics_bundle_header_is_mia_desktop(tmp_path: Path) -> None:
    bundle = build_diagnostics_bundle(AppSettings(), logs_dir=tmp_path / "logs")
    assert "=== Mia Desktop Diagnostics Bundle ===" in bundle
    assert "Yuki Desktop Diagnostics Bundle" not in bundle


def test_pruned_legacy_files_are_removed() -> None:
    removed = [
        PROJECT_ROOT / "run_jimmy.pyw",
        PROJECT_ROOT / "scripts" / "launch_jimmy.ps1",
        PROJECT_ROOT / "scripts" / "verify_live_fixes.py",
        PROJECT_ROOT / "scripts" / "verify_hud_reactions.py",
        PROJECT_ROOT / "scripts" / "verify_memory_restart.py",
        PROJECT_ROOT / "scripts" / "leak_audit.py",
        PROJECT_ROOT / "scripts" / "perf_probe.py",
        PROJECT_ROOT / "src" / "jimmy_desktop" / "ui" / "phase1_visual_proof.py",
        PROJECT_ROOT / "src" / "jimmy_desktop" / "ui" / "phase2_visual_proof.py",
        PROJECT_ROOT / "src" / "jimmy_desktop" / "ui" / "phase3_visual_proof.py",
        PROJECT_ROOT / "src" / "jimmy_desktop" / "ui" / "phase4_visual_proof.py",
        PROJECT_ROOT / "src" / "jimmy_desktop" / "ui" / "phase5_visual_proof.py",
        PROJECT_ROOT / "src" / "jimmy_desktop" / "ui" / "phase6_visual_proof.py",
    ]
    for fp in removed:
        assert not fp.exists(), f"Legacy file should be pruned: {fp}"


def test_clean_imports_after_pruning_and_dpapi_entropy_preserved() -> None:
    assert ENTROPY_BYTES == b"JimmyDesktop-DPAPI-Secrets-v1"
    for mod_name in (
        "jimmy_desktop.main",
        "jimmy_desktop.brain.command_router",
        "jimmy_desktop.brain.router",
        "jimmy_desktop.voice.gemini_live",
        "jimmy_desktop.ui.floating_bar",
        "jimmy_desktop.system.app_installer",
        "jimmy_desktop.system.build_info",
        "jimmy_desktop.system.runtime_ops",
    ):
        assert importlib.import_module(mod_name) is not None


def test_fresh_empty_appdata_onboarding_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APPDATA", str(tmp_path))
    paths = AppPaths.from_root()
    paths.ensure_dirs()
    settings = load_settings(paths.settings_json)
    vault = SecretVault(paths.secrets_bin)
    assert vault.has_key("gemini") is False
    assert settings.active_character == "cutiepie"

    ur, st = _build_harness("offline_no_key", tmp_path)
    out = ur.route_text("hello", entrypoint="studio_chat")
    assert out.route == "local_offline"
    assert out.hint_text == NO_API_KEY_HINT
    assert len(st["hints"]) == 1


def test_no_api_key_hint_is_subtle_and_non_nagging(tmp_path: Path) -> None:
    ur, st = _build_harness("offline_no_key", tmp_path)
    out1 = ur.route_text("hello", entrypoint="quick_chat")
    out2 = ur.route_text("kaise ho", entrypoint="quick_chat")
    out3 = ur.route_text("tell me a joke", entrypoint="studio_chat")
    assert out1.hint_text == NO_API_KEY_HINT
    assert out2.hint_text == ""
    assert out3.hint_text == ""
    assert len(st["hints"]) == 1


def test_floating_bar_dispatch_uses_unified_router_when_provided(tmp_path: Path) -> None:
    ur, st = _build_harness("gemini_live_standby", tmp_path)
    route = dispatch_floating_command("hello", unified_router=ur)
    assert route == "gemini_live"
    assert st["visual_waves"] == 1
    assert st["standard_tts_spoken"] == []
    assert len(st["gemini_ctrl"].queued) == 1


# ==============================================================================
# 8. Focused State-Machine Tests: Live Mic Upgrade & Floating Bar HUD Cleanup
# ==============================================================================
def test_gemini_live_upgrade_from_text_only_to_live_mic(monkeypatch: pytest.MonkeyPatch) -> None:
    statuses: list[str] = []
    ctrl = GeminiLiveController(
        api_key_getter=lambda: "AIza" + "SyFakeLiveKey12345678",
        model_getter=lambda: "gemini-2.5-flash-native-audio-preview-12-2025",
        system_instruction_getter=lambda: "You are Mia.",
        on_status=statuses.append,
    )
    # Prevent spawning real network thread while testing state transitions
    monkeypatch.setattr(ctrl, "_run_thread", lambda: None)

    assert ctrl.start(mic_enabled=False) is True
    assert ctrl.running is True
    assert ctrl.is_mic_enabled is False

    # Upgrading from text-only -> live mic must NOT no-op and must not emit 'Live Stopped' flicker
    assert ctrl.enable_live_mic() is True
    assert ctrl.running is True
    assert ctrl.is_mic_enabled is True
    assert "Live Stopped" not in statuses
    ctrl.stop()


def test_subtitle_hud_never_shows_listening_when_voice_off_and_resets_cleanly() -> None:
    from PySide6.QtWidgets import QApplication
    from jimmy_desktop.core.state_bus import CompanionStateBus
    from jimmy_desktop.ui.voice_subtitle_hud import VoiceSubtitleHUD

    _app = QApplication.instance() or QApplication([])
    bus = CompanionStateBus(voice_on=False)
    bus.set_voice_activity("thinking")
    hud = VoiceSubtitleHUD(state_bus=bus)
    try:
        assert "listening" not in hud._listening_label().lower()
        bus.set_voice_activity("speaking")
        assert "listening" not in hud._listening_label().lower()
        hud.set_status("Asking Mia...")
        hud.show()
        hud.reset_and_hide()
        assert hud.isVisible() is False
        assert hud.status_text == ""
    finally:
        hud.close()


def test_floating_bar_stop_and_double_esc_hide_fire_cleanup_callbacks() -> None:
    from PySide6.QtWidgets import QApplication
    from jimmy_desktop.ui.floating_bar import create_floating_command_bar

    _app = QApplication.instance() or QApplication([])
    now = [10.0]
    events: list[str] = []
    bar = create_floating_command_bar(
        on_stop=lambda: events.append("stop"),
        on_hide=lambda: events.append("hide"),
        clock_fn=lambda: now[0],
    )
    try:
        bar.show()
        assert bar.handle_escape_key() == "stop"
        now[0] = 10.4
        assert bar.handle_escape_key() == "hide"
        assert events == ["stop", "hide"]
        assert bar.isVisible() is False
    finally:
        bar.close()


def test_screen_vision_gate_excludes_greetings_and_normal_chat() -> None:
    from jimmy_desktop.brain.command_router import is_explicit_screen_vision_request

    for normal in ("hello", "hi mia", "how are you", "what is your name", "tell me a joke"):
        assert is_explicit_screen_vision_request(normal) is False
    for explicit in ("what is on my screen", "screen dekho", "analyze screen", "click on Connect"):
        assert is_explicit_screen_vision_request(explicit) is True


def test_gemini_live_session_gen_prevents_stale_thread_clobber() -> None:
    """Monotonic session_gen guarantees an exiting prior worker never clears a newer session's _running/_loop."""
    import asyncio

    ctrl = GeminiLiveController(
        api_key_getter=lambda: "AIza-fake-key",
        model_getter=lambda: "gemini-2.5-flash-native-audio-preview-12-2025",
        system_instruction_getter=lambda: "sys",
    )

    async def _fast_noop_supervisor(gen: int | None = None) -> None:
        await asyncio.sleep(0.01)

    ctrl._session_supervisor = _fast_noop_supervisor  # type: ignore[method-assign]
    assert ctrl.start(mic_enabled=False) is True
    gen1 = ctrl.session_gen
    # Simulate a newer generation already active before gen1 finishes cleanup
    with ctrl._lock:
        ctrl._session_gen = gen1 + 1
        ctrl._running = True
    ctrl._run_thread(gen=gen1)
    assert ctrl.running is True
    assert ctrl.session_gen == gen1 + 1
    ctrl.stop(emit_stopped=False)


def test_gemini_live_handshake_timeout_retries_once_and_fails_visibly() -> None:
    """A stalled WebSocket/setup handshake times out cleanly, retries once, then emits error + fallback (never hangs)."""
    import asyncio

    errors: list[str] = []
    fallbacks: list[str] = []
    calls = [0]

    ctrl = GeminiLiveController(
        api_key_getter=lambda: "AIza-fake-key",
        model_getter=lambda: "gemini-2.5-flash-native-audio-preview-12-2025",
        system_instruction_getter=lambda: "sys",
        on_error=errors.append,
        on_fallback_needed=fallbacks.append,
    )

    async def _always_timeout(_api_key: str, _model: str, _gen: int | None = None) -> bool:
        calls[0] += 1
        raise asyncio.TimeoutError("simulated 8s handshake timeout")

    ctrl._run_single_session = _always_timeout  # type: ignore[method-assign]
    ctrl._session_gen = 1
    ctrl._stop_event.clear()
    asyncio.run(ctrl._session_supervisor(gen=1))
    assert calls[0] == 2  # initial attempt + 1 automatic retry
    assert errors and "timeout" in errors[0].lower()
    assert fallbacks and "timed out" in fallbacks[0].lower()


def test_studio_hey_mia_pill_pauses_when_mic_on() -> None:
    """Studio header must NEVER display '\"Hey Mia\" Active' simultaneously with 'Mic on'."""
    from PySide6.QtWidgets import QApplication
    from jimmy_desktop.core.state_bus import CompanionStateBus
    from jimmy_desktop.ui.studio_pages import MiaHubPage

    _app = QApplication.instance() or QApplication([])
    bus = CompanionStateBus(voice_on=False, wake_word_enabled=True)
    # Lightweight bound check on _sync_status / _sync_hey_mia_link contract
    dummy = SimpleNamespace(
        state_bus=bus,
        mia_status_lbl=SimpleNamespace(text="", setText=lambda t: None),
        btn_mic_pill=SimpleNamespace(text=""),
        btn_hey_mia_link=SimpleNamespace(text=""),
    )
    dummy.btn_mic_pill.setText = lambda t: setattr(dummy.btn_mic_pill, "text", t)
    dummy.btn_hey_mia_link.setText = lambda t: setattr(dummy.btn_hey_mia_link, "text", t)
    dummy._sync_hey_mia_link = lambda en: MiaHubPage._sync_hey_mia_link(dummy, en)

    MiaHubPage._sync_status(dummy)
    assert dummy.btn_mic_pill.text == "Mic off"
    assert dummy.btn_hey_mia_link.text == '"Hey Mia" Active'

    bus.set_voice_on(True)
    MiaHubPage._sync_status(dummy)
    assert dummy.btn_mic_pill.text == "Mic on"
    assert dummy.btn_hey_mia_link.text == '"Hey Mia" Paused (Mic on)'

    bus.set_voice_on(False)
    MiaHubPage._sync_status(dummy)
    assert dummy.btn_mic_pill.text == "Mic off"
    assert dummy.btn_hey_mia_link.text == '"Hey Mia" Active'


def test_subtitle_hud_clears_stale_text_on_reset_and_clear_transient() -> None:
    from PySide6.QtWidgets import QApplication
    from jimmy_desktop.core.state_bus import CompanionStateBus
    from jimmy_desktop.ui.voice_subtitle_hud import VoiceSubtitleHUD

    _app = QApplication.instance() or QApplication([])
    bus = CompanionStateBus(voice_on=False)
    hud = VoiceSubtitleHUD(state_bus=bus)
    try:
        hud.set_transcript("go to sleep")
        hud.set_reply("Good night! So rahi hoon.")
        hud.reset_and_hide()
        assert hud.user_text == ""
        assert hud.assistant_text == ""
        assert hud.status_text == ""
        hud.set_reply("stale reply")
        hud.clear_transient_text()
        assert hud.assistant_text == ""
    finally:
        hud.close()


def test_overlay_ensure_visible_on_screen_clamps_offscreen_position() -> None:
    from PySide6.QtWidgets import QApplication
    from jimmy_desktop.characters.manager import CharacterManager
    from jimmy_desktop.config import AppSettings
    from jimmy_desktop.core.state_bus import CompanionStateBus
    from jimmy_desktop.ui.overlay_window import OverlayWindow

    _app = QApplication.instance() or QApplication([])
    settings = AppSettings()
    bus = CompanionStateBus(active_character="cutiepie", behavior="FREE_ROAM")
    char_mgr = CharacterManager(active_id="cutiepie")
    ov = OverlayWindow(settings, char_mgr, None, None, None, state_bus=bus, enable_win_events=False)
    try:
        ov.move(-5000, -5000)
        ov.hide()
        clamped = ov.ensure_visible_on_screen()
        avail = ov._primary_avail_rect()
        assert ov.isVisible() is True
        assert avail.contains(clamped)
        assert ov._anim_timer.isActive() is True
        if ov.cutiepie_motion is not None:
            assert ov._cutiepie_timer.isActive() is True
    finally:
        ov.close()


def test_desktop_guard_aim_preserves_exact_click_inside_large_browser_container() -> None:
    """Raw clicks on a YouTube video thumbnail must NOT snap to a giant Pane/Document container center."""
    from jimmy_desktop.vision.desktop_guard import DesktopGuard
    from jimmy_desktop.vision.uia_windows import UIAControl, UIASnapshot

    guard = DesktopGuard()
    snap = UIASnapshot(
        window="YouTube - Google Chrome",
        app="chrome.exe",
        controls=(
            UIAControl(id="pane1", name="YouTube", role="Pane", x=0, y=80, width=1366, height=688),
            UIAControl(id="doc1", name="Akbar Birbal - YouTube", role="Document", x=0, y=110, width=1366, height=630),
        ),
    )
    step = {"action": "click", "x": 280.0, "y": 420.0, "target": "Akbar Birbal first video"}
    aimed = guard.aim(step, snap, (0, 0, 1366, 768))
    assert aimed["x"] == pytest.approx(280.0, abs=0.5)
    assert aimed["y"] == pytest.approx(420.0, abs=0.5)


