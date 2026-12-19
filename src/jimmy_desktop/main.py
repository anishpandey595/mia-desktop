"""V2/V3 Main Entrypoint: Bounded Overlay + Liquid-Glass Edge Dock + Tray + Ctrl+Shift+J Hotkey."""

from __future__ import annotations

import argparse
import faulthandler
import logging
import os
import sys
from pathlib import Path
from typing import IO

_SRC_DIR = Path(__file__).resolve().parent.parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

log = logging.getLogger(__name__)
_FAULT_LOG_FH: IO[str] | None = None


def enable_native_faulthandler(appdata_root: Path | None = None) -> Path | None:
    """Enable faulthandler writing native segfault tracebacks to %APPDATA%\\YukiDesktop\\launcher_error.log."""
    global _FAULT_LOG_FH
    from jimmy_desktop.config import get_app_data_dir

    base = Path(appdata_root) if appdata_root is not None else get_app_data_dir()
    try:
        base.mkdir(parents=True, exist_ok=True)
        log_path = base / "launcher_error.log"
        if _FAULT_LOG_FH is None or _FAULT_LOG_FH.closed:
            _FAULT_LOG_FH = log_path.open("a", encoding="utf-8", buffering=1)
        faulthandler.enable(file=_FAULT_LOG_FH, all_threads=True)
        return log_path
    except Exception:
        return None


def run_self_check(online: bool = False) -> int:
    """Comprehensive verification: OS, lazy imports, DPAPI, zero-Devanagari, AST blur scan, secrets, models & providers."""
    from jimmy_desktop.system.self_check import run_comprehensive_self_check

    code, checks = run_comprehensive_self_check(online=online)
    for c in checks:
        tag = "PASS" if c.ok else "FAIL"
        print(f"[{tag}] {c.name}: {c.detail}")
    print(f"SELF_CHECK_{'OK' if code == 0 else 'FAILED'} | passed={sum(1 for c in checks if c.ok)}/{len(checks)}")
    return code


def run_brain_sim() -> int:
    """Headlessly simulate 24h in Asia/Kolkata (<10s) with an injectable fake clock and print transitions."""
    import tempfile
    import time as _time
    from datetime import datetime, timedelta
    from jimmy_desktop.brain.brain import YukiBrain
    from jimmy_desktop.brain.state import IST_TZ

    t_wall0 = _time.perf_counter()
    sim_now = [datetime(2026, 12, 18, 23, 50, 0, tzinfo=IST_TZ)]
    sim_idle = [0.0]
    sim_quns = [5]

    with tempfile.TemporaryDirectory() as tmp_dir:
        brain = YukiBrain(
            state_path=Path(tmp_dir) / "sim_brain_state.json",
            clock_fn=lambda: sim_now[0],
            idle_fn=lambda: sim_idle[0],
            notif_state_fn=lambda: sim_quns[0],
            char_name_fn=lambda: "Mia",
            persist_interval_sec=99999.0,
            load_persisted=False,
        )

        last_phase = brain.state.circadian_phase
        last_mood = brain.state.mood_label
        transitions = 0
        proactive_count = 0
        greetings_count = 0
        max_tick_ms = 0.0

        def _log(msg: str) -> None:
            print(f"[BRAIN-SIM {sim_now[0].strftime('%m-%d %H:%M:%S')}] {msg}")

        _log(f"start phase={last_phase} mood={last_mood}")
        total_ticks = (24 * 3600) // 5  # 17,280 x 5s ticks across 24 hours
        for step_idx in range(total_ticks):
            t_local = sim_now[0]
            h, m, s = t_local.hour, t_local.minute, t_local.second

            # Scripted 24h events in Asia/Kolkata:
            if (h, m, s) == (23, 52, 0):
                out = brain.record_interaction("compliment", persist=False)
                _log(f"event=compliment -> mood={out.mood_label}")
                sim_idle[0] = 0.0
            elif (h, m, s) == (2, 30, 0):
                out = brain.record_interaction("poke", persist=False)
                sim_idle[0] = 0.0
                _log(f"event=sleep_poke -> phase={out.circadian_phase} mood={out.mood_label} say={out.speech_text!r}")
                last_phase = out.circadian_phase
                last_mood = out.mood_label
                transitions += 1
            elif (h, m, s) == (10, 0, 0):
                sim_quns[0] = 3  # D3D fullscreen
                sim_idle[0] = 15.0
                _log("event=fullscreen_started (QUNS_RUNNING_D3D_FULL_SCREEN)")
            elif (h, m, s) == (10, 40, 0):
                sim_quns[0] = 5  # Back to desktop
                sim_idle[0] = 10.0
                _log("event=fullscreen_ended (QUNS_ACCEPTS_NOTIFICATIONS)")
            elif (h, m, s) == (12, 15, 0):
                for _p in range(4):
                    out = brain.record_interaction("poke", persist=False)
                sim_idle[0] = 0.0
                _log(f"event=rapid_pokes_x4 -> mood={out.mood_label} annoy={brain.state.annoyance:.1f}")
            elif (h, m, s) == (15, 0, 0):
                out = brain.record_interaction("pat", persist=False)
                sim_idle[0] = 0.0
                _log(f"event=gentle_pat -> mood={out.mood_label} affect={brain.state.affection:.1f}")
            elif (h, m, s) == (18, 0, 0):
                sim_idle[0] = 45.0  # User active at desktop, not interacting with companion -> boredom builds

            out = brain.tick(persist=False)
            max_tick_ms = max(max_tick_ms, out.tick_elapsed_ms)

            if out.circadian_phase != last_phase or out.mood_label != last_mood or out.speech_text:
                transitions += 1
                if out.speech_kind == "proactive":
                    proactive_count += 1
                elif out.speech_kind == "circadian_greeting":
                    greetings_count += 1
                _log(
                    f"phase={last_phase}->{out.circadian_phase} mood={last_mood}->{out.mood_label} "
                    f"fps={'ambient' if out.ambient_fps else 'normal'} kind={out.speech_kind or '-'} "
                    f"say={out.speech_text!r}"
                )
                last_phase = out.circadian_phase
                last_mood = out.mood_label

            sim_now[0] = t_local + timedelta(seconds=5)
            # Keep user active during work hours unless idle-sleeping or idle-boredom test
            if (h == 23 and m >= 53) or (0 <= h < 7):
                sim_idle[0] += 5.0
            elif 18 <= h < 20:
                sim_idle[0] = 30.0  # Active user at keyboard -> proactive trigger window
            else:
                sim_idle[0] = 20.0

        brain.flush()
    wall_sec = _time.perf_counter() - t_wall0
    print(
        f"BRAIN_SIM_OK | ticks={total_ticks} | transitions={transitions} | "
        f"greetings={greetings_count} | proactive={proactive_count} | "
        f"max_tick_ms={max_tick_ms:.3f} | wall_sec={wall_sec:.3f}"
    )
    return 0


def perform_clean_app_shutdown(
    *,
    app: object | None = None,
    watchdog_timer: object | None = None,
    wake_ctrl: object | None = None,
    gemini_live_ctrl: object | None = None,
    desktop_executor: object | None = None,
    voice_ctrl: object | None = None,
    voice_engine: object | None = None,
    downloads_importer: object | None = None,
    hotkey_mgr: object | None = None,
    cam_worker: object | None = None,
    subtitle_hud: object | None = None,
    dock: object | None = None,
    overlay: object | None = None,
    studio_win: object | None = None,
    tray: object | None = None,
    paths_root: Path | None = None,
    guard: object | None = None,
    skip_mutex: bool = False,
    clear_meta_fn: object | None = None,
    thread_pool: object | None = None,
    quit_app: bool = False,
) -> None:
    """Single shared shutdown sequence ensuring zero leftover threads, hooks, tray ghosts, or pythonw.exe."""
    for step_fn in (
        lambda: watchdog_timer.stop() if watchdog_timer is not None and hasattr(watchdog_timer, "stop") else None,
        lambda: wake_ctrl.stop() if wake_ctrl is not None and hasattr(wake_ctrl, "stop") else None,
        lambda: gemini_live_ctrl.stop() if gemini_live_ctrl is not None and hasattr(gemini_live_ctrl, "stop") else None,
        lambda: desktop_executor.close() if desktop_executor is not None and hasattr(desktop_executor, "close") else None,
        lambda: voice_ctrl.stop() if voice_ctrl is not None and hasattr(voice_ctrl, "stop") else None,
        lambda: voice_engine.stop_speaking() if voice_engine is not None and hasattr(voice_engine, "stop_speaking") else None,
        lambda: downloads_importer.stop() if downloads_importer is not None and hasattr(downloads_importer, "stop") else None,
        lambda: hotkey_mgr.stop() if hotkey_mgr is not None and hasattr(hotkey_mgr, "stop") else None,
        lambda: cam_worker.stop() if cam_worker is not None and hasattr(cam_worker, "stop") else None,
        lambda: subtitle_hud.close() if subtitle_hud is not None and hasattr(subtitle_hud, "close") else None,
        lambda: dock.close() if dock is not None and hasattr(dock, "close") else None,
        lambda: overlay.close() if overlay is not None and hasattr(overlay, "close") else None,
        lambda: studio_win.shutdown() if studio_win is not None and hasattr(studio_win, "shutdown") else None,
        lambda: tray.hide() if tray is not None and hasattr(tray, "hide") else None,
        lambda: thread_pool.waitForDone(400) if thread_pool is not None and hasattr(thread_pool, "waitForDone") else None,
    ):
        try:
            step_fn()
        except Exception:
            pass

    if not skip_mutex:
        try:
            if clear_meta_fn is not None and paths_root is not None:
                clear_meta_fn(paths_root, expected_pid=os.getpid())
        except Exception:
            pass
        try:
            if guard is not None and hasattr(guard, "release"):
                guard.release()
        except Exception:
            pass

    if quit_app and app is not None and hasattr(app, "quit"):
        try:
            app.quit()
        except Exception:
            pass


def _build_tray_icon():
    from jimmy_desktop.system.app_installer import load_app_qicon

    return load_app_qicon()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mia Desktop — Apple-Glass Companion")
    parser.add_argument("--version", action="store_true", help="Print version & BUILD_ID and exit")
    parser.add_argument("--voice-selftest", default="", metavar="WAV", help="Run VAD -> STT -> Router self-test on a WAV file and exit")
    parser.add_argument("--self-check", action="store_true", help="Run headless self-check and exit")
    parser.add_argument("--brain-sim", action="store_true", help="Headlessly simulate 24h YukiBrain circadian/mood/proactive transitions and exit")
    parser.add_argument("--online", action="store_true", help="Include live online provider key check in --self-check")
    parser.add_argument("--install-shortcut", action="store_true", help="Generate Yuki app icon and install Desktop + Start Menu shortcuts")
    parser.add_argument("--tray", action="store_true", help="Start hidden in tray + edge dock")
    parser.add_argument("--visual-proof", action="store_true", help="Run live desktop Phase 1 visual sharpness proof")
    parser.add_argument("--demo-dock-states", action="store_true", help="Render Phase 1 dock_states contact sheets")
    parser.add_argument("--demo-phase2", action="store_true", help="Render Phase 2 character states, animation strip & live perch demo")
    parser.add_argument("--demo-phase3", action="store_true", help="Render Phase 3 Studio contact sheets & live 5s drag interval check")
    parser.add_argument("--demo-phase4", action="store_true", help="Render Phase 4 lip-sync, speech bubble, API vault & FSM plots")
    parser.add_argument("--demo-phase5", action="store_true", help="Render Phase 5 scanner ring, Privacy Shield, camera dots & 60s guard timeline")
    parser.add_argument("--demo-phase6", action="store_true", help="Render Phase 6 Guide Mode, Act Dry-Run, Confirmation Dialog & Visual Regression")
    parser.add_argument("--perf-scenario", default="", help="Internal scenario hook for scripts/perf_probe.py")
    args = parser.parse_args(argv)

    if args.version:
        from jimmy_desktop.system.build_info import format_version_banner

        print(format_version_banner())
        return 0

    if args.voice_selftest:
        from jimmy_desktop.voice.stt_tts import run_voice_selftest

        rep = run_voice_selftest(args.voice_selftest)
        print(f"VOICE_SELFTEST | ok={rep.get('ok')} | stages={rep}")
        return 0 if rep.get("ok") else 1

    if args.self_check:
        return run_self_check(online=bool(args.online))

    if args.brain_sim:
        return run_brain_sim()

    if args.install_shortcut:
        from jimmy_desktop.system.app_installer import build_anime_app_icon, install_windows_shortcuts

        ico_p, png_p = build_anime_app_icon()
        res = install_windows_shortcuts(icon_path=ico_p)
        print(f"ICON: {ico_p} | PNG: {png_p}")
        print(f"DESKTOP: {res['desktop']}")
        print(f"START_MENU: {res['start_menu']}")
        return 0

    from jimmy_desktop.system.app_installer import load_app_qicon, set_windows_app_user_model_id

    set_windows_app_user_model_id()

    from PySide6.QtCore import Qt
    from PySide6.QtGui import QGuiApplication

    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )

    from PySide6.QtWidgets import QApplication, QSystemTrayIcon

    if args.demo_dock_states:
        _app = QApplication.instance() or QApplication(sys.argv)
        from jimmy_desktop.ui.phase1_visual_proof import render_dock_states_sheet

        paths_out = render_dock_states_sheet()
        for p in paths_out:
            print(f"DOCK_SHEET: {p}")
        return 0

    if args.demo_phase2:
        _app = QApplication.instance() or QApplication(sys.argv)
        from jimmy_desktop.ui.phase2_visual_proof import run_phase2_visual_proof

        paths_out = run_phase2_visual_proof()
        for p in paths_out:
            print(f"PHASE2_ARTIFACT: {p}")
        return 0

    if args.demo_phase3:
        _app = QApplication.instance() or QApplication(sys.argv)
        from jimmy_desktop.ui.phase3_visual_proof import run_phase3_visual_proof

        ok, paths_out = run_phase3_visual_proof()
        for p in paths_out:
            print(f"PHASE3_ARTIFACT: {p}")
        return 0 if ok else 1

    if args.demo_phase4:
        _app = QApplication.instance() or QApplication(sys.argv)
        from jimmy_desktop.ui.phase4_visual_proof import run_phase4_visual_proof

        paths_out = run_phase4_visual_proof()
        for p in paths_out:
            print(f"PHASE4_ARTIFACT: {p}")
        return 0

    if args.demo_phase5:
        _app = QApplication.instance() or QApplication(sys.argv)
        from jimmy_desktop.ui.phase5_visual_proof import run_phase5_visual_proof

        paths_out = run_phase5_visual_proof()
        for p in paths_out:
            print(f"PHASE5_ARTIFACT: {p}")
        return 0

    if args.demo_phase6:
        _app = QApplication.instance() or QApplication(sys.argv)
        from jimmy_desktop.ui.phase6_visual_proof import run_phase6_visual_proof

        paths_out = run_phase6_visual_proof()
        for p in paths_out:
            print(f"PHASE6_ARTIFACT: {p}")
        return 0

    from jimmy_desktop.brain.router import LocalIntentRouter
    from jimmy_desktop.characters.manager import CharacterManager
    from jimmy_desktop.config import (
        AppPaths,
        DEFAULT_GEMINI_LIVE_MODEL,
        load_settings,
        save_settings,
    )
    from jimmy_desktop.core.state_bus import CompanionStateBus
    from jimmy_desktop.security.vault import SecretVault
    from jimmy_desktop.system.autostart import SingleInstanceGuard
    from jimmy_desktop.system.build_info import (
        BUILD_GIT_HASH,
        BUILD_ID,
        clear_running_instance_meta,
        write_running_instance_meta,
    )
    from jimmy_desktop.system.runtime_ops import (
        RssWatchdog,
        install_global_exception_hooks,
        install_rotating_logging,
        set_process_eco_mode,
    )
    from jimmy_desktop.ui.overlay_window import OverlayWindow

    paths = AppPaths.from_root()
    paths.ensure_dirs()
    enable_native_faulthandler(paths.root)
    install_rotating_logging(paths.root / "logs")
    install_global_exception_hooks()
    skip_mutex = bool(args.visual_proof or args.perf_scenario)
    guard = SingleInstanceGuard()
    if not skip_mutex:
        acquired, _reason = guard.acquire_or_replace(
            paths.root,
            current_build_id=BUILD_ID,
            current_git_hash=BUILD_GIT_HASH,
        )
        if not acquired:
            return 0

    app = QApplication.instance() or QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)

    settings = load_settings(paths.settings_json)
    vault = SecretVault(paths.secrets_bin)

    # Gemini Live First-Class Default: promote to gemini_live + gemini-4-live whenever a Gemini key is saved
    # unless the user explicitly locked Standard voice mode.
    if vault.has_key("gemini") and not getattr(settings, "voice_engine_explicit", False):
        if settings.voice_engine_mode != "gemini_live":
            settings.voice_engine_mode = "gemini_live"
            if not (settings.gemini_live_model or "").strip():
                settings.gemini_live_model = DEFAULT_GEMINI_LIVE_MODEL
            save_settings(settings, paths.settings_json)

    char_mgr = CharacterManager(active_id=settings.active_character)
    router = LocalIntentRouter(training_log_path=paths.router_training_log)

    state_bus = CompanionStateBus(
        voice_on=settings.voice_on,
        vision_mode=settings.vision_mode,
        behavior=settings.behavior,
        posture_mode=settings.posture_mode,
        auto_dodge_enabled=settings.auto_dodge_enabled,
        active_character=settings.active_character,
        camera_gestures_enabled=getattr(settings, "camera_gestures_enabled", False),
        smart_replies_online=settings.smart_replies_online,
        google_stt_fallback=settings.google_stt_fallback,
        wake_word_enabled=settings.wake_word_enabled,
        offline_tts_fallback=settings.offline_tts_fallback,
        proactive_popups_enabled=settings.proactive_popups_enabled,
        voice_engine_mode=settings.voice_engine_mode,
        selected_provider=settings.selected_provider,
        gemini_live_model=settings.gemini_live_model,
        live_echo_guard=settings.live_echo_guard,
        desktop_approval_mode=settings.desktop_approval_mode,
        pointer_takeover_mode=settings.pointer_takeover_mode,
        mia_scale=settings.mia_scale,
    )

    def _persist_bus_setting() -> None:
        settings.voice_on = state_bus.voice_on
        settings.vision_mode = state_bus.vision_mode
        settings.behavior = state_bus.behavior
        settings.posture_mode = state_bus.posture_mode
        settings.auto_dodge_enabled = state_bus.auto_dodge_enabled
        settings.active_character = state_bus.active_character
        settings.smart_replies_online = state_bus.smart_replies_online
        settings.google_stt_fallback = state_bus.google_stt_fallback
        settings.wake_word_enabled = state_bus.wake_word_enabled
        settings.offline_tts_fallback = state_bus.offline_tts_fallback
        settings.proactive_popups_enabled = state_bus.proactive_popups_enabled
        settings.voice_engine_mode = state_bus.voice_engine_mode
        settings.selected_provider = state_bus.selected_provider
        settings.gemini_live_model = state_bus.gemini_live_model
        settings.live_echo_guard = state_bus.live_echo_guard
        settings.desktop_approval_mode = state_bus.desktop_approval_mode
        settings.pointer_takeover_mode = state_bus.pointer_takeover_mode
        settings.mia_scale = state_bus.mia_scale
        save_settings(settings, paths.settings_json)

    state_bus.voice_on_changed.connect(lambda _v: _persist_bus_setting())
    state_bus.vision_mode_changed.connect(lambda _v: _persist_bus_setting())
    state_bus.behavior_changed.connect(lambda _v: _persist_bus_setting())
    state_bus.posture_mode_changed.connect(lambda _v: _persist_bus_setting())
    state_bus.auto_dodge_changed.connect(lambda _v: _persist_bus_setting())
    state_bus.active_character_changed.connect(lambda _v: _persist_bus_setting())
    state_bus.smart_replies_online_changed.connect(lambda _v: _persist_bus_setting())
    state_bus.google_stt_fallback_changed.connect(lambda _v: _persist_bus_setting())
    state_bus.wake_word_enabled_changed.connect(lambda _v: _persist_bus_setting())
    state_bus.offline_tts_fallback_changed.connect(lambda _v: _persist_bus_setting())
    state_bus.proactive_popups_enabled_changed.connect(lambda _v: _persist_bus_setting())
    state_bus.voice_engine_mode_changed.connect(lambda _v: _persist_bus_setting())
    state_bus.selected_provider_changed.connect(lambda _v: _persist_bus_setting())
    state_bus.gemini_live_model_changed.connect(lambda _v: _persist_bus_setting())
    state_bus.live_echo_guard_changed.connect(lambda _v: _persist_bus_setting())
    state_bus.desktop_approval_mode_changed.connect(lambda _v: _persist_bus_setting())
    state_bus.pointer_takeover_mode_changed.connect(lambda _v: _persist_bus_setting())
    state_bus.mia_scale_changed.connect(lambda _v: _persist_bus_setting())

    studio_holder: dict[str, object] = {"win": None}
    dock_holder: dict[str, object] = {"dock": None}

    def _avoid_windows_rects():
        rects = []
        sw = studio_holder.get("win")
        if sw is not None and hasattr(sw, "isVisible") and sw.isVisible():
            rects.append(sw.geometry())
        return rects

    # Fast-path first paint (<3s): show Mia OverlayWindow BEFORE heavy imports (requests/numpy/qfluentwidgets/Dock/Tray/Voice)!
    overlay = OverlayWindow(
        settings,
        char_mgr,
        None,
        router,
        None,
        state_bus=state_bus,
        dock_rect_provider=lambda: (
            dock_holder["dock"].geometry()
            if dock_holder["dock"] is not None and dock_holder["dock"].expanded
            else (dock_holder["dock"].handle_window.geometry() if dock_holder["dock"] is not None else None)
        ),
        avoid_windows_provider=_avoid_windows_rects,
        enable_win_events=not bool(args.visual_proof or args.perf_scenario),
    )
    if not args.tray and not args.visual_proof and not args.perf_scenario and state_bus.behavior != "SLEEP":
        overlay.show()
        app.processEvents()

    # Post-first-paint imports & non-visible service wiring
    app_icon = load_app_qicon()
    app.setWindowIcon(app_icon)
    from jimmy_desktop.brain.llm_client import MultiProviderLLMClient
    from jimmy_desktop.brain.memory import LongTermMemory
    from jimmy_desktop.brain.memory_triage import MemoryTriageWorker
    from jimmy_desktop.platform.hotkeys import GlobalHotkeyManager
    from jimmy_desktop.system.reminders import ReminderManager

    llm = MultiProviderLLMClient(
        vault=vault,
        provider_priority=settings.provider_priority,
        models=settings.provider_models,
        persona_prompt=settings.persona_prompt,
        language_mode=settings.language_mode,
        active_character_provider=lambda: state_bus.active_character,
    )
    long_term_memory = LongTermMemory(
        paths.memory_db,
        memory_dir=paths.memory_dir,
        enabled=settings.memory_enabled,
        smart_memory_online=settings.smart_memory_online,
        llm_client=llm,
        smart_online_fn=lambda: bool(settings.smart_memory_online and state_bus.smart_replies_online),
    )
    llm.long_term_memory = long_term_memory
    overlay.llm = llm
    from PySide6.QtCore import QObject as _TriageQObject, Signal as _TriageSignal

    class _DataRefreshBridge(_TriageQObject):
        memories_updated = _TriageSignal()
        reminders_updated = _TriageSignal()

    data_refresh_bridge = _DataRefreshBridge()

    def _refresh_studio_memories() -> None:
        sw = studio_holder.get("win")
        if sw is not None and hasattr(sw, "module_interfaces"):
            mia_lazy = sw.module_interfaces.get("miaInterface")
            if mia_lazy is not None and mia_lazy.is_built:
                inner = mia_lazy.inner_page()
                if inner is not None and hasattr(inner, "widget") and hasattr(inner.widget(), "refresh_memories"):
                    inner.widget().refresh_memories()

    def _refresh_studio_reminders() -> None:
        sw = studio_holder.get("win")
        if sw is not None and hasattr(sw, "module_interfaces"):
            mia_lazy = sw.module_interfaces.get("miaInterface")
            if mia_lazy is not None and mia_lazy.is_built:
                inner = mia_lazy.inner_page()
                if inner is not None and hasattr(inner, "widget") and hasattr(inner.widget(), "refresh_reminders"):
                    inner.widget().refresh_reminders()

    data_refresh_bridge.memories_updated.connect(_refresh_studio_memories)
    data_refresh_bridge.reminders_updated.connect(_refresh_studio_reminders)

    reminder_manager = ReminderManager(paths.root / "reminders.json")
    memory_triage = MemoryTriageWorker(
        long_term_memory=long_term_memory,
        reminder_manager=reminder_manager,
        llm_client=llm,
        on_fact_saved=lambda _f: data_refresh_bridge.memories_updated.emit(),
        on_reminder_saved=lambda _r: data_refresh_bridge.reminders_updated.emit(),
    )
    brain_holder: dict[str, object] = {"brain": None}

    from jimmy_desktop.ui.edge_dock import EdgeDockWindow
    from jimmy_desktop.ui.voice_subtitle_hud import VoiceSubtitleHUD

    dock = EdgeDockWindow(state_bus=state_bus, dock_screen=settings.dock_screen)
    dock.chat_card.set_character_name(char_mgr.get_speaker_name(state_bus.active_character))
    state_bus.active_character_changed.connect(
        lambda cid: (
            dock.chat_card.set_character_name(char_mgr.get_speaker_name(cid)),
            long_term_memory.invalidate_cache(),
        )
    )
    dock_holder["dock"] = dock
    subtitle_hud = VoiceSubtitleHUD(state_bus=state_bus)

    def _open_chat_with_full_text(full_text: str) -> None:
        if not dock.expanded:
            dock.set_expanded(True)
        dock.chat_card.set_reply(full_text)
        dock.open_chat_card()

    overlay.bubble_more_requested.connect(_open_chat_with_full_text)
    state_bus.chat_expand_requested.connect(
        lambda large=False: (
            dock.set_expanded(True),
            dock.open_chat_card(large=bool(large)),
        )
    )

    def _open_studio() -> None:
        try:
            if studio_holder["win"] is None:
                from jimmy_desktop.ui.studio_window import MiaStudioWindow

                studio_win = MiaStudioWindow(
                    settings,
                    vault,
                    char_mgr,
                    llm,
                    router,
                    on_settings_applied=lambda _s: overlay.refresh_sprite_scale(),
                    state_bus=state_bus,
                    voice_engine=voice_engine,
                    voice_controller=voice_ctrl,
                    on_command_submitted=_on_hud_or_studio_command,
                    on_pose_requested=_on_silent_pose_requested,
                    brain=brain_holder["brain"],
                    long_term_memory=long_term_memory,
                    reminder_manager=reminder_manager,
                )
                studio_win.floating_bar_toggled.connect(_set_floating_bar_visible)
                studio_win.stop_requested.connect(_on_floating_bar_stop)
                studio_holder["win"] = studio_win
                if state_bus.locked:
                    studio_win.set_privacy_locked(True)
            win = studio_holder["win"]
            win.show()
            win.raise_()
            win.activateWindow()
        except Exception as exc:
            log.exception("Failed to open Mia Studio: %s", exc)
            dock.show_toast("Mia Studio failed to open")

    # Lazy Camera Hand Gestures (Magic FX) + Click-Through FX Overlay (OFF by default, 0% idle CPU)
    gesture_holder: dict[str, object] = {"worker": None, "fx": None}

    def _ensure_magic_fx_overlay():
        if gesture_holder["fx"] is None:
            from jimmy_desktop.ui.magic_fx_overlay import MagicFxOverlayWindow

            fx = MagicFxOverlayWindow(
                target_rect_getter=lambda: overlay.geometry(),
                mood_getter=lambda: overlay.mood,
            )

            def _on_ball_hit(outcome: str, _x: float, _y: float) -> None:
                reply = overlay.trigger_magic_ball_reaction(outcome)
                if state_bus.voice_on and voice_engine is not None:
                    try:
                        voice_engine.speak(reply, voice_id=settings.voice_id)
                    except Exception:
                        pass

            def _on_wand_poked(_x: float, _y: float) -> None:
                reply = overlay.trigger_wand_poke_reaction()
                if state_bus.voice_on and voice_engine is not None:
                    try:
                        voice_engine.speak(reply, voice_id=settings.voice_id)
                    except Exception:
                        pass

            fx.magic_ball_hit.connect(_on_ball_hit)
            fx.wand_poked.connect(_on_wand_poked)
            gesture_holder["fx"] = fx
        return gesture_holder["fx"]

    def _stop_gesture_worker() -> None:
        gw = gesture_holder.get("worker")
        gesture_holder["worker"] = None
        if gw is not None:
            try:
                gw.stop_worker()  # type: ignore[attr-defined]
            except Exception:
                pass
        state_bus.set_gesture_status("Gestures OFF (webcam released)")

    def _set_gestures_enabled(enabled: bool) -> None:
        want = bool(enabled)
        settings.camera_gestures_enabled = want
        try:
            save_settings(settings, paths.settings_json)
        except Exception:
            pass
        if not want:
            _stop_gesture_worker()
            fx = gesture_holder.get("fx")
            if fx is not None:
                fx.stop_and_hide()  # type: ignore[attr-defined]
            return
        if gesture_holder.get("worker") is not None:
            return
        from jimmy_desktop.vision.gesture_engine import GestureWorkerThread

        fx = _ensure_magic_fx_overlay()
        gw = GestureWorkerThread(models_dir=paths.models_dir)
        gw.status_changed.connect(state_bus.set_gesture_status)
        gw.error_occurred.connect(lambda msg: dock.show_toast(msg))

        def _on_wave(kind: str) -> None:
            reply = overlay.trigger_magic_wave(kind)
            if state_bus.voice_on and voice_engine is not None:
                try:
                    voice_engine.speak(reply, voice_id=settings.voice_id)
                except Exception:
                    pass

        gw.wave_detected.connect(_on_wave)
        gw.magic_ball_update.connect(fx.on_magic_ball_update)
        gw.magic_ball_thrown.connect(fx.on_magic_ball_thrown)
        gw.wand_update.connect(fx.on_wand_update)
        gesture_holder["worker"] = gw
        state_bus.set_gesture_status("Starting hand gestures...")
        gw.start()

    def _handle_magic_fx_test(action: str) -> None:
        fx = _ensure_magic_fx_overlay()
        if action == "throw_ball":
            fx.spawn_test_magic_ball(overlay.geometry())
        elif action == "wand_poke":
            fx.spawn_test_wand_poke(overlay.geometry())
        elif action == "wave_hi":
            reply = overlay.trigger_magic_wave("hi")
            if state_bus.voice_on and voice_engine is not None:
                try:
                    voice_engine.speak(reply, voice_id=settings.voice_id)
                except Exception:
                    pass

    state_bus.camera_gestures_changed.connect(_set_gestures_enabled)
    overlay.magic_fx_test_requested.connect(_handle_magic_fx_test)
    state_bus.behavior_changed.connect(lambda b: _set_gestures_enabled(False) if b == "SLEEP" else None)

    state_bus.locked_changed.connect(lambda locked: dock.chat_card.set_privacy_masked(bool(locked)))
    dock.open_studio_requested.connect(_open_studio)
    overlay.open_studio_requested.connect(_open_studio)

    # Wire Phase 4/10 VoiceEngine + ContinuousVoiceController + off-thread Router/LLM chat handler
    from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal
    from jimmy_desktop.voice.hinglish_guard import enforce_hinglish_only
    from jimmy_desktop.voice.stt_tts import ContinuousVoiceController, VoiceEngine

    class _VoiceBridge(QObject):
        activity = Signal(str)
        rms = Signal(float)
        transcript = Signal(str)
        transcript_partial = Signal(str)
        reply = Signal(str)
        reply_partial = Signal(str)
        status = Signal(str)
        error = Signal(str)
        command = Signal(str, dict)
        latency_trace = Signal(object)

    class _ChatSig(QObject):
        done = Signal(str)
        vision_plan = Signal(object)
        tts_reveal = Signal(int)

    class _TtsRunnable(QRunnable):
        def __init__(
            self,
            eng: VoiceEngine,
            text: str,
            *,
            req_id: int = 0,
            reveal_sig: Signal | None = None,
        ) -> None:
            super().__init__()
            self._eng = eng
            self._text = text
            self._req_id = req_id
            self._reveal_sig = reveal_sig

        def run(self) -> None:
            emitted = [False]

            def _emit_once() -> None:
                if not emitted[0]:
                    emitted[0] = True
                    if self._reveal_sig is not None and self._req_id > 0:
                        try:
                            self._reveal_sig.emit(self._req_id)
                        except Exception:
                            pass

            try:
                self._eng.speak_sync(self._text, on_first_audio=_emit_once)
            except Exception:
                pass
            finally:
                _emit_once()

    class _ChatJob(QRunnable):
        def __init__(self, text: str, sig: _ChatSig, vision_mode: str = "off", exclude_rects: list | None = None) -> None:
            super().__init__()
            self.text = text
            self.sig = sig
            self.vision_mode = vision_mode
            self.exclude_rects = exclude_rects or []

        def run(self) -> None:
            from jimmy_desktop.brain.local_replies import resolve_chat_reply

            if self.vision_mode in ("guide", "act"):
                try:
                    from jimmy_desktop.vision.screen_agent import (
                        capture_screen_image,
                        collect_uia_som_boxes,
                        plan_screen_action,
                    )

                    shot = capture_screen_image(scope=settings.capture_scope, exclude_rects=self.exclude_rects)
                    boxes = collect_uia_som_boxes()
                    plan, err = plan_screen_action(
                        llm,
                        self.text,
                        boxes=boxes,
                        screenshot=shot,
                        bounds_rect=(0, 0, shot.width, shot.height),
                    )
                    if plan is not None:
                        self.sig.vision_plan.emit((self.vision_mode, plan))
                        return
                    self.sig.done.emit(enforce_hinglish_only(f"Screen plan error: {err}"))
                    return
                except Exception as exc:
                    self.sig.done.emit(enforce_hinglish_only(f"Vision error: {exc}"))
                    return
            char_name = char_mgr.get_speaker_name(state_bus.active_character)
            _kind, reply_txt, _dec = resolve_chat_reply(
                self.text,
                router=router,
                llm_client=llm,
                local_engine=local_reply_engine,
                char_name=char_name,
                char_id=state_bus.active_character,
                smart_replies_online=state_bus.smart_replies_online,
                long_term_memory=long_term_memory,
            )
            self.sig.done.emit(enforce_hinglish_only(reply_txt))

    from jimmy_desktop.brain.local_replies import LocalReplyEngine, all_providers_unavailable, is_action_intent

    local_reply_engine = LocalReplyEngine()
    chat_sig = _ChatSig()
    _pending_tts_reveals: dict[int, object] = {}
    _tts_req_seq = [0]

    def _on_tts_reveal_ready(req_id: int) -> None:
        cb = _pending_tts_reveals.pop(int(req_id), None)
        if callable(cb):
            try:
                cb()
            except Exception:
                pass

    chat_sig.tts_reveal.connect(_on_tts_reveal_ready)

    def _speak_if_voice_on(reply_text: str, reveal_fn: object = None) -> None:
        if not state_bus.voice_on or not reply_text:
            if callable(reveal_fn):
                reveal_fn()
            return
        _tts_req_seq[0] += 1
        req_id = _tts_req_seq[0]
        if callable(reveal_fn):
            _pending_tts_reveals[req_id] = reveal_fn
        QThreadPool.globalInstance().start(
            _TtsRunnable(voice_engine, reply_text, req_id=req_id, reveal_sig=chat_sig.tts_reveal)
        )

    _speak_if_voice_on.supports_deferred_reveal = True  # type: ignore[attr-defined]
    overlay.actions.set_tts_callback(_speak_if_voice_on)

    def _on_silent_pose_requested(pose_cmd: str) -> None:
        """Execute Studio pose buttons (Wave/Sit/Walk/Sleep) as 100% silent visual animations (zero TTS/HUD/bubble)."""
        clean_pose = (pose_cmd or "").strip().lower()
        if not clean_pose:
            return
        overlay.actions.dispatch(clean_pose, speak_tts=False, show_feedback=False)

    def _on_hud_or_studio_command(txt: str) -> None:
        clean = enforce_hinglish_only((txt or "").strip(), fallback="")
        if not clean:
            return
        memory_triage.enqueue(clean, character=state_bus.active_character or "cutiepie")
        if brain_holder["brain"] is not None:
            brain_holder["brain"].record_interaction("chat", persist=True)  # type: ignore[attr-defined]
        dec = router.route(clean, log_sample=True)
        if is_action_intent(dec.intent):
            overlay.actions.dispatch(dec.intent, dec.params, raw_text=clean, speak_tts=True, show_feedback=True)
            return
        char_id = state_bus.active_character or "cutiepie"
        char_name = char_mgr.get_speaker_name(char_id)
        local_hit = local_reply_engine.match_chat(
            clean,
            char_name=char_name,
            long_term_memory=long_term_memory,
            char_id=char_id,
        )
        if local_hit is not None:
            long_term_memory.record_turn_async(char_id, "user", clean, extract_facts=False)
            long_term_memory.record_turn_async(char_id, "assistant", local_hit, extract_facts=False)
            _speak_if_voice_on(
                local_hit,
                reveal_fn=lambda r=local_hit, c=clean: _reveal_synced_reply(r, user_text=c),
            )
            return
        if not state_bus.smart_replies_online or all_providers_unavailable(llm):
            long_term_memory.record_turn_async(char_id, "user", clean, extract_facts=True)
            fb = local_reply_engine.fallback_reply(
                char_name=char_name,
                reason="smart_replies_off" if not state_bus.smart_replies_online else "offline",
            )
            long_term_memory.record_turn_async(char_id, "assistant", fb, extract_facts=False)
            _speak_if_voice_on(
                fb,
                reveal_fn=lambda r=fb, c=clean: _reveal_synced_reply(r, user_text=c),
            )
            return
        QThreadPool.globalInstance().start(
            _ChatJob(clean, chat_sig, vision_mode=state_bus.vision_mode, exclude_rects=_jimmy_exclude_rects())
        )

    def _log_agent_step(line: str) -> None:
        state_bus._record("vision_agent", line)

    def _on_vision_plan(payload) -> None:
        mode, plan = payload
        from jimmy_desktop.ui.agent_confirm_dialog import ScreenAgentConfirmDialog
        from jimmy_desktop.ui.guide_canvas import GuideAnnotationCanvas
        from jimmy_desktop.vision.screen_agent import ScreenAgent

        if mode == "guide":
            canvas = GuideAnnotationCanvas()
            canvas.show_highlight(
                (plan.rect[0], plan.rect[1], max(16, plan.rect[2] - plan.rect[0]), max(16, plan.rect[3] - plan.rect[1])),
                duration_ms=2500,
                caption=plan.explanation,
            )
            _log_agent_step(f"[GUIDE] {plan.action} -> {plan.explanation}")
            dock.chat_card.set_reply(plan.explanation)
            return

        def _confirm(act: str, expl: str) -> bool:
            dlg = ScreenAgentConfirmDialog(act, expl, timeout_sec=15)
            return bool(dlg.exec())

        agent = ScreenAgent(confirm_fn=_confirm, step_logger=_log_agent_step)
        res = agent.execute_step(
            plan.action,
            mode="act",
            target_rect=plan.rect,
            text=plan.text,
            target_id=plan.target_id,
            explanation=plan.explanation,
        )
        dock.chat_card.set_reply(res.message)
        overlay.show_bubble(res.message)

    def _on_chat_reply(reply: str) -> None:
        if reply.startswith("CMD:"):
            intent = reply[4:]
            res = overlay.actions.dispatch(intent, speak_tts=True, show_feedback=True)
            dock.chat_card.set_reply(res.reply)
            return
        if reply.startswith("DODGE:"):
            en = reply[6:] == "1"
            res = overlay.actions.dispatch("set_auto_dodge", {"enabled": en}, speak_tts=True, show_feedback=True)
            dock.chat_card.set_reply(res.reply)
            return
        if reply.startswith("MIC:"):
            en = reply[4:] == "1"
            res = overlay.actions.dispatch("set_mic", {"enabled": en}, speak_tts=True, show_feedback=True)
            dock.chat_card.set_reply(res.reply)
            return
        if reply.startswith("EXPAND_CHAT:"):
            res = overlay.actions.dispatch("expand_chat", speak_tts=True, show_feedback=True)
            dock.chat_card.set_reply(res.reply)
            return
        if reply.startswith("CHAR:"):
            cid = reply[5:]
            res = overlay.actions.dispatch("switch_character", {"character": cid}, speak_tts=True, show_feedback=True)
            dock.chat_card.set_reply(res.reply)
            return
        _speak_if_voice_on(
            reply,
            reveal_fn=lambda r=reply: _reveal_synced_reply(r, update_chat_card=True),
        )

    def _jimmy_exclude_rects() -> list[tuple[int, int, int, int]]:
        rects: list[tuple[int, int, int, int]] = []
        for w in (overlay, dock, dock.handle_window, studio_holder.get("win")):
            if w is not None and hasattr(w, "isVisible") and w.isVisible():
                g = w.geometry()
                rects.append((g.left(), g.top(), g.right(), g.bottom()))
        return rects

    chat_sig.done.connect(_on_chat_reply)
    chat_sig.vision_plan.connect(_on_vision_plan)
    dock.chat_card._auto_phase1_note = False
    def _on_quick_chat_submitted(txt: str) -> None:
        clean = enforce_hinglish_only((txt or "").strip(), fallback="")
        if not clean:
            return
        memory_triage.enqueue(clean, character=state_bus.active_character or "cutiepie")
        if brain_holder["brain"] is not None:
            brain_holder["brain"].record_interaction("chat", persist=True)  # type: ignore[attr-defined]
        dec = router.route(clean, log_sample=True)
        if is_action_intent(dec.intent):
            res = overlay.actions.dispatch(dec.intent, dec.params, raw_text=clean, speak_tts=True, show_feedback=True)
            dock.chat_card.set_reply(res.reply)
            return
        char_id = state_bus.active_character or "cutiepie"
        char_name = char_mgr.get_speaker_name(char_id)
        local_hit = local_reply_engine.match_chat(
            clean,
            char_name=char_name,
            long_term_memory=long_term_memory,
            char_id=char_id,
        )
        if local_hit is not None and state_bus.vision_mode == "off":
            long_term_memory.record_turn_async(char_id, "user", clean, extract_facts=False)
            long_term_memory.record_turn_async(char_id, "assistant", local_hit, extract_facts=False)
            _speak_if_voice_on(
                local_hit,
                reveal_fn=lambda r=local_hit, c=clean: _reveal_synced_reply(r, user_text=c, update_chat_card=True),
            )
            return
        if state_bus.vision_mode == "off" and (not state_bus.smart_replies_online or all_providers_unavailable(llm)):
            long_term_memory.record_turn_async(char_id, "user", clean, extract_facts=True)
            fb = local_reply_engine.fallback_reply(
                char_name=char_name,
                reason="smart_replies_off" if not state_bus.smart_replies_online else "offline",
            )
            long_term_memory.record_turn_async(char_id, "assistant", fb, extract_facts=False)
            _speak_if_voice_on(
                fb,
                reveal_fn=lambda r=fb, c=clean: _reveal_synced_reply(r, user_text=c, update_chat_card=True),
            )
            return
        QThreadPool.globalInstance().start(
            _ChatJob(clean, chat_sig, vision_mode=state_bus.vision_mode, exclude_rects=_jimmy_exclude_rects())
        )

    dock.quick_chat_submitted.connect(_on_quick_chat_submitted)

    voice_bridge = _VoiceBridge()
    voice_engine = VoiceEngine(
        vault=vault,
        voice_id=settings.voice_id,
        google_stt_fallback=settings.google_stt_fallback,
        google_stt_getter=lambda: state_bus.google_stt_fallback,
        offline_tts_fallback=settings.offline_tts_fallback,
        offline_tts_getter=lambda: state_bus.offline_tts_fallback,
    )
    voice_ctrl = ContinuousVoiceController(
        voice_engine=voice_engine,
        router=router,
        llm_client=llm,
        mic_device_name=settings.mic_device_name,
        vad_sensitivity=settings.vad_sensitivity,
        voice_mode=settings.voice_mode,
        on_activity=voice_bridge.activity.emit,
        on_rms=voice_bridge.rms.emit,
        on_transcript=voice_bridge.transcript.emit,
        on_reply=voice_bridge.reply.emit,
        on_status=voice_bridge.status.emit,
        on_error=voice_bridge.error.emit,
        on_command=voice_bridge.command.emit,
        on_latency_trace=voice_bridge.latency_trace.emit,
        enable_ptt_hotkey=not bool(args.visual_proof or args.perf_scenario),
        smart_replies_online_getter=lambda: state_bus.smart_replies_online,
        char_name_getter=lambda: char_mgr.get_speaker_name(state_bus.active_character),
        char_id_getter=lambda: state_bus.active_character,
        long_term_memory=long_term_memory,
    )

    def _reveal_synced_reply(reply_text: str, *, user_text: str = "", update_chat_card: bool = False) -> None:
        """Atomically update SpeechBubbleWindow and VoiceSubtitleHUD with the exact same reply text."""
        safe_r = enforce_hinglish_only(reply_text or "", fallback="")
        if not safe_r:
            return
        if update_chat_card:
            dock.chat_card.set_reply(safe_r)
        state_bus.set_assistant_reply(safe_r)
        subtitle_hud.set_reply(safe_r)
        overlay.show_bubble(safe_r)
        if user_text:
            state_bus.emit_command_feedback(user_text, safe_r)

    def _on_voice_activity(act: str) -> None:
        state_bus.set_voice_activity(act)
        overlay.is_speaking = act == "speaking"
        if act == "thinking":
            overlay.clear_bubble()
        if act in ("listening", "thinking", "speaking"):
            state_bus.set_mood(act)
            set_process_eco_mode(idle=False, enabled=bool(settings.low_priority_mode))
        elif act in ("off", "idle"):
            if state_bus.mood in ("listening", "thinking", "speaking"):
                state_bus.set_mood("idle")
            set_process_eco_mode(idle=True, enabled=bool(settings.low_priority_mode))

    def _on_voice_command(intent: str, params: dict) -> None:
        overlay.actions.dispatch(intent, params, speak_tts=False, show_feedback=False)

    def _on_voice_error(err_msg: str) -> None:
        subtitle_hud.set_error(err_msg)
        dock.show_toast(err_msg, anchor_btn=dock.btn_mic)
        if not voice_ctrl.enabled and state_bus.voice_on:
            state_bus.set_voice_on(False)

    _live_turn_pose_fired: list[str | None] = [None]

    def _dispatch_live_pose_if_explicit(user_text: str, *, allow_wave: bool = False) -> bool:
        from jimmy_desktop.core.motion_engine import detect_pose_command

        pose_cmd = detect_pose_command(user_text)
        if pose_cmd is None:
            return False
        if pose_cmd == "wave" and not allow_wave:
            return False
        if _live_turn_pose_fired[0] == pose_cmd:
            return True
        _live_turn_pose_fired[0] = pose_cmd
        if pose_cmd == "stand" and overlay.cutiepie_motion is not None and overlay.cutiepie_motion.pose_key == "sleep":
            overlay.actions.dispatch("wake", raw_text=user_text, speak_tts=False, show_feedback=False)
        else:
            overlay.actions.dispatch(pose_cmd, raw_text=user_text, speak_tts=False, show_feedback=False)
        return True

    def _on_voice_transcript(t: str) -> None:
        # Clear any stale/proactive bubble & reply as a new user voice turn arrives
        overlay.clear_bubble()
        state_bus.set_assistant_reply("")
        state_bus.set_user_transcript(t)
        memory_triage.enqueue(t, character=state_bus.active_character or "cutiepie")
        if _try_handle_number_overlay_command(t):
            return
        # Ensure explicit pose commands (sleep/wake/stand/sit/walk/wave) apply without double-firing
        if _live_turn_pose_fired[0] is None:
            if not _dispatch_live_pose_if_explicit(t, allow_wave=True):
                # Voice turns already dispatch desktop quick actions once via voice_bridge.command
                overlay.handle_user_text(t, dispatch_quick_actions=False)
        _live_turn_pose_fired[0] = None
        if brain_holder["brain"] is not None:
            brain_holder["brain"].record_interaction("chat", persist=True)  # type: ignore[attr-defined]

    def _on_live_transcript_partial(t: str) -> None:
        # Stream live partial user text ONLY to the floating subtitle HUD (never spam Studio Conversation log)
        safe_t = enforce_hinglish_only(t or "", fallback="")
        if safe_t:
            subtitle_hud.set_transcript(safe_t)
            # Trigger sleep/wake/stand/sit/walk immediately on GUI thread before Mia replies verbally
            _dispatch_live_pose_if_explicit(safe_t, allow_wave=False)

    def _on_live_reply_partial(r: str) -> None:
        # Stream live partial Mia text ONLY to HUD + speech bubble (logged once on turnComplete/interrupted)
        safe_r = enforce_hinglish_only(r or "", fallback="")
        if safe_r:
            subtitle_hud.set_reply(safe_r)
            overlay.show_bubble(safe_r)

    voice_bridge.activity.connect(_on_voice_activity)
    voice_bridge.rms.connect(state_bus.set_audio_rms)
    voice_bridge.transcript.connect(_on_voice_transcript)
    voice_bridge.transcript_partial.connect(_on_live_transcript_partial)
    voice_bridge.reply.connect(lambda r: _reveal_synced_reply(r))
    voice_bridge.reply_partial.connect(_on_live_reply_partial)
    voice_bridge.status.connect(state_bus.set_voice_status)
    voice_bridge.error.connect(_on_voice_error)
    voice_bridge.command.connect(_on_voice_command)
    voice_bridge.latency_trace.connect(state_bus.emit_latency_trace)
    state_bus.voice_mode_changed.connect(
        lambda m: (
            setattr(settings, "voice_mode", m),
            state_bus.set_wake_word_enabled(False) if (m == "always_listening" and state_bus.wake_word_enabled) else None,
            save_settings(settings, paths.settings_json),
            voice_ctrl.set_voice_mode(m),
        )
    )

    # Local zero-RAM 'Hey Yuki' Wake Word Engine (System.Speech closed grammar, OFF by default)
    from jimmy_desktop.voice.chimes import play_chime
    from jimmy_desktop.voice.wake_word import WakeWordController

    class _WakeBridge(QObject):
        wake_triggered = Signal()
        command_triggered = Signal(str)
        stop_triggered = Signal()
        error_triggered = Signal(str)

    wake_bridge = _WakeBridge()
    _WAKE_LOCAL_COMMANDS: dict[str, tuple[str, dict]] = {
        "sleep": ("sleep", {}),
        "wave": ("wave", {}),
        "open_chrome": ("open_app", {"app": "chrome", "exe": "chrome.exe"}),
        "open_notepad": ("open_app", {"app": "notepad", "exe": "notepad.exe"}),
        "open_calculator": ("open_app", {"app": "calculator", "exe": "calc.exe"}),
        "snap_left": ("window_snap", {"side": "left", "target": "active"}),
        "snap_right": ("window_snap", {"side": "right", "target": "active"}),
        "minimize_window": ("window_minimize", {"target": "active"}),
        "close_window": ("window_close", {"target": "active"}),
        "volume_up": ("volume_up", {}),
        "volume_down": ("volume_down", {}),
        "volume_mute": ("volume_mute", {}),
    }

    wake_ctrl = WakeWordController(
        on_wake=wake_bridge.wake_triggered.emit,
        on_command=wake_bridge.command_triggered.emit,
        on_stop=wake_bridge.stop_triggered.emit,
        on_error=wake_bridge.error_triggered.emit,
        mic_device_getter=lambda: settings.mic_device_name,
    )

    def _on_wake_word_triggered() -> None:
        play_chime("wake", enabled=True)
        char_name = char_mgr.get_speaker_name(state_bus.active_character)
        state_bus.set_voice_status(f"{char_name} is listening...")
        if state_bus.behavior == "SLEEP":
            state_bus.set_behavior("FREE_ROAM")
        if not overlay.isVisible():
            overlay.show()
        state_bus.set_mood("listening")
        if overlay.cutiepie_motion is not None:
            if overlay.cutiepie_motion.pose_key == "sleep":
                overlay.cutiepie_motion.set_pose("stand")
            overlay.cutiepie_motion.set_mood("listening")
            overlay.cutiepie_motion.trigger_tail_wag(bursts=1)
        # Never drop wake-triggered speech via name gate
        voice_ctrl.set_bypass_name_gate(True)
        wake_ctrl.pause_for_voice()
        if not state_bus.voice_on:
            state_bus.set_voice_on(True)

    # Phase 3/A2 Jiwa-Grade DesktopExecutor + VisionOverlay (240ms click-pulse & Show Numbers)
    import threading as _threading
    from jimmy_desktop.ui.vision_overlay import (
        NumberOverlayController,
        VisionOverlayController,
        is_show_numbers_phrase,
        parse_click_number_phrase,
    )
    from jimmy_desktop.vision.desktop_executor import DesktopExecutor

    vision_overlay = VisionOverlayController()
    number_overlay = NumberOverlayController(overlay_sink=vision_overlay)

    class _DesktopConfirmBridge(QObject):
        ask = Signal(str, str, bool, object)

        def __init__(self) -> None:
            super().__init__()
            self.ask.connect(self._on_ask)

        def _on_ask(self, action: str, summary: str, allow_voice: bool, box: dict) -> None:
            try:
                from jimmy_desktop.ui.agent_confirm_dialog import ScreenAgentConfirmDialog

                dlg = ScreenAgentConfirmDialog(action, summary, timeout_sec=15, allow_voice=bool(allow_voice))
                box["ok"] = bool(dlg.exec())
            except Exception:
                box["ok"] = False
            finally:
                box["ev"].set()

    confirm_bridge = _DesktopConfirmBridge()

    def _desktop_confirm_threadsafe(action: str, summary: str, allow_voice: bool) -> bool:
        ev = _threading.Event()
        box = {"ok": False, "ev": ev}
        confirm_bridge.ask.emit(str(action), str(summary), bool(allow_voice), box)
        ev.wait(timeout=20.0)
        return bool(box.get("ok", False))

    desktop_executor = DesktopExecutor(
        approval_mode_getter=lambda: state_bus.desktop_approval_mode,
        takeover_mode_getter=lambda: state_bus.pointer_takeover_mode,
        confirm_fn=_desktop_confirm_threadsafe,
        vision_overlay=vision_overlay,
        number_overlay=number_overlay,
        step_logger=_log_agent_step,
        enable_esc_hook=not bool(args.visual_proof or args.perf_scenario),
    )

    def _try_handle_number_overlay_command(text: str) -> bool:
        if is_show_numbers_phrase(text):
            badges = number_overlay.show_numbers()
            state_bus.set_voice_status(f"Showing {len(badges)} numbered controls (20s)")
            return True
        num = parse_click_number_phrase(text)
        if num is not None and number_overlay.is_active:
            try:
                number_overlay.click_number(num, desktop_executor=desktop_executor)
                state_bus.set_voice_status(f"Clicked #{num}")
            except Exception as exc:
                state_bus.set_voice_status(enforce_hinglish_only(str(exc)))
            return True
        return False

    # Lazy Gemini Live (BidiGenerateContent) controller — zero threads/sockets until voice_engine_mode=='gemini_live'
    from jimmy_desktop.voice.gemini_live import (
        GeminiLiveController,
        build_mia_live_system_instruction,
        read_user_exact_name,
    )

    def _resolve_gemini_live_model() -> str:
        chosen = (state_bus.gemini_live_model or settings.gemini_live_model or "").strip()
        if chosen:
            return chosen
        return DEFAULT_GEMINI_LIVE_MODEL

    def _build_live_sys_prompt() -> str:
        char_name = char_mgr.get_speaker_name(state_bus.active_character)
        mood_hint = brain_holder["brain"].llm_mood_hint() if brain_holder["brain"] is not None else ""  # type: ignore[attr-defined]
        exact_name = read_user_exact_name(paths.memory_dir / "user_profile.md")
        return build_mia_live_system_instruction(
            char_name=char_name,
            persona_prompt=settings.persona_prompt,
            mood_hint=mood_hint,
            approval_mode=state_bus.desktop_approval_mode,
            user_exact_name=exact_name,
        )

    def _on_gemini_live_fallback(msg: str) -> None:
        # Never silently fall back into a broken Standard STT loop — show clear notice and stop cleanly
        dock.show_toast(msg, anchor_btn=dock.btn_mic)
        subtitle_hud.set_status(msg)
        state_bus.set_voice_activity("off")
        if state_bus.voice_on:
            state_bus.set_voice_on(False)

    class _LiveBridge(QObject):
        fallback = Signal(str)
        standby = Signal(str)

    live_bridge = _LiveBridge()
    live_bridge.fallback.connect(_on_gemini_live_fallback)
    live_bridge.standby.connect(lambda _reason: state_bus.set_voice_on(False) if state_bus.voice_on else None)

    gemini_live_ctrl = GeminiLiveController(
        api_key_getter=lambda: vault.get_key_safe("gemini"),
        model_getter=_resolve_gemini_live_model,
        system_instruction_getter=_build_live_sys_prompt,
        on_activity=voice_bridge.activity.emit,
        on_rms=voice_bridge.rms.emit,
        on_user_transcript=voice_bridge.transcript.emit,
        on_user_transcript_partial=voice_bridge.transcript_partial.emit,
        on_assistant_reply=voice_bridge.reply.emit,
        on_assistant_reply_partial=voice_bridge.reply_partial.emit,
        on_status=voice_bridge.status.emit,
        on_error=voice_bridge.error.emit,
        on_fallback_needed=live_bridge.fallback.emit,
        on_standby_requested=live_bridge.standby.emit,
        desktop_executor=desktop_executor,
        reminder_manager=reminder_manager,
        long_term_memory=long_term_memory,
        on_memory_saved=lambda _f: data_refresh_bridge.memories_updated.emit(),
        on_reminder_saved=lambda _r: data_refresh_bridge.reminders_updated.emit(),
        screen_vision_getter=lambda: state_bus.vision_mode in ("guide", "act"),
        echo_guard_getter=lambda: state_bus.live_echo_guard,
        media_auto_duck_getter=lambda: getattr(settings, "media_auto_duck", False),
        user_exact_name_getter=lambda: read_user_exact_name(paths.memory_dir / "user_profile.md"),
    )

    # Lazy Floating Command Bar (Ctrl+Space toggle, Double-Esc hide, routes to Gemini Live / router)
    floating_bar_holder: dict[str, object] = {"bar": None}

    def _on_floating_bar_submit(cmd_text: str) -> None:
        if _try_handle_number_overlay_command(cmd_text):
            return
        from jimmy_desktop.ui.floating_bar import dispatch_floating_command

        dispatch_floating_command(
            cmd_text,
            gemini_live_ctrl=gemini_live_ctrl,
            fallback_submit=_on_hud_or_studio_command,
        )

    def _on_floating_bar_stop() -> None:
        gemini_live_ctrl.barge_in()
        voice_ctrl.cancel_playback()
        desktop_executor.kill_switch.trigger()

    def _ensure_floating_bar():
        bar = floating_bar_holder.get("bar")
        if bar is None:
            from jimmy_desktop.ui.floating_bar import create_floating_command_bar

            bar = create_floating_command_bar(
                on_submit=_on_floating_bar_submit,
                on_stop=_on_floating_bar_stop,
                on_mic_toggle=lambda: state_bus.set_voice_on(not state_bus.voice_on),
            )
            bar.set_mic_active(bool(state_bus.voice_on))
            state_bus.voice_on_changed.connect(bar.set_mic_active)
            state_bus.voice_status_changed.connect(bar.set_status)
            floating_bar_holder["bar"] = bar
        return bar

    def _set_floating_bar_visible(visible: bool) -> None:
        bar = _ensure_floating_bar()
        want = bool(visible)
        if want and not bar.isVisible():
            bar.toggle_bar()  # type: ignore[attr-defined]
        elif not want and bar.isVisible():
            bar.hide()  # type: ignore[attr-defined]

    def _toggle_floating_bar() -> None:
        bar = _ensure_floating_bar()
        bar.toggle_bar()  # type: ignore[attr-defined]
        sw = studio_holder.get("win")
        if sw is not None and hasattr(sw, "set_floating_bar_checked"):
            sw.set_floating_bar_checked(bool(bar.isVisible()))  # type: ignore[attr-defined]

    dock.ask_mia_requested.connect(_toggle_floating_bar)
    dock.hide_requested.connect(overlay.hide)
    overlay.quick_chat_requested.connect(_toggle_floating_bar)

    def _on_wake_stop_triggered() -> None:
        play_chime("stop", enabled=True)
        gemini_live_ctrl.barge_in()
        voice_ctrl.cancel_playback()
        voice_engine.stop_playback()
        if state_bus.voice_on and state_bus.wake_word_enabled:
            state_bus.set_voice_on(False)

    def _on_wake_command_triggered(cmd: str) -> None:
        mapped = _WAKE_LOCAL_COMMANDS.get(cmd)
        if mapped is None:
            return
        play_chime("done", enabled=True)
        intent_name, params = mapped
        overlay.actions.dispatch(intent_name, dict(params), raw_text=cmd, speak_tts=True, show_feedback=True)

    wake_bridge.wake_triggered.connect(_on_wake_word_triggered)
    wake_bridge.stop_triggered.connect(_on_wake_stop_triggered)
    wake_bridge.command_triggered.connect(_on_wake_command_triggered)
    wake_bridge.error_triggered.connect(lambda msg: dock.show_toast(msg))

    def _sync_wake_word(on: bool) -> None:
        if args.visual_proof or args.perf_scenario:
            return
        if on:
            subtitle_hud.set_status("Wake word active — 'Hey Mia' bolo!")
            wake_ctrl.start()
            if state_bus.voice_on:
                wake_ctrl.pause_for_voice()
        else:
            wake_ctrl.stop()

    state_bus.wake_word_enabled_changed.connect(_sync_wake_word)

    def _sync_voice_loop(on: bool) -> None:
        if args.visual_proof or args.perf_scenario:
            return
        from jimmy_desktop.voice.stt_tts import DEFAULT_WARM_LOCAL_REPLIES

        voice_engine.voice_id = settings.voice_id
        if on:
            wake_ctrl.pause_for_voice()
            # Direct listen / wake-triggered speech must NEVER be dropped by name gate
            voice_ctrl.set_bypass_name_gate(True)
            if state_bus.voice_engine_mode == "gemini_live":
                # Strict mutual exclusion: STOP Standard STT completely when Gemini Live is selected
                voice_ctrl.set_enabled(False)
                if not gemini_live_ctrl.start():
                    state_bus.set_voice_activity("off")
            else:
                gemini_live_ctrl.stop()
                voice_ctrl.set_enabled(True)
                voice_engine.warm_connection_async()
                voice_engine.warm_local_replies_async(list(DEFAULT_WARM_LOCAL_REPLIES))
        else:
            gemini_live_ctrl.stop()
            voice_ctrl.set_enabled(False)
            voice_ctrl.set_bypass_name_gate(False)
            # Session-end cleanup: flush durable fact triage, then clear ephemeral in-memory session buffer
            try:
                memory_triage.flush(timeout=0.5)
                long_term_memory.end_session()
            except Exception:
                pass
            wake_ctrl.resume_after_voice(900)

    def _on_voice_engine_mode_switched(mode: str) -> None:
        if args.visual_proof or args.perf_scenario:
            return
        settings.voice_engine_explicit = True
        save_settings(settings, paths.settings_json)
        if mode == "gemini_live":
            # Immediately stop Standard STT and engage Gemini Live listening when key is available
            voice_ctrl.set_enabled(False)
            if state_bus.voice_on:
                _sync_voice_loop(True)
            elif not state_bus.wake_word_enabled and vault.has_key("gemini"):
                state_bus.set_voice_on(True)
        elif state_bus.voice_on:
            _sync_voice_loop(True)

    state_bus.voice_engine_mode_changed.connect(_on_voice_engine_mode_switched)

    state_bus.voice_on_changed.connect(_sync_voice_loop)
    overlay.mic_requested.connect(lambda: state_bus.set_voice_on(not state_bus.voice_on))
    if settings.voice_on and not args.visual_proof and not args.perf_scenario:
        _sync_voice_loop(True)
    if settings.wake_word_enabled and not args.visual_proof and not args.perf_scenario:
        _sync_wake_word(True)

    def _sync_voice_for_char(cid: str) -> None:
        from jimmy_desktop.characters.registry import get_character_spec

        spec = get_character_spec(cid)
        target_voice = spec.default_voice or "en-IN-NeerjaNeural"
        if settings.voice_id != target_voice:
            settings.voice_id = target_voice
            voice_engine.voice_id = target_voice
            save_settings(settings, paths.settings_json)

    state_bus.active_character_changed.connect(_sync_voice_for_char)

    # Phase 1A: YukiBrain single 5s GUI timer (zero extra threads; circadian + mood + proactive)
    from jimmy_desktop.brain.brain import YukiBrain

    brain_voice_saved: dict[str, str | None] = {"mode": None}

    def _sync_sleep_voice_mode(sleep_wake_only: bool) -> None:
        if sleep_wake_only:
            if voice_ctrl.voice_mode == "always_listening":
                brain_voice_saved["mode"] = voice_ctrl.voice_mode
                voice_ctrl.set_voice_mode("hands_free_named")
            voice_ctrl.name_gate.reset()
        elif brain_voice_saved["mode"] is not None:
            prev_vm = brain_voice_saved["mode"]
            brain_voice_saved["mode"] = None
            voice_ctrl.set_voice_mode(prev_vm)

    brain = YukiBrain(
        state_path=paths.brain_state_json,
        llm_client=llm,
        smart_online_fn=lambda: state_bus.smart_replies_online,
        char_name_fn=lambda: char_mgr.get_speaker_name(state_bus.active_character),
        mid_turn_fn=lambda: bool(overlay.is_speaking or state_bus.voice_activity in ("listening", "thinking", "speaking")),
        is_locked_fn=lambda: state_bus.locked,
        sleep_time=settings.sleep_time,
        wake_time=settings.wake_time,
        proactive_enabled=bool(settings.proactive_enabled and settings.proactive_popups_enabled),
        proactive_max_per_hour=settings.proactive_max_per_hour,
        proactive_use_llm=settings.proactive_use_llm,
    )
    brain_holder["brain"] = brain
    state_bus.proactive_popups_enabled_changed.connect(
        lambda en: brain.sync_settings(proactive_enabled=bool(settings.proactive_enabled and en))
    )
    brain.add_listener(lambda _o: long_term_memory.maybe_checkpoint())
    llm.mood_prompt_provider = brain.llm_mood_hint
    overlay.attach_brain(brain, sleep_voice_sync=_sync_sleep_voice_mode)
    if not args.visual_proof:
        brain.start_qt_timer(overlay)

    # Tray Icon + SystemTrayMenu (fallback RoundMenu)
    tray = QSystemTrayIcon(app_icon, app)
    tray.setToolTip(f"Mia Desktop ({BUILD_ID})")

    from jimmy_desktop.platform.hotkeys import MOD_CONTROL, MOD_NOREPEAT

    hotkey_mgr = GlobalHotkeyManager()
    bar_hotkey_mgr = GlobalHotkeyManager(
        hotkey_id=1002,
        modifiers=MOD_CONTROL | MOD_NOREPEAT,
        vk=0x20,  # VK_SPACE (Ctrl+Space toggles FloatingCommandBar)
    )
    bar_hotkey_mgr.hotkey_triggered.connect(_toggle_floating_bar)
    watchdog_holder: dict[str, object] = {"timer": None}
    shutdown_state: dict[str, bool] = {"ran": False}

    def _perform_clean_shutdown(*, quit_app: bool = False) -> None:
        if not shutdown_state["ran"]:
            shutdown_state["ran"] = True
            _stop_gesture_worker()
            for cleanup_fn in (
                lambda: reminder_manager.stop_qt_timer(),
                lambda: memory_triage.flush(timeout=0.5),
                lambda: memory_triage.stop(),
                lambda: long_term_memory.end_session(),
                lambda: bar_hotkey_mgr.stop(),
                lambda: floating_bar_holder["bar"].close() if floating_bar_holder.get("bar") is not None else None,
                lambda: vision_overlay.clear_overlay(),
                lambda: number_overlay.clear(),
            ):
                try:
                    cleanup_fn()
                except Exception:
                    pass
            fx_obj = gesture_holder.get("fx")
            if fx_obj is not None:
                try:
                    fx_obj.stop_and_hide()  # type: ignore[attr-defined]
                    fx_obj.close()  # type: ignore[attr-defined]
                except Exception:
                    pass
            if brain_holder["brain"] is not None:
                try:
                    brain_holder["brain"].stop_qt_timer()  # type: ignore[attr-defined]
                    brain_holder["brain"].flush()  # type: ignore[attr-defined]
                except Exception:
                    pass
            perform_clean_app_shutdown(
                app=app,
                watchdog_timer=watchdog_holder["timer"],
                wake_ctrl=wake_ctrl,
                gemini_live_ctrl=gemini_live_ctrl,
                desktop_executor=desktop_executor,
                voice_ctrl=voice_ctrl,
                voice_engine=voice_engine,
                hotkey_mgr=hotkey_mgr,
                subtitle_hud=subtitle_hud,
                dock=dock,
                overlay=overlay,
                studio_win=studio_holder["win"],
                tray=tray,
                paths_root=paths.root,
                guard=guard,
                skip_mutex=skip_mutex,
                clear_meta_fn=clear_running_instance_meta,
                thread_pool=QThreadPool.globalInstance(),
                quit_app=False,
            )
            # Last shutdown step: drain worker queue, TRUNCATE WAL checkpoint, and close DB connection
            try:
                long_term_memory.close()
            except Exception:
                pass
        if quit_app:
            app.quit()

    def _request_clean_shutdown() -> None:
        _perform_clean_shutdown(quit_app=True)

    try:
        from qfluentwidgets import Action, FluentIcon, SystemTrayMenu

        tray_menu = SystemTrayMenu()
        tray_menu.addAction(
            Action(
                FluentIcon.PEOPLE,
                "Show/Hide Mia",
                triggered=lambda: overlay.hide() if overlay.isVisible() else overlay.show(),
            )
        )
        tray_menu.addAction(Action(FluentIcon.CHEVRON_RIGHT, "Open Dock", triggered=lambda: dock.set_expanded(True)))
        tray_menu.addAction(Action(FluentIcon.APPLICATION, "Open Mia Studio", triggered=_open_studio))
        tray_dodge_act = Action(FluentIcon.PIN, "Auto-Dodge")
        tray_dodge_act.setCheckable(True)
        tray_dodge_act.setChecked(bool(state_bus.auto_dodge_enabled))
        tray_dodge_act.toggled.connect(lambda chk: state_bus.set_auto_dodge_enabled(bool(chk)))
        state_bus.auto_dodge_changed.connect(lambda en: tray_dodge_act.setChecked(bool(en)))
        tray_menu.addAction(tray_dodge_act)
        tray_menu.addSeparator()
        tray_menu.addAction(Action(FluentIcon.CLOSE, "Quit Mia Desktop", triggered=_request_clean_shutdown))
    except Exception:
        from qfluentwidgets import Action, RoundMenu

        tray_menu = RoundMenu()
        tray_menu.addAction(Action("Show/Hide Mia", triggered=lambda: overlay.hide() if overlay.isVisible() else overlay.show()))
        tray_menu.addAction(Action("Open Dock", triggered=lambda: dock.set_expanded(True)))
        tray_menu.addAction(Action("Open Mia Studio", triggered=_open_studio))
        tray_dodge_act = Action("Auto-Dodge")
        tray_dodge_act.setCheckable(True)
        tray_dodge_act.setChecked(bool(state_bus.auto_dodge_enabled))
        tray_dodge_act.toggled.connect(lambda chk: state_bus.set_auto_dodge_enabled(bool(chk)))
        state_bus.auto_dodge_changed.connect(lambda en: tray_dodge_act.setChecked(bool(en)))
        tray_menu.addAction(tray_dodge_act)
        tray_menu.addSeparator()
        tray_menu.addAction(Action("Quit Mia Desktop", triggered=_request_clean_shutdown))

    tray.setContextMenu(tray_menu)
    tray.activated.connect(
        lambda reason: dock.toggle_expand()
        if reason == QSystemTrayIcon.ActivationReason.Trigger
        else None
    )
    tray.show()

    def _on_reminder_due(item) -> None:
        play_chime("done", enabled=True)
        exact_name = read_user_exact_name(paths.memory_dir / "user_profile.md")
        prefix = f"{exact_name}! " if exact_name else ""
        alert = enforce_hinglish_only(f"{prefix}Yaad dilana tha: {item.title}")
        if not overlay.isVisible():
            overlay.show()
        overlay.show_bubble(alert)
        state_bus.set_assistant_reply(alert)
        try:
            tray.showMessage("Mia Reminder", alert, QSystemTrayIcon.MessageIcon.Information, 6000)
        except Exception:
            pass
        _speak_if_voice_on(alert)
        sw = studio_holder.get("win")
        if sw is not None and hasattr(sw, "module_interfaces"):
            mia_lazy = sw.module_interfaces.get("miaInterface")
            if mia_lazy is not None and mia_lazy.is_built:
                inner = mia_lazy.inner_page()
                if inner is not None and hasattr(inner, "widget") and hasattr(inner.widget(), "refresh_reminders"):
                    inner.widget().refresh_reminders()

    if not args.visual_proof and not args.perf_scenario:
        reminder_manager.start_qt_timer(overlay, _on_reminder_due, interval_ms=10_000)

    def _toggle_dock_and_show_companion() -> None:
        if state_bus.behavior == "SLEEP":
            state_bus.set_behavior("FREE_ROAM")
        if not overlay.isVisible():
            overlay.show()
        dock.toggle_expand()

    hotkey_mgr.hotkey_triggered.connect(_toggle_dock_and_show_companion)
    hotkey_mgr.focus_existing_requested.connect(lambda: dock.set_expanded(True))
    hotkey_mgr.quit_instance_requested.connect(_request_clean_shutdown)
    hotkey_mgr.work_area_changed.connect(overlay.reanchor_for_work_area_change)
    hotkey_mgr.taskbar_created.connect(overlay.reanchor_for_work_area_change)
    overlay.fallback_toast_requested.connect(lambda msg: dock.show_toast(msg))
    hotkey_mgr.registration_failed.connect(
        lambda msg: tray.showMessage("Mia Desktop Hotkey", msg, QSystemTrayIcon.MessageIcon.Warning, 3000)
    )
    if not args.visual_proof and not args.perf_scenario:
        hotkey_mgr.start(app)
        bar_hotkey_mgr.start(app)
        if not skip_mutex:
            write_running_instance_meta(
                paths.root,
                build_id=BUILD_ID,
                git_hash=BUILD_GIT_HASH,
                hwnd=hotkey_mgr.hwnd,
            )

    dock.quit_requested.connect(_request_clean_shutdown)
    overlay.quit_requested.connect(_request_clean_shutdown)
    app.aboutToQuit.connect(lambda: _perform_clean_shutdown(quit_app=False))

    if args.visual_proof:
        from jimmy_desktop.ui.phase1_visual_proof import run_live_visual_proof

        ok, _rep = run_live_visual_proof(overlay, dock)
        dock.close()
        overlay.close()
        if studio_holder["win"] is not None and hasattr(studio_holder["win"], "shutdown"):
            studio_holder["win"].shutdown()
        tray.hide()
        return 0 if ok else 1

    if args.perf_scenario == "expanded-idle":
        overlay.show()
        dock.snap_to_geometry(expanded=True)
    elif args.perf_scenario == "collapsed-idle":
        overlay.show()
        dock.snap_to_geometry(expanded=False)
    elif args.perf_scenario == "roaming":
        state_bus.set_behavior("FREE_ROAM")
        overlay.show()
        overlay.target_x = 120.0
        overlay.target_y = 120.0
        dock.snap_to_geometry(expanded=False)
    elif args.perf_scenario == "perched-idle":
        state_bus.set_behavior("PERCH")
        overlay.show()
        overlay.animator._quiet_sec = 25.0
        overlay._anim_timer.setInterval(100)
        dock.snap_to_geometry(expanded=False)
    elif args.perf_scenario == "studio-open-hud":
        overlay.show()
        dock.snap_to_geometry(expanded=False)
        _open_studio()
    elif args.perf_scenario == "studio-closed":
        import gc
        from PySide6.QtCore import QTimer

        overlay.show()
        dock.snap_to_geometry(expanded=False)
        _open_studio()
        if studio_holder["win"] is not None:
            def _close_it():
                if studio_holder["win"] is not None:
                    studio_holder["win"].close()
                    studio_holder["win"].deleteLater()
                    studio_holder["win"] = None
                    gc.collect()
            QTimer.singleShot(1500, _close_it)
    elif args.perf_scenario == "mic-closed-idle":
        state_bus.set_voice_on(False)
        overlay.show()
        dock.snap_to_geometry(expanded=False)
    elif args.perf_scenario == "ptt-active":
        state_bus.set_voice_on(True)
        state_bus.set_voice_activity("listening")
        overlay.show()
        dock.snap_to_geometry(expanded=True)
    elif args.perf_scenario == "tts-playing":
        state_bus.set_voice_on(True)
        state_bus.set_voice_activity("speaking")
        overlay.is_speaking = True
        overlay.show()
        dock.snap_to_geometry(expanded=True)
        from PySide6.QtCore import QTimer
        import math

        _t = [0.0]

        def _drive_rms():
            _t[0] += 0.033
            state_bus.set_audio_rms(0.4 + 0.4 * abs(math.sin(_t[0] * 10.0)))

        rms_tm = QTimer(overlay)
        rms_tm.setInterval(33)
        rms_tm.timeout.connect(_drive_rms)
        rms_tm.start()
    elif args.perf_scenario == "screen-agent-run":
        from PySide6.QtCore import QTimer
        from jimmy_desktop.vision.screen_agent import SomBox, annotate_som_boxes, capture_screen_image, encode_screen_jpeg

        overlay.show()
        dock.snap_to_geometry(expanded=True)
        state_bus.set_vision_mode("guide")

        def _tick_agent():
            ex = []
            for w in (overlay, dock, dock.handle_window):
                if w.isVisible():
                    g = w.geometry()
                    ex.append((g.left(), g.top(), g.right(), g.bottom()))
            img = capture_screen_image(scope=settings.capture_scope, app_rect=(0, 0, 960, 640), exclude_rects=ex)
            ann = annotate_som_boxes(img, [SomBox(1, "File", (12, 32, 72, 56), "MenuItem")])
            _ = encode_screen_jpeg(ann)

        agent_tm = QTimer(overlay)
        agent_tm.setInterval(3000)
        agent_tm.timeout.connect(_tick_agent)
        agent_tm.start()
    else:
        if not args.tray and state_bus.behavior != "SLEEP" and not overlay.isVisible():
            overlay.show()
        if settings.edge_dock_enabled:
            dock.snap_to_geometry(expanded=False)

    # Deferred post-first-paint housekeeping: RSS watchdog (190 MB), BELOW_NORMAL + EcoQoS, gc.freeze()
    from PySide6.QtCore import QTimer as _QTimer
    import gc as _gc

    rss_watchdog = RssWatchdog(
        threshold_mb=190.0,
        trim_callbacks=[
            lambda: char_mgr.release_inactive_caches(state_bus.active_character),
        ],
    )
    watchdog_timer = _QTimer(overlay)
    watchdog_timer.setInterval(15_000)
    watchdog_timer.timeout.connect(rss_watchdog.check_once)
    watchdog_holder["timer"] = watchdog_timer

    def _post_startup_finalize() -> None:
        set_process_eco_mode(idle=True, enabled=bool(settings.low_priority_mode))
        try:
            long_term_memory.schedule_startup_maintenance()
        except Exception:
            pass
        watchdog_timer.start()
        _gc.collect()
        if hasattr(_gc, "freeze"):
            _gc.freeze()

    _QTimer.singleShot(1500, _post_startup_finalize)

    try:
        return app.exec()
    finally:
        _perform_clean_shutdown(quit_app=False)


if __name__ == "__main__":
    raise SystemExit(main())
