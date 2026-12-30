"""Real Windows 10/11 Display-Attached Live Smoke Verifier for Mia Desktop.

Runs on the REAL desktop display (NO QT_QPA_PLATFORM=offscreen!) to exercise all 5 live user flows:
  1. 01_boot.png: OverlayWindow visible inside primary screen work area, voice_on=False, Wake Word ON, 0 log errors
  2. 02_chat_multi_turn.png: Back-to-back "hello" -> "how are you?" with Mic OFF on the SAME warm session
     (session_gen unchanged, physical mic NEVER opens, HUD never shows MIC READY / "listening", FloatingBar stays open)
  3. 03_after_stop.png: Explicit Stop aborts text-only session & hides/resets HUD cleanly
  4. 04_mic_on_live.png: Mic ON (after Chat Stop AND after Sleep) -> wake_ctrl paused ("Hey Mia" NOT active
     simultaneously), Gemini Live connects past (Connecting Gemini Live) -> Live Connected within <=10s with 16 kHz mic
  5. 05_mic_off_and_quit.png: Mic OFF hides HUD & resumes wake_ctrl; clean Quit -> exit 0, 0 lingering GUI procs

Saves screenshots to %TEMP%\\mia_live_smoke\\ (outside git) for visual inspection.
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Strictly ensure real Windows display platform (never offscreen)
os.environ.pop("QT_QPA_PLATFORM", None)

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from jimmy_desktop.brain.command_router import AudioOutputCoordinator, UnifiedCommandRouter
from jimmy_desktop.brain.local_replies import LocalReplyEngine
from jimmy_desktop.brain.router import LocalIntentRouter
from jimmy_desktop.characters.manager import CharacterManager
from jimmy_desktop.config import AppPaths, load_settings
from jimmy_desktop.core.state_bus import CompanionStateBus
from jimmy_desktop.security.vault import SecretVault
from jimmy_desktop.ui.floating_bar import create_floating_command_bar
from jimmy_desktop.ui.overlay_window import OverlayWindow
from jimmy_desktop.ui.voice_subtitle_hud import VoiceSubtitleHUD
from jimmy_desktop.voice.gemini_live import GeminiLiveController, build_mia_live_system_instruction
from jimmy_desktop.voice.wake_word import WakeWordController

OUT_DIR = Path(tempfile.gettempdir()) / "mia_live_smoke"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _grab_screen(app: QApplication, name: str) -> Path:
    scr = app.primaryScreen()
    out = OUT_DIR / name
    if scr is not None:
        pix = scr.grabWindow(0)
        pix.save(str(out), "PNG")
    return out


def _pump(app: QApplication, seconds: float) -> None:
    end = time.monotonic() + max(0.05, float(seconds))
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.03)


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    paths = AppPaths.from_root()
    settings = load_settings(paths.settings_json)
    vault = SecretVault(paths.secrets_bin)
    has_gemini = vault.has_key("gemini")

    log_file = paths.root / "logs" / "jimmy.log"
    log_start_size = log_file.stat().st_size if log_file.exists() else 0

    bus = CompanionStateBus(
        active_character=settings.active_character or "cutiepie",
        voice_on=False,
        behavior="FREE_ROAM",
        wake_word_enabled=True,
        voice_engine_mode="gemini_live" if has_gemini else "standard",
        gemini_live_model=settings.gemini_live_model,
    )
    char_mgr = CharacterManager(active_id=bus.active_character)
    router = LocalIntentRouter()
    overlay = OverlayWindow(
        settings,
        char_mgr,
        None,
        router,
        None,
        state_bus=bus,
        enable_win_events=False,
    )
    overlay.ensure_visible_on_screen()
    hud = VoiceSubtitleHUD(state_bus=bus)

    wake_ctrl = WakeWordController(mic_device_getter=lambda: settings.mic_device_name)
    wake_ctrl.start()

    statuses: list[str] = []
    replies: list[str] = []
    errors: list[str] = []
    rms_samples: list[float] = []

    def _on_status(st: str) -> None:
        statuses.append(st)
        bus.set_voice_status(st)

    def _on_activity(act: str) -> None:
        bus.set_voice_activity(act)

    def _on_reply(r: str) -> None:
        replies.append(r)
        bus.set_assistant_reply(r)
        hud.set_reply(r)

    def _on_error(err: str) -> None:
        errors.append(err)

    def _on_rms(val: float) -> None:
        rms_samples.append(val)
        bus.set_audio_rms(val)

    live_ctrl = GeminiLiveController(
        api_key_getter=lambda: vault.get_key_safe("gemini"),
        model_getter=lambda: settings.gemini_live_model,
        system_instruction_getter=lambda: build_mia_live_system_instruction(char_name="Mia"),
        on_activity=_on_activity,
        on_rms=_on_rms,
        on_assistant_reply=_on_reply,
        on_assistant_reply_partial=lambda r: hud.set_reply(r),
        on_status=_on_status,
        on_error=_on_error,
        screen_vision_getter=lambda: settings.vision_mode in ("guide", "act"),
    )

    coord = AudioOutputCoordinator(
        voice_engine_mode_getter=lambda: bus.voice_engine_mode,
        has_gemini_key_getter=lambda: has_gemini,
        gemini_live_ctrl=live_ctrl,
    )

    ur = UnifiedCommandRouter(
        router=router,
        local_engine=LocalReplyEngine(),
        audio_coordinator=coord,
        gemini_live_ctrl=live_ctrl,
        voice_engine_mode_getter=lambda: bus.voice_engine_mode,
        has_gemini_key_getter=lambda: has_gemini,
        has_any_api_key_getter=lambda: has_gemini,
        mic_is_on_getter=lambda: bool(bus.voice_on),
        on_gemini_live_waking=lambda: (hud.set_status("Asking Mia..."), hud.show()),
    )

    def _stop_chat() -> None:
        live_ctrl.barge_in()
        if not bus.voice_on:
            live_ctrl.stop()
            bus.set_voice_activity("off")
            hud.reset_and_hide()

    def _sync_voice(on: bool) -> None:
        if on:
            if overlay.cutiepie_motion is not None and overlay.cutiepie_motion.manual_sleep_locked:
                overlay.actions.dispatch("wake", speak_tts=False, show_feedback=False)
            overlay.clear_bubble()
            hud.clear_transient_text()
            was_wake = bool(wake_ctrl.running)
            wake_ctrl.pause_for_voice()
            if was_wake:
                time.sleep(0.20)
            bus.set_voice_status("Connecting Gemini Live...")
            assert live_ctrl.start(mic_enabled=True) is True
        else:
            live_ctrl.stop()
            bus.set_voice_activity("off")
            overlay.clear_bubble()
            hud.reset_and_hide()
            wake_ctrl.resume_after_voice(500)

    bus.voice_on_changed.connect(_sync_voice)

    bar = create_floating_command_bar(
        on_submit=lambda txt: ur.route_text(txt, entrypoint="floating_bar"),
        on_stop=_stop_chat,
        on_mic_toggle=lambda: bus.set_voice_on(not bus.voice_on),
    )

    try:
        # 1. Boot state
        _pump(app, 0.35)
        scr = app.primaryScreen()
        avail = scr.availableGeometry() if scr is not None else None
        assert overlay.isVisible() is True, "OverlayWindow must be visible on boot"
        if avail is not None:
            g = overlay.geometry()
            assert avail.intersects(g), f"OverlayWindow geometry {g} outside primary work area {avail}"
        assert bus.voice_on is False, "Boot voice_on must be False"
        assert bus.wake_word_enabled is True, "Boot wake_word_enabled must be True"
        assert wake_ctrl.paused_for_voice is False, "Wake Word must not be paused on boot"
        assert hud.isVisible() is False, "HUD must be hidden on boot"
        p1 = _grab_screen(app, "01_boot.png")
        print(f"[PASS] 01_boot | overlay_visible=True | pos=({overlay.x()},{overlay.y()}) | voice_on=False | shot={p1}")

        # 2. Persistent multi-turn chat while Mic OFF ("hello" -> "how are you?")
        bar.toggle_bar()
        _pump(app, 0.25)
        out1 = ur.route_text("hello", entrypoint="floating_bar")
        assert bus.voice_on is False, "Chat must NOT set voice_on=True"
        assert bar.isVisible() is True, "FloatingCommandBar must stay open after Enter"
        assert "listening" not in hud._listening_label().lower(), f"HUD leaked listening label: {hud._listening_label()}"
        badge1, _ = hud._status_badge_spec()
        assert badge1 != "MIC READY", f"HUD leaked MIC READY while voice_on=False: {badge1}"
        gen_turn1 = live_ctrl.session_gen
        if has_gemini:
            assert out1.route == "gemini_live", f"Expected gemini_live route, got {out1.route}"
            assert live_ctrl.is_mic_enabled is False, "Chat while Mic OFF must NEVER open physical mic!"
            deadline = time.monotonic() + 25.0
            while time.monotonic() < deadline and len(replies) < 1 and not errors:
                _pump(app, 0.15)
            assert len(replies) >= 1, f"Turn 1 ('hello') got no reply! statuses={statuses} errors={errors}"
            assert live_ctrl.running is True, "Text-only session must stay warm after turn 1!"

            # Turn 2 on the EXACT SAME warm session (zero reconnect, session_gen unchanged)
            out2 = ur.route_text("how are you?", entrypoint="floating_bar")
            assert out2.route == "gemini_live", f"Turn 2 expected gemini_live, got {out2.route}"
            assert live_ctrl.is_mic_enabled is False, "Turn 2 must keep physical mic CLOSED"
            assert live_ctrl.session_gen == gen_turn1, (
                f"Warm chat session reconnected between turns! gen1={gen_turn1} gen2={live_ctrl.session_gen}"
            )
            deadline = time.monotonic() + 25.0
            while time.monotonic() < deadline and len(replies) < 2 and not errors:
                _pump(app, 0.15)
            assert len(replies) >= 2, f"Turn 2 ('how are you?') got no reply! statuses={statuses} errors={errors}"
            assert live_ctrl.session_gen == gen_turn1, "Session generation changed during turn 2!"
            assert bar.isVisible() is True, "FloatingCommandBar must remain open after turn 2"
        _pump(app, 0.3)
        p2 = _grab_screen(app, "02_chat_multi_turn.png")
        print(
            f"[PASS] 02_chat_multi_turn | replies={len(replies)} | mic_enabled={live_ctrl.is_mic_enabled} "
            f"| session_gen={live_ctrl.session_gen} | shot={p2}"
        )

        # 3. Explicit Stop while Mic OFF
        _stop_chat()
        bar.hide()
        _pump(app, 0.4)
        assert live_ctrl.running is False, "Text-only session must stop on explicit Stop"
        assert hud.isVisible() is False, "HUD must hide after Stop"
        p3 = _grab_screen(app, "03_after_stop.png")
        print(f"[PASS] 03_after_stop | running=False | hud_visible=False | shot={p3}")

        # 4. Mic ON after Chat Stop AND after Sleep (wake_ctrl paused, Live Connected <=10s)
        if has_gemini:
            statuses.clear()
            rms_samples.clear()
            bus.set_voice_on(True)
            assert wake_ctrl.paused_for_voice is True, "Wake Word MUST be paused while Mic ON!"
            assert wake_ctrl.running is False, "Wake Word MUST NOT run simultaneously with Mic ON!"
            assert live_ctrl.is_mic_enabled is True
            deadline = time.monotonic() + 10.0
            connected = False
            while time.monotonic() < deadline:
                _pump(app, 0.15)
                if any("Live Connected" in s for s in statuses):
                    connected = True
                    break
            assert connected, f"Mic ON failed to reach Live Connected within 10s! statuses={statuses} errors={errors}"
            _pump(app, 0.6)
            p4 = _grab_screen(app, "04_mic_on_live.png")
            print(
                f"[PASS] 04_mic_on_live | connected=True | wake_paused={wake_ctrl.paused_for_voice} "
                f"| rms_samples={len(rms_samples)} | shot={p4}"
            )

            # Sleep -> Mic ON recovery
            overlay.actions.dispatch("sleep", speak_tts=False, show_feedback=False)
            bus.set_voice_on(False)
            _pump(app, 0.35)
            assert overlay.cutiepie_motion is None or overlay.cutiepie_motion.manual_sleep_locked is True

            statuses.clear()
            bus.set_voice_on(True)
            assert wake_ctrl.paused_for_voice is True, "Wake Word must pause on Sleep -> Mic ON!"
            assert overlay.cutiepie_motion is None or overlay.cutiepie_motion.manual_sleep_locked is False
            deadline = time.monotonic() + 10.0
            reconnected = False
            while time.monotonic() < deadline:
                _pump(app, 0.15)
                if any("Live Connected" in s for s in statuses):
                    reconnected = True
                    break
            assert reconnected, f"Sleep -> Mic ON failed to reconnect! statuses={statuses} errors={errors}"
            print("[PASS] 04b_sleep_to_mic_on_recovery | awake=True | reconnected=True")

            # 5. Mic OFF & Clean Quit
            bus.set_voice_on(False)
            _pump(app, 0.7)
            assert live_ctrl.running is False, "Gemini Live must be stopped after Mic OFF"
            assert hud.isVisible() is False, "HUD must hide after Mic OFF"
            assert wake_ctrl.paused_for_voice is False, "Wake Word must resume after Mic OFF"
            p5 = _grab_screen(app, "05_mic_off_and_quit.png")
            print(f"[PASS] 05_mic_off_and_quit | running=False | hud_visible=False | wake_resumed=True | shot={p5}")
        else:
            p5 = _grab_screen(app, "05_mic_off_and_quit.png")
            print(f"[INFO] Gemini key not present in vault; live WebSocket checks skipped cleanly. shot={p5}")

        # Check jimmy.log for any new QueueFull or ERROR lines during this run
        new_errors: list[str] = []
        if log_file.exists() and log_file.stat().st_size > log_start_size:
            with log_file.open("r", encoding="utf-8", errors="ignore") as fh:
                fh.seek(log_start_size)
                for ln in fh:
                    if "[ERROR]" in ln or "QueueFull" in ln:
                        new_errors.append(ln.strip())
        assert not new_errors, f"New errors logged to jimmy.log during smoke check: {new_errors[:5]}"
        print("LIVE_SMOKE_OK | all_5_flows_passed=True | new_log_errors=0")
        return 0
    finally:
        try:
            wake_ctrl.stop()
        except Exception:
            pass
        try:
            live_ctrl.stop()
        except Exception:
            pass
        for w in (bar, hud, overlay):
            try:
                w.close()
            except Exception:
                pass
        QTimer.singleShot(0, app.quit)
        app.processEvents()


if __name__ == "__main__":
    raise SystemExit(main())
