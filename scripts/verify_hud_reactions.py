"""Live Windows display-attached verification for P0-FIX: HUD reactions, bubbles, CutiePie MotionEngine, & RSS."""

from __future__ import annotations

import gc
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import psutil

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

os.environ.pop("QT_QPA_PLATFORM", None)

from PySide6.QtCore import Qt
from PySide6.QtGui import QPainter
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from jimmy_desktop.brain.llm_client import MemoryStore, MultiProviderLLMClient
from jimmy_desktop.brain.local_replies import LocalReplyEngine, is_action_intent
from jimmy_desktop.brain.proactive_fsm import ProactiveBrainFSM
from jimmy_desktop.brain.router import LocalIntentRouter
from jimmy_desktop.characters.cutiepie_rig import CUTIEPIE_CHAR_ID
from jimmy_desktop.characters.manager import CharacterManager
from jimmy_desktop.config import AppPaths, AppSettings
from jimmy_desktop.core.state_bus import CompanionStateBus
from jimmy_desktop.security.vault import SecretVault
from jimmy_desktop.ui.edge_dock import EdgeDockWindow
from jimmy_desktop.ui.overlay_window import OverlayWindow
from jimmy_desktop.ui.studio_pages import CommandHudPage
from jimmy_desktop.ui.studio_window import JarvisStudioWindow
from jimmy_desktop.ui.voice_subtitle_hud import VoiceSubtitleHUD
from jimmy_desktop.vision.face_id import FaceIDVault


def _pump(app: QApplication, sec: float = 0.15) -> None:
    deadline = time.monotonic() + sec
    while time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.02)


def _save_overlay_and_bubble_png(overlay: OverlayWindow, out_path: Path) -> None:
    overlay.repaint()
    if overlay.bubble_window.isVisible():
        overlay.bubble_window.repaint()
    ov_pm = overlay.grab()
    if overlay.bubble_window.isVisible():
        bb_pm = overlay.bubble_window.grab()
        w = max(ov_pm.width(), bb_pm.width()) + 16
        h = ov_pm.height() + bb_pm.height() + 16
        from PySide6.QtGui import QColor, QPixmap

        canvas = QPixmap(w, h)
        canvas.fill(QColor(18, 22, 32))
        p = QPainter(canvas)
        p.drawPixmap((w - bb_pm.width()) // 2, 4, bb_pm)
        p.drawPixmap((w - ov_pm.width()) // 2, bb_pm.height() + 8, ov_pm)
        p.end()
        canvas.save(str(out_path), "PNG")
    else:
        ov_pm.save(str(out_path), "PNG")


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    proc = psutil.Process(os.getpid())
    logical_cpus = max(1, psutil.cpu_count(logical=True) or 1)

    real_paths = AppPaths.from_root()
    diag_dir = real_paths.diagnostics_dir / "P0FIX"
    diag_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as td:
        tmp_root = Path(td)
        settings = AppSettings(
            active_character=CUTIEPIE_CHAR_ID,
            behavior="FREE_ROAM",
            posture_mode="FREE_ROAM",
            voice_on=False,
            smart_replies_online=True,
        )
        cm = CharacterManager(
            custom_sprites_dir=real_paths.custom_sprites_dir,
            live2d_models_dir=real_paths.live2d_models_dir,
            rar_preview_dir=real_paths.rar_preview_dir,
            active_id=CUTIEPIE_CHAR_ID,
        )
        bus = CompanionStateBus(
            active_character=CUTIEPIE_CHAR_ID,
            behavior="FREE_ROAM",
            posture_mode="FREE_ROAM",
            voice_on=False,
            smart_replies_online=True,
        )
        router = LocalIntentRouter(training_log_path=tmp_root / "router.jsonl")
        mem = MemoryStore(tmp_root / "mem.sqlite")
        vault = SecretVault(tmp_root / "sec.bin")
        fv = FaceIDVault(tmp_root / "face.bin")
        llm = MultiProviderLLMClient(vault=vault, memory=mem)
        local_replies = LocalReplyEngine()

        overlay = OverlayWindow(
            settings,
            cm,
            ProactiveBrainFSM(),
            router,
            llm,
            state_bus=bus,
            enable_win_events=False,
        )
        dock = EdgeDockWindow(state_bus=bus, enable_global_mouse_listener=False)
        subtitle_hud = VoiceSubtitleHUD(state_bus=bus)

        def _handle_cmd(txt: str) -> None:
            dec = router.route(txt, log_sample=False)
            if is_action_intent(dec.intent):
                overlay.actions.dispatch(dec.intent, dec.params, raw_text=txt, speak_tts=False, show_feedback=True)
                return
            rep = local_replies.match_chat(txt, char_name=cm.get_display_name(bus.active_character))
            if rep:
                overlay.show_bubble(rep)
                bus.emit_command_feedback(txt, rep)

        overlay.show()
        dock.snap_to_geometry(expanded=False)
        _pump(app, 1.0)
        proc.cpu_percent(None)
        _pump(app, 1.5)
        cold_rss_mb = round(proc.memory_info().rss / 1048576.0, 2)
        cold_cpu_pct = round(proc.cpu_percent(None) / float(logical_cpus), 2)
        print(f"COLD_CUTIEPIE: rss_mb={cold_rss_mb:.1f} | cpu_pct={cold_cpu_pct:.2f}%")
        assert cold_rss_mb < 130.0, f"Cold cutiepie RSS {cold_rss_mb:.1f} MB >= 130.0 MB"
        assert cold_cpu_pct < 2.0, f"Cold cutiepie idle CPU {cold_cpu_pct:.2f}% >= 2.0%"

        studio = JarvisStudioWindow(
            settings,
            vault,
            fv,
            cm,
            llm,
            mem,
            None,
            router,
            state_bus=bus,
            on_command_submitted=_handle_cmd,
        )
        studio.show()
        hud_lazy = studio.module_interfaces["hudInterface"]
        hud_lazy.ensure_built()
        hud_page = hud_lazy.inner_page().widget()
        assert isinstance(hud_page, CommandHudPage)
        _pump(app, 0.6)
        studio_cold_rss_mb = round(proc.memory_info().rss / 1048576.0, 2)
        _save_overlay_and_bubble_png(overlay, diag_dir / "before_cutiepie.png")

        # Programmatically type commands into HUD and verify MotionEngine + bubble + VoiceSubtitleHUD
        commands: list[tuple[str, str]] = [
            ("hii", "wave"),
            ("soo jao", "sleep"),
            ("uth jao", "stand"),
            ("baith jao", "sit_left"),
            ("khadi ho jao", "stand"),
            ("chalo ghoomo", "walk"),
        ]
        cmd_results: list[dict[str, object]] = []
        assert overlay.cutiepie_motion is not None

        for cmd_text, expected_pose in commands:
            t0 = time.perf_counter()
            hud_page.cmd_input.setText(cmd_text)
            QTest.keyClick(hud_page.cmd_input, Qt.Key.Key_Return)
            app.processEvents()
            reaction_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            _pump(app, 0.10)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            actual_pose = overlay.cutiepie_motion.pose_key
            bubble_vis = overlay.bubble_window.isVisible()
            bubble_txt = overlay.bubble_text
            sub_vis = subtitle_hud.isVisible()
            sub_txt = subtitle_hud.assistant_text

            assert reaction_ms < 300.0, f"HUD '{cmd_text}' reaction took {reaction_ms}ms >= 300ms"
            assert actual_pose == expected_pose, (
                f"HUD '{cmd_text}' expected pose={expected_pose}, got pose={actual_pose}"
            )
            assert bubble_vis and bubble_txt, f"Bubble missing for '{cmd_text}'"
            assert sub_vis and sub_txt, f"VoiceSubtitleHUD missing for '{cmd_text}'"

            slug = cmd_text.replace(" ", "_")
            _save_overlay_and_bubble_png(overlay, diag_dir / f"after_{slug}.png")
            cmd_results.append(
                {
                    "command": cmd_text,
                    "expected_pose": expected_pose,
                    "actual_pose": actual_pose,
                    "bubble_visible": bubble_vis,
                    "bubble_text": bubble_txt,
                    "subtitle_visible": sub_vis,
                    "reaction_ms": reaction_ms,
                    "settled_ms": elapsed_ms,
                }
            )
            print(f"HUD_CMD_OK: '{cmd_text}' -> pose={actual_pose} | bubble='{bubble_txt}' | reaction={reaction_ms}ms")

        # Switch cutiepie -> rar_preview -> cutiepie and measure RSS
        rar_rss_mb = studio_cold_rss_mb
        after_rar_rss_mb = studio_cold_rss_mb
        if "rar_preview" in cm.packs:
            bus.set_active_character("rar_preview")
            _pump(app, 0.8)
            rar_rss_mb = round(proc.memory_info().rss / 1048576.0, 2)
            bus.set_active_character(CUTIEPIE_CHAR_ID)
            _pump(app, 0.8)
            gc.collect()
            after_rar_rss_mb = round(proc.memory_info().rss / 1048576.0, 2)
            _save_overlay_and_bubble_png(overlay, diag_dir / "after_rar_to_cutiepie.png")
            delta_rar = round(after_rar_rss_mb - studio_cold_rss_mb, 2)
            print(
                f"SWITCH_RAR_TO_CUTIEPIE: rar_rss={rar_rss_mb:.1f}MB | "
                f"after_cutiepie={after_rar_rss_mb:.1f}MB (studio_cold={studio_cold_rss_mb:.1f}MB, delta={delta_rar:+.1f}MB)"
            )
            assert after_rar_rss_mb <= studio_cold_rss_mb + 20.0, (
                f"RSS after rar_preview -> cutiepie ({after_rar_rss_mb:.1f}) exceeded cold+20MB ({studio_cold_rss_mb + 20.0:.1f})"
            )

        report = {
            "cold_cutiepie_rss_mb": cold_rss_mb,
            "cold_cutiepie_cpu_pct": cold_cpu_pct,
            "studio_cold_cutiepie_rss_mb": studio_cold_rss_mb,
            "rar_preview_rss_mb": rar_rss_mb,
            "after_rar_to_cutiepie_rss_mb": after_rar_rss_mb,
            "commands": cmd_results,
            "artifacts_dir": str(diag_dir),
        }
        (diag_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

        studio.shutdown()
        subtitle_hud.close()
        dock.close()
        overlay.close()
        _pump(app, 0.1)

    print("VERIFY_HUD_REACTIONS_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
