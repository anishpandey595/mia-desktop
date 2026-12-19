"""Phase 6.4 Live Soak / Leak Audit Script (Studio open/close, character switches, TTS RMS, guide highlights)."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import psutil
from PySide6.QtCore import QRect
from PySide6.QtWidgets import QApplication

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))


def run_leak_audit(duration_sec: int = 600, warmup_sec: int = 30) -> int:
    from jimmy_desktop.brain.llm_client import MemoryStore, MultiProviderLLMClient
    from jimmy_desktop.brain.proactive_fsm import ProactiveBrainFSM
    from jimmy_desktop.brain.productivity import ProductivityStore
    from jimmy_desktop.brain.router import LocalIntentRouter
    from jimmy_desktop.characters.manager import CharacterManager
    from jimmy_desktop.config import CHARACTER_ORDER, AppPaths, load_settings
    from jimmy_desktop.core.state_bus import CompanionStateBus
    from jimmy_desktop.security.vault import SecretVault
    from jimmy_desktop.ui.edge_dock import EdgeDockWindow
    from jimmy_desktop.ui.guide_canvas import GuideAnnotationCanvas
    from jimmy_desktop.ui.overlay_window import OverlayWindow
    from jimmy_desktop.ui.studio_window import JarvisStudioWindow
    from jimmy_desktop.vision.face_id import FaceIDVault

    app = QApplication.instance() or QApplication(sys.argv)
    paths = AppPaths.from_root()
    paths.ensure_dirs()
    settings = load_settings(paths.settings_json)
    vault = SecretVault(paths.secrets_bin)
    face_vault = FaceIDVault(paths.face_id_bin)
    mem = MemoryStore(paths.memory_db)
    prod = ProductivityStore(paths.calendar_db)
    cm = CharacterManager(active_id=settings.active_character)
    router = LocalIntentRouter(training_log_path=paths.router_training_log)
    llm = MultiProviderLLMClient(vault=vault, memory=mem, language_mode=settings.language_mode)
    fsm = ProactiveBrainFSM(idle_threshold_sec=settings.idle_threshold_sec, mute_gag_enabled=settings.mute_gag_enabled)
    bus = CompanionStateBus()

    dock = EdgeDockWindow(state_bus=bus, enable_global_mouse_listener=False)
    overlay = OverlayWindow(settings, cm, fsm, router, llm, state_bus=bus, enable_win_events=False)
    overlay.show()
    dock.snap_to_geometry(expanded=False)

    studio = JarvisStudioWindow(settings, vault, face_vault, cm, llm, mem, prod, router, state_bus=bus)
    mod_keys = list(JarvisStudioWindow.MODULE_ORDER)

    proc = psutil.Process()
    samples: list[dict[str, float | int]] = []
    start = time.monotonic()
    warmup_baseline: dict[str, float | int] | None = None
    cycle = 0

    try:
        while (time.monotonic() - start) < float(duration_sec):
            cycle += 1
            # 1. Cycle Studio open -> switch page -> close (tears down inner pages cleanly without C++ FluentWindow churn)
            studio.show()
            studio.switchTo(studio.module_interfaces[mod_keys[cycle % len(mod_keys)]])
            QApplication.processEvents()
            studio.close()
            QApplication.processEvents()

            # 2. Switch character
            cid = CHARACTER_ORDER[cycle % len(CHARACTER_ORDER)]
            bus.set_active_character(cid)

            # 3. Simulate brief TTS RMS envelope
            for r in (0.2, 0.7, 0.4, 0.0):
                bus.set_audio_rms(r)
                QApplication.processEvents()

            # 4. Guide highlight open & auto-destroy cleanup
            gc_win = GuideAnnotationCanvas()
            gc_win.show_highlight(QRect(100, 100, 160, 44), duration_ms=150, caption="Leak Audit Check")
            QApplication.processEvents()
            time.sleep(0.2)
            QApplication.processEvents()

            gc.collect()
            app.processEvents()

            elapsed = time.monotonic() - start
            rss_mb = proc.memory_info().rss / (1024.0 * 1024.0)
            threads = proc.num_threads()
            handles = proc.num_handles() if hasattr(proc, "num_handles") else 0
            rec = {
                "t_sec": round(elapsed, 1),
                "cycle": cycle,
                "rss_mb": round(rss_mb, 2),
                "num_threads": int(threads),
                "num_handles": int(handles),
            }
            samples.append(rec)
            if warmup_baseline is None and elapsed >= float(warmup_sec):
                warmup_baseline = rec
            time.sleep(4.0)
    finally:
        studio.shutdown()
        dock.close()
        overlay.close()
        dock.deleteLater()
        overlay.deleteLater()

    base = warmup_baseline or (samples[0] if samples else {"rss_mb": 0.0, "num_threads": 0, "num_handles": 0})
    final = samples[-1] if samples else base
    rss_growth_mb = round(float(final["rss_mb"]) - float(base["rss_mb"]), 2)
    thread_growth = int(final["num_threads"]) - int(base["num_threads"])
    handle_growth = int(final["num_handles"]) - int(base["num_handles"])
    passed = (rss_growth_mb < 10.0) and (thread_growth <= 2)

    out_dir = paths.diagnostics_dir / "phase6"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "duration_sec": duration_sec,
        "warmup_sec": warmup_sec,
        "cycles": cycle,
        "baseline": base,
        "final": final,
        "rss_growth_mb": rss_growth_mb,
        "thread_growth": thread_growth,
        "handle_growth": handle_growth,
        "pass": passed,
        "samples": samples,
    }
    out_file = out_dir / "leak_audit.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"LEAK_AUDIT | duration={duration_sec}s | cycles={cycle} | rss_growth={rss_growth_mb:+.2f}MB "
        f"| thread_delta={thread_growth:+d} | handle_delta={handle_growth:+d} | {'PASS' if passed else 'FAIL'}"
    )
    return 0 if passed else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Live leak audit for Jimmy Desktop")
    ap.add_argument("--minutes", type=float, default=10.0, help="Soak duration in minutes (default 10 for time-constrained run)")
    ap.add_argument("--warmup-sec", type=int, default=30)
    args = ap.parse_args()
    return run_leak_audit(duration_sec=max(10, int(round(args.minutes * 60))), warmup_sec=args.warmup_sec)


if __name__ == "__main__":
    raise SystemExit(main())
