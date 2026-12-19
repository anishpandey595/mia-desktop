"""Real Windows 10 display-attached + live-API end-to-end verification for Jimmy Desktop."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import psutil

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _verify_live_llms() -> dict[str, object]:
    from jimmy_desktop.brain.llm_client import MemoryStore, MultiProviderLLMClient
    from jimmy_desktop.config import AppPaths, load_settings
    from jimmy_desktop.security.vault import SecretVault
    from jimmy_desktop.voice.hinglish_guard import contains_devanagari

    paths = AppPaths.from_root()
    cfg = load_settings(paths.settings_json)
    vault = SecretVault(paths.secrets_bin)
    if not vault.has_key("groq") or not vault.has_key("nvidia"):
        raise RuntimeError("Missing groq or nvidia key in DPAPI vault for live verification.")

    with tempfile.TemporaryDirectory() as td:
        mem = MemoryStore(Path(td) / "mem.sqlite")

        # 1. Discover live catalogs
        probe_client = MultiProviderLLMClient(vault=vault, memory=mem, provider_priority=["groq", "nvidia", "gemini"])
        groq_models = probe_client.discover_live_chat_models("groq", force_refresh=True)
        nvidia_models = probe_client.discover_live_chat_models("nvidia", force_refresh=True)
        assert groq_models, "Expected non-empty live Groq chat models"
        assert nvidia_models, "Expected non-empty live NVIDIA chat models"
        print(f"LIVE_DISCOVERED_GROQ: top={groq_models[0]} | all={groq_models}")
        print(f"LIVE_DISCOVERED_NVIDIA: top={nvidia_models[0]} | count={len(nvidia_models)} | top5={nvidia_models[:5]}")

        # 2. Groq sync chat + SSE streaming
        groq_client = MultiProviderLLMClient(vault=vault, memory=mem, provider_priority=["groq"])
        groq_sync = groq_client.chat("Ek line mein Hinglish mein apna intro do.")
        assert groq_sync.provider == "groq" and groq_sync.text.strip(), "Groq sync chat empty"
        assert not contains_devanagari(groq_sync.text), f"Devanagari leaked in Groq sync: {groq_sync.text!r}"

        groq_stream_chunks = list(groq_client.stream_chat("Aaj ka mood Hinglish mein 1 line mein batao."))
        groq_stream_txt = "".join(groq_stream_chunks).strip()
        assert groq_stream_txt, "Groq stream_chat empty"
        assert not contains_devanagari(groq_stream_txt), f"Devanagari leaked in Groq stream: {groq_stream_txt!r}"
        print(f"LIVE_GROQ_OK: model={groq_sync.model} | sync_len={len(groq_sync.text)} | stream_len={len(groq_stream_txt)}")

        # 3. NVIDIA sync chat + SSE streaming
        nvidia_client = MultiProviderLLMClient(vault=vault, memory=mem, provider_priority=["nvidia"])
        nv_sync = nvidia_client.chat("Ek line mein Hinglish mein apna intro do.")
        assert nv_sync.provider == "nvidia" and nv_sync.text.strip(), "NVIDIA sync chat empty"
        assert not contains_devanagari(nv_sync.text), f"Devanagari leaked in NVIDIA sync: {nv_sync.text!r}"

        nv_stream_chunks = list(nvidia_client.stream_chat("Aaj ka mood Hinglish mein 1 line mein batao."))
        nv_stream_txt = "".join(nv_stream_chunks).strip()
        assert nv_stream_txt, "NVIDIA stream_chat empty"
        assert not contains_devanagari(nv_stream_txt), f"Devanagari leaked in NVIDIA stream: {nv_stream_txt!r}"
        print(f"LIVE_NVIDIA_OK: model={nv_sync.model} | sync_len={len(nv_sync.text)} | stream_len={len(nv_stream_txt)}")

        # 4. Gemini 403 circuit-breaker failover speed (<5ms skip on 2nd call)
        if vault.has_key("gemini"):
            fail_client = MultiProviderLLMClient(vault=vault, memory=mem, provider_priority=["gemini", "groq", "nvidia"])
            r1 = fail_client.chat("Hi Jimmy, Hinglish mein bolo.")
            assert r1.provider in ("groq", "nvidia") and r1.text.strip()
            gem_open = fail_client.breaker.is_open("gemini")
            gem_rem = fail_client.breaker.remaining_sec("gemini")
            assert gem_open and gem_rem > 500.0, f"Expected 10-min breaker on Gemini 403, got open={gem_open} rem={gem_rem}"

            # Second turn should skip Gemini instantaneously
            t0 = time.perf_counter()
            r2 = fail_client.chat("Fast check!")
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            assert r2.provider in ("groq", "nvidia") and r2.text.strip()
            print(f"LIVE_FAILOVER_OK: provider={r2.provider} | gemini_breaker_rem={gem_rem:.1f}s | turn2_ms={elapsed_ms:.1f}")

    return {
        "groq_models": groq_models,
        "nvidia_models": nvidia_models,
        "groq_used": groq_sync.model,
        "nvidia_used": nv_sync.model,
    }


def _verify_cold_boot_hiyori() -> None:
    from jimmy_desktop.characters.live2d_renderer import clear_live2d_boot_lock, get_live2d_boot_lock_path
    from jimmy_desktop.config import AppPaths, load_settings, save_settings

    paths = AppPaths.from_root()
    settings_path = paths.settings_json
    orig_bytes = settings_path.read_bytes() if settings_path.exists() else None
    lock_path = get_live2d_boot_lock_path(paths.root)
    clear_live2d_boot_lock(paths.root)

    proc: subprocess.Popen[str] | None = None
    try:
        cfg = load_settings(settings_path)
        cfg.active_character = "hiyori"
        cfg.behavior = "FREE_ROAM"
        save_settings(cfg, settings_path)

        env = os.environ.copy()
        env.pop("QT_QPA_PLATFORM", None)
        proc = subprocess.Popen(
            [sys.executable, str(PROJECT_ROOT / "run_jimmy.pyw")],
            cwd=str(PROJECT_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        deadline = time.monotonic() + 12.0
        min_alive = time.monotonic() + 6.5
        while time.monotonic() < deadline:
            rc = proc.poll()
            assert rc is None, f"Cold boot with hiyori exited prematurely with code={rc}"
            if time.monotonic() >= min_alive and not lock_path.exists():
                break
            time.sleep(0.25)
        rc = proc.poll()
        assert rc is None, f"Cold boot with hiyori exited prematurely with code={rc}"
        assert not lock_path.exists(), f"live2d_boot.lock still exists after cold boot: {lock_path}"
        rss_mb = psutil.Process(proc.pid).memory_info().rss / (1024.0 * 1024.0)
        print(f"COLD_BOOT_HIYORI_OK: pid={proc.pid} | alive_>=6.5s=True | boot_lock_cleared=True | rss_mb={rss_mb:.1f}")
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3.0)
        clear_live2d_boot_lock(paths.root)
        if orig_bytes is not None:
            settings_path.write_bytes(orig_bytes)
        elif settings_path.exists():
            settings_path.unlink()


def _count_non_blank_pixels(img) -> int:
    if img is None or img.isNull():
        return 0
    w, h = img.width(), img.height()
    count = 0
    step_y = max(1, h // 64)
    step_x = max(1, w // 64)
    for y in range(0, h, step_y):
        for x in range(0, w, step_x):
            c = img.pixelColor(x, y)
            if c.alpha() > 10 or (c.red() + c.green() + c.blue()) > 15:
                count += 1
    return count


def _verify_live_character_switches() -> dict[str, int]:
    from PySide6.QtOpenGLWidgets import QOpenGLWidget
    from PySide6.QtWidgets import QApplication

    from jimmy_desktop.brain.proactive_fsm import ProactiveBrainFSM
    from jimmy_desktop.brain.router import LocalIntentRouter
    from jimmy_desktop.characters.live2d_renderer import clear_live2d_boot_lock
    from jimmy_desktop.characters.manager import CharacterManager
    from jimmy_desktop.config import AppPaths, AppSettings
    from jimmy_desktop.core.state_bus import CompanionStateBus
    from jimmy_desktop.ui.overlay_window import OverlayWindow

    if os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen":
        raise RuntimeError("verify_live_fixes.py MUST NOT run under QT_QPA_PLATFORM=offscreen")

    app = QApplication.instance() or QApplication([])
    paths = AppPaths.from_root()
    settings = AppSettings(active_character="yuki", behavior="FREE_ROAM", posture_mode="FREE_ROAM")
    cm = CharacterManager(
        custom_sprites_dir=paths.custom_sprites_dir,
        live2d_models_dir=paths.live2d_models_dir,
        active_id="yuki",
    )
    bus = CompanionStateBus(active_character="yuki", behavior="FREE_ROAM", posture_mode="FREE_ROAM")
    overlay = OverlayWindow(settings, cm, ProactiveBrainFSM(), LocalIntentRouter(), None, state_bus=bus)
    overlay.show()

    sequence = ["yuki", "hiyori", "wanko", "mao", "cutiepie", "yuki"]
    results: dict[str, int] = {}
    try:
        for cid in sequence:
            bus.set_active_character(cid)
            is_l2d = cid in ("hiyori", "wanko", "mao")
            deadline = time.monotonic() + 5.0
            non_blank = 0
            while time.monotonic() < deadline:
                app.processEvents()
                if is_l2d:
                    l2d = overlay.live2d_renderer
                    if l2d is not None and l2d.is_active and l2d.successful_frames >= 2:
                        overlay.repaint()
                        app.processEvents()
                        non_blank = _count_non_blank_pixels(overlay.grab().toImage())
                        if non_blank > 50:
                            break
                else:
                    overlay.repaint()
                    app.processEvents()
                    non_blank = _count_non_blank_pixels(overlay.grab().toImage())
                    if non_blank > 50:
                        break
                time.sleep(0.03)

            assert overlay.findChildren(QOpenGLWidget) == [], f"Child QOpenGLWidget leaked on {cid}!"
            assert non_blank > 50, f"Blank overlay render on {cid}: non_blank={non_blank}"
            results[cid] = non_blank

        rss_mb = psutil.Process().memory_info().rss / (1024.0 * 1024.0)
        assert rss_mb < 220.0, f"RSS too high after Live2D switches: {rss_mb:.1f} MB"
        print(f"LIVE_SWITCH_SEQUENCE_OK: pixels={results} | rss_mb={rss_mb:.1f}")
        return results
    finally:
        overlay.close()
        app.processEvents()
        clear_live2d_boot_lock(paths.root)


def main() -> int:
    _verify_live_llms()
    _verify_cold_boot_hiyori()
    _verify_live_character_switches()
    print("VERIFY_LIVE_FIXES_ALL_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
