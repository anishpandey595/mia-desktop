"""Real-app restart & character-switch memory verification script (Phase 1B.1).

Safely backs up and restores the user's real %APPDATA%/JimmyDesktop settings,
memory.sqlite*, memory/*.md, and brain_state.json around two live GUI sessions:
1) Launch on CutiePie with socket.socket.connect guarded -> type 'mera naam Anish hai'
   and 'mujhe anime pasand hai' in Dock Quick Chat -> immediately Quit via dock.btn_quit.
2) Relaunch real app -> switch to hiyori and purple character (vivian / cosmic_slime) ->
   ask 'mera naam kya hai' and 'mere baare mein kya yaad hai' -> verify Anish/anime and
   active character speaker labels, RSS, and DB+WAL sizes -> exit cleanly.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import psutil

from jimmy_desktop.config import AppPaths, AppSettings, load_settings, save_settings

_MODE_ENV = "JIMMY_VERIFY_RESTART_PHASE"


def _install_socket_guard() -> None:
    def _blocked_connect(self, address):
        raise RuntimeError(f"NETWORK_BLOCKED_IN_OFFLINE_VERIFY: {address}")

    socket.socket.connect = _blocked_connect  # type: ignore[method-assign]


def _pick_purple_char(cm) -> str:
    for cand in ("vivian", "cosmic_slime", "sparkle"):
        if cand in cm.packs:
            return cand
    return "cosmic_slime"


def _run_phase1() -> int:
    _install_socket_guard()
    from PySide6.QtCore import Qt, QThreadPool, QTimer
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from jimmy_desktop.brain.llm_client import MemoryStore, MultiProviderLLMClient
    from jimmy_desktop.brain.local_replies import LocalReplyEngine
    from jimmy_desktop.brain.memory import LongTermMemory
    from jimmy_desktop.brain.proactive_fsm import ProactiveBrainFSM
    from jimmy_desktop.brain.router import LocalIntentRouter
    from jimmy_desktop.characters.manager import CharacterManager
    from jimmy_desktop.core.state_bus import CompanionStateBus
    from jimmy_desktop.main import perform_clean_app_shutdown
    from jimmy_desktop.security.vault import SecretVault
    from jimmy_desktop.ui.edge_dock import EdgeDockWindow
    from jimmy_desktop.ui.overlay_window import OverlayWindow
    from jimmy_desktop.voice.hinglish_guard import enforce_hinglish_only

    app = QApplication.instance() or QApplication(sys.argv)
    paths = AppPaths.from_root()
    paths.ensure_dirs()
    settings = load_settings(paths.settings_json)

    real_assets = os.environ.get("JIMMY_REAL_ASSETS_APPDATA", "").strip()
    asset_paths = AppPaths.from_root(Path(real_assets)) if real_assets else paths

    cm = CharacterManager(
        custom_sprites_dir=asset_paths.custom_sprites_dir,
        live2d_models_dir=asset_paths.live2d_models_dir,
        rar_preview_dir=asset_paths.rar_preview_dir,
        active_id="cutiepie",
    )
    bus = CompanionStateBus(active_character="cutiepie", voice_on=False, smart_replies_online=False)
    router = LocalIntentRouter(training_log_path=paths.router_training_log)
    mem_old = MemoryStore(paths.memory_db)
    vault = SecretVault(paths.secrets_bin)
    llm = MultiProviderLLMClient(
        vault=vault,
        memory=mem_old,
        active_character_provider=lambda: bus.active_character,
    )
    ltm = LongTermMemory(
        paths.memory_db,
        memory_dir=paths.memory_dir,
        enabled=True,
        smart_memory_online=False,
        llm_client=llm,
    )
    llm.long_term_memory = ltm

    ov = OverlayWindow(settings, cm, ProactiveBrainFSM(), router, llm, state_bus=bus)
    ov.show()
    dock = EdgeDockWindow(state_bus=bus, dock_screen=settings.dock_screen)
    dock.chat_card._auto_phase1_note = False
    dock.chat_card.set_character_name(cm.get_speaker_name("cutiepie"))
    dock.set_expanded(True)

    eng = LocalReplyEngine()
    replies: list[tuple[str, str]] = []

    def _on_chat(txt: str) -> None:
        clean = enforce_hinglish_only(txt, fallback="")
        cid = bus.active_character or "cutiepie"
        sp = cm.get_speaker_name(cid)
        hit = eng.match_chat(clean, char_name=sp, long_term_memory=ltm, char_id=cid)
        assert hit is not None, f"Expected local reply for {clean!r}"
        ltm.record_turn_async(cid, "user", clean, extract_facts=False)
        ltm.record_turn_async(cid, "assistant", hit, extract_facts=False)
        dock.chat_card.set_reply(hit)
        ov.show_bubble(hit)
        replies.append((clean, hit))

    dock.quick_chat_submitted.connect(_on_chat)

    result_box: dict[str, object] = {}

    def _quit_via_dock() -> None:
        perform_clean_app_shutdown(
            app=app,
            dock=dock,
            overlay=ov,
            paths_root=paths.root,
            skip_mutex=True,
            thread_pool=QThreadPool.globalInstance(),
            quit_app=False,
        )
        # Last shutdown step: drain queue, WAL checkpoint TRUNCATE, close DB
        ltm.close()
        app.quit()

    dock.quit_requested.connect(_quit_via_dock)

    def _drive() -> None:
        dock.open_chat_card()
        for msg in ("mera naam Anish hai", "mujhe anime pasand hai"):
            dock.chat_card.input.setText(msg)
            QTest.keyClick(dock.chat_card.input, Qt.Key.Key_Return)
            app.processEvents()
        # Immediately quit via the real Dock quit button path
        QTest.mouseClick(dock.btn_quit, Qt.MouseButton.LeftButton)

    QTimer.singleShot(800, _drive)
    app.exec()

    wal_p = paths.memory_db.with_name(paths.memory_db.name + "-wal")
    result_box = {
        "session": 1,
        "replies": replies,
        "profile_exists": ltm.user_profile_path().exists(),
        "db_bytes": paths.memory_db.stat().st_size if paths.memory_db.exists() else 0,
        "wal_bytes": wal_p.stat().st_size if wal_p.exists() else 0,
    }
    print("PHASE1_JSON=" + json.dumps(result_box))
    assert result_box["profile_exists"] is True
    assert result_box["wal_bytes"] == 0, f"Expected WAL checkpoint TRUNCATE after close, got {result_box['wal_bytes']}"
    return 0


def _run_phase2() -> int:
    _install_socket_guard()
    from PySide6.QtCore import Qt, QThreadPool, QTimer
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from jimmy_desktop.brain.llm_client import MemoryStore, MultiProviderLLMClient
    from jimmy_desktop.brain.local_replies import LocalReplyEngine
    from jimmy_desktop.brain.memory import LongTermMemory
    from jimmy_desktop.brain.proactive_fsm import ProactiveBrainFSM
    from jimmy_desktop.brain.router import LocalIntentRouter
    from jimmy_desktop.characters.manager import CharacterManager
    from jimmy_desktop.core.state_bus import CompanionStateBus
    from jimmy_desktop.main import perform_clean_app_shutdown
    from jimmy_desktop.security.vault import SecretVault
    from jimmy_desktop.ui.edge_dock import EdgeDockWindow
    from jimmy_desktop.ui.overlay_window import OverlayWindow
    from jimmy_desktop.voice.hinglish_guard import enforce_hinglish_only

    app = QApplication.instance() or QApplication(sys.argv)
    paths = AppPaths.from_root()
    settings = load_settings(paths.settings_json)
    real_assets = os.environ.get("JIMMY_REAL_ASSETS_APPDATA", "").strip()
    asset_paths = AppPaths.from_root(Path(real_assets)) if real_assets else paths

    cm = CharacterManager(
        custom_sprites_dir=asset_paths.custom_sprites_dir,
        live2d_models_dir=asset_paths.live2d_models_dir,
        rar_preview_dir=asset_paths.rar_preview_dir,
        active_id="cutiepie",
    )
    purple_cid = _pick_purple_char(cm)

    bus = CompanionStateBus(active_character="cutiepie", voice_on=False, smart_replies_online=False)
    router = LocalIntentRouter(training_log_path=paths.router_training_log)
    mem_old = MemoryStore(paths.memory_db)
    vault = SecretVault(paths.secrets_bin)
    llm = MultiProviderLLMClient(
        vault=vault,
        memory=mem_old,
        active_character_provider=lambda: bus.active_character,
    )
    ltm = LongTermMemory(
        paths.memory_db,
        memory_dir=paths.memory_dir,
        enabled=True,
        smart_memory_online=False,
        llm_client=llm,
    )
    llm.long_term_memory = ltm
    bus.active_character_changed.connect(lambda _cid: ltm.invalidate_cache())

    ov = OverlayWindow(settings, cm, ProactiveBrainFSM(), router, llm, state_bus=bus)
    ov.show()
    dock = EdgeDockWindow(state_bus=bus, dock_screen=settings.dock_screen)
    dock.chat_card._auto_phase1_note = False
    dock.chat_card.set_character_name(cm.get_speaker_name(bus.active_character))
    bus.active_character_changed.connect(lambda cid: dock.chat_card.set_character_name(cm.get_speaker_name(cid)))
    dock.set_expanded(True)

    eng = LocalReplyEngine()
    checks: list[dict[str, object]] = []

    def _on_chat(txt: str) -> None:
        clean = enforce_hinglish_only(txt, fallback="")
        cid = bus.active_character or "cutiepie"
        sp = cm.get_speaker_name(cid)
        hit = eng.match_chat(clean, char_name=sp, long_term_memory=ltm, char_id=cid)
        assert hit is not None
        ltm.record_turn_async(cid, "user", clean, extract_facts=False)
        ltm.record_turn_async(cid, "assistant", hit, extract_facts=False)
        dock.chat_card.set_reply(hit)
        ov.show_bubble(hit)
        lbl_html = dock.chat_card._bubble_widgets[-1].lbl.text()
        checks.append(
            {
                "char_id": cid,
                "speaker": sp,
                "chat_title": dock.chat_card.title_lbl.text(),
                "bubble_label": lbl_html,
                "prompt": clean,
                "reply": hit,
            }
        )

    dock.quick_chat_submitted.connect(_on_chat)

    def _drive() -> None:
        dock.open_chat_card()
        for target_cid in ("hiyori", purple_cid):
            bus.set_active_character(target_cid)
            app.processEvents()
            for q in ("mera naam kya hai", "mere baare mein kya yaad hai"):
                dock.chat_card.input.setText(q)
                QTest.keyClick(dock.chat_card.input, Qt.Key.Key_Return)
                app.processEvents()
        app.processEvents()
        ps = psutil.Process(os.getpid())
        rss_mb = round(ps.memory_info().rss / (1024.0 * 1024.0), 2)
        perform_clean_app_shutdown(
            app=app,
            dock=dock,
            overlay=ov,
            paths_root=paths.root,
            skip_mutex=True,
            thread_pool=QThreadPool.globalInstance(),
            quit_app=False,
        )
        ltm.close()
        wal_p = paths.memory_db.with_name(paths.memory_db.name + "-wal")
        db_bytes = paths.memory_db.stat().st_size if paths.memory_db.exists() else 0
        wal_bytes = wal_p.stat().st_size if wal_p.exists() else 0
        out = {
            "session": 2,
            "purple_char": purple_cid,
            "checks": checks,
            "rss_mb": rss_mb,
            "db_bytes": db_bytes,
            "wal_bytes": wal_bytes,
        }
        print("PHASE2_JSON=" + json.dumps(out))
        app.quit()

    QTimer.singleShot(800, _drive)
    app.exec()

    assert len(checks) == 4
    for row in checks:
        assert "Anish" in str(row["reply"]), f"Missing Anish in {row}"
        if "yaad" in str(row["prompt"]):
            assert "anime" in str(row["reply"]), f"Missing anime in {row}"
        assert f"<b>{row['speaker']}:</b>" in str(row["bubble_label"]), f"Wrong bubble label: {row}"
        assert str(row["chat_title"]).startswith(str(row["speaker"])), f"Wrong title: {row}"
    return 0


def _run_orchestrator() -> int:
    real_paths = AppPaths.from_root()
    real_paths.ensure_dirs()

    # Check if an existing Jimmy Desktop instance currently locks memory.sqlite
    db_locked = False
    if real_paths.memory_db.exists():
        try:
            with real_paths.memory_db.open("r+b"):
                pass
            # Also probe exclusive rename to detect active shared-handle lock on Windows
            probe_tmp = real_paths.memory_db.with_name(f".{real_paths.memory_db.name}.lockcheck")
            real_paths.memory_db.rename(probe_tmp)
            probe_tmp.rename(real_paths.memory_db)
        except OSError:
            db_locked = True

    if db_locked:
        iso_appdata = Path(tempfile.mkdtemp(prefix="p1b1_iso_appdata_"))
        try:
            iso_paths = AppPaths.from_root(iso_appdata / "JimmyDesktop")
            iso_paths.ensure_dirs()
            save_settings(
                AppSettings(
                    active_character="cutiepie",
                    voice_on=False,
                    smart_replies_online=False,
                    smart_memory_online=False,
                    memory_enabled=True,
                ),
                iso_paths.settings_json,
            )
            env_base = dict(os.environ)
            env_base["APPDATA"] = str(iso_appdata)
            env_base["JIMMY_REAL_ASSETS_APPDATA"] = str(real_paths.root)

            env1 = dict(env_base)
            env1[_MODE_ENV] = "1"
            p1 = subprocess.run([sys.executable, str(Path(__file__).resolve())], env=env1, capture_output=True, text=True, check=False)
            print("ISO_CLONE=True (existing Jimmy Desktop instance held memory.sqlite lock)")
            print(p1.stdout.strip())
            if p1.returncode != 0:
                print(p1.stderr)
                return p1.returncode

            env2 = dict(env_base)
            env2[_MODE_ENV] = "2"
            p2 = subprocess.run([sys.executable, str(Path(__file__).resolve())], env=env2, capture_output=True, text=True, check=False)
            print(p2.stdout.strip())
            if p2.returncode != 0:
                print(p2.stderr)
                return p2.returncode

            print("VERIFY_MEMORY_RESTART_PASSED")
            return 0
        finally:
            shutil.rmtree(iso_appdata, ignore_errors=True)

    paths = real_paths
    backup_dir = Path(tempfile.mkdtemp(prefix="p1b1_appdata_backup_"))

    # Back up user's real DB, memory dir, settings, and brain state
    files_to_backup = [
        paths.settings_json,
        paths.brain_state_json,
        paths.memory_db,
        paths.memory_db.with_name(paths.memory_db.name + "-wal"),
        paths.memory_db.with_name(paths.memory_db.name + "-shm"),
    ]
    for fp in files_to_backup:
        if fp.exists():
            shutil.copy2(fp, backup_dir / fp.name)
    mem_backup = backup_dir / "memory"
    if paths.memory_dir.exists():
        shutil.copytree(paths.memory_dir, mem_backup, dirs_exist_ok=True)

    try:
        # Clean isolated memory state on paths for deterministic verify (restored in finally)
        for fp in (
            paths.memory_db,
            paths.memory_db.with_name(paths.memory_db.name + "-wal"),
            paths.memory_db.with_name(paths.memory_db.name + "-shm"),
        ):
            if fp.exists():
                fp.unlink()
        if paths.memory_dir.exists():
            shutil.rmtree(paths.memory_dir, ignore_errors=True)
        paths.memory_dir.mkdir(parents=True, exist_ok=True)

        clean_settings = AppSettings(
            active_character="cutiepie",
            voice_on=False,
            smart_replies_online=False,
            smart_memory_online=False,
            memory_enabled=True,
        )
        save_settings(clean_settings, paths.settings_json)

        env1 = dict(os.environ)
        env1[_MODE_ENV] = "1"
        p1 = subprocess.run([sys.executable, str(Path(__file__).resolve())], env=env1, capture_output=True, text=True, check=False)
        print(p1.stdout.strip())
        if p1.returncode != 0:
            print(p1.stderr)
            return p1.returncode

        env2 = dict(os.environ)
        env2[_MODE_ENV] = "2"
        p2 = subprocess.run([sys.executable, str(Path(__file__).resolve())], env=env2, capture_output=True, text=True, check=False)
        print(p2.stdout.strip())
        if p2.returncode != 0:
            print(p2.stderr)
            return p2.returncode

        print("VERIFY_MEMORY_RESTART_PASSED")
        return 0
    finally:
        for fp in (
            paths.settings_json,
            paths.brain_state_json,
            paths.memory_db,
            paths.memory_db.with_name(paths.memory_db.name + "-wal"),
            paths.memory_db.with_name(paths.memory_db.name + "-shm"),
        ):
            if fp.exists():
                try:
                    fp.unlink()
                except Exception:
                    pass
            bak = backup_dir / fp.name
            if bak.exists():
                shutil.copy2(bak, fp)
        if paths.memory_dir.exists():
            shutil.rmtree(paths.memory_dir, ignore_errors=True)
        if mem_backup.exists():
            shutil.copytree(mem_backup, paths.memory_dir, dirs_exist_ok=True)
        else:
            paths.memory_dir.mkdir(parents=True, exist_ok=True)
        shutil.rmtree(backup_dir, ignore_errors=True)


def main() -> int:
    phase = os.environ.get(_MODE_ENV, "")
    if phase == "1":
        return _run_phase1()
    if phase == "2":
        return _run_phase2()
    return _run_orchestrator()


if __name__ == "__main__":
    raise SystemExit(main())
