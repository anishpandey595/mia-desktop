"""Phase 5 Visual Proof Generator: Scanner Ring, Privacy Shield, Dock Camera Dots, and 60s Guard Timeline."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPixmap
from PySide6.QtWidgets import QApplication

from jimmy_desktop.brain.llm_client import MemoryStore, MultiProviderLLMClient
from jimmy_desktop.brain.router import LocalIntentRouter
from jimmy_desktop.characters.manager import CharacterManager
from jimmy_desktop.config import AppPaths, load_settings
from jimmy_desktop.core.state_bus import CompanionStateBus
from jimmy_desktop.security.vault import SecretVault
from jimmy_desktop.ui.edge_dock import EdgeDockWindow
from jimmy_desktop.ui.face_enroll_dialog import FaceEnrollDialog, ScannerRingWidget
from jimmy_desktop.ui.studio_window import JarvisStudioWindow
from jimmy_desktop.vision.attention_monitor import AttentionAnalyzer, CameraAttentionWorker
from jimmy_desktop.vision.face_id import FaceIDVault


def _paste_labeled(canvas: QPainter, x: int, y: int, img: QPixmap, label: str) -> None:
    canvas.drawPixmap(x, y + 22, img)
    canvas.setPen(QColor("#F5F7FA"))
    canvas.drawText(x + 4, y + 16, label)


def _synth_face_img(kind: str) -> np.ndarray:
    img = np.full((96, 96, 3), 24, dtype=np.uint8)
    if kind == "master":
        img[20:76, 22:74] = (205, 195, 185)
        img[34:42, 32:42] = (20, 20, 30)
        img[34:42, 54:64] = (20, 20, 30)
        img[56:64, 36:60] = (140, 70, 70)
    else:
        for y in range(0, 96, 12):
            img[y : y + 6, :] = (230, 80, 90)
            img[y + 6 : y + 12, :] = (30, 220, 240)
    return img


def _render_scanner_ring_sheet(out_path: Path, vault: FaceIDVault) -> Path:
    dlg = FaceEnrollDialog(vault)
    dlg.resize(440, 400)
    dlg.show()
    QApplication.processEvents()

    angles = [0.0, 60.0, 120.0, 180.0, 240.0, 300.0]
    ring = ScannerRingWidget()
    ring.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.NoDropShadowWindowHint)
    ring.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
    ring.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
    ring.show()
    ring.stop_anim()
    ring.setFixedSize(160, 160)

    tile_w, tile_h = 200, 196
    cols = 3
    rows = 2
    dlg_shot = dlg.grab()
    w = max(cols * tile_w + 48, dlg_shot.width() + 48)
    h = rows * tile_h + dlg_shot.height() + 64

    sheet = QImage(w, h, QImage.Format.Format_ARGB32)
    sheet.fill(QColor(16, 18, 28, 255))
    p = QPainter(sheet)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setPen(QColor("#5AC8FA"))
    p.drawText(20, 24, "Phase 5 Face ID Scanner Ring Frames + Modal Dialog")

    for i, ang in enumerate(angles):
        ring._angle = ang
        ring.set_progress(int((i + 1) * 15))
        ring.repaint()
        QApplication.processEvents()
        shot = ring.grab()
        cx = 20 + (i % cols) * tile_w
        cy = 38 + (i // cols) * tile_h
        p.fillRect(QRect(cx, cy + 20, 164, 164), QColor(24, 28, 40, 255))
        _paste_labeled(p, cx + 2, cy, shot, f"Sweep {int(ang)} deg")

    _paste_labeled(p, 20, 42 + rows * tile_h, dlg_shot, "Enroll Modal Dialog")
    p.end()

    ring.close()
    ring.deleteLater()
    dlg.close()
    dlg.deleteLater()
    sheet.save(str(out_path))
    return out_path


def _render_dock_camera_dots(out_path: Path) -> Path:
    bus = CompanionStateBus()
    dock = EdgeDockWindow(state_bus=bus)
    dock.snap_to_geometry(expanded=True)
    QApplication.processEvents()

    states = [
        ("CAMERA_OFF", "CAMERA_OFF (#8E8E93 gray)"),
        ("MASTER_VERIFIED", "MASTER_VERIFIED (#34C759 green)"),
        ("DISTRACTED_AWAY", "DISTRACTED_AWAY (#FF9F0A amber)"),
        ("STRANGER_LOCK", "STRANGER_LOCK (#FF3B30 red)"),
    ]
    btn = dock.btn_cam
    tile_w = 240
    tile_h = 120
    sheet = QImage(len(states) * tile_w + 32, tile_h + 44, QImage.Format.Format_ARGB32)
    sheet.fill(QColor(18, 22, 34, 255))
    p = QPainter(sheet)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setPen(QColor("#5AC8FA"))
    p.drawText(16, 22, "Phase 5 Dock Camera Indicator Dots (All 4 Live States)")
    grab_rect = btn.geometry().adjusted(-8, -8, 8, 8)
    for i, (st, lbl) in enumerate(states):
        bus.set_camera_state(st)
        QApplication.processEvents()
        shot = dock.grab(grab_rect)
        cx = 16 + i * tile_w
        p.fillRect(QRect(cx, 36, 220, 84), QColor(28, 32, 46, 255))
        p.drawPixmap(cx + 80, 50, shot)
        p.setPen(QColor("#F5F7FA"))
        p.drawText(cx + 12, 50, lbl)
    p.end()

    dock.close()
    dock.deleteLater()
    sheet.save(str(out_path))
    return out_path


def _render_privacy_shield_studio(out_path: Path, paths: AppPaths, settings, vault, face_vault) -> Path:
    mem = MemoryStore(paths.memory_db)
    cm = CharacterManager(active_id=settings.active_character)
    router = LocalIntentRouter(training_log_path=paths.router_training_log)
    llm = MultiProviderLLMClient(vault=vault, memory=mem, language_mode=settings.language_mode)
    bus = CompanionStateBus()

    studio = JarvisStudioWindow(settings, vault, face_vault, cm, llm, mem, None, router, state_bus=bus)
    studio.resize(1120, 700)
    studio.show()
    studio.switchTo(studio.module_interfaces["vaultInterface"])
    QApplication.processEvents()
    studio.set_privacy_locked(True)
    QApplication.processEvents()
    vault_locked_shot = studio.grab()

    studio.switchTo(studio.module_interfaces["chatInterface"])
    studio.set_privacy_locked(False)
    QApplication.processEvents()
    studio.set_privacy_locked(True)
    QApplication.processEvents()
    chat_locked_shot = studio.grab()

    studio.close()
    studio.deleteLater()

    w = max(vault_locked_shot.width(), chat_locked_shot.width()) + 40
    h = vault_locked_shot.height() + chat_locked_shot.height() + 80
    sheet = QImage(w, h, QImage.Format.Format_ARGB32)
    sheet.fill(QColor(14, 16, 24, 255))
    p = QPainter(sheet)
    _paste_labeled(p, 20, 12, vault_locked_shot, "Privacy Shield Locked: API Vault")
    _paste_labeled(p, 20, 48 + vault_locked_shot.height(), chat_locked_shot, "Privacy Shield Locked: Voice, Chat & Memory")
    p.end()
    sheet.save(str(out_path))
    return out_path


def _run_60s_guard_simulation_and_timing(out_png: Path, out_json: Path, tmp_vault_dir: Path) -> tuple[Path, Path]:
    vault = FaceIDVault(tmp_vault_dir / "sim_face_id.bin", similarity_threshold=0.72)
    master_frame = _synth_face_img("master")
    stranger_frame = _synth_face_img("stranger")
    blank_frame = np.zeros((96, 96, 3), dtype=np.uint8)
    vault.enroll_from_frames([master_frame, master_frame, master_frame], require_face_detect=False)

    clock = [0.0]
    analyzer = AttentionAnalyzer(
        vault,
        reaction_cooldown_sec=180.0,
        distraction_delay_sec=20.0,
        reverification_frames=2,
        clock_fn=lambda: clock[0],
    )

    timeline: list[dict[str, object]] = []
    for sec in range(0, 62, 2):
        clock[0] = float(sec)
        if sec < 10:
            upd = analyzer.analyze_frame(
                master_frame,
                busy_background=False,
                input_idle_seconds=0.0,
                require_face_detect=False,
                force_distracted=False,
            )
        elif sec < 34:
            # Looking down continuously for >= 20s triggers MASTER_DISTRACTED_PHONE at sec=30
            upd = analyzer.analyze_frame(
                master_frame,
                busy_background=False,
                input_idle_seconds=30.0,
                require_face_detect=False,
                force_distracted=True,
            )
        elif sec < 44:
            # Stranger enters -> >=5s locks Privacy Shield
            upd = analyzer.analyze_frame(
                stranger_frame,
                busy_background=False,
                input_idle_seconds=30.0,
                require_face_detect=False,
            )
        elif sec < 50:
            # Master returns: frame 1 stays locked, frame 2 unlocks
            upd = analyzer.analyze_frame(
                master_frame,
                busy_background=False,
                input_idle_seconds=0.0,
                require_face_detect=False,
                force_distracted=False,
            )
        else:
            # No face -> away countdown
            upd = analyzer.analyze_frame(
                blank_frame,
                busy_background=False,
                input_idle_seconds=30.0,
                require_face_detect=False,
            )

        timeline.append(
            {
                "t": sec,
                "state": upd.attention.value,
                "dot": upd.badge_color,
                "privacy_shield": upd.privacy_shield_active,
                "reaction": upd.reaction_text,
            }
        )

    # Measure mocked VideoCapture cap.release() LED-off latency across OFF paths
    release_events: list[float] = []

    class _FakeCap:
        def __init__(self, _idx=0):
            self._open = True

        def isOpened(self):
            return self._open

        def set(self, *_a):
            return True

        def read(self):
            time.sleep(0.02)
            return True, np.zeros((240, 320, 3), dtype=np.uint8)

        def release(self):
            self._open = False
            release_events.append(time.monotonic())

    release_timings_ms: dict[str, float] = {}
    for path_name in ("dock_toggle_off", "studio_kill_switch", "sleep_mode", "quit"):
        worker = CameraAttentionWorker(analyzer, poll_interval_sec=1.5, capture_factory=lambda _i: _FakeCap(_i))
        worker.start()
        release_events.clear()
        worker.set_enabled(True)
        t_wait = time.monotonic()
        while worker._cap is None and (time.monotonic() - t_wait) < 3.0:
            time.sleep(0.01)
        t0 = time.monotonic()
        if path_name == "quit":
            worker.stop()
        else:
            worker.set_enabled(False)
        while not release_events and (time.monotonic() - t0) < 0.8:
            time.sleep(0.005)
        elapsed_ms = (release_events[0] - t0) * 1000.0 if release_events else 999.0
        release_timings_ms[path_name] = round(elapsed_ms, 2)
        if path_name != "quit":
            worker.stop()

    out_json.write_text(
        json.dumps({"timeline": timeline, "release_timings_ms": release_timings_ms}, indent=2),
        encoding="utf-8",
    )

    # Plot timeline onto PNG
    w, h = 1100, 380
    img = QImage(w, h, QImage.Format.Format_ARGB32)
    img.fill(QColor(16, 18, 28, 255))
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setPen(QColor("#5AC8FA"))
    p.drawText(20, 26, "Phase 5: 60s Attention Guard Simulation & Camera Release Timing (<500ms)")

    dot_colors = {
        "green": QColor("#34C759"),
        "amber": QColor("#FF9F0A"),
        "red": QColor("#FF3B30"),
        "gray": QColor("#8E8E93"),
    }
    x0, bar_w, y_bar = 24, 16, 110
    for idx, row in enumerate(timeline):
        col = dot_colors.get(str(row["dot"]), QColor("#8E8E93"))
        bx = x0 + idx * (bar_w + 15)
        p.fillRect(QRect(bx, y_bar, bar_w, 60), col)
        p.setPen(QColor("#C9CED8"))
        if idx % 2 == 0:
            p.drawText(bx, y_bar + 80, f"{row['t']}s")
        if row["privacy_shield"]:
            p.setPen(QColor("#FF3B30"))
            p.drawText(bx - 2, y_bar - 10, "LOCK")

    p.setPen(QColor("#F5F7FA"))
    ty = 235
    for k, ms in release_timings_ms.items():
        p.drawText(24, ty, f"OFF Path '{k}': cap.release() latency = {ms:.2f} ms (budget < 500.0 ms)")
        ty += 24
    p.end()
    img.save(str(out_png))
    return out_png, out_json


def run_phase5_visual_proof() -> list[Path]:
    paths = AppPaths.from_root()
    paths.ensure_dirs()
    out_dir = paths.diagnostics_dir / "phase5"
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = load_settings(paths.settings_json)
    vault = SecretVault(paths.secrets_bin)
    face_vault = FaceIDVault(paths.face_id_bin)

    p1 = _render_scanner_ring_sheet(out_dir / "scanner_ring_frames.png", face_vault)
    p2 = _render_dock_camera_dots(out_dir / "dock_camera_dots.png")
    p3 = _render_privacy_shield_studio(out_dir / "privacy_shield_locked.png", paths, settings, vault, face_vault)
    p4, p5 = _run_60s_guard_simulation_and_timing(
        out_dir / "guard_60s_timeline.png",
        out_dir / "guard_60s_log.json",
        out_dir,
    )
    return [p1, p2, p3, p4, p5]
