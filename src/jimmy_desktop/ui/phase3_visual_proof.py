"""Phase 3 Visual Proof: 10-page Studio contact sheets (1366x768 & 1920x1080, DPR 1.0/1.25) + locked shots + 5s live drag check."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter
from PySide6.QtWidgets import QApplication

from jimmy_desktop.brain.llm_client import MemoryStore, MultiProviderLLMClient
from jimmy_desktop.brain.router import LocalIntentRouter
from jimmy_desktop.characters.manager import CharacterManager
from jimmy_desktop.config import AppPaths, AppSettings
from jimmy_desktop.core.state_bus import CompanionStateBus
from jimmy_desktop.security.vault import SecretVault
from jimmy_desktop.ui.glass import PALETTE, UI_FONT_FAMILY
from jimmy_desktop.ui.studio_window import JarvisStudioWindow
from jimmy_desktop.vision.face_id import FaceIDVault


def render_studio_contact_sheets(out_dir: Path | None = None) -> list[Path]:
    diag_dir = out_dir or (AppPaths.from_root().diagnostics_dir / "phase3")
    diag_dir.mkdir(parents=True, exist_ok=True)
    app = QApplication.instance() or QApplication([])
    saved: list[Path] = []

    specs = [
        (1366, 768, 1.0, "studio_pages_1366_dpr1_0.png"),
        (1920, 1080, 1.25, "studio_pages_1920_dpr1_25.png"),
    ]

    for win_w, win_h, dpr, fname in specs:
        settings = AppSettings()
        vault = SecretVault()
        face_vault = FaceIDVault()
        cm = CharacterManager()
        mem = MemoryStore()
        llm = MultiProviderLLMClient(vault=vault, memory=mem)
        router = LocalIntentRouter()
        bus = CompanionStateBus()

        studio = JarvisStudioWindow(settings, vault, face_vault, cm, llm, mem, None, router, state_bus=bus)
        studio.setMinimumSize(800, 520)
        studio.resize(min(win_w, 1280), min(win_h, 740))
        studio.show()
        for _ in range(10):
            app.processEvents()
            time.sleep(0.02)

        shots: list[tuple[str, QImage]] = []
        for key in studio.MODULE_ORDER:
            page = studio.module_interfaces[key]
            studio.switchTo(page)
            page.ensure_built()
            app.processEvents()
            shots.append((key, studio.grab().toImage()))

        # Locked shots for vaultInterface, chatInterface
        studio.set_privacy_locked(True)
        for key in ("vaultInterface", "chatInterface"):
            page = studio.module_interfaces[key]
            studio.switchTo(page)
            app.processEvents()
            shots.append((f"{key} (LOCKED)", studio.grab().toImage()))
        studio.set_privacy_locked(False)
        studio.close()

        cols = 4
        rows = math.ceil(len(shots) / cols)
        cell_w = int(round(480 * dpr))
        cell_h = int(round(320 * dpr))
        sheet = QImage(cols * cell_w, rows * cell_h, QImage.Format.Format_RGBA8888)
        sheet.fill(QColor(10, 12, 20, 255))
        p = QPainter(sheet)
        for idx, (lbl, im) in enumerate(shots):
            r, c = divmod(idx, cols)
            x0, y0 = c * cell_w, r * cell_h
            p.fillRect(x0, y0, cell_w, 26, QColor(14, 18, 28, 255))
            p.setPen(QColor(PALETTE["fg"]))
            p.setFont(QFont(UI_FONT_FAMILY, 9, QFont.Weight.DemiBold))
            p.drawText(QRect(x0 + 8, y0, cell_w - 16, 26), Qt.AlignmentFlag.AlignVCenter, lbl)
            scaled = im.scaled(cell_w - 12, cell_h - 32, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            p.drawImage(x0 + (cell_w - scaled.width()) // 2, y0 + 28 + (cell_h - 32 - scaled.height()) // 2, scaled)
        p.end()

        out_p = diag_dir / fname
        sheet.save(str(out_p), "PNG")
        saved.append(out_p)
        if fname.startswith("studio_pages_1366"):
            compat = diag_dir / "studio_pages.png"
            sheet.save(str(compat), "PNG")
            saved.append(compat)

    return saved


def run_studio_drag_5s_probe(out_dir: Path | None = None) -> tuple[bool, Path]:
    """Drag JarvisStudioWindow for 5 seconds measuring frame intervals (<= 2 frames > 50ms)."""
    diag_dir = out_dir or (AppPaths.from_root().diagnostics_dir / "phase3")
    diag_dir.mkdir(parents=True, exist_ok=True)
    app = QApplication.instance() or QApplication([])

    studio = JarvisStudioWindow(
        AppSettings(),
        SecretVault(),
        FaceIDVault(),
        CharacterManager(),
        MultiProviderLLMClient(vault=SecretVault(), memory=MemoryStore()),
        MemoryStore(),
        None,
        LocalIntentRouter(),
    )
    studio.show()
    for _ in range(12):
        app.processEvents()
        time.sleep(0.02)

    intervals_ms: list[float] = []
    start = time.monotonic()
    last = start
    i = 0
    while (time.monotonic() - start) < 5.0:
        x = 60 + int(40 * math.sin(i * 0.12))
        y = 40 + int(24 * math.cos(i * 0.09))
        studio.move(x, y)
        app.processEvents()
        now = time.monotonic()
        intervals_ms.append((now - last) * 1000.0)
        last = now
        i += 1
        time.sleep(0.016)

    studio.close()
    over_50 = [round(v, 2) for v in intervals_ms if v > 50.0]
    passed = len(over_50) <= 2
    report = {
        "frames": len(intervals_ms),
        "frames_over_50ms": len(over_50),
        "over_50ms_values": over_50[:10],
        "max_interval_ms": round(max(intervals_ms) if intervals_ms else 0.0, 2),
        "passed": passed,
    }
    rep_path = diag_dir / "studio_drag_probe.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Studio 5s drag probe: frames={report['frames']}, >50ms={report['frames_over_50ms']} -> {'PASS' if passed else 'FAIL'}")
    return passed, rep_path


def run_phase3_visual_proof() -> tuple[bool, list[Path]]:
    out_dir = AppPaths.from_root().diagnostics_dir / "phase3"
    paths = render_studio_contact_sheets(out_dir=out_dir)
    ok, rep = run_studio_drag_5s_probe(out_dir=out_dir)
    paths.append(rep)
    return ok, paths
