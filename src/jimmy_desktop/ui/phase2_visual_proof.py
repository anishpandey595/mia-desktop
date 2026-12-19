"""Phase 2 Visual Proof: characters_states.png (dark+light checkerboards), animation_strip.png, perch_demo.png."""

from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path

from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QTransform
from PySide6.QtWidgets import QApplication

from jimmy_desktop.brain.llm_client import MemoryStore, MultiProviderLLMClient
from jimmy_desktop.brain.proactive_fsm import ProactiveBrainFSM
from jimmy_desktop.brain.router import LocalIntentRouter
from jimmy_desktop.characters.live_animator import LiveCharacterAnimator
from jimmy_desktop.characters.manager import CharacterManager
from jimmy_desktop.characters.registry import CHARACTER_REGISTRY, CHARACTER_STATES, get_character_spec
from jimmy_desktop.characters.sprite_loader import render_glass_placeholder
from jimmy_desktop.config import AppPaths, AppSettings
from jimmy_desktop.core.state_bus import CompanionStateBus
from jimmy_desktop.security.vault import SecretVault
from jimmy_desktop.ui.edge_dock import EdgeDockWindow
from jimmy_desktop.ui.glass import PALETTE, UI_FONT_FAMILY
from jimmy_desktop.ui.overlay_window import OverlayWindow
from jimmy_desktop.vision.perch_targets import compute_perch_anchor_pos


def _draw_checkerboard(p: QPainter, rect: QRect, dark: bool) -> None:
    sq = 12
    c1 = QColor(28, 32, 46) if dark else QColor(235, 240, 248)
    c2 = QColor(20, 24, 36) if dark else QColor(210, 218, 230)
    for y in range(rect.top(), rect.bottom() + 1, sq):
        for x in range(rect.left(), rect.right() + 1, sq):
            col = c1 if (((x - rect.left()) // sq + (y - rect.top()) // sq) % 2 == 0) else c2
            w = min(sq, rect.right() + 1 - x)
            h = min(sq, rect.bottom() + 1 - y)
            p.fillRect(x, y, w, h, col)


def render_characters_states_sheets(
    out_dir: Path | None = None,
    dprs: tuple[float, ...] = (1.0, 1.5),
) -> list[Path]:
    """Render each of 4 characters x every state at DPR 1.0 & 1.5 on BOTH dark and light checkerboards."""
    diag_dir = out_dir or (AppPaths.from_root().diagnostics_dir / "phase2")
    diag_dir.mkdir(parents=True, exist_ok=True)
    cm = CharacterManager()
    saved: list[Path] = []

    for dpr in dprs:
        cell_w = int(round(200 * dpr))
        cell_h = int(round(170 * dpr))
        hdr_h = int(round(26 * dpr))
        cols = len(CHARACTER_STATES)
        rows = len(CHARACTER_REGISTRY) * 2  # Dark row + Light row per character

        sheet = QImage(cols * cell_w, rows * cell_h, QImage.Format.Format_RGBA8888)
        sheet.fill(QColor(14, 17, 26, 255))
        p = QPainter(sheet)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        for c_idx, spec in enumerate(CHARACTER_REGISTRY):
            cm.hot_swap(spec.char_id)
            for theme_idx, is_dark in enumerate((True, False)):
                row_idx = c_idx * 2 + theme_idx
                theme_tag = "Dark" if is_dark else "Light"
                for s_idx, st in enumerate(CHARACTER_STATES):
                    x0 = s_idx * cell_w
                    y0 = row_idx * cell_h
                    p.fillRect(x0, y0, cell_w, hdr_h, QColor(12, 15, 24, 255))
                    p.setPen(QColor(PALETTE["fg"]))
                    p.setFont(QFont(UI_FONT_FAMILY, max(7, int(round(8 * dpr))), QFont.Weight.DemiBold))
                    p.drawText(
                        QRect(x0 + 4, y0, cell_w - 8, hdr_h),
                        Qt.AlignmentFlag.AlignVCenter,
                        f"{spec.display_name} | {st} ({theme_tag})",
                    )
                    body_rect = QRect(x0, y0 + hdr_h, cell_w, cell_h - hdr_h)
                    _draw_checkerboard(p, body_rect, dark=is_dark)

                    pix, _frame = cm.get_pixmap_or_placeholder(
                        st,
                        int(round(body_rect.width() / dpr)) - 12,
                        int(round(body_rect.height() / dpr)) - 12,
                        dpr=dpr,
                    )
                    # Draw at native pixel size scaled cleanly into body_rect
                    pm = pix.scaled(
                        body_rect.width() - 12,
                        body_rect.height() - 12,
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                    dx = body_rect.x() + (body_rect.width() - pm.width()) // 2
                    dy = body_rect.y() + (body_rect.height() - pm.height()) // 2
                    p.drawPixmap(dx, dy, pm)

        p.end()
        tag = str(dpr).replace(".", "_")
        out_p = diag_dir / f"characters_states_dpr{tag}.png"
        sheet.save(str(out_p), "PNG")
        saved.append(out_p)
        if dpr == 1.0:
            compat = diag_dir / "characters_states.png"
            sheet.save(str(compat), "PNG")
            saved.append(compat)
    return saved


def render_animation_strip(out_dir: Path | None = None) -> Path:
    """Render 12 frames breathing + blink + speaking per character."""
    diag_dir = out_dir or (AppPaths.from_root().diagnostics_dir / "phase2")
    diag_dir.mkdir(parents=True, exist_ok=True)
    cm = CharacterManager()
    cols = 12
    cell_w, cell_h = 150, 175
    rows = len(CHARACTER_REGISTRY)
    sheet = QImage(cols * cell_w, rows * cell_h, QImage.Format.Format_RGBA8888)
    sheet.fill(QColor(16, 20, 30, 255))
    p = QPainter(sheet)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

    for r_idx, spec in enumerate(CHARACTER_REGISTRY):
        cm.hot_swap(spec.char_id)
        anim = LiveCharacterAnimator(seed=42, blink_interval_sec=0.35, blink_duration_sec=0.14)
        for f_idx in range(cols):
            # Walk through breathing, blinking, and speaking
            speaking = f_idx >= 7
            if speaking:
                anim.set_audio_rms(0.2 + 0.7 * ((f_idx - 7) / 4.0))
            else:
                anim.set_audio_rms(0.0)
            # Advance 0.1s per strip frame so breathing/blink/mouth change visibly
            pose = None
            for _ in range(3):
                pose = anim.step(0.033, "idle", (75.0, 90.0), (140.0 if f_idx % 2 == 0 else 10.0, 60.0), is_speaking=speaking)

            x0 = f_idx * cell_w
            y0 = r_idx * cell_h
            p.fillRect(x0, y0, cell_w, 22, QColor(12, 15, 24, 255))
            p.setPen(QColor(PALETTE["fg"]))
            p.setFont(QFont(UI_FONT_FAMILY, 8))
            tag = "BLINK" if (pose and pose.is_blinking) else (f"SPK m{pose.mouth_frame}" if speaking else "BREATH")
            p.drawText(QRect(x0 + 4, y0, cell_w - 8, 22), Qt.AlignmentFlag.AlignVCenter, f"{spec.display_name[:6]} #{f_idx+1} {tag}")

            pix, _fr = cm.get_pixmap_or_placeholder(pose.effective_state if pose else "idle", 120, 130, dpr=1.0)
            pm = pix.scaled(118, 128, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            p.save()
            cx = x0 + cell_w / 2.0
            cy = y0 + cell_h - 6.0 + (pose.breath_offset_y if pose else 0.0)
            xf = QTransform()
            xf.translate(cx, cy)
            if pose is not None:
                xf.rotate(pose.tilt_deg)
                xf.scale(pose.squash_x, pose.squash_y)
            p.setTransform(xf, combine=True)
            p.drawPixmap(int(-pm.width() / 2.0), -pm.height(), pm)
            p.restore()

    p.end()
    out_p = diag_dir / "animation_strip.png"
    sheet.save(str(out_p), "PNG")
    return out_p


def capture_live_perch_demo(out_dir: Path | None = None) -> Path:
    """Capture live screenshot of Yuki perched on a Chrome tab (or Notepad title bar fallback)."""
    import mss
    import numpy as np
    from PIL import Image

    diag_dir = out_dir or (AppPaths.from_root().diagnostics_dir / "phase2")
    diag_dir.mkdir(parents=True, exist_ok=True)
    app = QApplication.instance() or QApplication([])

    proc = None
    chrome_exe = shutil.which("chrome") or shutil.which("chrome.exe")
    if not chrome_exe:
        for cand in (
            Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
            Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
        ):
            if cand.exists():
                chrome_exe = str(cand)
                break
    if chrome_exe:
        proc = subprocess.Popen([chrome_exe, "--new-window", "https://gemini.google.com"])
        time.sleep(2.5)
    else:
        proc = subprocess.Popen(["notepad.exe"])
        time.sleep(1.2)

    bus = CompanionStateBus(active_character="yuki", behavior="PERCH")
    cm = CharacterManager(active_id="yuki")
    ov = OverlayWindow(
        AppSettings(active_character="yuki", behavior="PERCH"),
        cm,
        ProactiveBrainFSM(),
        LocalIntentRouter(),
        MultiProviderLLMClient(vault=SecretVault(), memory=MemoryStore()),
        state_bus=bus,
    )
    dock = EdgeDockWindow(state_bus=bus, enable_global_mouse_listener=False)
    dock.snap_to_geometry(expanded=False)

    avail = app.primaryScreen().availableGeometry() if app.primaryScreen() else QRect(0, 0, 1366, 728)
    perch_pos = compute_perch_anchor_pos(
        QRect(avail.left() + 140, avail.top() + 8, 180, 32),
        ov.size(),
        get_character_spec("yuki").seat_norm,
        [avail],
        dock.handle_window.geometry(),
    )
    ov.move(perch_pos)
    ov.target_x, ov.target_y = float(perch_pos.x()), float(perch_pos.y())
    ov.show()

    end = time.monotonic() + 0.8
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.02)

    out_p = diag_dir / "perch_demo.png"
    with mss.mss() as sct:
        raw = sct.grab(sct.monitors[1])
        arr = np.asarray(raw)[:, :, [2, 1, 0]]
        Image.fromarray(arr).save(out_p, "PNG")

    dock.close()
    ov.close()
    if proc is not None and proc.poll() is None:
        proc.terminate()
    return out_p


def run_phase2_visual_proof() -> list[Path]:
    out_dir = AppPaths.from_root().diagnostics_dir / "phase2"
    paths = render_characters_states_sheets(out_dir=out_dir)
    paths.append(render_animation_strip(out_dir=out_dir))
    paths.append(capture_live_perch_demo(out_dir=out_dir))
    return paths
