"""Phase 1 Visual Proof (--visual-proof & --demo-dock-states) saving PNGs + JSON to diagnostics\\phase1\\."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPixmap
from PySide6.QtWidgets import QApplication

from jimmy_desktop.config import AppPaths
from jimmy_desktop.core.state_bus import CompanionStateBus
from jimmy_desktop.ui.dock_flyouts import CharacterSwitcherFlyout, HudToast, QuickChatCard
from jimmy_desktop.ui.edge_dock import EdgeDockWindow
from jimmy_desktop.ui.glass import PALETTE, UI_FONT_FAMILY


def _grab_widget_image(widget, scale: float = 1.0) -> QImage:
    pix = widget.grab()
    if scale != 1.0:
        target_w = max(1, int(round(pix.width() * scale)))
        target_h = max(1, int(round(pix.height() * scale)))
        return pix.toImage().scaled(
            target_w,
            target_h,
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
    return pix.toImage()


def _tile_card(label: str, img: QImage, cell_w: int, cell_h: int) -> QImage:
    tile = QImage(cell_w, cell_h, QImage.Format.Format_RGBA8888)
    tile.fill(QColor(18, 22, 34, 255))
    p = QPainter(tile)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    # Checkerboard behind translucent surface to reveal halos/bleed
    sq = 12
    for y in range(28, cell_h, sq):
        for x in range(0, cell_w, sq):
            c = QColor(32, 38, 52) if ((x // sq + y // sq) % 2 == 0) else QColor(24, 29, 42)
            p.fillRect(x, y, sq, sq, c)

    p.fillRect(0, 0, cell_w, 28, QColor(12, 15, 24, 255))
    p.setPen(QColor(PALETTE["fg"]))
    p.setFont(QFont(UI_FONT_FAMILY, 9, QFont.Weight.DemiBold))
    p.drawText(QRect(8, 2, cell_w - 16, 24), Qt.AlignmentFlag.AlignVCenter, label)

    max_w = cell_w - 16
    max_h = cell_h - 36
    scaled = img
    if img.width() > max_w or img.height() > max_h:
        scaled = img.scaled(max_w, max_h, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
    dx = (cell_w - scaled.width()) // 2
    dy = 28 + (max_h - scaled.height()) // 2
    p.drawImage(dx, dy, scaled)
    p.end()
    return tile


def render_dock_states_sheet(out_dir: Path | None = None, dprs: tuple[float, ...] = (1.0, 1.5)) -> list[Path]:
    """Render dock_states_dpr*.png contact sheets covering every required Phase 1 state."""
    diag_dir = out_dir or (AppPaths.from_root().diagnostics_dir / "phase1")
    diag_dir.mkdir(parents=True, exist_ok=True)
    app = QApplication.instance() or QApplication([])
    saved: list[Path] = []

    for dpr in dprs:
        bus = CompanionStateBus()
        dock = EdgeDockWindow(state_bus=bus, enable_global_mouse_listener=False)
        shots: list[tuple[str, QImage]] = []

        # 1. Handle rest
        dock.snap_to_geometry(expanded=False)
        dock.handle_window.set_hover_t(0.0)
        app.processEvents()
        shots.append(("Handle Rest", _grab_widget_image(dock.handle_window, dpr)))

        # 2. Handle hover
        dock.handle_window.set_hover_t(1.0)
        app.processEvents()
        shots.append(("Handle Hover", _grab_widget_image(dock.handle_window, dpr)))

        # 3. Expanded rest
        dock.snap_to_geometry(expanded=True)
        app.processEvents()
        shots.append(("Expanded Rest", _grab_widget_image(dock, dpr)))

        # 4. Each button hover
        for idx, btn in enumerate(dock.dock_buttons, 1):
            btn._is_hovered = True
            btn._hover_scale = 1.08
            btn.update()
            app.processEvents()
            shots.append((f"Btn {idx} Hover", _grab_widget_image(dock, dpr)))
            btn._is_hovered = False
            btn._hover_scale = 1.0
            btn.update()

        # 5. Mic listening & speaking
        bus.set_voice_on(True)
        bus.set_voice_activity("listening")
        dock._pulse_phase = 0.35
        dock.update()
        app.processEvents()
        shots.append(("Mic Listening", _grab_widget_image(dock, dpr)))

        bus.set_voice_activity("speaking")
        dock._pulse_phase = 0.6
        dock.update()
        app.processEvents()
        shots.append(("Mic Speaking", _grab_widget_image(dock, dpr)))
        bus.set_voice_on(False)

        # 6. Camera dot x4
        for cam_st in ("CAMERA_OFF", "MASTER_VERIFIED", "DISTRACTED_AWAY", "STRANGER_LOCK"):
            bus.set_camera_state(cam_st)
            app.processEvents()
            shots.append((f"Cam: {cam_st}", _grab_widget_image(dock, dpr)))
        bus.set_camera_state("CAMERA_OFF")

        # 7. Vision GUIDE / ACT
        for vm in ("guide", "act"):
            bus.set_vision_mode(vm)
            app.processEvents()
            shots.append((f"Vision: {vm.upper()}", _grab_widget_image(dock, dpr)))
        bus.set_vision_mode("off")

        # 8. Behavior x3
        for beh in ("FREE_ROAM", "PERCH", "SLEEP"):
            bus.set_behavior(beh)
            app.processEvents()
            shots.append((f"Behav: {beh}", _grab_widget_image(dock, dpr)))
        bus.set_behavior("FREE_ROAM")

        # 9. Chat card
        chat = QuickChatCard()
        chat.set_reply("Haan bhai, sab ready hai! Phase 4 me full voice + LLM connect hoga.")
        chat.show()
        app.processEvents()
        shots.append(("QuickChatCard", _grab_widget_image(chat, dpr)))
        chat.close()

        # 10. Switcher flyout
        sw = CharacterSwitcherFlyout(bus)
        sw.show()
        app.processEvents()
        shots.append(("SwitcherFlyout", _grab_widget_image(sw, dpr)))
        sw.close()

        # 11. HudToast
        toast = HudToast()
        toast.show_toast("Guide Mode", QPoint(500, 300), QRect(0, 0, 1366, 728))
        toast._stop_timers()
        toast.setWindowOpacity(1.0)
        app.processEvents()
        shots.append(("HudToast", _grab_widget_image(toast, dpr)))
        toast.close()

        dock.close()

        cols = 5
        rows = math.ceil(len(shots) / cols)
        cell_w = int(round(390 * dpr))
        cell_h = int(round(440 * dpr))
        sheet = QImage(cols * cell_w, rows * cell_h, QImage.Format.Format_RGBA8888)
        sheet.fill(QColor(10, 12, 20, 255))
        sp = QPainter(sheet)
        for idx, (lbl, im) in enumerate(shots):
            r, c = divmod(idx, cols)
            tile = _tile_card(lbl, im, cell_w, cell_h)
            sp.drawImage(c * cell_w, r * cell_h, tile)
        sp.end()

        tag = str(dpr).replace(".", "_")
        out_path = diag_dir / f"dock_states_dpr{tag}.png"
        sheet.save(str(out_path), "PNG")
        saved.append(out_path)
        if dpr == 1.0:
            compat_path = diag_dir / "dock_states.png"
            sheet.save(str(compat_path), "PNG")
            saved.append(compat_path)

    return saved


def _laplacian_variance(bgr_or_gray_np) -> float:
    import cv2

    gray = cv2.cvtColor(bgr_or_gray_np, cv2.COLOR_BGRA2GRAY) if bgr_or_gray_np.shape[2] == 4 else cv2.cvtColor(bgr_or_gray_np, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def run_live_visual_proof(
    overlay,
    dock: EdgeDockWindow,
    out_dir: Path | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Capture desktop BEFORE Jimmy windows, show overlay+handle, expand dock, fire guide highlight, verify Laplacian sharpness >= 0.90."""
    import mss
    import numpy as np

    diag_dir = out_dir or (AppPaths.from_root().diagnostics_dir / "phase1")
    diag_dir.mkdir(parents=True, exist_ok=True)
    app = QApplication.instance()

    def _wait_qt(ms: int) -> None:
        end = time.monotonic() + ms / 1000.0
        while time.monotonic() < end:
            if app is not None:
                app.processEvents()
            time.sleep(0.02)

    # Ensure everything hidden for clean baseline
    overlay.hide()
    dock.hide()
    dock.handle_window.hide()
    _wait_qt(250)

    with mss.mss() as sct:
        mon = sct.monitors[1]
        mon_w, mon_h = mon["width"], mon["height"]

        def _cap(name: str):
            raw = sct.grab(mon)
            arr = np.asarray(raw)  # BGRA
            from PIL import Image

            rgb = Image.fromarray(arr[:, :, [2, 1, 0]])
            p = diag_dir / name
            rgb.save(p, "PNG")
            return arr, p

        base_arr, base_path = _cap("desktop_baseline.png")

        # Step 1: overlay + collapsed handle
        overlay.show()
        dock.snap_to_geometry(expanded=False)
        _wait_qt(350)
        ov_arr, ov_path = _cap("desktop_overlay_handle.png")

        # Step 2: expand dock
        dock.set_expanded(True, animate=False)
        _wait_qt(350)
        exp_arr, exp_path = _cap("desktop_dock_expanded.png")

        # Step 3: guide highlight
        target_rect = QRect(max(40, mon_w // 4), max(40, mon_h // 4), 180, 60)
        overlay.show_guide_highlight(target_rect, label="Click here", duration_ms=1200)
        _wait_qt(350)
        guide_arr, guide_path = _cap("desktop_guide_highlight.png")

    # Pick 4 sample regions NOT intersecting any Jimmy window
    busy_rects = [
        overlay.geometry(),
        dock.geometry(),
        dock.handle_window.geometry(),
        target_rect.adjusted(-24, -48, 24, 48),
    ]

    candidate_regions = [
        ("top_left", QRect(20, 20, 220, 140)),
        ("top_mid", QRect(max(260, mon_w // 2 - 110), 20, 220, 140)),
        ("bot_left", QRect(20, max(180, mon_h - 200), 220, 140)),
        ("mid_left", QRect(20, max(180, mon_h // 2 - 70), 220, 140)),
        ("mid_center", QRect(max(260, mon_w // 2 - 110), max(180, mon_h // 2 - 70), 220, 140)),
        ("bot_mid", QRect(max(260, mon_w // 2 - 110), max(180, mon_h - 200), 220, 140)),
    ]
    chosen: list[tuple[str, QRect]] = []
    for name, r in candidate_regions:
        if not any(r.intersects(b) for b in busy_rects):
            chosen.append((name, r))
        if len(chosen) == 4:
            break

    # Compute Laplacian variance ratios after/baseline
    results: list[dict[str, Any]] = []
    all_pass = True
    for name, r in chosen:
        x0, y0, x1, y1 = max(0, r.x()), max(0, r.y()), min(mon_w, r.right()), min(mon_h, r.bottom())
        base_var = _laplacian_variance(base_arr[y0:y1, x0:x1])
        ov_var = _laplacian_variance(ov_arr[y0:y1, x0:x1])
        exp_var = _laplacian_variance(exp_arr[y0:y1, x0:x1])
        guide_var = _laplacian_variance(guide_arr[y0:y1, x0:x1])

        denom = max(1e-6, base_var)
        r_ov = 1.0 if base_var < 1e-3 else ov_var / denom
        r_exp = 1.0 if base_var < 1e-3 else exp_var / denom
        r_guide = 1.0 if base_var < 1e-3 else guide_var / denom
        min_ratio = min(r_ov, r_exp, r_guide)
        passed = min_ratio >= 0.90
        if not passed:
            all_pass = False
        results.append({
            "region": name,
            "rect": [x0, y0, x1 - x0, y1 - y0],
            "baseline_var": round(base_var, 3),
            "overlay_ratio": round(r_ov, 4),
            "expanded_ratio": round(r_exp, 4),
            "guide_ratio": round(r_guide, 4),
            "min_ratio": round(min_ratio, 4),
            "status": "PASS" if passed else "FAIL",
        })

    report = {
        "overall_pass": all_pass,
        "screenshots": {
            "baseline": str(base_path),
            "overlay_handle": str(ov_path),
            "dock_expanded": str(exp_path),
            "guide_highlight": str(guide_path),
        },
        "regions": results,
    }
    report_path = diag_dir / "visual_proof_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== Phase 1 Desktop Sharpness Report (Laplacian Variance Ratio >= 0.90) ===")
    for row in results:
        print(
            f"  {row['region']:12s} | base={row['baseline_var']:8.2f} | "
            f"ov={row['overlay_ratio']:.3f} exp={row['expanded_ratio']:.3f} guide={row['guide_ratio']:.3f} | {row['status']}"
        )
    print(f"OVERALL: {'PASS' if all_pass else 'FAIL'} | report={report_path}")
    return all_pass, report
