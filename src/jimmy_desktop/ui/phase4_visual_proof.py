"""Phase 4 Visual Proof: lipsync_strip.png + RMS plot, speech_bubble.png, api_vault_states.png, fsm_timeline.png."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPoint, QPointF, QRect, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen, QTransform
from PySide6.QtWidgets import QApplication

from jimmy_desktop.brain.llm_client import MemoryStore, MultiProviderLLMClient
from jimmy_desktop.brain.proactive_fsm import ProactiveBrainFSM
from jimmy_desktop.brain.router import LocalIntentRouter
from jimmy_desktop.brain.telemetry import DesktopTelemetry
from jimmy_desktop.characters.live_animator import LiveCharacterAnimator
from jimmy_desktop.characters.manager import CharacterManager
from jimmy_desktop.config import AppPaths, AppSettings
from jimmy_desktop.core.state_bus import CompanionStateBus
from jimmy_desktop.security.vault import SecretVault
from jimmy_desktop.ui.glass import PALETTE, UI_FONT_FAMILY
from jimmy_desktop.ui.overlay_window import OverlayWindow
from jimmy_desktop.ui.studio_window import JarvisStudioWindow
from jimmy_desktop.vision.face_id import FaceIDVault


def render_lipsync_and_rms_plot(out_dir: Path) -> list[Path]:
    cm = CharacterManager(active_id="yuki")
    anim = LiveCharacterAnimator(seed=9, blink_interval_sec=99.0)
    cols = 12
    cell_w, cell_h = 140, 175
    strip = QImage(cols * cell_w, cell_h + 150, QImage.Format.Format_RGBA8888)
    strip.fill(QColor(14, 17, 26, 255))
    p = QPainter(strip)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

    rms_vals: list[float] = []
    mouth_vals: list[float] = []
    for i in range(cols):
        t_sec = i * 0.25
        rms = 0.0 if i in (0, 11) else round(0.2 + 0.75 * abs(math.sin(t_sec * 2.1)), 3)
        anim.set_audio_rms(rms)
        pose = anim.step(0.033, "speaking", (70.0, 90.0), (90.0, 80.0), is_speaking=(rms > 0.05))
        rms_vals.append(rms)
        mouth_vals.append(pose.mouth_open)

        x0 = i * cell_w
        p.fillRect(x0, 0, cell_w, 24, QColor(12, 15, 24, 255))
        p.setPen(QColor(PALETTE["fg"]))
        p.setFont(QFont(UI_FONT_FAMILY, 8))
        p.drawText(QRect(x0 + 4, 0, cell_w - 8, 24), Qt.AlignmentFlag.AlignVCenter, f"t={t_sec:.2f}s m={pose.mouth_frame}")

        pix, _ = cm.get_pixmap_or_placeholder("speaking", 116, 130, dpr=1.0)
        pm = pix.scaled(114, 128, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        p.drawPixmap(x0 + (cell_w - pm.width()) // 2, 28, pm)
        # Mouth RMS bar indicator below frame
        bar_w = int(round((cell_w - 28) * pose.mouth_open))
        p.fillRect(x0 + 14, cell_h - 14, cell_w - 28, 6, QColor(255, 255, 255, 30))
        p.fillRect(x0 + 14, cell_h - 14, bar_w, 6, QColor(PALETTE["violet"]))

    # Bottom RMS + Envelope plot
    plot = QRectF(40, cell_h + 24, strip.width() - 80, 100)
    p.fillRect(plot, QColor(22, 26, 38, 255))
    p.setPen(QPen(QColor(255, 255, 255, 40), 1.0))
    p.drawRect(plot)
    p.setPen(QColor(PALETTE["fg"]))
    p.drawText(QPointF(plot.left() + 8, plot.top() + 16), "3s TTS RMS (Cyan) vs Attack/Release Envelope (Violet)")

    def _draw_curve(vals: list[float], color: QColor) -> None:
        path = QPainterPath()
        for idx, v in enumerate(vals):
            px = plot.left() + (idx / max(1, len(vals) - 1)) * plot.width()
            py = plot.bottom() - 10 - v * (plot.height() - 28)
            if idx == 0:
                path.moveTo(px, py)
            else:
                path.lineTo(px, py)
        p.setPen(QPen(color, 2.2))
        p.drawPath(path)

    _draw_curve(rms_vals, QColor(PALETTE["cyan"]))
    _draw_curve(mouth_vals, QColor(PALETTE["violet"]))
    p.end()

    out_p = out_dir / "lipsync_strip.png"
    strip.save(str(out_p), "PNG")
    return [out_p]


def render_speech_bubble_shot(out_dir: Path) -> Path:
    app = QApplication.instance() or QApplication([])
    bus = CompanionStateBus()
    ov = OverlayWindow(
        AppSettings(),
        CharacterManager(),
        ProactiveBrainFSM(),
        LocalIntentRouter(),
        MultiProviderLLMClient(vault=SecretVault()),
        state_bus=bus,
    )
    ov.move(320, 260)
    ov.show()
    ov.show_bubble("Haan bhai! Sab set hai, bolo kya kaam karna hai?")
    app.processEvents()

    bw = ov.bubble_window
    canvas = QImage(360, 440, QImage.Format.Format_RGBA8888)
    canvas.fill(QColor(16, 20, 32, 255))
    p = QPainter(canvas)
    b_img = bw.grab().toImage()
    o_img = ov.grab().toImage()
    p.drawImage((360 - b_img.width()) // 2, 16, b_img)
    p.drawImage((360 - o_img.width()) // 2, 16 + b_img.height() - 10, o_img)
    p.end()

    ov.close()
    out_p = out_dir / "speech_bubble.png"
    canvas.save(str(out_p), "PNG")
    return out_p


def render_api_vault_states(out_dir: Path, tmp_root: Path) -> Path:
    app = QApplication.instance() or QApplication([])
    vault = SecretVault(tmp_root / "vault.bin")
    vault.set_key("gemini", "AIza" + "DemoKeyForVisual123")
    vault.set_key("groq", "gsk_" + "DemoKeyForVisual123")

    class _FakeResp:
        def __init__(self, code: int, payload: dict):
            self.status_code = code
            self._p = payload
            self.text = ""
            self.headers = {}

        def json(self):
            return self._p

    def _fake_get(url: str, headers=None, timeout=None):
        if "groq" in url:
            return _FakeResp(401, {"error": {"message": "Invalid API Key"}})
        return _FakeResp(200, {"models": [{"name": "models/gemini-2.5-flash"}]})

    def _fake_post(url: str, headers=None, json=None, timeout=None):
        return _FakeResp(404, {"error": {"message": "Model not found"}})

    llm = MultiProviderLLMClient(vault=vault, http_get=_fake_get, http_post=_fake_post)
    studio = JarvisStudioWindow(
        AppSettings(),
        vault,
        FaceIDVault(tmp_root / "face.bin"),
        CharacterManager(),
        llm,
        MemoryStore(tmp_root / "mem.sqlite"),
        None,
        LocalIntentRouter(),
    )
    studio.resize(1100, 700)
    studio.show()
    vp = studio.module_interfaces["vaultInterface"]
    studio.switchTo(vp)
    vp.ensure_built()
    inner = vp.inner_page().widget()
    app.processEvents()

    shots: list[tuple[str, QImage]] = []
    # Success state (Gemini 200)
    res_ok = llm.validate_key_detailed("gemini")
    inner._on_test_done(res_ok)
    app.processEvents()
    shots.append(("Vault Success (200)", studio.grab().toImage()))

    # Forced 401 state (Groq)
    res_401 = llm.validate_key_detailed("groq")
    inner._on_test_done(res_401)
    app.processEvents()
    shots.append(("Vault Error (401)", studio.grab().toImage()))

    # Forced 404 state (AQ. Vertex Express)
    vault.set_key("gemini", "AQ." + "DemoVertexKeyFor404Test")
    res_404 = llm.validate_key_detailed("gemini")
    inner._on_test_done(res_404)
    app.processEvents()
    shots.append(("Vault Error (404)", studio.grab().toImage()))

    studio.close()

    cell_w, cell_h = 560, 380
    sheet = QImage(cell_w * 3, cell_h, QImage.Format.Format_RGBA8888)
    sheet.fill(QColor(10, 12, 20, 255))
    p = QPainter(sheet)
    for idx, (lbl, im) in enumerate(shots):
        x0 = idx * cell_w
        p.fillRect(x0, 0, cell_w, 26, QColor(14, 18, 28, 255))
        p.setPen(QColor(PALETTE["fg"]))
        p.setFont(QFont(UI_FONT_FAMILY, 9, QFont.Weight.DemiBold))
        p.drawText(QRect(x0 + 8, 0, cell_w - 16, 26), Qt.AlignmentFlag.AlignVCenter, lbl)
        sc = im.scaled(cell_w - 12, cell_h - 32, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        p.drawImage(x0 + (cell_w - sc.width()) // 2, 28, sc)
    p.end()

    out_p = out_dir / "api_vault_states.png"
    sheet.save(str(out_p), "PNG")
    return out_p


def render_fsm_timeline(out_dir: Path) -> Path:
    now = [0.0]
    fsm = ProactiveBrainFSM(idle_threshold_sec=300.0, toast_fn=lambda _t, _b: True, clock_fn=lambda: now[0])
    trace: list[tuple[float, str, str]] = []
    steps = [
        (0.0, 2.0, False, "ACTIVE"),
        (100.0, 102.0, True, "BUSY (agy)"),
        (200.0, 20.0, False, "ACTIVE"),
        (510.0, 310.0, False, "SPOKE_ONCE"),
        (535.0, 335.0, False, "TOAST"),
        (850.0, 650.0, False, "SLEEP"),
        (870.0, 0.5, False, "RESET"),
    ]
    for ts, idle_s, busy, label in steps:
        now[0] = ts
        ev = fsm.step(
            DesktopTelemetry(
                idle_seconds=idle_s,
                foreground_hwnd=1,
                foreground_title="Test",
                foreground_process="agy.exe" if busy else "chrome.exe",
                foreground_rect=(0, 0, 1366, 768),
                dpi_scale=1.0,
                is_fullscreen=False,
                busy_dev_active=busy,
                busy_process_name="agy.exe" if busy else "",
                system_muted=False,
                ram_used_pct=40.0,
                cpu_pct=5.0,
            )
        )
        trace.append((ts, ev.state.value, label))

    img = QImage(900, 260, QImage.Format.Format_RGBA8888)
    img.fill(QColor(14, 17, 26, 255))
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setPen(QColor(PALETTE["fg"]))
    p.setFont(QFont(UI_FONT_FAMILY, 10, QFont.Weight.DemiBold))
    p.drawText(QPointF(24, 28), "ProactiveBrainFSM Simulated Timeline (0s -> 870s)")

    states_y = {
        "ACTIVE": 70,
        "BUSY_BACKGROUND": 105,
        "SPOKE_ONCE": 140,
        "SILENT_TOAST_COOLDOWN": 175,
        "SLEEP": 210,
    }
    for st, yy in states_y.items():
        p.setPen(QColor(PALETTE["fg_inactive"]))
        p.setFont(QFont(UI_FONT_FAMILY, 8))
        p.drawText(QPointF(16, yy + 4), st)
        p.setPen(QPen(QColor(255, 255, 255, 24), 1.0))
        p.drawLine(QPointF(180, yy), QPointF(870, yy))

    pts = []
    for ts, st, lbl in trace:
        xx = 190 + (ts / 900.0) * 660
        yy = states_y.get(st, 70)
        pts.append((xx, yy, st, lbl))

    p.setPen(QPen(QColor(PALETTE["cyan"]), 2.5))
    for i in range(len(pts) - 1):
        p.drawLine(QPointF(pts[i][0], pts[i][1]), QPointF(pts[i + 1][0], pts[i + 1][1]))

    for xx, yy, st, lbl in pts:
        p.setBrush(QColor(PALETTE["violet"] if st in ("SPOKE_ONCE", "SILENT_TOAST_COOLDOWN") else PALETTE["cyan"]))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QPointF(xx, yy), 6.0, 6.0)
        p.setPen(QColor(PALETTE["fg"]))
        p.drawText(QPointF(xx - 20, yy - 12), f"{lbl}")

    p.end()
    out_p = out_dir / "fsm_timeline.png"
    img.save(str(out_p), "PNG")
    return out_p


def run_phase4_visual_proof() -> list[Path]:
    import tempfile

    diag_dir = AppPaths.from_root().diagnostics_dir / "phase4"
    diag_dir.mkdir(parents=True, exist_ok=True)
    paths = render_lipsync_and_rms_plot(diag_dir)
    paths.append(render_speech_bubble_shot(diag_dir))
    with tempfile.TemporaryDirectory() as td:
        paths.append(render_api_vault_states(diag_dir, Path(td)))
    paths.append(render_fsm_timeline(diag_dir))
    return paths
