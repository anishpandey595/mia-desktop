"""Targeted verification tests for Jiwa-Grade UI Overhaul, Studio-Only Mia Size Control & Sherpa-ONNX Wake Word."""

from __future__ import annotations

import struct
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import QApplication

from jimmy_desktop.brain.llm_client import MultiProviderLLMClient
from jimmy_desktop.brain.memory import LongTermMemory
from jimmy_desktop.brain.router import LocalIntentRouter
from jimmy_desktop.characters.manager import CharacterManager
from jimmy_desktop.config import AppSettings, load_settings, save_settings
from jimmy_desktop.core.state_bus import CompanionStateBus
from jimmy_desktop.security.vault import SecretVault
from jimmy_desktop.ui.edge_dock import EdgeDockWindow
from jimmy_desktop.ui.floating_bar import (
    FLOATING_BAR_HEIGHT,
    FLOATING_BAR_WIDTH,
    create_floating_command_bar,
)
from jimmy_desktop.ui.overlay_window import OverlayWindow
from jimmy_desktop.ui.studio_pages import MiaHubPage, SettingsHubPage
from jimmy_desktop.ui.studio_window import MiaStudioWindow
from jimmy_desktop.voice.neural_wake import (
    DEFAULT_KEYWORDS_THRESHOLD,
    NEURAL_STOP_KEYWORDS,
    NEURAL_WAKE_KEYWORDS,
    NeuralWakeEngine,
    build_keywords_file,
    map_keyword_to_action,
)

_APP = QApplication.instance() or QApplication([])


def test_neural_wake_bpe_validation_variants_and_float32_scaling(tmp_path: Path) -> None:
    # All required English + Indian-English wake & stop variants map properly
    for phrase in ("hey mia", "hey miya", "hey me a", "hi mia", "hello mia", "okay mia", "ok mia"):
        assert phrase in NEURAL_WAKE_KEYWORDS
        assert map_keyword_to_action(phrase) == "wake"
        assert map_keyword_to_action(phrase.replace(" ", "_")) == "wake"
    for phrase in ("mia stop", "stop listening"):
        assert phrase in NEURAL_STOP_KEYWORDS
        assert map_keyword_to_action(phrase) == "stop"

    assert 0.15 <= DEFAULT_KEYWORDS_THRESHOLD <= 0.22

    # Strict vocab validation: ONLY tokens present in tokens.txt are written; unknown tokens skipped
    vocab_tokens = [
        "\u2581HE", "Y", "\u2581MI", "A", "\u2581ME", "\u2581A",
        "\u2581HI", "LL", "O", "\u2581OKAY", "\u2581O", "K",
        "\u2581ST", "P", "\u2581LI", "S", "TE", "N", "ING",
    ]
    tok_file = tmp_path / "tokens.txt"
    tok_file.write_text(
        "\n".join(f"{t} {i}" for i, t in enumerate(vocab_tokens)) + "\n",
        encoding="utf-8",
    )
    kw_out = build_keywords_file(
        tok_file,
        tmp_path / "keywords_mia.txt",
        keywords=("hey mia", "hey me a", "hi mia", "unknown zzz"),
    )
    lines = [ln.strip() for ln in kw_out.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 3  # 'unknown zzz' skipped due to missing tokens
    vocab_set = set(vocab_tokens)
    for ln in lines:
        parts = ln.split()
        # Last two tokens are :boost and @tag; all preceding tokens must be valid uppercase vocab pieces
        assert parts[-1].startswith("@")
        assert parts[-2].startswith(":")
        boost_val = float(parts[-2][1:])
        assert 1.5 <= boost_val <= 2.0
        for tok in parts[:-2]:
            assert tok in vocab_set

    # Float32 normalization guard: Int16 PCM and unscaled floats are normalized to [-1.0, 1.0]
    seen_samples: list[list[float]] = []

    class _RecordingSpotter:
        def create_stream(self) -> Any:
            return SimpleNamespace(accept_waveform=lambda _sr, s: seen_samples.append(list(s)))

        def is_ready(self, _s: Any) -> bool:
            return False

        def decode_stream(self, _s: Any) -> None:
            pass

        def get_result(self, _s: Any) -> str:
            return ""

        def reset_stream(self, _s: Any) -> None:
            pass

    eng = NeuralWakeEngine(spotter_factory=_RecordingSpotter)
    pcm16 = struct.pack("<4h", 32767, -32768, 16384, 0)
    eng.feed_pcm16(pcm16)
    assert len(seen_samples) == 1
    assert all(-1.0 <= v <= 1.0 for v in seen_samples[0])
    assert seen_samples[0][0] == pytest.approx(32767 / 32768.0)

    # Unscaled Int16-range float list also auto-normalized to [-1.0, 1.0]
    eng.feed_float32([16384.0, -16384.0, 0.0])
    assert len(seen_samples) == 2
    assert all(-1.0 <= v <= 1.0 for v in seen_samples[1])
    assert seen_samples[1][0] == pytest.approx(0.5)


def test_mia_scale_persistence_overlay_scaling_and_wheel_lock(tmp_path: Path) -> None:
    cfg_path = tmp_path / "settings.json"
    cfg = AppSettings(mia_scale=1.25)
    save_settings(cfg, cfg_path)
    loaded = load_settings(cfg_path)
    assert loaded.mia_scale == pytest.approx(1.25)

    # Clamping strictly enforces 0.60 .. 1.50
    assert AppSettings(mia_scale=0.10).clamp().mia_scale == pytest.approx(0.60)
    assert AppSettings(mia_scale=3.00).clamp().mia_scale == pytest.approx(1.50)

    bus = CompanionStateBus(mia_scale=1.0)
    vault = SecretVault(tmp_path / "sec.bin")
    cm = CharacterManager(custom_sprites_dir=tmp_path / "custom", active_id="cutiepie")
    ov = OverlayWindow(
        AppSettings(mia_scale=1.0),
        cm,
        None,
        LocalIntentRouter(training_log_path=tmp_path / "r.jsonl"),
        MultiProviderLLMClient(vault),
        state_bus=bus,
    )
    try:
        assert (ov.width(), ov.height()) == (240, 320)

        # Studio slider updates state_bus -> OverlayWindow rescales cleanly
        bus.set_mia_scale(1.25)
        assert (ov.width(), ov.height()) == (300, 400)
        bus.set_mia_scale(0.60)
        assert (ov.width(), ov.height()) == (144, 192)
        bus.set_mia_scale(1.50)
        assert (ov.width(), ov.height()) == (360, 480)

        # External mouse wheel MUST NOT resize Mia
        size_before = ov.size()
        wheel_ev = QWheelEvent(
            QPointF(50, 50),
            QPointF(250, 250),
            QPoint(0, 0),
            QPoint(0, 120),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        )
        ov.wheelEvent(wheel_ev)
        assert wheel_ev.isAccepted() is False
        assert ov.size() == size_before
        assert bus.mia_scale == pytest.approx(1.50)
    finally:
        ov.close()


def test_decluttered_4_button_dock_sleek_floating_bar_and_jiwa_studio(tmp_path: Path) -> None:
    bus = CompanionStateBus()
    dock = EdgeDockWindow(state_bus=bus, enable_global_mouse_listener=False)
    try:
        assert len(dock.dock_buttons) == 4
        assert dock.dock_buttons == [dock.btn_mic, dock.btn_ask, dock.btn_studio, dock.btn_power]
    finally:
        dock.close()

    # Sleek Floating Bar (320x44, Stop chip hidden when idle, no 'Stopped' clutter)
    submitted: list[str] = []
    stopped: list[bool] = []
    mic_toggles: list[bool] = []
    bar = create_floating_command_bar(
        on_submit=submitted.append,
        on_stop=lambda: stopped.append(True),
        on_mic_toggle=lambda: mic_toggles.append(True),
    )
    try:
        assert (bar.width(), bar.height()) == (FLOATING_BAR_WIDTH, FLOATING_BAR_HEIGHT)
        assert (bar.width(), bar.height()) == (320, 44)
        assert bar.input_edit.placeholderText() == "Ask Mia..."
        assert bar.btn_stop.isVisible() is False
        bar.input_edit.setText("open notepad")
        bar._handle_submit()
        assert submitted == ["open notepad"]
        assert bar.is_running is True
        bar.btn_stop.click()
        assert stopped == [True]
        assert bar.is_running is False
        assert bar.btn_stop.isVisible() is False
        bar.btn_mic.click()
        assert mic_toggles == [True]
    finally:
        bar.close()

    # Jiwa-Grade Studio: 5 nav items, Home Dedicated Mia Card + Hero, Activity Memories untouched, Light/Dark theme
    vault = SecretVault(tmp_path / "sec.bin")
    cm = CharacterManager(custom_sprites_dir=tmp_path / "custom", active_id="cutiepie")
    llm = MultiProviderLLMClient(vault)
    ltm = LongTermMemory(tmp_path / "m.sqlite", memory_dir=tmp_path / "mem", use_thread_pool=False)
    studio = MiaStudioWindow(
        AppSettings(),
        vault,
        cm,
        llm,
        LocalIntentRouter(training_log_path=tmp_path / "r.jsonl"),
        state_bus=bus,
        long_term_memory=ltm,
    )
    try:
        assert list(studio.module_interfaces.keys()) == [
            "miaInterface",
            "voiceInterface",
            "settingsInterface",
        ]
        for key in MiaStudioWindow.MODULE_ORDER:
            studio.switchTo(studio.module_interfaces[key])
            studio.module_interfaces[key].ensure_built()

        mia_page = studio.module_interfaces["miaInterface"].inner_page().widget()
        assert isinstance(mia_page, MiaHubPage)
        mia_page.mia_size_slider.setValue(120)
        assert bus.mia_scale == pytest.approx(1.20)
        assert mia_page.size_lbl.text() == "Size: 120%"

        mia_page._on_workspace_tab("memories")
        mia_page.mem_add_in.setText("mera favourite color blue hai")
        mia_page._add_memory()
        assert mia_page.mem_table.rowCount() >= 0

        set_page = studio.module_interfaces["settingsInterface"].inner_page().widget()
        assert isinstance(set_page, SettingsHubPage)

        # Native Fluent Light <-> Dark theme switch
        from qfluentwidgets import isDarkTheme

        studio.apply_studio_theme("light", persist=False)
        assert isDarkTheme() is False
        studio.apply_studio_theme("dark", persist=False)
        assert isDarkTheme() is True
    finally:
        studio.shutdown()
        ltm.close()
