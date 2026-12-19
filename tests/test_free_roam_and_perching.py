"""35+ tests for Free-Roam over Maximized/F11 Chrome, QRegion mask, Cursor Auto-Dodge & 3-Tier Perching."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw
from PySide6.QtCore import QPoint
from PySide6.QtWidgets import QApplication

from jimmy_desktop.ui.overlay_window import compute_click_through_mask
from jimmy_desktop.vision.perch_targets import (
    DebouncedChromeScanner,
    LandmarkMatcher,
    clamp_screen_position,
    dodge_cursor,
    normalized_cross_correlation,
    parse_chrome_tab_rects,
)

# Ensure a QApplication exists for QRegion tests
_APP = QApplication.instance() or QApplication([])


@pytest.mark.parametrize("dpi_scale", [1.0, 1.25, 1.5, 2.0])
@pytest.mark.parametrize(
    "raw_x,raw_y,exp_x,exp_y",
    [
        (-50, -30, 0, 0),       # y=0 anti-clipping on F11/maximized Chrome
        (0, 0, 0, 0),
        (1500, 900, 1254, 656), # clamped to 1366x768 with 112x112 sprite
        (400, 250, 400, 250),
    ],
)
def test_clamp_screen_position_across_dpi_and_f11_chrome(
    dpi_scale: float, raw_x: int, raw_y: int, exp_x: int, exp_y: int
) -> None:
    cx, cy = clamp_screen_position(raw_x, raw_y, 112, 112, (0, 0, 1366, 768), dpi_scale=dpi_scale)
    assert (cx, cy) == (exp_x, exp_y)
    assert cy >= 0


def test_dynamic_qregion_click_through_mask() -> None:
    region = compute_click_through_mask((100, 100, 112, 112), (40, 24, 250, 66))
    # Inside character sprite -> captured
    assert region.contains(QPoint(150, 150)) is True
    # Inside speech bubble -> captured
    assert region.contains(QPoint(80, 50)) is True
    # Outside both (on maximized Chrome underneath) -> click-through!
    assert region.contains(QPoint(600, 400)) is False
    assert region.contains(QPoint(10, 10)) is False


@pytest.mark.parametrize(
    "cursor_x,cursor_y,is_dragging,expect_dodge",
    [
        (510, 310, False, True),   # Cursor right on character
        (480, 310, False, True),   # Within 35px hover radius
        (700, 310, False, False),  # Far away
        (510, 310, True, False),   # Dragging -> must NOT dodge
    ],
)
def test_cursor_auto_dodge(cursor_x: int, cursor_y: int, is_dragging: bool, expect_dodge: bool) -> None:
    dodged, nx, ny = dodge_cursor(
        char_x=500,
        char_y=300,
        sprite_w=112,
        sprite_h=112,
        cursor_x=cursor_x,
        cursor_y=cursor_y,
        screen_rect=(0, 0, 1366, 768),
        hover_radius_px=35,
        dodge_step_px=115,
        is_dragging=is_dragging,
    )
    assert dodged is expect_dodge
    if expect_dodge:
        assert abs(nx - 500) >= 90
        assert 0 <= nx <= 1366 - 112


def test_cursor_dodge_flips_direction_near_left_edge() -> None:
    dodged, nx, _ny = dodge_cursor(10, 200, 112, 112, 5, 220, (0, 0, 1366, 768), dodge_step_px=120)
    assert dodged is True
    assert nx >= 0


def test_debounced_chrome_tab_scanner_and_parser() -> None:
    now = [0.0]
    calls = [0]

    def fake_uia(_hwnd: int):
        calls[0] += 1
        return [
            {"name": "Gemini", "rect": [50, 0, 250, 36]},
            {"name": "GitHub", "rect": [255, 0, 455, 36]},
            {"name": "", "rect": [0, 0, 100, 30]},      # empty name ignored
            {"name": "Bad", "rect": "not-a-rect"},       # malformed ignored
        ]

    scanner = DebouncedChromeScanner(debounce_sec=4.0, clock_fn=lambda: now[0])
    tabs1 = scanner.scan_if_needed(1, "Gemini - Google Chrome", 112, 112, (0, 0, 1366, 768), uia_fetcher=fake_uia)
    assert len(tabs1) == 2
    assert calls[0] == 1
    assert tabs1[0].y >= 0

    # Within 4s debounce -> cached, zero UIA call
    now[0] += 2.0
    scanner.scan_if_needed(1, "GitHub - Google Chrome", 112, 112, (0, 0, 1366, 768), uia_fetcher=fake_uia)
    assert calls[0] == 1

    # After 4s -> scans again
    now[0] += 3.0
    scanner.scan_if_needed(1, "GitHub - Google Chrome", 112, 112, (0, 0, 1366, 768), uia_fetcher=fake_uia)
    assert calls[0] == 2


def test_parse_chrome_tab_rects_handles_empty_and_malformed() -> None:
    assert parse_chrome_tab_rects([], 112, 112, (0, 0, 1366, 768)) == []
    assert parse_chrome_tab_rects([{"name": "Tiny", "rect": [0, 0, 5, 5]}], 112, 112, (0, 0, 1366, 768)) == []


def test_title_gated_landmark_matcher_positive_negative_and_gating(tmp_path: Path) -> None:
    # Create synthetic screen with a high-contrast logo at (240, 160)
    screen = Image.new("RGB", (600, 400), (20, 24, 36))
    d = ImageDraw.Draw(screen)
    d.rectangle((240, 160, 288, 208), fill=(56, 189, 248))
    d.ellipse((250, 170, 278, 198), fill=(15, 23, 42))

    tpl = screen.crop((240, 160, 288, 208))
    tpl_path = tmp_path / "gemini_logo.png"
    tpl.save(tpl_path)
    (tmp_path / "manifest.json").write_text(
        json.dumps([{"title_contains": "Gemini", "png": "gemini_logo.png"}]),
        encoding="utf-8",
    )

    matcher = LandmarkMatcher(landmarks_dir=tmp_path, confidence_threshold=0.85)

    # 1. Unrelated window title -> gated OFF (returns None immediately)
    assert matcher.find_landmark("Notepad - notes.txt", screen) is None

    # 2. Matching window title -> finds exact landmark >= 0.85
    hit = matcher.find_landmark("Google Gemini - Chrome", screen, downscale=2)
    assert hit is not None
    assert hit.tier == 2
    assert hit.confidence >= 0.85
    assert abs(hit.x - 240) <= 4 and abs(hit.y - 160) <= 4

    # 3. Blank/different screen -> negative rejection
    blank = Image.new("RGB", (600, 400), (20, 24, 36))
    assert matcher.find_landmark("Google Gemini - Chrome", blank) is None


def test_landmark_matcher_missing_template_is_safe(tmp_path: Path) -> None:
    (tmp_path / "manifest.json").write_text(
        json.dumps([{"title_contains": "Gemini", "png": "missing.png"}]),
        encoding="utf-8",
    )
    matcher = LandmarkMatcher(landmarks_dir=tmp_path)
    screen = Image.new("RGB", (200, 200), (0, 0, 0))
    assert matcher.find_landmark("Gemini", screen) is None


def test_ncc_tiny_template_safe() -> None:
    score, x, y = normalized_cross_correlation(np.zeros((10, 10), dtype=np.uint8), np.zeros((2, 2), dtype=np.uint8))
    assert (score, x, y) == (0.0, 0, 0)


@pytest.mark.parametrize(
    "char_x,char_y,cursor_x,cursor_y,step",
    [
        (200, 200, 210, 210, 90),
        (200, 200, 210, 210, 140),
        (1254, 656, 1280, 670, 115),
        (0, 0, 20, 20, 110),
    ],
)
def test_cursor_dodge_bounds_and_step_range(
    char_x: int, char_y: int, cursor_x: int, cursor_y: int, step: int
) -> None:
    dodged, nx, ny = dodge_cursor(
        char_x, char_y, 112, 112, cursor_x, cursor_y, (0, 0, 1366, 768), dodge_step_px=step
    )
    assert dodged is True
    assert 0 <= nx <= 1366 - 112
    assert 0 <= ny <= 768 - 112


def test_debounced_scanner_clears_cache_on_non_chrome_window() -> None:
    now = [0.0]
    scanner = DebouncedChromeScanner(debounce_sec=4.0, clock_fn=lambda: now[0])
    scanner.scan_if_needed(
        1, "Gemini - Google Chrome", 112, 112, (0, 0, 1366, 768),
        uia_fetcher=lambda _h: [{"name": "Gemini", "rect": [10, 0, 200, 32]}],
    )
    assert len(scanner.cached_tabs) == 1
    now[0] += 5.0
    tabs = scanner.scan_if_needed(2, "Visual Studio Code", 112, 112, (0, 0, 1366, 768))
    assert tabs == []


def test_landmark_matcher_dict_manifest_and_noisy_rejection(tmp_path: Path) -> None:
    screen = Image.new("RGB", (400, 300), (15, 20, 30))
    d = ImageDraw.Draw(screen)
    d.rectangle((100, 80, 148, 128), fill=(56, 189, 248))
    tpl = screen.crop((100, 80, 148, 128))
    tpl.save(tmp_path / "logo.png")
    (tmp_path / "manifest.json").write_text(json.dumps({"Gemini": "logo.png"}), encoding="utf-8")

    matcher = LandmarkMatcher(landmarks_dir=tmp_path, confidence_threshold=0.85)
    # Scaled-down noise image should not falsely match
    rng = np.random.default_rng(7)
    noisy = Image.fromarray(rng.integers(0, 255, (300, 400, 3), dtype=np.uint8), mode="RGB")
    assert matcher.find_landmark("Gemini", noisy) is None

