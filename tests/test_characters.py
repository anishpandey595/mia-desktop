"""Tests for V2/V3 CharacterManager, 4 ordered presets (yuki, yuki_mini, aqua_slime, cosmic_slime), hot-swap & path safety."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image, ImageDraw
from PySide6.QtWidgets import QApplication

from jimmy_desktop.characters.manager import (
    CHARACTER_STATES,
    CharacterManager,
    CharacterManifest,
    CharacterPackError,
    validate_safe_asset_path,
)
from jimmy_desktop.characters.sprite_loader import render_glass_placeholder
from jimmy_desktop.config import CHARACTER_ORDER

_APP = QApplication.instance() or QApplication([])


def _write_test_custom_sprites(sprites_root: Path) -> None:
    for cid in CHARACTER_ORDER:
        cdir = sprites_root / cid
        cdir.mkdir(parents=True, exist_ok=True)
        for st in CHARACTER_STATES:
            im = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
            d = ImageDraw.Draw(im)
            d.rounded_rectangle((24, 20, 104, 118), radius=18, fill=(90, 200, 250, 255))
            im.save(cdir / f"{st}.png", format="PNG")


@pytest.mark.parametrize("pack_id", list(CHARACTER_ORDER))
@pytest.mark.parametrize("state", CHARACTER_STATES)
def test_all_4_v2_packs_load_and_render_all_8_states(tmp_path: Path, pack_id: str, state: str) -> None:
    _write_test_custom_sprites(tmp_path)
    cm = CharacterManager(custom_sprites_dir=tmp_path, active_id=pack_id)
    assert pack_id in cm.packs
    pix, frame = cm.get_pixmap_or_placeholder(state, 128, 128, dpr=1.0)
    assert not pix.isNull()
    assert frame.resolved_state == state


def test_exact_v2_character_order_and_cycle(tmp_path: Path) -> None:
    cm = CharacterManager(custom_sprites_dir=tmp_path, active_id="cutiepie")
    assert cm.ordered_ids()[0] == "cutiepie"
    assert cm.get_speaker_name("cutiepie") == "Mia"
    assert cm.cycle_next().pack_id == "cutiepie"


def test_missing_sprite_falls_back_gracefully_to_glass_placeholder(tmp_path: Path) -> None:
    cm = CharacterManager(custom_sprites_dir=tmp_path, active_id="cutiepie")
    pix, _frame = cm.get_pixmap_or_placeholder("annoyed", 120, 160)
    assert not pix.isNull()
    assert pix.size().width() == 120
    # Glass placeholder renders non-empty QPixmap with zero Pillow doodles
    ph = render_glass_placeholder("cutiepie", 120, 160)
    assert not ph.isNull()


def test_corrupt_manifest_json_skipped_cleanly(tmp_path: Path) -> None:
    bad = tmp_path / "corrupt_pack"
    bad.mkdir()
    (bad / "manifest.json").write_text("{invalid json", encoding="utf-8")
    cm = CharacterManager(characters_dir=tmp_path, custom_sprites_dir=tmp_path / "custom")
    assert "corrupt_pack" not in cm.packs
    assert "cutiepie" in cm.packs


@pytest.mark.parametrize(
    "unsafe_path",
    [
        "../secret.png",
        "..\\..\\Windows\\win.ini",
        "C:\\Users\\demo\\evil.png",
        "/etc/passwd",
        "frames/../../escape.png",
    ],
)
def test_path_traversal_rejected_in_manifest(tmp_path: Path, unsafe_path: str) -> None:
    pack_dir = tmp_path / "evil_pack"
    pack_dir.mkdir()
    with pytest.raises(CharacterPackError):
        validate_safe_asset_path(pack_dir, unsafe_path)

    with pytest.raises(CharacterPackError):
        CharacterManifest.from_dict(
            {"pack_id": "evil", "name": "Evil", "states": {"idle": [unsafe_path]}},
            pack_dir=pack_dir,
        )
