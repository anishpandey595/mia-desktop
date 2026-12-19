"""Tests for P0 idempotent %APPDATA% legacy backfill (JimmyDesktop -> YukiDesktop)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jimmy_desktop.config import backfill_legacy_appdata, get_appdata_dir
from jimmy_desktop.security.vault import ENTROPY_BYTES


def test_entropy_bytes_unchanged() -> None:
    assert ENTROPY_BYTES == b"JimmyDesktop-DPAPI-Secrets-v1"


def test_get_appdata_dir_backfills_missing_files_when_yukidesktop_already_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("APPDATA", str(tmp_path))
    old_dir = tmp_path / "JimmyDesktop"
    new_dir = tmp_path / "YukiDesktop"
    old_dir.mkdir()
    new_dir.mkdir()

    # Legacy files that were previously left behind
    legacy_files = {
        "secrets.bin": b"dpapi-encrypted-blob-v1",
        "calendar.sqlite": b"SQLite format 3\x00calendar",
        "face_id.bin": b"face-embedding-blob",
        "routines.json": b'{"routines": ["morning"]}',
        "pose_calibration.json": b'{"offset": 12}',
        "router_training_log.jsonl": b'{"intent": "greet"}\n',
        "downloads_import_ledger.json": b'{"imported": []}',
    }
    for name, payload in legacy_files.items():
        (old_dir / name).write_bytes(payload)

    # Legacy nested directories
    (old_dir / "voice_cache").mkdir()
    (old_dir / "voice_cache" / "ack_haan.wav").write_bytes(b"RIFFwave")
    (old_dir / "live2d_cache" / "hiyori").mkdir(parents=True)
    (old_dir / "live2d_cache" / "hiyori" / "meta.json").write_text('{"ok": true}', encoding="utf-8")
    (old_dir / "memory").mkdir()
    (old_dir / "memory" / "facts.json").write_text('{"name": "Anish"}', encoding="utf-8")
    (old_dir / "diagnostics").mkdir()
    (old_dir / "diagnostics" / "old_report.json").write_text('{"old": 1}', encoding="utf-8")

    # Pre-existing newer files in YukiDesktop MUST NEVER be overwritten
    (new_dir / "settings.json").write_text('{"companion_name": "YukiNew"}', encoding="utf-8")
    (old_dir / "settings.json").write_text('{"companion_name": "JimmyOld"}', encoding="utf-8")
    (new_dir / "routines.json").write_text('{"routines": ["updated_yuki"]}', encoding="utf-8")
    (new_dir / "voice_cache").mkdir()
    (new_dir / "voice_cache" / "existing.wav").write_bytes(b"NEW_AUDIO")
    (old_dir / "voice_cache" / "existing.wav").write_bytes(b"OLD_AUDIO")

    resolved = get_appdata_dir()
    assert resolved == new_dir

    # All missing legacy files copied intact
    assert (new_dir / "secrets.bin").read_bytes() == b"dpapi-encrypted-blob-v1"
    assert (new_dir / "calendar.sqlite").read_bytes() == b"SQLite format 3\x00calendar"
    assert (new_dir / "face_id.bin").read_bytes() == b"face-embedding-blob"
    assert (new_dir / "pose_calibration.json").read_bytes() == b'{"offset": 12}'
    assert (new_dir / "router_training_log.jsonl").read_bytes() == b'{"intent": "greet"}\n'
    assert (new_dir / "downloads_import_ledger.json").read_bytes() == b'{"imported": []}'

    # Missing nested directory files merged
    assert (new_dir / "voice_cache" / "ack_haan.wav").read_bytes() == b"RIFFwave"
    assert (new_dir / "live2d_cache" / "hiyori" / "meta.json").read_text(encoding="utf-8") == '{"ok": true}'
    assert (new_dir / "memory" / "facts.json").read_text(encoding="utf-8") == '{"name": "Anish"}'
    assert (new_dir / "diagnostics" / "old_report.json").read_text(encoding="utf-8") == '{"old": 1}'

    # Existing files in YukiDesktop NEVER overwritten
    assert json.loads((new_dir / "settings.json").read_text(encoding="utf-8")) == {"companion_name": "YukiNew"}
    assert json.loads((new_dir / "routines.json").read_text(encoding="utf-8")) == {"routines": ["updated_yuki"]}
    assert (new_dir / "voice_cache" / "existing.wav").read_bytes() == b"NEW_AUDIO"

    # Legacy folder preserved untouched (copy-only, never deleted)
    assert (old_dir / "secrets.bin").read_bytes() == b"dpapi-encrypted-blob-v1"
    assert (old_dir / "voice_cache" / "ack_haan.wav").exists()

    # Zero leftover atomic temp files
    leftover_tmps = [p for p in new_dir.rglob("*.tmp_*")]
    assert leftover_tmps == []

    # Second backfill call is strictly idempotent no-op
    assert backfill_legacy_appdata(old_dir, new_dir) == []
