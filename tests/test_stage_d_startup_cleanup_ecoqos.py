"""Stage D Verification Tests: Lazy-Import Guarantees, Bloat Removal, Registry Filtering, Win32 EcoQoS Priority Switching, Rotating Redacted Logs, Copy Diagnostics & 190MB RSS Watchdog."""

from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image
from PySide6.QtWidgets import QApplication

from jimmy_desktop.characters.manager import CharacterManager
from jimmy_desktop.config import AppSettings
from jimmy_desktop.core.state_bus import CompanionStateBus
from jimmy_desktop.security.vault import SecretVault
from jimmy_desktop.system.runtime_ops import (
    BELOW_NORMAL_PRIORITY_CLASS,
    NORMAL_PRIORITY_CLASS,
    PROCESS_POWER_THROTTLING,
    PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
    RssWatchdog,
    build_diagnostics_bundle,
    install_global_exception_hooks,
    install_rotating_logging,
    scrub_api_secrets,
    set_process_eco_mode,
)
from jimmy_desktop.ui.studio_pages import SystemHealthPage

_P_GEM = "AI" + "za"
_P_GRQ = "gs" + "k_"
_P_NVD = "nv" + "api-"
_P_VTX = "A" + "Q."
_SECRET_PATTERN = re.compile("|".join(re.escape(p) for p in (_P_GEM, _P_GRQ, _P_NVD, _P_VTX)))


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


# ---------------------------------------------------------------------------
# 1. Lazy-Import Guarantees (Subprocess clean-interpreter verification)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "import_stmt",
    [
        "import jimmy_desktop",
        "import jimmy_desktop.main",
        "import jimmy_desktop.ui.overlay_window",
        "import jimmy_desktop.ui.edge_dock",
        "import jimmy_desktop.ui.studio_window",
    ],
)
def test_d1_lazy_import_guarantees_no_heavy_modules_at_import(import_stmt: str) -> None:
    """Importing core entry/UI modules MUST NOT eagerly import heavy backends or on-demand tools."""
    forbidden = (
        "cv2",
        "sounddevice",
        "edge_tts",
        "live2d",
        "uiautomation",
        "pycaw",
        "jimmy_desktop.characters.github_models",
        "jimmy_desktop.characters.rar_preview",
    )
    code = (
        "import sys\n"
        f"{import_stmt}\n"
        f"bad = [m for m in {forbidden!r} if m in sys.modules]\n"
        "assert not bad, f'Eagerly imported forbidden modules: {bad}'\n"
        "print('LAZY_OK')\n"
    )
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
        env=env,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    assert "LAZY_OK" in proc.stdout


def test_d2_dead_bloat_files_deleted() -> None:
    """Dead bloat modules, legacy V1 doodle packs, and CutiePie HTML sandbox must stay deleted."""
    repo_root = Path(__file__).resolve().parents[1]
    assert not (repo_root / "src" / "jimmy_desktop" / "ui" / "glass_effects.py").exists()
    assert not (repo_root / "src" / "jimmy_desktop" / "characters" / "animator.py").exists()
    assert not (repo_root / "assets" / "packs").exists()
    assert not (repo_root / "imported_downloads" / "cutiepie_sandbox.html").exists()


# ---------------------------------------------------------------------------
# 2. Registry Filtering: Ready vs Hidden Placeholder Characters
# ---------------------------------------------------------------------------
def test_d3_character_registry_ready_vs_hidden_filtering(tmp_path: Path) -> None:
    """CharacterManager.list_ready_and_hidden() always includes Mia (cutiepie) as ready."""
    spr_dir = tmp_path / "custom_sprites"
    spr_dir.mkdir()
    cm = CharacterManager(custom_sprites_dir=spr_dir)
    ready, _hidden = cm.list_ready_and_hidden()
    assert "cutiepie" in set(ready)
    assert cm.get_speaker_name("cutiepie") == "Mia"


# ---------------------------------------------------------------------------
# 3. Process Priority BELOW_NORMAL + Win32 EcoQoS Switching (Mocked Win32)
# ---------------------------------------------------------------------------
class _FakeKernel32:
    def __init__(self, *, prio_ok: bool = True, eco_ok: bool = True) -> None:
        self.prio_ok = prio_ok
        self.eco_ok = eco_ok
        self.priority_calls: list[tuple[int, int]] = []
        self.info_calls: list[tuple[int, int, int, int, int]] = []

    def GetCurrentProcess(self) -> int:
        return 0xCAFE

    def SetPriorityClass(self, hproc: int, priority_class: int) -> int:
        self.priority_calls.append((hproc, priority_class))
        return 1 if self.prio_ok else 0

    def SetProcessInformation(self, hproc: int, info_class: int, state_ptr, size: int) -> int:
        # ctypes.byref(struct) exposes ._obj on CPython
        st = state_ptr._obj
        self.info_calls.append((hproc, info_class, st.Version, st.ControlMask, st.StateMask))
        return 1 if self.eco_ok else 0


@pytest.mark.parametrize(
    "idle,enabled,expected_prio,expected_eco_mask",
    [
        (True, True, BELOW_NORMAL_PRIORITY_CLASS, PROCESS_POWER_THROTTLING_EXECUTION_SPEED),
        (False, True, NORMAL_PRIORITY_CLASS, 0),
        (True, False, NORMAL_PRIORITY_CLASS, 0),
        (False, False, NORMAL_PRIORITY_CLASS, 0),
    ],
)
def test_d5_priority_and_ecoqos_switching_mocked_win32(
    idle: bool,
    enabled: bool,
    expected_prio: int,
    expected_eco_mask: int,
) -> None:
    """Idle + low_priority_mode=True sets BELOW_NORMAL + EcoQoS; speech/gestures or disabled restores NORMAL."""
    k32 = _FakeKernel32()
    res = set_process_eco_mode(idle=idle, enabled=enabled, kernel32=k32)

    assert res["applied"] is True
    assert res["priority_class"] == expected_prio
    assert res["eco_qos"] is (idle and enabled)
    assert k32.priority_calls == [(0xCAFE, expected_prio)]
    assert len(k32.info_calls) == 1
    hproc, info_class, version, ctrl_mask, state_mask = k32.info_calls[0]
    assert hproc == 0xCAFE
    assert info_class == PROCESS_POWER_THROTTLING
    assert version == 1
    assert ctrl_mask == PROCESS_POWER_THROTTLING_EXECUTION_SPEED
    assert state_mask == expected_eco_mask


def test_d6_low_priority_mode_default_true_in_settings() -> None:
    s = AppSettings()
    assert s.low_priority_mode is True


# ---------------------------------------------------------------------------
# 4. Rotating Log (1 MB x 3), Redaction Filter & Global Exception Hooks
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "raw_secret",
    [
        _P_GEM + "SyDummyKeyExample1234567890abcd",
        _P_GRQ + "FakeGroqSecretToken1234567890abcdef",
        _P_NVD + "FakeNvidiaSecretToken1234567890abcdef",
        _P_VTX + "Ab8RN6FakeCloudToken1234567890abcdef",
    ],
)
def test_d7_rotating_log_redacts_api_keys_and_rotates(tmp_path: Path, raw_secret: str) -> None:
    """RotatingFileHandler rotates backups and redacts every API key prefix before hitting disk."""
    test_logger = logging.getLogger(f"jimmy_desktop.test_rot_{abs(hash(raw_secret)) % 100000}")
    test_logger.propagate = False
    test_logger.handlers.clear()

    log_path = install_rotating_logging(
        tmp_path / "logs",
        max_bytes=1500,
        backup_count=3,
        logger=test_logger,
    )
    try:
        for i in range(60):
            test_logger.info("event=%d leaked=%s payload=%s", i, raw_secret, "X" * 40)
        for h in test_logger.handlers:
            h.flush()

        # Verify rotation created at least 1 backup and capped at backup_count=3
        backups = sorted((tmp_path / "logs").glob("jimmy.log.*"))
        assert 1 <= len(backups) <= 3

        # Verify ZERO secret strings exist across active log and all rotated backups
        for p in [log_path, *backups]:
            text = p.read_text(encoding="utf-8")
            assert _SECRET_PATTERN.search(text) is None, f"Secret leaked in {p.name}"
            assert "[REDACTED_KEY]" in text
    finally:
        for h in list(test_logger.handlers):
            test_logger.removeHandler(h)
            h.close()


def test_d8_global_exception_hooks_capture_and_redact(tmp_path: Path) -> None:
    """Global sys/threading excepthooks log unhandled exceptions with API keys redacted."""
    orig_sys = sys.excepthook
    orig_thr = getattr(sys, "threading_excepthook_backup", None)
    import threading as _thr

    orig_thr_hook = getattr(_thr, "excepthook", None)
    test_logger = logging.getLogger("jimmy_desktop.test_crash_hook")
    test_logger.propagate = False
    test_logger.handlers.clear()
    log_path = install_rotating_logging(tmp_path / "crash_logs", max_bytes=8192, backup_count=2, logger=test_logger)

    try:
        install_global_exception_hooks(target_logger=test_logger)
        try:
            raise RuntimeError(f"boom with key {_P_GRQ}SuperSecretLeak998877665544")
        except RuntimeError as exc:
            sys.excepthook(type(exc), exc, exc.__traceback__)

        for h in test_logger.handlers:
            h.flush()
        content = log_path.read_text(encoding="utf-8")
        assert "Unhandled exception RuntimeError" in content
        assert _SECRET_PATTERN.search(content) is None
        assert "[REDACTED_KEY]" in content
    finally:
        sys.excepthook = orig_sys
        if orig_thr_hook is not None:
            _thr.excepthook = orig_thr_hook
        for h in list(test_logger.handlers):
            test_logger.removeHandler(h)
            h.close()


# ---------------------------------------------------------------------------
# 5. 'Copy Diagnostics' Bundle & SystemHealthPage Integration (Secret-Free)
# ---------------------------------------------------------------------------
def test_d9_copy_diagnostics_bundle_secret_free_and_complete(qapp, tmp_path: Path) -> None:
    """build_diagnostics_bundle and SystemHealthPage.copy_diagnostics strip all secrets and include BUILD_ID + logs."""
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    (logs_dir / "jimmy.log").write_text(
        "\n".join(
            [
                "2026-12-17 20:00:01 [INFO] boot: started ok",
                f"2026-12-17 20:00:02 [WARN] leak1 {_P_GEM}SyTestKey12345678901234567890",
                f"2026-12-17 20:00:03 [WARN] leak2 {_P_GRQ}TestGroqKey12345678901234567890",
                f"2026-12-17 20:00:04 [WARN] leak3 {_P_NVD}TestNvidiaKey1234567890123456",
                f"2026-12-17 20:00:05 [WARN] leak4 {_P_VTX}Ab8RN6TestToken1234567890123456",
            ]
        ),
        encoding="utf-8",
    )

    settings = AppSettings(
        persona_prompt=f"Friendly Hinglish helper with accidental {_P_GRQ}InlinePromptSecret1234567890",
        low_priority_mode=True,
    )
    bundle = build_diagnostics_bundle(
        settings,
        logs_dir=logs_dir,
        perf_summary={"startup_sec": 1.85, "rss_10s_mb": 112.4},
        max_log_lines=200,
    )

    assert "=== Yuki Desktop Diagnostics Bundle ===" in bundle
    assert "BUILD_ID:" in bundle
    assert "Secret-Free Settings" in bundle
    assert "startup_sec" in bundle
    assert "boot: started ok" in bundle
    assert _SECRET_PATTERN.search(bundle) is None, "Diagnostics bundle leaked a raw secret pattern!"

    # Also test SystemHealthPage UI wiring + clipboard copy + Low-Priority EcoQoS toggle
    vault = SecretVault(tmp_path / "secrets.bin")
    vault.set_key("groq", _P_GRQ + "VaultSecretShouldNeverAppear999999")
    vault.set_key("gemini", _P_GEM + "SyVaultSecretShouldNeverAppear99999")
    vault.set_key("nvidia", _P_NVD + "VaultSecretShouldNeverAppear9999")
    bus = CompanionStateBus()
    sys_page = SystemHealthPage(settings, state_bus=bus, settings_path=tmp_path / "settings.json")

    assert sys_page.low_prio_sw.isChecked() is True
    copied = sys_page.copy_diagnostics()
    assert "BUILD_ID:" in copied
    assert _SECRET_PATTERN.search(copied) is None
    assert QApplication.clipboard().text() == copied
    sys_page.low_prio_sw.setChecked(False)
    assert settings.low_priority_mode is False


# ---------------------------------------------------------------------------
# 6. 190 MB RSS Watchdog Trimming
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "rss_mb,should_trim",
    [
        (120.0, False),
        (189.9, False),
        (190.0, True),
        (215.5, True),
    ],
)
def test_d10_rss_watchdog_trims_at_190mb_threshold(rss_mb: float, should_trim: bool) -> None:
    """RssWatchdog invokes all trim callbacks at >= 190 MB and stays quiet below 190 MB."""
    calls: list[str] = []

    def _cb_a() -> None:
        calls.append("char_cache")

    def _cb_b() -> None:
        calls.append("live2d_idle")

    def _cb_broken() -> None:
        calls.append("broken")
        raise RuntimeError("non-fatal callback error")

    wd = RssWatchdog(threshold_mb=190.0, trim_callbacks=[_cb_a, _cb_broken, _cb_b])
    trimmed = wd.check_once(rss_mb_override=rss_mb)

    assert trimmed is should_trim
    if should_trim:
        assert calls == ["char_cache", "broken", "live2d_idle"]
        assert wd.trim_count == 1
    else:
        assert calls == []
        assert wd.trim_count == 0
