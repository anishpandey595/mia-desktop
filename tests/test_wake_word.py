"""Tests for local zero-RAM 'Hey Yuki' wake word state machine, controller, env scrubbing & Studio toggle."""

from __future__ import annotations

import io
import logging
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jimmy_desktop.config import AppSettings
from jimmy_desktop.core.state_bus import CompanionStateBus
from jimmy_desktop.voice.wake_word import (
    DEFAULT_SCRIPT_PATH,
    POWERSHELL_ENV_ALLOWLIST,
    WakeListener,
    WakeWordController,
    build_minimal_powershell_env,
    load_wake_spec,
)


def test_wake_spec_contains_expected_prefixes_and_commands() -> None:
    spec = load_wake_spec()
    assert "mia" not in spec["wake"]
    for prefix in ("hey mia", "hello mia", "hi mia", "okay mia", "ok mia", "hey yuki"):
        assert prefix in spec["wake"]
    for prefix in spec["wake"]:
        assert len(prefix.split()) >= 2, f"Bare 1-word wake prefix disallowed: {prefix!r}"
    for cmd in (
        "stop",
        "sleep",
        "wave",
        "open_chrome",
        "open_notepad",
        "open_calculator",
        "snap_left",
        "snap_right",
        "minimize_window",
        "close_window",
        "volume_up",
        "volume_down",
        "volume_mute",
    ):
        assert cmd in spec["commands"]


def test_wake_listener_prefixes_awake_window_sleep_and_stop() -> None:
    listener = WakeListener(awake_window_sec=30.0)

    # Default require_prefix=True: bare words (including bare "wave", "mia", "stop", "ruko") are ignored
    assert listener.hear("open chrome", now=100.0) is None
    assert listener.hear("snap left", now=100.0) is None
    assert listener.hear("wave", now=100.0) is None
    assert listener.hear("mia", now=100.0) is None
    assert listener.hear("stop", now=100.0) is None
    assert listener.hear("ruko", now=100.0) is None

    # Explicit multi-word stop phrases ALWAYS trigger even with require_prefix=True
    assert listener.hear("stop listening", now=100.0) == "stop"
    assert listener.hear("mia stop", now=100.0) == "stop"
    assert listener.hear("mia ruko", now=100.0) == "stop"

    # Wake prefix opens internal awake window, but default require_prefix=True STILL ignores bare commands
    assert listener.hear("Hey Yuki!", now=200.0) == "wake"
    assert listener.is_awake(now=210.0) is True
    assert listener.hear("wave", now=212.0) is None
    assert listener.hear("snap left", now=225.0) is None
    assert listener.hear("hey yuki snap left", now=225.0) == "snap_left"
    assert listener.hear("hey mia wave", now=226.0) == "wave"

    # Explicit require_prefix=False still honors the awake window and bare stop if a caller opts in
    assert listener.hear("stop", now=227.0, require_prefix=False) == "stop"
    assert listener.hear("open chrome", now=228.0, require_prefix=False) == "open_chrome"
    assert listener.hear("notepad kholo", now=229.0, require_prefix=False) == "open_notepad"

    # Sleep resets awake window immediately
    assert listener.hear("so ja", now=230.0, require_prefix=False) == "sleep"
    assert listener.is_awake(now=230.1) is False
    assert listener.hear("open calculator", now=231.0, require_prefix=False) is None

    # Awake window expires after 30s when opted into require_prefix=False
    assert listener.hear("hey mia", now=300.0) == "wake"
    assert listener.hear("volume up", now=329.9, require_prefix=False) == "volume_up"
    assert listener.hear("volume down", now=360.0, require_prefix=False) is None


def test_wake_listener_doubt_handles_unsure_stop_and_prefixed_commands() -> None:
    listener = WakeListener()
    # UNSURE explicit multi-word stop phrases always trigger
    assert listener.doubt("stop listening") == "stop"
    assert listener.doubt("mia stop") == "stop"
    assert listener.doubt("mia ruko") == "stop"
    # UNSURE bare single-word commands/stops/prefixes are ignored
    assert listener.doubt("stop") is None
    assert listener.doubt("ruko") is None
    assert listener.doubt("wave") is None
    assert listener.doubt("open chrome") is None
    assert listener.doubt("hey mia") is None
    # UNSURE prefixed command passes
    assert listener.doubt("hey mia open chrome") == "open_chrome"
    assert listener.doubt("hey yuki close window") == "close_window"


def test_minimal_powershell_env_scrubs_secrets() -> None:
    dirty = {
        "SystemRoot": r"C:\Windows",
        "APPDATA": r"C:\Users\test\AppData\Roaming",
        "LOCALAPPDATA": r"C:\Users\test\AppData\Local",
        "USERPROFILE": r"C:\Users\test",
        "TEMP": r"C:\Temp",
        "TMP": r"C:\Temp",
        "Path": r"C:\Windows\System32",
        "GEMINI_API_KEY": "AIza" + "SySecretKey1234567890",
        "GROQ_API_KEY": "gsk_" + "secret_token_999999",
        "NVIDIA_API_KEY": "nvapi-secret-value",
        "CUSTOM_SECRET": "top-secret",
    }
    clean = build_minimal_powershell_env(dirty)
    assert set(clean.keys()).issubset(set(POWERSHELL_ENV_ALLOWLIST))
    assert "SystemRoot" in clean and "PATH" in clean
    for forbidden in ("GEMINI_API_KEY", "GROQ_API_KEY", "NVIDIA_API_KEY", "CUSTOM_SECRET"):
        assert forbidden not in clean


class _FakePipe:
    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._lines: list[str] = []
        self._closed = False

    def push(self, line: str) -> None:
        with self._cond:
            self._lines.append(line)
            self._cond.notify_all()

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    def __iter__(self):
        return self

    def __next__(self) -> str:
        with self._cond:
            while not self._lines and not self._closed:
                self._cond.wait(timeout=0.05)
            if self._lines:
                return self._lines.pop(0)
            raise StopIteration


class _FakeProc:
    def __init__(self, auto_eof: bool = False) -> None:
        self.stdout = _FakePipe()
        self.stderr = io.StringIO()
        self._rc: int | None = None
        self.terminated = False
        if auto_eof:
            self._rc = 1
            self.stdout.close()

    def poll(self) -> int | None:
        return self._rc

    def terminate(self) -> None:
        self.terminated = True
        self._rc = 0
        self.stdout.close()

    def kill(self) -> None:
        self.terminated = True
        self._rc = -9
        self.stdout.close()

    def wait(self, timeout: float | None = None) -> int:  # noqa: ARG002
        if self._rc is None:
            self._rc = 0
        return self._rc


def test_wake_word_controller_pause_resume_env_and_privacy(caplog: pytest.LogCaptureFixture) -> None:
    procs: list[_FakeProc] = []
    spawn_kwargs: list[dict[str, Any]] = []
    events: list[str] = []
    ready_ev = threading.Event()
    wake_ev = threading.Event()
    cmd_ev = threading.Event()
    stop_ev = threading.Event()

    def _factory(cmd: list[str], **kw: Any) -> _FakeProc:  # noqa: ARG001
        spawn_kwargs.append(kw)
        p = _FakeProc()
        procs.append(p)
        return p

    ctrl = WakeWordController(
        on_ready=lambda: (events.append("ready"), ready_ev.set()),
        on_wake=lambda: (events.append("wake"), wake_ev.set()),
        on_command=lambda c: (events.append(f"cmd:{c}"), cmd_ev.set()),
        on_stop=lambda: (events.append("stop"), stop_ev.set()),
        popen_factory=_factory,
        retry_base_delay_sec=0.05,
    )
    try:
        with caplog.at_level(logging.DEBUG, logger="jimmy_desktop.voice.wake_word"):
            assert ctrl.start() is True
            deadline = time.monotonic() + 1.0
            while not procs and time.monotonic() < deadline:
                time.sleep(0.01)
            assert len(procs) == 1

            # Verify minimal env & CREATE_NO_WINDOW
            env_used = spawn_kwargs[0]["env"]
            assert set(env_used.keys()).issubset(set(POWERSHELL_ENV_ALLOWLIST))
            if sys.platform == "win32":
                assert spawn_kwargs[0]["creationflags"] == subprocess.CREATE_NO_WINDOW

            assert ctrl.require_prefix is True
            p0 = procs[0]
            p0.stdout.push("READY\n")
            assert ready_ev.wait(timeout=1.0)

            p0.stdout.push("HEARD hey yuki\n")
            assert wake_ev.wait(timeout=1.0)

            # Bare unprefixed command MUST be ignored even immediately after wake
            p0.stdout.push("HEARD wave\n")
            p0.stdout.push("HEARD open chrome\n")
            p0.stdout.push("HEARD hey yuki open chrome\n")
            assert cmd_ev.wait(timeout=1.0)

            p0.stdout.push("UNSURE mia ruko\n")
            assert stop_ev.wait(timeout=1.0)

            # Privacy check: never log raw heard text
            for rec in caplog.records:
                msg = rec.getMessage().lower()
                assert "hey yuki" not in msg
                assert "mia ruko" not in msg

            # Mic handoff: pause_for_voice immediately kills wake process
            ctrl.pause_for_voice()
            assert p0.terminated is True
            assert ctrl.paused_for_voice is True
            assert ctrl.enabled is True

            # Resume after voice restarts fresh subprocess after delay
            ctrl.resume_after_voice(delay_ms=40)
            deadline2 = time.monotonic() + 1.0
            while len(procs) < 2 and time.monotonic() < deadline2:
                time.sleep(0.01)
            assert len(procs) == 2
    finally:
        ctrl.stop()

    assert events == ["ready", "wake", "cmd:open_chrome", "stop"]


def test_wake_word_controller_bounded_crash_backoff() -> None:
    spawns = [0]
    errors: list[str] = []
    err_ev = threading.Event()

    def _crashing_factory(_cmd: list[str], **_kw: Any) -> _FakeProc:
        spawns[0] += 1
        return _FakeProc(auto_eof=True)

    ctrl = WakeWordController(
        on_error=lambda m: (errors.append(m), err_ev.set()),
        max_retries=2,
        retry_base_delay_sec=0.05,
        popen_factory=_crashing_factory,
    )
    try:
        ctrl.start()
        assert err_ev.wait(timeout=2.0)
        # Initial spawn + 2 retries = 3 total attempts, then stops spinning
        assert spawns[0] == 3
        assert ctrl.enabled is False
        assert errors
    finally:
        ctrl.stop()


def test_studio_wake_word_toggle_default_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")

    from PySide6.QtWidgets import QApplication
    from jimmy_desktop.brain.llm_client import MultiProviderLLMClient
    from jimmy_desktop.brain.router import LocalIntentRouter
    from jimmy_desktop.characters.manager import CharacterManager
    from jimmy_desktop.security.vault import SecretVault
    from jimmy_desktop.ui.studio_pages import MiaVoicePage

    app = QApplication.instance() or QApplication([])
    settings = AppSettings()
    assert settings.wake_word_enabled is False
    bus = CompanionStateBus(wake_word_enabled=settings.wake_word_enabled)
    vault = SecretVault(secrets_path=tmp_path / "secrets.bin")
    page = MiaVoicePage(
        settings,
        bus,
        CharacterManager(custom_sprites_dir=tmp_path / "custom", active_id="cutiepie"),
        MultiProviderLLMClient(vault),
        router=LocalIntentRouter(training_log_path=tmp_path / "r.jsonl"),
    )
    try:
        assert page.wake_word_switch.isChecked() is False
        page.wake_word_switch.setChecked(True)
        app.processEvents()
        assert bus.wake_word_enabled is True
        assert settings.wake_word_enabled is True
        page.wake_word_switch.setChecked(False)
        app.processEvents()
        assert bus.wake_word_enabled is False
        assert settings.wake_word_enabled is False
    finally:
        page.release_resources()
        page.close()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows System.Speech test")
def test_wake_yuki_ps1_test_audio_smoke() -> None:
    """Smoke-test wake_yuki.ps1 -TestAudio (zero microphone required) and grammar/threshold guards."""
    assert DEFAULT_SCRIPT_PATH.exists()
    ps_src = DEFAULT_SCRIPT_PATH.read_text(encoding="utf-8")
    assert "$wordCount -ge 2" in ps_src
    assert "$durMs -lt 250" in ps_src
    assert "0.78" in ps_src
    assert "0.72" in ps_src
    assert "'stop listening', 'mia stop', 'mia ruko'" in ps_src
    proc = subprocess.run(
        [
            "powershell.exe",
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(DEFAULT_SCRIPT_PATH),
            "-TestAudio",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=25,
        env=build_minimal_powershell_env(),
        creationflags=subprocess.CREATE_NO_WINDOW,
        check=False,
    )
    if proc.returncode != 0 and "No recognizer of the required ID found" in (proc.stderr or ""):
        pytest.skip("Windows en-US Speech Recognition language pack not installed on this runner")
    assert proc.returncode == 0, proc.stderr or proc.stdout
    out = proc.stdout.lower()
    assert "hey mia =>" in out
    assert "stop listening =>" in out
