"""Local zero-RAM 'Hey Yuki' wake word engine using Windows System.Speech closed grammar."""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Mapping

log = logging.getLogger(__name__)

DEFAULT_AWAKE_WINDOW_SEC = 30.0
DEFAULT_SPEC_PATH = Path(__file__).resolve().with_name("wake_phrases.json")
DEFAULT_SCRIPT_PATH = Path(__file__).resolve().with_name("wake_yuki.ps1")
EXPLICIT_UNPREFIXED_STOP_PHRASES: frozenset[str] = frozenset({
    "stop listening",
    "mia stop",
    "mia ruko",
})

POWERSHELL_ENV_ALLOWLIST: tuple[str, ...] = (
    "SystemRoot",
    "APPDATA",
    "LOCALAPPDATA",
    "USERPROFILE",
    "TEMP",
    "TMP",
    "PATH",
)

_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
_PUNCT_RE = re.compile(r"[,.!?]+")
_WS_RE = re.compile(r"\s+")


def build_minimal_powershell_env(source_env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return a minimal allowlisted environment for spawning powershell.exe (never inherits API keys)."""
    src = os.environ if source_env is None else source_env
    lower_map = {str(k).lower(): str(v) for k, v in src.items()}
    out: dict[str, str] = {}
    for key in POWERSHELL_ENV_ALLOWLIST:
        val = lower_map.get(key.lower())
        if val is not None:
            out[key] = val
    return out


def load_wake_spec(path: Path | None = None) -> dict[str, Any]:
    """Load wake prefixes and local command phrases from wake_phrases.json."""
    target = Path(path) if path is not None else DEFAULT_SPEC_PATH
    raw = json.loads(target.read_text(encoding="utf-8"))
    wake_list = [str(p).strip().lower() for p in raw.get("wake", []) if str(p).strip()]
    # Match longest prefix first so multi-word prefixes win over shorter ones.
    wake_list.sort(key=len, reverse=True)
    commands: dict[str, tuple[str, ...]] = {}
    for cmd_name, phrases in (raw.get("commands") or {}).items():
        norm_phrases = tuple(str(p).strip().lower() for p in (phrases or []) if str(p).strip())
        if norm_phrases:
            commands[str(cmd_name).strip()] = norm_phrases
    return {"wake": tuple(wake_list), "commands": commands}


def _normalize_utterance(raw: str) -> str:
    s = (raw or "").strip().lower()
    s = _PUNCT_RE.sub("", s)
    s = _WS_RE.sub(" ", s).strip()
    return s


class WakeListener:
    """Pure-Python wake-word & short local command state machine (unit-testable without subprocess)."""

    def __init__(
        self,
        spec: dict[str, Any] | None = None,
        *,
        awake_window_sec: float = DEFAULT_AWAKE_WINDOW_SEC,
        spec_path: Path | None = None,
    ) -> None:
        loaded = load_wake_spec(spec_path) if spec is None else spec
        wake_raw = [str(p).strip().lower() for p in loaded.get("wake", []) if str(p).strip()]
        wake_raw.sort(key=len, reverse=True)
        self.wake_prefixes: tuple[str, ...] = tuple(wake_raw)
        self.commands: dict[str, tuple[str, ...]] = {
            str(k): tuple(str(p).strip().lower() for p in v if str(p).strip())
            for k, v in (loaded.get("commands") or {}).items()
        }
        self.awake_window_sec: float = max(1.0, float(awake_window_sec))
        self.until: float = 0.0

    def _find_prefix(self, normalized: str, *, require_trailing_space: bool = False) -> str | None:
        for p in self.wake_prefixes:
            if require_trailing_space:
                if normalized.startswith(p + " "):
                    return p
            else:
                if normalized == p or normalized.startswith(p + " "):
                    return p
        return None

    def _find_command(self, phrase: str) -> str | None:
        if not phrase:
            return None
        for cmd, variants in self.commands.items():
            if phrase in variants:
                return cmd
        return None

    def is_awake(self, now: float | None = None) -> bool:
        ts = time.monotonic() if now is None else float(now)
        return ts < self.until

    def reset(self) -> None:
        self.until = 0.0

    def hear(
        self,
        raw: str,
        now: float | None = None,
        require_prefix: bool = True,
    ) -> str | None:
        """Process a confirmed HEARD phrase. Returns 'stop', 'wake', a command key, or None."""
        ts = time.monotonic() if now is None else float(now)
        s = _normalize_utterance(raw)
        if not s:
            return None

        # Explicit multi-word stop phrases always trigger immediately, even without wake prefix.
        if s in EXPLICIT_UNPREFIXED_STOP_PHRASES:
            return "stop"

        prefix = self._find_prefix(s, require_trailing_space=False)
        rest = s[len(prefix) :].strip() if prefix else s
        command = self._find_command(rest)

        # Prefixed stop always triggers; bare single-word stop is only accepted when require_prefix=False.
        if command == "stop" and (prefix or not require_prefix):
            return "stop"

        if not prefix and (require_prefix or ts >= self.until):
            return None

        if command == "sleep":
            self.until = 0.0
            return "sleep"

        if not command and (not prefix or rest):
            return None

        self.until = ts + self.awake_window_sec
        return command or "wake"

    def doubt(self, raw: str) -> str | None:
        """Process an UNSURE phrase (0.84 <= conf < 0.90). Only multi-word stop or prefixed commands pass."""
        s = _normalize_utterance(raw)
        if not s:
            return None
        if s in EXPLICIT_UNPREFIXED_STOP_PHRASES:
            return "stop"
        prefix = self._find_prefix(s, require_trailing_space=True)
        rest = s[len(prefix) :].strip() if prefix else s
        command = self._find_command(rest)
        if prefix and command:
            return command
        return None


class WakeWordController:
    """Manages wake_yuki.ps1 subprocess with mic handoff pause/resume and bounded crash backoff."""

    def __init__(
        self,
        *,
        on_wake: Callable[[], None] | None = None,
        on_command: Callable[[str], None] | None = None,
        on_stop: Callable[[], None] | None = None,
        on_ready: Callable[[], None] | None = None,
        on_error: Callable[[str], None] | None = None,
        require_prefix: bool = True,
        awake_window_sec: float = DEFAULT_AWAKE_WINDOW_SEC,
        script_path: Path | None = None,
        spec_path: Path | None = None,
        max_retries: int = 3,
        retry_base_delay_sec: float = 1.0,
        popen_factory: Callable[..., Any] | None = None,
        prefer_neural: bool = True,
        auto_download_neural: bool = True,
        neural_engine: Any = None,
        kws_model_dir: Path | None = None,
        mic_device_getter: Callable[[], str] | None = None,
    ) -> None:
        self.listener = WakeListener(awake_window_sec=awake_window_sec, spec_path=spec_path)
        self.require_prefix = bool(require_prefix)
        self.script_path = Path(script_path) if script_path is not None else DEFAULT_SCRIPT_PATH
        self.max_retries = max(0, int(max_retries))
        self.retry_base_delay_sec = max(0.05, float(retry_base_delay_sec))
        self._popen_factory = popen_factory
        self._prefer_neural = bool(prefer_neural)
        self._auto_download_neural = bool(auto_download_neural)
        self._neural_engine: Any = neural_engine
        self._kws_model_dir = Path(kws_model_dir) if kws_model_dir is not None else None
        self._mic_device_getter = mic_device_getter
        self._using_neural = False
        self._download_started = False

        self._on_wake = on_wake
        self._on_command = on_command
        self._on_stop = on_stop
        self._on_ready = on_ready
        self._on_error = on_error

        self._lock = threading.RLock()
        self._enabled = False
        self._paused_for_voice = False
        self._ready = False
        self._proc: Any = None
        self._thread: threading.Thread | None = None
        self._resume_timer: threading.Timer | None = None
        self._stop_event = threading.Event()
        self._retry_count = 0

    @property
    def active_backend(self) -> str:
        with self._lock:
            return "neural_kws" if self._using_neural else "windows_speech_ps1"

    def get_backend_status(self) -> dict[str, Any]:
        from jimmy_desktop.voice.neural_wake import get_kws_status

        st = get_kws_status(self._kws_model_dir)
        st["active_backend"] = self.active_backend
        return st

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def paused_for_voice(self) -> bool:
        return self._paused_for_voice

    @property
    def running(self) -> bool:
        with self._lock:
            if self._using_neural and self._neural_engine is not None:
                return bool(getattr(self._neural_engine, "running", False))
            return self._proc is not None and self._proc.poll() is None

    def _try_start_neural_locked(self) -> bool:
        if not self._prefer_neural:
            return False
        if self._popen_factory is not None and self._neural_engine is None:
            return False
        eng = self._neural_engine
        if eng is None:
            from jimmy_desktop.voice.neural_wake import NeuralWakeEngine, find_kws_model_files

            if find_kws_model_files(self._kws_model_dir) is None:
                return False
            eng = NeuralWakeEngine(
                on_wake=self._on_wake,
                on_stop=self._on_stop,
                on_ready=self._on_ready,
                on_error=self._on_error,
                model_dir=self._kws_model_dir,
                mic_device_getter=self._mic_device_getter,
            )
            self._neural_engine = eng
        elif hasattr(eng, "is_model_installed") and not eng.is_model_installed():
            return False
        if eng.start():
            self._using_neural = True
            self._ready = True
            return True
        return False

    def _maybe_schedule_neural_download_locked(self) -> None:
        """Auto-download Sherpa-ONNX KWS model in background if missing, then seamlessly upgrade."""
        if not self._prefer_neural or not self._auto_download_neural or self._download_started:
            return
        if self._popen_factory is not None or self._neural_engine is not None:
            return
        self._download_started = True

        def _bg_download() -> None:
            try:
                from jimmy_desktop.voice.neural_wake import download_kws_model

                ok, _msg = download_kws_model(self._kws_model_dir)
                if not ok:
                    return
                with self._lock:
                    if not self._enabled or self._paused_for_voice or self._using_neural:
                        return
                    self._stop_event.set()
                    self._terminate_proc_locked()
                    self._stop_event.clear()
                    self._try_start_neural_locked()
            except Exception as exc:
                log.debug("Background KWS download skipped: %s", type(exc).__name__)

        threading.Thread(target=_bg_download, name="MiaKwsDownload", daemon=True).start()

    def set_enabled(self, enabled: bool) -> bool:
        if enabled:
            return self.start()
        self.stop()
        return False

    def start(self) -> bool:
        """Enable and start Neural KWS (if model installed) or fall back to wake_yuki.ps1."""
        with self._lock:
            self._enabled = True
            self._paused_for_voice = False
            self._retry_count = 0
            self._cancel_resume_timer_locked()
            if self._try_start_neural_locked():
                return True
            self._using_neural = False
            self._maybe_schedule_neural_download_locked()

        if sys.platform != "win32" and self._popen_factory is None:
            log.debug("WakeWordController skipped on non-Windows platform.")
            return False
        if not self.script_path.exists() and self._popen_factory is None:
            self._emit_error("Wake word script missing.")
            return False

        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return True
            self._stop_event.clear()
            t = threading.Thread(target=self._supervisor_loop, name="YukiWakeWord", daemon=True)
            self._thread = t
            t.start()
            return True

    def stop(self) -> None:
        """Disable wake word detection and terminate any running neural or PowerShell worker."""
        with self._lock:
            self._enabled = False
            self._paused_for_voice = False
            self._ready = False
            self._cancel_resume_timer_locked()
            self._stop_event.set()
            if self._using_neural and self._neural_engine is not None:
                try:
                    self._neural_engine.stop()
                except Exception:
                    pass
                self._using_neural = False
            self._terminate_proc_locked()
            thread = self._thread
            self._thread = None

        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=1.5)

    def pause_for_voice(self) -> None:
        """Immediately pause neural KWS or terminate wake_yuki.ps1 before live mic capture starts."""
        with self._lock:
            self._paused_for_voice = True
            self._ready = False
            self._cancel_resume_timer_locked()
            if self._using_neural and self._neural_engine is not None:
                try:
                    self._neural_engine.pause_for_voice()
                except Exception:
                    pass
            self._terminate_proc_locked()

    def resume_after_voice(self, delay_ms: int = 900) -> None:
        """Schedule wake listener restart after live voice session ends (only if still enabled)."""
        with self._lock:
            self._paused_for_voice = False
            self._cancel_resume_timer_locked()
            if not self._enabled:
                return
            delay_sec = max(0.0, float(delay_ms) / 1000.0)

            def _do_resume() -> None:
                with self._lock:
                    self._resume_timer = None
                    if not self._enabled or self._paused_for_voice:
                        return
                    if self._try_start_neural_locked():
                        return
                    self._using_neural = False
                    if self._thread is not None and self._thread.is_alive():
                        return
                    self._retry_count = 0
                    self._stop_event.clear()
                    t = threading.Thread(target=self._supervisor_loop, name="YukiWakeWord", daemon=True)
                    self._thread = t
                    t.start()

            if delay_sec <= 0.0:
                _do_resume()
            else:
                tm = threading.Timer(delay_sec, _do_resume)
                tm.daemon = True
                self._resume_timer = tm
                tm.start()

    def _cancel_resume_timer_locked(self) -> None:
        tm = self._resume_timer
        self._resume_timer = None
        if tm is not None:
            try:
                tm.cancel()
            except Exception:
                pass

    def _terminate_proc_locked(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=0.6)
                except Exception:
                    proc.kill()
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        for pipe in (getattr(proc, "stdout", None), getattr(proc, "stderr", None)):
            if pipe is not None:
                try:
                    pipe.close()
                except Exception:
                    pass

    def _spawn_process(self) -> Any:
        cmd = [
            "powershell.exe",
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(self.script_path),
        ]
        env = build_minimal_powershell_env()
        kwargs: dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "env": env,
            "bufsize": 1,
        }
        if sys.platform == "win32":
            kwargs["creationflags"] = _CREATE_NO_WINDOW
        factory = self._popen_factory or subprocess.Popen
        return factory(cmd, **kwargs)

    def _dispatch_action(self, action: str | None) -> None:
        if not action:
            return
        try:
            if action == "stop":
                if self._on_stop is not None:
                    self._on_stop()
            elif action == "wake":
                if self._on_wake is not None:
                    self._on_wake()
            else:
                if self._on_command is not None:
                    self._on_command(action)
        except Exception as exc:
            log.debug("WakeWordController callback error: %s", exc)

    def _handle_stdout_line(self, line: str) -> None:
        text = (line or "").strip()
        if not text:
            return
        if text == "READY":
            with self._lock:
                self._ready = True
                self._retry_count = 0
            log.debug("WakeWordController: listener ready")
            if self._on_ready is not None:
                try:
                    self._on_ready()
                except Exception:
                    pass
            return
        if text.startswith("HEARD "):
            # Privacy guardrail: never log the raw heard phrase.
            action = self.listener.hear(text[6:], require_prefix=self.require_prefix)
            if action:
                log.debug("WakeWordController: event=heard action=%s", action)
                self._dispatch_action(action)
            return
        if text.startswith("UNSURE "):
            action = self.listener.doubt(text[7:])
            if action:
                log.debug("WakeWordController: event=unsure action=%s", action)
                self._dispatch_action(action)

    def _emit_error(self, msg: str) -> None:
        log.debug("WakeWordController status: %s", msg)
        if self._on_error is not None:
            try:
                self._on_error(msg)
            except Exception:
                pass

    def _supervisor_loop(self) -> None:
        while not self._stop_event.is_set():
            with self._lock:
                if not self._enabled or self._paused_for_voice:
                    return
                try:
                    proc = self._spawn_process()
                    self._proc = proc
                except Exception as exc:
                    self._proc = None
                    self._retry_count += 1
                    retry_num = self._retry_count
                    log.debug("WakeWordController spawn failed (attempt %d): %s", retry_num, exc)
                    if retry_num > self.max_retries:
                        self._enabled = False
                        self._emit_error("Local wake word could not start.")
                        return
                    backoff = self.retry_base_delay_sec * (2 ** (retry_num - 1))
                    if self._stop_event.wait(timeout=backoff):
                        return
                    continue

            stdout = getattr(proc, "stdout", None)
            try:
                if stdout is not None:
                    for raw_line in stdout:
                        if self._stop_event.is_set():
                            break
                        with self._lock:
                            if not self._enabled or self._paused_for_voice:
                                break
                        self._handle_stdout_line(raw_line)
            except Exception as exc:
                log.debug("WakeWordController reader exit: %s", exc)
            finally:
                with self._lock:
                    if self._proc is proc:
                        self._terminate_proc_locked()

            with self._lock:
                if not self._enabled or self._paused_for_voice or self._stop_event.is_set():
                    return
                self._ready = False
                self._retry_count += 1
                retry_num = self._retry_count
                if retry_num > self.max_retries:
                    self._enabled = False
                    self._emit_error("Local wake word stopped after repeated exits.")
                    return
                backoff = self.retry_base_delay_sec * (2 ** (retry_num - 1))

            log.debug("WakeWordController unexpected exit; retrying in %.2fs (%d/%d)", backoff, retry_num, self.max_retries)
            if self._stop_event.wait(timeout=backoff):
                return


__all__ = [
    "DEFAULT_AWAKE_WINDOW_SEC",
    "DEFAULT_SCRIPT_PATH",
    "DEFAULT_SPEC_PATH",
    "EXPLICIT_UNPREFIXED_STOP_PHRASES",
    "POWERSHELL_ENV_ALLOWLIST",
    "WakeListener",
    "WakeWordController",
    "build_minimal_powershell_env",
    "load_wake_spec",
]
