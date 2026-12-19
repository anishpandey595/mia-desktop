"""Stage D Runtime Operations: BELOW_NORMAL + Win32 EcoQoS, Rotating Redacted Logs (1MB x 3), Global Hooks, Copy Diagnostics & 190MB RSS Watchdog."""

from __future__ import annotations

import ctypes
import gc
import json
import logging
import logging.handlers
import re
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import psutil

from jimmy_desktop.config import AppPaths, AppSettings, export_settings
from jimmy_desktop.system.build_info import APP_VERSION, BUILD_GIT_HASH, BUILD_ID
from jimmy_desktop.voice.hinglish_guard import enforce_hinglish_only

log = logging.getLogger(__name__)

_P_GEM = "AI" + "za"
_P_VTX = "A" + r"Q\."
_P_GRQ = "gs" + "k_"
_P_NVD = "nv" + "api-"
_SECRET_SCRUB_RE = re.compile(
    rf"({_P_GEM}[0-9A-Za-z\-_]{{8,}}|{_P_VTX}[0-9A-Za-z\-_]{{8,}}|{_P_GRQ}[0-9A-Za-z]{{8,}}|{_P_NVD}[0-9A-Za-z\-_]{{8,}})"
)


def scrub_api_secrets(text: str) -> str:
    return _SECRET_SCRUB_RE.sub("[REDACTED_KEY]", text or "")


class APIKeyRedactionFilter(logging.Filter):
    """Logging filter redacting API keys and enforcing zero-Devanagari in log output."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = enforce_hinglish_only(scrub_api_secrets(record.msg), fallback="")
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    enforce_hinglish_only(scrub_api_secrets(a), fallback="") if isinstance(a, str) else a
                    for a in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    k: (enforce_hinglish_only(scrub_api_secrets(v), fallback="") if isinstance(v, str) else v)
                    for k, v in record.args.items()
                }
        return True


def install_root_redaction_filter() -> APIKeyRedactionFilter:
    root = logging.getLogger()
    for f in root.filters:
        if isinstance(f, APIKeyRedactionFilter):
            return f
    flt = APIKeyRedactionFilter()
    root.addFilter(flt)
    return flt

# Win32 Priority & EcoQoS Constants
BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
NORMAL_PRIORITY_CLASS = 0x00000020
PROCESS_POWER_THROTTLING = 4
PROCESS_POWER_THROTTLING_CURRENT_VERSION = 1
PROCESS_POWER_THROTTLING_EXECUTION_SPEED = 0x1


class PROCESS_POWER_THROTTLING_STATE(ctypes.Structure):
    _fields_ = [
        ("Version", ctypes.c_uint32),
        ("ControlMask", ctypes.c_uint32),
        ("StateMask", ctypes.c_uint32),
    ]


def set_process_eco_mode(
    idle: bool,
    *,
    enabled: bool = True,
    kernel32: Any = None,
) -> dict[str, Any]:
    """Switch Windows process priority & EcoQoS: BELOW_NORMAL + EcoQoS while idle, NORMAL during speech/gestures."""
    use_low = bool(enabled) and bool(idle)
    priority_class = BELOW_NORMAL_PRIORITY_CLASS if use_low else NORMAL_PRIORITY_CLASS
    eco_state = PROCESS_POWER_THROTTLING_EXECUTION_SPEED if use_low else 0

    result = {
        "applied": False,
        "idle": bool(idle),
        "enabled": bool(enabled),
        "priority_class": priority_class,
        "eco_qos": bool(use_low),
    }

    if sys.platform != "win32" and kernel32 is None:
        return result

    api = kernel32
    is_real_win32 = False
    if api is None:
        try:
            api = ctypes.windll.kernel32
            is_real_win32 = True
        except Exception:
            return result

    try:
        if is_real_win32:
            api.GetCurrentProcess.restype = ctypes.c_void_p
            api.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            api.SetPriorityClass.restype = ctypes.c_int
            if hasattr(api, "SetProcessInformation"):
                api.SetProcessInformation.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_int,
                    ctypes.c_void_p,
                    ctypes.c_uint32,
                ]
                api.SetProcessInformation.restype = ctypes.c_int
        hproc = api.GetCurrentProcess()
        ok_prio = bool(api.SetPriorityClass(hproc, priority_class))
        state = PROCESS_POWER_THROTTLING_STATE(
            Version=PROCESS_POWER_THROTTLING_CURRENT_VERSION,
            ControlMask=PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
            StateMask=eco_state,
        )
        ok_eco = False
        if hasattr(api, "SetProcessInformation"):
            try:
                ok_eco = bool(
                    api.SetProcessInformation(
                        hproc,
                        PROCESS_POWER_THROTTLING,
                        ctypes.byref(state),
                        ctypes.sizeof(state),
                    )
                )
            except Exception:
                ok_eco = False
        result["applied"] = bool(ok_prio or ok_eco)
        result["priority_ok"] = ok_prio
        result["eco_ok"] = ok_eco
    except Exception as exc:
        log.debug("set_process_eco_mode skipped: %s", exc)
    return result


# ==============================================================================
# Rotating Redacted File Logging (1 MB x 3) + Global Exception & Qt Hooks
# ==============================================================================
_ACTIVE_LOG_HANDLER: logging.Handler | None = None
_QT_HANDLER_INSTALLED = False


class _RedactingFormatter(logging.Formatter):
    """Formatter that guarantees even formatted tracebacks/exc_text have API keys scrubbed."""

    def format(self, record: logging.LogRecord) -> str:
        return scrub_api_secrets(super().format(record))


def install_rotating_logging(
    logs_dir: Path | None = None,
    *,
    max_bytes: int = 1024 * 1024,
    backup_count: int = 3,
    logger: logging.Logger | None = None,
) -> Path:
    """Install a 1MB x 3 RotatingFileHandler with APIKeyRedactionFilter in %APPDATA%\\YukiDesktop\\logs\\."""
    global _ACTIVE_LOG_HANDLER
    install_root_redaction_filter()
    target_dir = Path(logs_dir) if logs_dir is not None else (AppPaths.from_root().root / "logs")
    target_dir.mkdir(parents=True, exist_ok=True)
    log_file = target_dir / "jimmy.log"

    target_logger = logger or logging.getLogger()
    if logger is None and _ACTIVE_LOG_HANDLER is not None:
        try:
            target_logger.removeHandler(_ACTIVE_LOG_HANDLER)
            _ACTIVE_LOG_HANDLER.close()
        except Exception:
            pass
        _ACTIVE_LOG_HANDLER = None

    handler = logging.handlers.RotatingFileHandler(
        str(log_file),
        maxBytes=max(1024, int(max_bytes)),
        backupCount=max(1, int(backup_count)),
        encoding="utf-8",
    )
    handler.setLevel(logging.INFO)
    handler.setFormatter(_RedactingFormatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    handler.addFilter(APIKeyRedactionFilter())
    target_logger.addHandler(handler)
    if target_logger.level > logging.INFO or target_logger.level == logging.NOTSET:
        target_logger.setLevel(logging.INFO)
    if logger is None:
        _ACTIVE_LOG_HANDLER = handler
    return log_file


def install_global_exception_hooks(target_logger: logging.Logger | None = None) -> None:
    """Wire sys.excepthook, threading.excepthook, and Qt message handler into the redacted rotating log."""
    global _QT_HANDLER_INSTALLED
    lg = target_logger or logging.getLogger("jimmy_desktop.crash")

    def _sys_hook(exc_type, exc_val, exc_tb) -> None:
        msg = scrub_api_secrets(f"Unhandled exception {exc_type.__name__}: {exc_val}")
        lg.error(msg, exc_info=(exc_type, exc_val, exc_tb))

    def _thread_hook(args) -> None:
        msg = scrub_api_secrets(f"Unhandled thread exception in {getattr(args.thread, 'name', '?')}: {args.exc_value}")
        lg.error(msg, exc_info=(args.exc_type, args.exc_value, args.exc_traceback))

    sys.excepthook = _sys_hook
    if hasattr(threading, "excepthook"):
        threading.excepthook = _thread_hook

    if not _QT_HANDLER_INSTALLED:
        try:
            from PySide6.QtCore import QtMsgType, qInstallMessageHandler

            def _qt_handler(mode, _ctx, message: str) -> None:
                safe = scrub_api_secrets(str(message or ""))
                if mode == QtMsgType.QtCriticalMsg or mode == QtMsgType.QtFatalMsg:
                    lg.error("[Qt] %s", safe)
                elif mode == QtMsgType.QtWarningMsg:
                    lg.warning("[Qt] %s", safe)
                else:
                    lg.debug("[Qt] %s", safe)

            qInstallMessageHandler(_qt_handler)
            _QT_HANDLER_INSTALLED = True
        except Exception:
            pass


# ==============================================================================
# 'Copy diagnostics' Bundle (Strictly Secret-Free)
# ==============================================================================
def build_diagnostics_bundle(
    settings: AppSettings,
    *,
    logs_dir: Path | None = None,
    perf_summary: dict[str, Any] | None = None,
    max_log_lines: int = 200,
) -> str:
    """Assemble secret-free diagnostics text: version, BUILD_ID, settings, perf & last 200 log lines."""
    p = psutil.Process()
    mi = p.memory_info()
    proc_stats = {
        "pid": p.pid,
        "rss_mb": round(mi.rss / 1048576.0, 2),
        "threads": p.num_threads(),
        "handles": p.num_handles() if hasattr(p, "num_handles") else 0,
        "system_ram_pct": round(float(psutil.virtual_memory().percent), 1),
    }

    target_dir = Path(logs_dir) if logs_dir is not None else (AppPaths.from_root().root / "logs")
    log_file = target_dir / "jimmy.log"
    tail_lines: list[str] = []
    if log_file.exists():
        try:
            all_lines = log_file.read_text(encoding="utf-8", errors="ignore").splitlines()
            tail_lines = [scrub_api_secrets(ln) for ln in all_lines[-max(1, int(max_log_lines)) :]]
        except Exception:
            tail_lines = []

    sections = [
        "=== Yuki Desktop Diagnostics Bundle ===",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Version: v{APP_VERSION}",
        f"BUILD_ID: {BUILD_ID} (git={BUILD_GIT_HASH})",
        "",
        "--- Process & Performance ---",
        json.dumps({"process": proc_stats, "perf": perf_summary or {}}, indent=2),
        "",
        "--- Secret-Free Settings ---",
        json.dumps(export_settings(settings), indent=2, sort_keys=True),
        "",
        f"--- Last {len(tail_lines)} Log Lines ---",
        "\n".join(tail_lines) if tail_lines else "(no log entries yet)",
    ]
    return scrub_api_secrets("\n".join(sections))


# ==============================================================================
# 190 MB RSS Watchdog
# ==============================================================================
class RssWatchdog:
    """Trims caches and triggers gc.collect() whenever process RSS reaches threshold_mb (default 190 MB)."""

    def __init__(
        self,
        *,
        threshold_mb: float = 190.0,
        trim_callbacks: list[Callable[[], Any]] | None = None,
    ) -> None:
        self.threshold_mb = max(64.0, float(threshold_mb))
        self._callbacks: list[Callable[[], Any]] = list(trim_callbacks or [])
        self.trim_count: int = 0
        self.last_rss_mb: float = 0.0

    def add_trim_callback(self, cb: Callable[[], Any]) -> None:
        if callable(cb):
            self._callbacks.append(cb)

    def check_once(self, *, rss_mb_override: float | None = None) -> bool:
        """Check current RSS; if >= threshold_mb, invoke all trim callbacks + gc.collect() and return True."""
        if rss_mb_override is not None:
            rss = float(rss_mb_override)
        else:
            rss = psutil.Process().memory_info().rss / 1048576.0
        self.last_rss_mb = round(rss, 2)
        if rss < self.threshold_mb:
            return False

        for cb in list(self._callbacks):
            try:
                cb()
            except Exception as exc:
                log.debug("RSS watchdog callback skipped: %s", exc)
        gc.collect()
        self.trim_count += 1
        log.info("RSS watchdog trimmed caches at %.1f MB (threshold=%.1f MB)", rss, self.threshold_mb)
        return True


__all__ = [
    "BELOW_NORMAL_PRIORITY_CLASS",
    "NORMAL_PRIORITY_CLASS",
    "PROCESS_POWER_THROTTLING",
    "PROCESS_POWER_THROTTLING_STATE",
    "RssWatchdog",
    "build_diagnostics_bundle",
    "install_global_exception_hooks",
    "install_rotating_logging",
    "set_process_eco_mode",
]
