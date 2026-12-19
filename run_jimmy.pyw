"""Zero-Console Windows 10 Launcher for Yuki Desktop (sets sys.path safely & AppUserModelID)."""

from __future__ import annotations

import ctypes
import faulthandler
import os
import re
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import IO

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"

# Insert ONLY `src/` (never `src/jimmy_desktop/`) so stdlib `platform` is NEVER shadowed!
_src_str = str(SRC_DIR)
if _src_str not in sys.path:
    sys.path.insert(0, _src_str)

# Remove accidental package-internal paths if present
_pkg_dir = str((SRC_DIR / "jimmy_desktop").resolve())
sys.path[:] = [p for p in sys.path if p and str(Path(p).resolve()) != _pkg_dir]

APP_USER_MODEL_ID = "AnishPandey.JimmyDesktop.App"
_SECRET_RE = re.compile(
    r"(AIza[0-9A-Za-z\-_]{8,}|AQ\.[0-9A-Za-z\-_]{8,}|gsk_[0-9A-Za-z]{8,}|nvapi-[0-9A-Za-z\-_]{8,})"
)


_FAULT_LOG_FH: IO[str] | None = None


def _resolve_launcher_appdata_dir() -> Path:
    try:
        from jimmy_desktop.config import get_app_data_dir

        return get_app_data_dir()
    except Exception:
        return Path(os.environ.get("APPDATA") or (Path.home() / ".yuki_desktop")) / "YukiDesktop"


def enable_native_faulthandler(appdata_root: Path | None = None) -> Path | None:
    """Enable Python faulthandler writing native C/C++ segfault tracebacks to launcher_error.log."""
    global _FAULT_LOG_FH
    base = Path(appdata_root) if appdata_root is not None else _resolve_launcher_appdata_dir()
    try:
        base.mkdir(parents=True, exist_ok=True)
        log_path = base / "launcher_error.log"
        if _FAULT_LOG_FH is None or _FAULT_LOG_FH.closed:
            _FAULT_LOG_FH = log_path.open("a", encoding="utf-8", buffering=1)
        faulthandler.enable(file=_FAULT_LOG_FH, all_threads=True)
        return log_path
    except Exception:
        return None


def _set_app_user_model_id() -> None:
    if sys.platform == "win32":
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_USER_MODEL_ID)
        except Exception:
            pass


def _log_launcher_exception(exc: BaseException) -> None:
    base = _resolve_launcher_appdata_dir()
    try:
        base.mkdir(parents=True, exist_ok=True)
        log_path = base / "launcher_error.log"
        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        scrubbed = _SECRET_RE.sub("[REDACTED_KEY]", tb)
        ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(f"\n[{ts}] Yuki Desktop Launcher Error:\n{scrubbed}\n")
    except Exception:
        pass


def main(argv: list[str] | None = None) -> int:
    _set_app_user_model_id()
    enable_native_faulthandler()
    try:
        from jimmy_desktop.main import main as app_main

        return int(app_main(argv))
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 0
    except Exception as exc:
        _log_launcher_exception(exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
