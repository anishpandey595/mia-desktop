"""Zero-subprocess BUILD_ID, version info, and single-instance runtime metadata."""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

APP_VERSION = "3.0.0"
_REPO_ROOT = Path(__file__).resolve().parents[3]


def get_git_short_hash(repo_root: Path | None = None) -> str:
    """Read current HEAD git short hash directly from .git without spawning subprocesses."""
    root = repo_root or _REPO_ROOT
    git_dir = root / ".git"
    if not git_dir.exists():
        return "nogit"
    try:
        head_txt = (git_dir / "HEAD").read_text(encoding="utf-8", errors="ignore").strip()
        if head_txt.startswith("ref:"):
            ref_rel = head_txt.split(":", 1)[1].strip()
            ref_file = git_dir / Path(ref_rel)
            if ref_file.exists():
                sha = ref_file.read_text(encoding="utf-8", errors="ignore").strip()
                if len(sha) >= 7:
                    return sha[:7]
            packed = git_dir / "packed-refs"
            if packed.exists():
                for line in packed.read_text(encoding="utf-8", errors="ignore").splitlines():
                    line = line.strip()
                    if not line or line.startswith("#") or line.startswith("^"):
                        continue
                    parts = line.split()
                    if len(parts) >= 2 and parts[1] == ref_rel:
                        return parts[0][:7]
        elif len(head_txt) >= 7:
            return head_txt[:7]
    except Exception:
        pass
    return "unknown"


BUILD_GIT_HASH: str = get_git_short_hash()
BUILD_START_TIME: str = datetime.now().strftime("%Y%m%d-%H%M%S")
BUILD_ID: str = f"{BUILD_GIT_HASH}-{BUILD_START_TIME}"


def format_version_banner() -> str:
    return f"Yuki Desktop v{APP_VERSION} | BUILD_ID={BUILD_ID} | git={BUILD_GIT_HASH}"


def instance_meta_path(appdata_root: Path) -> Path:
    return Path(appdata_root) / "instance.json"


def write_running_instance_meta(
    appdata_root: Path,
    *,
    pid: int | None = None,
    build_id: str | None = None,
    git_hash: str | None = None,
    hwnd: int = 0,
) -> Path:
    path = instance_meta_path(appdata_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "pid": int(pid if pid is not None else os.getpid()),
        "build_id": str(build_id or BUILD_ID),
        "git_hash": str(git_hash or BUILD_GIT_HASH),
        "hwnd": int(hwnd or 0),
        "started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def read_running_instance_meta(appdata_root: Path) -> dict[str, Any] | None:
    path = instance_meta_path(appdata_root)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def clear_running_instance_meta(appdata_root: Path, *, expected_pid: int | None = None) -> None:
    path = instance_meta_path(appdata_root)
    if not path.exists():
        return
    try:
        if expected_pid is not None:
            meta = read_running_instance_meta(appdata_root)
            if meta and int(meta.get("pid") or 0) != int(expected_pid):
                return
        path.unlink(missing_ok=True)
    except Exception:
        pass


__all__ = [
    "APP_VERSION",
    "BUILD_GIT_HASH",
    "BUILD_ID",
    "BUILD_START_TIME",
    "clear_running_instance_meta",
    "format_version_banner",
    "get_git_short_hash",
    "instance_meta_path",
    "read_running_instance_meta",
    "write_running_instance_meta",
]
