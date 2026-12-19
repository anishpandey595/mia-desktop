"""Atomic, secret-free Saved Workflows store (`%APPDATA%\\YukiDesktop\\workflows.json`) with risk-policy replay."""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from jimmy_desktop.config import AppPaths
from jimmy_desktop.vision.desktop_tool import validate_steps
from jimmy_desktop.voice.hinglish_guard import enforce_hinglish_only

log = logging.getLogger(__name__)

_SECRET_RE = re.compile(
    r"(AIza[0-9A-Za-z\-_]{8,}|AQ\.[0-9A-Za-z\-_]{8,}|gsk_[0-9A-Za-z]{8,}|nvapi-[0-9A-Za-z\-_]{8,}|"
    r"sk-[0-9A-Za-z\-_]{8,}|[?&]key=[^&\s\"']+)",
    re.IGNORECASE,
)


def _scrub_secrets(value: Any) -> Any:
    if isinstance(value, str):
        return _SECRET_RE.sub("[REDACTED]", value)
    if isinstance(value, list):
        return [_scrub_secrets(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _scrub_secrets(v) for k, v in value.items()}
    return value


@dataclass
class SavedWorkflow:
    id: str
    name: str
    steps: list[dict[str, Any]]
    description: str = ""
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return _scrub_secrets(asdict(self))

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "SavedWorkflow":
        return cls(
            id=str(raw.get("id") or uuid.uuid4().hex[:8]),
            name=enforce_hinglish_only(str(raw.get("name") or "Untitled Workflow").strip(), fallback="Workflow"),
            steps=[dict(s) for s in (raw.get("steps") or []) if isinstance(s, dict)],
            description=enforce_hinglish_only(str(raw.get("description") or "").strip(), fallback=""),
            created_at=float(raw.get("created_at") or time.time()),
        )


class WorkflowStore:
    """Thread-safe atomic JSON persistence for reusable multi-step Mia desktop workflows."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path is not None else (AppPaths.from_root().root / "workflows.json")
        self._lock = threading.RLock()

    def _read_all_locked(self) -> list[SavedWorkflow]:
        if not self.path.is_file():
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            items = data.get("workflows") if isinstance(data, dict) else data
            if not isinstance(items, list):
                return []
            return [SavedWorkflow.from_dict(it) for it in items if isinstance(it, dict)]
        except Exception as exc:
            log.debug("WorkflowStore read warning: %s", type(exc).__name__)
            return []

    def _write_all_locked(self, workflows: list[SavedWorkflow]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "workflows": [w.to_dict() for w in workflows]}
        encoded = json.dumps(payload, indent=2, ensure_ascii=True)
        tmp = self.path.with_name(f".{self.path.name}.tmp_{os.getpid()}_{threading.get_ident()}")
        try:
            tmp.write_text(encoded, encoding="utf-8")
            os.replace(tmp, self.path)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise

    def list_workflows(self) -> list[SavedWorkflow]:
        with self._lock:
            return self._read_all_locked()

    def get_workflow(self, key: str) -> SavedWorkflow | None:
        q = (key or "").strip().lower()
        if not q:
            return None
        with self._lock:
            for wf in self._read_all_locked():
                if wf.id.lower() == q or wf.name.strip().lower() == q:
                    return wf
        return None

    def save_workflow(
        self,
        name: str,
        steps: list[dict[str, Any]],
        *,
        description: str = "",
        workflow_id: str | None = None,
    ) -> SavedWorkflow:
        clean_name = enforce_hinglish_only((name or "").strip(), fallback="")
        if not clean_name:
            raise ValueError("Workflow name cannot be empty.")
        # Validate every step through desktop_tool schema before saving
        normalized_steps = validate_steps(steps)
        scrubbed_steps = _scrub_secrets(normalized_steps)

        with self._lock:
            items = self._read_all_locked()
            wf_id = (workflow_id or "").strip() or uuid.uuid4().hex[:8]
            wf = SavedWorkflow(
                id=wf_id,
                name=clean_name,
                steps=scrubbed_steps,
                description=enforce_hinglish_only(_scrub_secrets(description or ""), fallback=""),
            )
            updated = [it for it in items if it.id != wf_id and it.name.lower() != clean_name.lower()]
            updated.append(wf)
            self._write_all_locked(updated)
            return wf

    def delete_workflow(self, key: str) -> bool:
        q = (key or "").strip().lower()
        if not q:
            return False
        with self._lock:
            items = self._read_all_locked()
            kept = [it for it in items if it.id.lower() != q and it.name.strip().lower() != q]
            if len(kept) == len(items):
                return False
            self._write_all_locked(kept)
            return True

    def replay_workflow(self, key: str, *, desktop_executor: Any) -> Any:
        """Replay a saved workflow strictly through DesktopExecutor (enforcing risk_policy & takeover guards)."""
        wf = self.get_workflow(key)
        if wf is None:
            raise KeyError(f"Workflow '{key}' not found.")
        return desktop_executor.execute_steps(wf.steps, include_fresh_jpeg=True)


__all__ = [
    "SavedWorkflow",
    "WorkflowStore",
]
