"""Atomic BrainState persistence in %APPDATA%\\YukiDesktop\\brain_state.json."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Any, Callable


def _load_kolkata_tz() -> tzinfo:
    try:
        from zoneinfo import ZoneInfo

        return ZoneInfo("Asia/Kolkata")
    except Exception:
        return timezone(timedelta(hours=5, minutes=30))


IST_TZ: tzinfo = _load_kolkata_tz()


def default_kolkata_now() -> datetime:
    """Return current timezone-aware datetime in Asia/Kolkata."""
    return datetime.now(IST_TZ)


def ensure_kolkata_dt(dt: datetime | None) -> datetime:
    """Normalize a datetime to Asia/Kolkata timezone."""
    if dt is None:
        return default_kolkata_now()
    if dt.tzinfo is None:
        return dt.replace(tzinfo=IST_TZ)
    return dt.astimezone(IST_TZ)


def parse_iso_dt(raw: str | None) -> datetime | None:
    if not raw or not isinstance(raw, str):
        return None
    try:
        parsed = datetime.fromisoformat(raw.strip())
        return ensure_kolkata_dt(parsed)
    except Exception:
        return None


def _clamp_score(val: float, default: float = 50.0) -> float:
    try:
        f = float(val)
    except Exception:
        return default
    if f != f:  # NaN
        return default
    return max(0.0, min(100.0, f))


VALID_MOOD_LABELS: tuple[str, ...] = ("happy", "sleepy", "annoyed", "playful", "bored", "neutral")
VALID_CIRCADIAN_PHASES: tuple[str, ...] = ("awake", "wind_down", "sleeping", "groggy_awake")


@dataclass
class BrainState:
    energy: float = 80.0
    affection: float = 55.0
    annoyance: float = 0.0
    boredom: float = 10.0
    mood_label: str = "neutral"
    circadian_phase: str = "awake"
    manual_sleep: bool = False
    last_interaction_iso: str = ""
    sleep_override_until_iso: str = ""
    wind_down_started_iso: str = ""
    last_greet_date: str = ""
    proactive_timestamps_iso: list[str] = field(default_factory=list)
    recent_poke_timestamps_iso: list[str] = field(default_factory=list)
    last_tick_iso: str = ""

    def normalize(self) -> "BrainState":
        self.energy = _clamp_score(self.energy, 80.0)
        self.affection = _clamp_score(self.affection, 55.0)
        self.annoyance = _clamp_score(self.annoyance, 0.0)
        self.boredom = _clamp_score(self.boredom, 10.0)
        if self.mood_label not in VALID_MOOD_LABELS:
            self.mood_label = "neutral"
        if self.circadian_phase not in VALID_CIRCADIAN_PHASES:
            self.circadian_phase = "awake"
        self.manual_sleep = bool(self.manual_sleep)
        self.proactive_timestamps_iso = [s for s in self.proactive_timestamps_iso if parse_iso_dt(s) is not None][-24:]
        self.recent_poke_timestamps_iso = [s for s in self.recent_poke_timestamps_iso if parse_iso_dt(s) is not None][-16:]
        return self

    def to_dict(self) -> dict[str, Any]:
        self.normalize()
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BrainState":
        if not isinstance(data, dict):
            return cls()
        valid = set(cls.__dataclass_fields__)
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered).normalize()


class BrainStateStore:
    """Atomic JSON persistence for BrainState via sibling temp file + os.replace()."""

    def __init__(
        self,
        path: Path | None = None,
        *,
        clock_fn: Callable[[], datetime] | None = None,
    ) -> None:
        if path is None:
            from jimmy_desktop.config import AppPaths

            path = AppPaths.from_root().brain_state_json
        self.path = Path(path)
        self.clock_fn = clock_fn or default_kolkata_now

    def now(self) -> datetime:
        return ensure_kolkata_dt(self.clock_fn())

    def load(self) -> BrainState:
        if not self.path.exists():
            return BrainState()
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return BrainState.from_dict(raw)
        except Exception:
            pass
        return BrainState()

    def save(self, state: BrainState) -> Path:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(state.to_dict(), indent=2, ensure_ascii=True)
        tmp_path = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
        try:
            with tmp_path.open("w", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, self.path)
        except Exception:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except Exception:
                pass
            raise
        return self.path


__all__ = [
    "BrainState",
    "BrainStateStore",
    "IST_TZ",
    "VALID_CIRCADIAN_PHASES",
    "VALID_MOOD_LABELS",
    "default_kolkata_now",
    "ensure_kolkata_dt",
    "parse_iso_dt",
]
