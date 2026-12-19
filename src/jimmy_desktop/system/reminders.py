"""System-clock ReminderManager & English/Hinglish time parser (%APPDATA%\\YukiDesktop\\reminders.json).

Zero new pip dependencies. Atomic .tmp + os.replace persistence.
Polls on a lightweight 10s QTimer (0% idle CPU) synced to local OS clock/calendar.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

from jimmy_desktop.config import AppPaths
from jimmy_desktop.voice.hinglish_guard import enforce_hinglish_only

log = logging.getLogger(__name__)

_REMINDER_TRIGGER_RE = re.compile(
    r"\b(?:remind(?:\s+me)?|reminder|yaad\s+dila(?:na|\s+dena|\s+de|\s+do)?|alarm|"
    r"baje|baad|after|in\s+\d+\s*(?:sec(?:ond)?s?|min(?:ute)?s?|h(?:ou)?rs?)|"
    r"kal\s+(?:subah|shaam|raat)?|tomorrow)\b",
    re.IGNORECASE,
)

_RELATIVE_TIME_RE = re.compile(
    r"(?:\bin\s+(?P<num1>\d+)\s*(?P<unit1>sec(?:ond)?s?|min(?:ute)?s?|h(?:ou)?rs?)\b|"
    r"\b(?P<num2>\d+)\s*(?P<unit2>sec(?:ond)?s?|min(?:ute)?s?|ghante|ghanta|h(?:ou)?rs?)\s+(?:baad|bad|mein|me|later)\b)",
    re.IGNORECASE,
)

_CLOCK_TIME_RE = re.compile(
    r"\b(?:at\s+)?(?P<hour>\d{1,2})(?::(?P<minute>\d{2}))?\s*(?:(?P<ampm>am|pm)\b|(?P<baje>baje)\b)",
    re.IGNORECASE,
)

_TOMORROW_RE = re.compile(r"\b(?:kal|tomorrow)\b", re.IGNORECASE)
_MORNING_RE = re.compile(r"\b(?:subah|morning)\b", re.IGNORECASE)
_EVENING_RE = re.compile(r"\b(?:shaam|sham|evening|raat|night)\b", re.IGNORECASE)

_TITLE_STRIP_PATTERNS: tuple[re.Pattern[str], ...] = (
    _RELATIVE_TIME_RE,
    _CLOCK_TIME_RE,
    re.compile(r"\b(?:please|pls|hey\s+mia|mia|ok\s+mia)\b", re.IGNORECASE),
    re.compile(r"\b(?:remind(?:\s+me)?(?:\s+to|\s+about)?|set\s+(?:a\s+)?reminder(?:\s+for|\s+to)?)\b", re.IGNORECASE),
    re.compile(r"\b(?:mujhe|mujhko|yaad\s+dila(?:\s+dena|\s+de|\s+do|na)?|remind\s+kar(?:o|na|dena)?)\b", re.IGNORECASE),
    re.compile(r"\b(?:kal|tomorrow|aaj|today|subah|shaam|sham|raat|morning|evening|night|at|on|ko|pe|par|karna|dena)\b", re.IGNORECASE),
)


_GARBAGE_REMINDER_TITLES: frozenset[str] = frozenset(
    {
        "yaad kar lo",
        "yaad karlo",
        "yaad rakhna",
        "yaad rakh lena",
        "yaad rakho",
        "ke aata hai",
        "ko aata hai",
        "aata hai",
        "remember",
        "remember this",
        "save karo",
        "save kar",
        "save kar lo",
        "reminder",
    }
)

_MEANINGLESS_TOKENS: frozenset[str] = frozenset(
    {
        "ke",
        "ko",
        "ka",
        "ki",
        "se",
        "me",
        "mein",
        "pe",
        "par",
        "hai",
        "hain",
        "ho",
        "tha",
        "thi",
        "the",
        "aata",
        "aati",
        "aate",
        "kar",
        "karo",
        "karna",
        "lo",
        "le",
        "lena",
        "de",
        "do",
        "dena",
        "yaad",
        "rakhna",
        "rakho",
        "ye",
        "yeh",
        "wo",
        "woh",
        "mera",
        "meri",
        "mere",
        "mujhe",
        "to",
        "the",
        "a",
        "an",
        "is",
        "are",
        "it",
        "this",
        "that",
    }
)


def is_garbage_reminder_title(title: str) -> bool:
    """Return True if a reminder title is imperative/fragment garbage (e.g. 'ke aata hai', 'yaad kar lo')."""
    s = re.sub(r"\s+", " ", (title or "").strip().lower()).strip(" .!?,:;-'\"")
    if not s or len(s) < 3:
        return True
    if s in _GARBAGE_REMINDER_TITLES:
        return True
    words = [w for w in re.findall(r"[a-z0-9]+", s) if w]
    if not words:
        return True
    meaningful = [w for w in words if w not in _MEANINGLESS_TOKENS and len(w) >= 2]
    if not meaningful:
        return True
    return False


def validate_reminder_title(title: str) -> str | None:
    """Sanitize and validate a reminder title; return None if it is garbage/empty."""
    clean = enforce_hinglish_only((title or "").strip(), fallback="").strip(" .!?,:;-")
    clean = re.sub(r"\s+", " ", clean)
    if not clean or is_garbage_reminder_title(clean):
        return None
    return clean[:120]


@dataclass
class ReminderItem:
    id: str
    title: str
    due_iso: str
    status: str = "pending"  # "pending" | "delivered" | "done"
    created_iso: str = ""

    def due_datetime(self) -> datetime | None:
        try:
            return datetime.fromisoformat(self.due_iso)
        except Exception:
            return None

    def format_due_human(self) -> str:
        dt = self.due_datetime()
        if dt is None:
            return self.due_iso
        return dt.strftime("%d %b, %I:%M %p")


def parse_reminder_text(
    text: str,
    *,
    now: datetime | None = None,
) -> tuple[str, datetime] | None:
    """Parse an English/Hinglish reminder phrase into `(title, due_datetime)` using local OS clock."""
    raw = enforce_hinglish_only((text or "").strip(), fallback="").strip()
    if not raw or not _REMINDER_TRIGGER_RE.search(raw):
        return None

    ref = now or datetime.now()
    due: datetime | None = None

    # 1. Relative offset ("in 5 minutes", "10 minute baad", "2 hours baad")
    m_rel = _RELATIVE_TIME_RE.search(raw)
    if m_rel:
        num = int(m_rel.group("num1") or m_rel.group("num2") or 0)
        unit = str(m_rel.group("unit1") or m_rel.group("unit2") or "").lower()
        if num > 0:
            if unit.startswith("sec"):
                due = ref + timedelta(seconds=num)
            elif unit.startswith("min"):
                due = ref + timedelta(minutes=num)
            else:
                due = ref + timedelta(hours=num)

    # 2. Absolute local clock time ("5 baje", "kal subah 8 baje", "6:30 pm")
    if due is None:
        m_clk = _CLOCK_TIME_RE.search(raw)
        if m_clk:
            hh = int(m_clk.group("hour"))
            mm = int(m_clk.group("minute") or 0)
            ampm = (m_clk.group("ampm") or "").lower()
            is_tomorrow = bool(_TOMORROW_RE.search(raw))
            is_morning = bool(_MORNING_RE.search(raw))
            is_evening = bool(_EVENING_RE.search(raw))

            if 0 <= hh <= 23 and 0 <= mm <= 59:
                if ampm == "pm" and 1 <= hh < 12:
                    hh += 12
                elif ampm == "am" and hh == 12:
                    hh = 0
                elif not ampm and 1 <= hh <= 12:
                    if is_evening and hh < 12:
                        hh += 12
                    elif is_morning:
                        if hh == 12:
                            hh = 0
                    else:
                        # Ambiguous "5 baje" without am/pm: pick upcoming slot today (e.g. 5 PM if 5 AM passed)
                        cand_am = ref.replace(hour=hh % 12, minute=mm, second=0, microsecond=0)
                        cand_pm = ref.replace(hour=(hh % 12) + 12, minute=mm, second=0, microsecond=0)
                        if not is_tomorrow:
                            if cand_am > ref:
                                hh = cand_am.hour
                            elif cand_pm > ref:
                                hh = cand_pm.hour
                            else:
                                hh = cand_am.hour
                cand = ref.replace(hour=hh, minute=mm, second=0, microsecond=0)
                if is_tomorrow:
                    cand = cand + timedelta(days=1)
                elif cand <= ref:
                    cand = cand + timedelta(days=1)
                due = cand

    if due is None:
        return None

    # Clean reminder title
    title = raw
    for pat in _TITLE_STRIP_PATTERNS:
        title = pat.sub(" ", title)
    title = re.sub(r"[:,\-!?]+", " ", title)
    title = re.sub(r"\s+", " ", title).strip(" .")
    valid_title = validate_reminder_title(title)
    if not valid_title:
        return None
    return (valid_title, due)


class ReminderManager:
    """Atomic JSON-persisted system-clock reminder manager with optional 10s QTimer scheduler."""

    def __init__(
        self,
        path: Path | None = None,
        *,
        clock_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self.path = Path(path) if path is not None else (AppPaths.from_root().root / "reminders.json")
        self._clock = clock_fn or datetime.now
        self._lock = threading.RLock()
        self._items: list[ReminderItem] = []
        self._qt_timer: Any = None
        self._on_due_cb: Callable[[ReminderItem], None] | None = None
        self._load()

    def _load(self) -> None:
        with self._lock:
            if not self.path.exists():
                self._items = []
                return
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                loaded: list[ReminderItem] = []
                pruned = False
                if isinstance(raw, list):
                    for row in raw:
                        if isinstance(row, dict) and row.get("id") and row.get("due_iso"):
                            clean_title = enforce_hinglish_only(str(row.get("title") or "").strip(), fallback="")
                            if is_garbage_reminder_title(clean_title):
                                pruned = True
                                continue
                            loaded.append(
                                ReminderItem(
                                    id=str(row["id"]),
                                    title=clean_title,
                                    due_iso=str(row["due_iso"]),
                                    status=str(row.get("status") or "pending"),
                                    created_iso=str(row.get("created_iso") or ""),
                                )
                            )
                self._items = loaded
                if pruned:
                    self._save_locked()
            except Exception as exc:
                log.debug("Failed loading reminders.json: %s", type(exc).__name__)
                self._items = []

    def _save_locked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f".{self.path.name}.tmp_{os.getpid()}_{threading.get_ident()}")
        payload = [asdict(it) for it in self._items]
        try:
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            os.replace(tmp, self.path)
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass
            raise

    def add_reminder(self, title: str, due_dt: datetime) -> ReminderItem:
        clean_title = enforce_hinglish_only((title or "").strip(), fallback="Reminder")[:120]
        due_iso = due_dt.replace(microsecond=0).isoformat()
        created_iso = self._clock().replace(microsecond=0).isoformat()
        with self._lock:
            # Deduplicate identical pending reminder within 2 minutes
            for existing in self._items:
                if existing.status == "pending" and existing.title.lower() == clean_title.lower():
                    ex_dt = existing.due_datetime()
                    if ex_dt is not None and abs((ex_dt - due_dt).total_seconds()) <= 120:
                        return existing
            item = ReminderItem(
                id=uuid.uuid4().hex[:10],
                title=clean_title,
                due_iso=due_iso,
                status="pending",
                created_iso=created_iso,
            )
            self._items.append(item)
            self._items.sort(key=lambda r: r.due_iso)
            self._save_locked()
            return item

    def add_validated_reminder(self, title: str, due_dt: datetime) -> ReminderItem | None:
        """Validate title & due_dt before saving; returns None on garbage title."""
        valid = validate_reminder_title(title)
        if not valid:
            return None
        return self.add_reminder(valid, due_dt)

    def add_from_text(self, text: str) -> ReminderItem | None:
        parsed = parse_reminder_text(text, now=self._clock())
        if parsed is None:
            return None
        title, due_dt = parsed
        return self.add_reminder(title, due_dt)

    def list_reminders(self, *, include_done: bool = True) -> list[ReminderItem]:
        with self._lock:
            if include_done:
                return list(self._items)
            return [it for it in self._items if it.status != "done"]

    def mark_done(self, rem_id: str) -> bool:
        with self._lock:
            for it in self._items:
                if it.id == rem_id:
                    it.status = "done"
                    self._save_locked()
                    return True
            return False

    def snooze(self, rem_id: str, *, minutes: int = 10) -> ReminderItem | None:
        with self._lock:
            for it in self._items:
                if it.id == rem_id:
                    new_due = self._clock() + timedelta(minutes=max(1, int(minutes)))
                    it.due_iso = new_due.replace(microsecond=0).isoformat()
                    it.status = "pending"
                    self._items.sort(key=lambda r: r.due_iso)
                    self._save_locked()
                    return it
            return None

    def delete_reminder(self, rem_id: str) -> bool:
        with self._lock:
            before = len(self._items)
            self._items = [it for it in self._items if it.id != rem_id]
            if len(self._items) != before:
                self._save_locked()
                return True
            return False

    def pop_due_reminders(self, *, now: datetime | None = None) -> list[ReminderItem]:
        """Mark and return all pending reminders whose due_iso <= now."""
        ref = now or self._clock()
        due_now: list[ReminderItem] = []
        with self._lock:
            changed = False
            for it in self._items:
                if it.status != "pending":
                    continue
                dt = it.due_datetime()
                if dt is not None and dt <= ref:
                    it.status = "delivered"
                    due_now.append(it)
                    changed = True
            if changed:
                self._save_locked()
        return due_now

    def start_qt_timer(
        self,
        parent: Any,
        on_due: Callable[[ReminderItem], None],
        *,
        interval_ms: int = 10_000,
    ) -> None:
        from PySide6.QtCore import Qt, QTimer

        self.stop_qt_timer()
        self._on_due_cb = on_due
        tm = QTimer(parent)
        tm.setTimerType(Qt.TimerType.CoarseTimer)
        tm.setInterval(max(1000, int(interval_ms)))
        tm.timeout.connect(self._poll_once)
        tm.start()
        self._qt_timer = tm

    def _poll_once(self) -> None:
        due_list = self.pop_due_reminders()
        cb = self._on_due_cb
        if cb is None:
            return
        for item in due_list:
            try:
                cb(item)
            except Exception as exc:
                log.debug("Reminder callback error: %s", type(exc).__name__)

    def stop_qt_timer(self) -> None:
        tm = self._qt_timer
        self._qt_timer = None
        if tm is not None:
            try:
                tm.stop()
            except Exception:
                pass


__all__ = [
    "ReminderItem",
    "ReminderManager",
    "is_garbage_reminder_title",
    "parse_reminder_text",
    "validate_reminder_title",
]
