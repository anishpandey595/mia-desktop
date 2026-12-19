"""Non-blocking Async Background Memory & Reminder Triage (Structured JSON LLM + Strict Validator).

Enqueues every completed user turn onto a single daemon worker thread (0 ms added to live response latency):
- Maintains a rolling 3-turn context buffer so multi-turn memory requests
  (Turn 1: "Mera date of birth 15 August 1998 hai", Turn 2: "Ye yaad rakh lena") are evaluated together.
- Uses a lightweight Structured JSON LLM call (via existing MultiProviderLLMClient when online)
  expecting strict JSON:
    {"memories": [{"key": "...", "value": "..."}], "reminders": [{"title": "...", "due_iso": "YYYY-MM-DDTHH:MM:SS"}]}
- Strict local validator rejects imperative/fragment garbage ("yaad kar lo", "yaad rakhna", "ke aata hai", etc.)
  and NEVER creates a reminder without an explicit parsed time/date (never defaults undated facts to 18:00).
- Every saved fact writes to BOTH user_profile.md (deduped upsert) AND LongTermMemory SQLite.
"""

from __future__ import annotations

import collections
import json
import logging
import queue
import re
import threading
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable

from jimmy_desktop.brain.memory import CoreMemoryData, is_garbage_memory_value
from jimmy_desktop.brain.reasoning_filter import strip_reasoning
from jimmy_desktop.system.reminders import (
    ReminderItem,
    ReminderManager,
    is_garbage_reminder_title,
    parse_reminder_text,
    validate_reminder_title,
)
from jimmy_desktop.voice.hinglish_guard import enforce_hinglish_only

log = logging.getLogger(__name__)

_EPHEMERAL_TASK_RE = re.compile(
    r"^\s*(?:please\s+)?(?:"
    r"(?:open|kholo|khol\s+do|launch|close|band\s+kar|minimize|maximize|snap|focus|click|scroll|"
    r"type|likho|press|search|youtube|google|show\s+numbers|volume|mute|unmute|screenshot|play|pause|stop|wait|"
    r"write\s+(?:a\s+)?(?:poem|story|essay|code|email)|tell\s+me\s+a\s+joke|what\s+is\s+the\s+time|"
    r"wave|sit|stand|walk|sleep|wake|baith\s+jao|so\s+jao|uth\s+jao|ghoomo)\b)",
    re.IGNORECASE,
)

_FOLLOWUP_REMEMBER_RE = re.compile(
    r"^\s*(?:please\s+)?(?:ye|yeh|ise|isko|this|that|it)?\s*"
    r"(?:yaad\s+(?:rakh(?:na|o|\s+lena)?|kar\s*lo)|remember(?:\s+(?:this|that|it))?|save\s+kar(?:o|\s*lo)?)\s*[.!?]*$",
    re.IGNORECASE,
)

_EXPLICIT_TIME_HINT_RE = re.compile(
    r"(?:\b\d{1,2}(?::\d{2})?\s*(?:am|pm|baje)\b|"
    r"\bin\s+\d+\s*(?:sec(?:ond)?s?|min(?:ute)?s?|h(?:ou)?rs?)\b|"
    r"\b\d+\s*(?:sec(?:ond)?s?|min(?:ute)?s?|ghante|ghanta|h(?:ou)?rs?)\s+(?:baad|bad|mein|me|later)\b|"
    r"\b(?:remind(?:\s+me)?|reminder|yaad\s+dila(?:na|\s+dena|\s+de|\s+do)?|alarm)\b)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class TriageDecision:
    kind: str  # "ephemeral" | "fact" | "reminder"
    raw_text: str
    fact_text: str = ""
    reminder_title: str = ""
    due_dt: datetime | None = None
    memories: tuple[tuple[str, str], ...] = field(default_factory=tuple)
    reminders: tuple[tuple[str, datetime], ...] = field(default_factory=tuple)


def validate_memory_entry(key: str, value: str) -> tuple[str, str] | None:
    """Strictly validate a (key, value) personal fact pair; reject imperative/fragment garbage."""
    k = enforce_hinglish_only((key or "").strip(), fallback="").strip(" \t\r\n:-'\"")
    v = enforce_hinglish_only((value or "").strip(), fallback="").strip(" \t\r\n:-'\"")
    if not k or not v:
        return None
    if is_garbage_memory_value(k) or is_garbage_memory_value(v):
        return None
    if len(k) > 40 or len(v) > 120:
        return None
    return (k, v)


def validate_reminder_entry(
    title: str,
    due_iso: str,
    *,
    now: datetime | None = None,
    allow_past: bool = False,
) -> tuple[str, datetime] | None:
    """Strictly validate a reminder (title, due_iso); reject garbage titles and invalid/past datetimes."""
    clean_title = validate_reminder_title(title)
    if not clean_title:
        return None
    raw_iso = (due_iso or "").strip()
    if not raw_iso:
        return None
    try:
        dt = datetime.fromisoformat(raw_iso)
    except Exception:
        return None
    if dt.tzinfo is not None:
        dt = dt.replace(tzinfo=None)
    ref = now or datetime.now()
    if ref.tzinfo is not None:
        ref = ref.replace(tzinfo=None)
    if not allow_past and dt <= ref:
        return None
    return (clean_title, dt)


def parse_triage_json(
    raw_response: str,
    *,
    now: datetime | None = None,
    source_text: str = "",
) -> tuple[list[tuple[str, str]], list[tuple[str, datetime]]]:
    """Parse and strictly validate LLM structured JSON triage response."""
    cleaned = strip_reasoning(raw_response or "")
    m = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not m:
        return ([], [])
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return ([], [])
    if not isinstance(obj, dict):
        return ([], [])

    valid_mems: list[tuple[str, str]] = []
    seen_mem: set[tuple[str, str]] = set()
    for item in obj.get("memories") or []:
        if not isinstance(item, dict):
            continue
        pair = validate_memory_entry(str(item.get("key") or ""), str(item.get("value") or ""))
        if pair is not None:
            sig = (pair[0].lower(), pair[1].lower())
            if sig not in seen_mem:
                seen_mem.add(sig)
                valid_mems.append(pair)

    valid_rems: list[tuple[str, datetime]] = []
    # Guard: NEVER allow LLM to hallucinate a reminder if source text had no explicit time/reminder cue
    has_time_cue = not source_text or bool(_EXPLICIT_TIME_HINT_RE.search(source_text))
    if has_time_cue:
        for item in obj.get("reminders") or []:
            if not isinstance(item, dict):
                continue
            pair_r = validate_reminder_entry(
                str(item.get("title") or ""),
                str(item.get("due_iso") or ""),
                now=now,
            )
            if pair_r is not None:
                valid_rems.append(pair_r)

    return (valid_mems, valid_rems)


def _extract_local_facts(text: str) -> list[tuple[str, str]]:
    """Extract strictly validated personal facts locally (offline fallback)."""
    probe = CoreMemoryData()
    changed, notes = probe.apply_local_rules(text)
    if not changed:
        return []
    out: list[tuple[str, str]] = []
    if probe.user_name:
        pair = validate_memory_entry("User name", probe.user_name)
        if pair:
            out.append(pair)
    if probe.birthday:
        pair = validate_memory_entry("Birthday", probe.birthday)
        if pair:
            out.append(pair)
    if probe.location:
        pair = validate_memory_entry("Location", probe.location)
        if pair:
            out.append(pair)
    if probe.occupation:
        pair = validate_memory_entry("Occupation", probe.occupation)
        if pair:
            out.append(pair)
    for lk in probe.likes:
        pair = validate_memory_entry("Likes", lk)
        if pair:
            out.append(pair)
    for dl in probe.dislikes:
        pair = validate_memory_entry("Dislikes", dl)
        if pair:
            out.append(pair)
    for rel, nm in probe.people.items():
        pair = validate_memory_entry(rel.title(), nm)
        if pair:
            out.append(pair)
    for fct in probe.facts:
        pair = validate_memory_entry("Fact", fct)
        if pair:
            out.append(pair)
    return out


def classify_turn(
    text: str,
    *,
    now: datetime | None = None,
    context_turns: list[str] | tuple[str, ...] | None = None,
) -> TriageDecision:
    """Classify a user turn locally into 'reminder', 'fact', or 'ephemeral' (zero network calls)."""
    clean = enforce_hinglish_only((text or "").strip(), fallback="").strip()
    if not clean or len(clean) < 3:
        return TriageDecision(kind="ephemeral", raw_text=clean)

    if _EPHEMERAL_TASK_RE.search(clean):
        return TriageDecision(kind="ephemeral", raw_text=clean)

    # 1. Explicit timed reminder (strictly requires explicit clock/relative time + valid non-garbage title)
    rem_parsed = parse_reminder_text(clean, now=now)
    if rem_parsed is not None:
        title, due_dt = rem_parsed
        if not is_garbage_reminder_title(title):
            return TriageDecision(
                kind="reminder",
                raw_text=clean,
                reminder_title=title,
                due_dt=due_dt,
                reminders=((title, due_dt),),
            )

    # 2. If this turn is a follow-up like "Ye yaad rakh lena", inspect prior turns in the rolling context
    if _FOLLOWUP_REMEMBER_RE.match(clean):
        if context_turns:
            for prev in reversed(context_turns):
                prev_clean = enforce_hinglish_only((prev or "").strip(), fallback="").strip()
                if not prev_clean or _FOLLOWUP_REMEMBER_RE.match(prev_clean):
                    continue
                facts = _extract_local_facts(prev_clean)
                if facts:
                    k, v = facts[0]
                    return TriageDecision(
                        kind="fact",
                        raw_text=clean,
                        fact_text=f"{k}: {v}",
                        memories=tuple(facts),
                    )
        return TriageDecision(kind="ephemeral", raw_text=clean)

    # 3. Direct personal fact extraction (strictly validated; rejects "yaad kar lo", "ke aata hai", etc.)
    facts = _extract_local_facts(clean)
    if facts:
        k, v = facts[0]
        return TriageDecision(
            kind="fact",
            raw_text=clean,
            fact_text=f"{k}: {v}",
            memories=tuple(facts),
        )

    return TriageDecision(kind="ephemeral", raw_text=clean)


class MemoryTriageWorker:
    """Non-blocking background worker triaging completed user turns into Memory or Reminders."""

    def __init__(
        self,
        *,
        long_term_memory: Any = None,
        reminder_manager: ReminderManager | None = None,
        llm_client: Any = None,
        on_fact_saved: Callable[[str], None] | None = None,
        on_reminder_saved: Callable[[ReminderItem], None] | None = None,
        clock_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self._ltm = long_term_memory
        self._reminders = reminder_manager
        self._llm = llm_client
        self._on_fact_saved = on_fact_saved
        self._on_reminder_saved = on_reminder_saved
        self._clock = clock_fn or datetime.now

        self._recent_turns: collections.deque[str] = collections.deque(maxlen=3)
        self._q: queue.Queue[tuple[str, str] | None] = queue.Queue(maxsize=256)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            t = threading.Thread(target=self._run_loop, name="MiaMemoryTriage", daemon=True)
            self._thread = t
            t.start()

    def enqueue(self, text: str, *, character: str = "cutiepie") -> None:
        """Enqueue a completed user turn without blocking the caller (0 ms latency)."""
        clean = (text or "").strip()
        if not clean:
            return
        self.start()
        try:
            self._q.put_nowait((clean, character or "cutiepie"))
        except queue.Full:
            pass

    def _try_llm_triage(
        self,
        turns_window: list[str],
        now_dt: datetime,
    ) -> tuple[list[tuple[str, str]], list[tuple[str, datetime]]] | None:
        """Run a lightweight Structured JSON LLM extraction over the rolling 3-turn context when online."""
        if self._llm is None:
            return None
        try:
            from jimmy_desktop.brain.local_replies import all_providers_unavailable

            if all_providers_unavailable(self._llm):
                return None
        except Exception:
            return None

        now_iso = now_dt.replace(microsecond=0).isoformat()
        transcript_block = "\n".join(f"Turn {i + 1}: {t}" for i, t in enumerate(turns_window))
        prompt = (
            "You are a strict JSON memory & reminder extractor for a Roman Hinglish desktop assistant.\n"
            f"Current local datetime: {now_iso} ({now_dt.strftime('%A')}).\n"
            "Return STRICT JSON ONLY with this exact schema:\n"
            '{"memories": [{"key": "...", "value": "..."}], "reminders": [{"title": "...", "due_iso": "YYYY-MM-DDTHH:MM:SS"}]}\n'
            "Rules:\n"
            "- Extract durable personal facts (Birthday, User name, Location, Occupation, Likes, Dislikes, etc.) with their REAL value.\n"
            "- NEVER save imperative/placeholder phrases like 'yaad kar lo', 'yaad rakhna', 'remember', 'save karo', or 'ke aata hai'.\n"
            "- ONLY add a reminder when the user explicitly asked to be reminded at a specific future time/date.\n"
            "- NEVER create a reminder for a birthday statement or undated personal fact (NEVER default to 18:00).\n"
            "- If nothing durable or timed is present, return {\"memories\": [], \"reminders\": []}.\n"
            f"Recent user turns:\n{transcript_block}"
        )
        try:
            res = self._llm.chat(prompt)
            raw = getattr(res, "text", str(res))
            combined_src = " ".join(turns_window)
            return parse_triage_json(raw, now=now_dt, source_text=combined_src)
        except Exception as exc:
            log.debug("Structured LLM memory triage skipped: %s", type(exc).__name__)
            return None

    def _apply_extracted(
        self,
        character: str,
        memories: list[tuple[str, str]],
        reminders: list[tuple[str, datetime]],
    ) -> None:
        if self._ltm is not None:
            for key, value in memories:
                try:
                    if hasattr(self._ltm, "save_memory_fact"):
                        ok, saved_str = self._ltm.save_memory_fact(character, key, value)
                    else:
                        ok, saved_str = True, f"{key}: {value}"
                        if hasattr(self._ltm, "handle_explicit_command"):
                            self._ltm.handle_explicit_command(character, f"remember {key}: {value}")
                    if ok and self._on_fact_saved is not None:
                        try:
                            self._on_fact_saved(saved_str)
                        except Exception:
                            pass
                except Exception as exc:
                    log.debug("Memory triage fact save error: %s", type(exc).__name__)

        if self._reminders is not None:
            for title, due_dt in reminders:
                try:
                    item = self._reminders.add_validated_reminder(title, due_dt)
                    if item is not None and self._on_reminder_saved is not None:
                        try:
                            self._on_reminder_saved(item)
                        except Exception:
                            pass
                except Exception as exc:
                    log.debug("Memory triage reminder save error: %s", type(exc).__name__)

    def process_turn(self, text: str, *, character: str = "cutiepie") -> TriageDecision:
        """Synchronously classify & apply one user turn (used by worker thread & unit tests)."""
        clean = enforce_hinglish_only((text or "").strip(), fallback="").strip()
        if not clean:
            return TriageDecision(kind="ephemeral", raw_text="")

        prior_turns = list(self._recent_turns)
        self._recent_turns.append(clean)
        turns_window = list(self._recent_turns)
        now_dt = self._clock()

        # Skip ephemeral desktop commands immediately without LLM calls
        if _EPHEMERAL_TASK_RE.search(clean):
            return TriageDecision(kind="ephemeral", raw_text=clean)

        # 1. Try Structured JSON LLM extraction when online
        llm_out = self._try_llm_triage(turns_window, now_dt)
        if llm_out is not None:
            mems, rems = llm_out
            if mems or rems:
                self._apply_extracted(character, mems, rems)
                if rems:
                    r_title, r_dt = rems[0]
                    return TriageDecision(
                        kind="reminder",
                        raw_text=clean,
                        reminder_title=r_title,
                        due_dt=r_dt,
                        memories=tuple(mems),
                        reminders=tuple(rems),
                    )
                k, v = mems[0]
                return TriageDecision(
                    kind="fact",
                    raw_text=clean,
                    fact_text=f"{k}: {v}",
                    memories=tuple(mems),
                    reminders=tuple(rems),
                )
            return TriageDecision(kind="ephemeral", raw_text=clean)

        # 2. Offline / local strictly-validated fallback
        dec = classify_turn(clean, now=now_dt, context_turns=prior_turns)
        self._apply_extracted(character, list(dec.memories), list(dec.reminders))
        return dec

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                item = self._q.get(timeout=0.5)
            except queue.Empty:
                continue
            if item is None:
                self._q.task_done()
                break
            text, char_id = item
            try:
                self.process_turn(text, character=char_id)
            except Exception as exc:
                log.debug("MemoryTriageWorker item error: %s", type(exc).__name__)
            finally:
                self._q.task_done()

    def flush(self, timeout: float = 2.0) -> None:
        """Wait for queued turns to finish processing."""
        done = threading.Event()

        def _wait() -> None:
            self._q.join()
            done.set()

        t = threading.Thread(target=_wait, daemon=True)
        t.start()
        done.wait(timeout=max(0.05, float(timeout)))

    def stop(self) -> None:
        self._stop_event.set()
        try:
            self._q.put_nowait(None)
        except Exception:
            pass
        with self._lock:
            th = self._thread
            self._thread = None
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=1.0)


__all__ = [
    "MemoryTriageWorker",
    "TriageDecision",
    "classify_turn",
    "parse_triage_json",
    "validate_memory_entry",
    "validate_reminder_entry",
]
