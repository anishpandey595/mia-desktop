"""Phase 1B/1B.1 Offline-First Long-Term Memory (shared user_profile.md + per-char notes + SQLite FTS5).

Zero new dependencies and zero network calls by default:
- Shared user facts in %APPDATA%\\YukiDesktop\\memory\\user_profile.md (cap 1,500 chars), read by every character.
- Per-character relationship notes in %APPDATA%\\YukiDesktop\\memory\\<character>.md (cap 800 chars).
- Synchronous atomic (.tmp + os.replace) writes on profile/notes extraction; turn inserts queued on single QThreadPool worker.
- WAL checkpoint (TRUNCATE) every 5 min and on clean shutdown after draining the worker queue.
- FTS5 index with `tokenize='trigram'` when sqlite >= 3.34 else `unicode61`.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    import sqlite3

from jimmy_desktop.brain.reasoning_filter import strip_reasoning

log = logging.getLogger(__name__)

USER_PROFILE_FILENAME = "user_profile.md"
MAX_CORE_MEMORY_CHARS = 1500
MAX_USER_PROFILE_CHARS = 1500
MAX_CHARACTER_MEMORY_CHARS = 800
MAX_CAPTURED_VALUE_LEN = 40
DEFAULT_PRUNE_DAYS = 90
VACUUM_MIN_INTERVAL_SEC = 30.0 * 86400.0
WAL_CHECKPOINT_INTERVAL_SEC = 300.0  # 5 min periodic WAL checkpoint
ONLINE_EXTRACT_MIN_TURNS = 3
ONLINE_EXTRACT_MIN_INTERVAL_SEC = 120.0
PROMPT_SNIPPETS_MAX_CHARS = 400

_GENERIC_BEARER_RE = re.compile(r"\b(Bearer)\s+[A-Za-z0-9._\-]{8,}", re.IGNORECASE)
_SECRET_SCRUB_RE = re.compile(
    r"(AIza[0-9A-Za-z\-_]{8,}|AQ\.[0-9A-Za-z\-_]{8,}|gsk_[0-9A-Za-z]{8,}|nvapi-[0-9A-Za-z\-_]{8,})"
)

_STOP_WORDS: frozenset[str] = frozenset(
    {
        "hai",
        "hain",
        "tha",
        "the",
        "thi",
        "ho",
        "hoon",
        "hu",
        "kya",
        "kab",
        "kahan",
        "kaun",
        "kaise",
        "mera",
        "meri",
        "mere",
        "mujhe",
        "main",
        "tum",
        "aap",
        "ka",
        "ki",
        "ke",
        "ko",
        "se",
        "mein",
        "me",
        "aur",
        "par",
        "what",
        "who",
        "when",
        "where",
        "how",
        "why",
        "is",
        "are",
        "am",
        "was",
        "the",
        "a",
        "an",
        "my",
        "your",
        "you",
        "about",
        "remember",
        "yaad",
    }
)

_REJECT_CAPTURED_WORDS: frozenset[str] = frozenset(
    {
        "kya",
        "kaun",
        "kab",
        "kahan",
        "kaise",
        "kyun",
        "nahi",
        "nahin",
        "not",
        "no",
        "none",
        "nothing",
        "kuch",
        "ye",
        "yeh",
        "wo",
        "woh",
        "what",
        "who",
        "when",
        "where",
        "why",
        "which",
        "how",
        "some",
        "something",
        "anything",
        "fine",
        "good",
        "happy",
        "sad",
        "angry",
        "bored",
        "tired",
        "sleepy",
        "busy",
        "ready",
        "sorry",
        "ok",
        "okay",
        "here",
        "back",
        "home",
        "from",
        "a",
        "an",
        "na",
        "yaar",
        "hai",
        "hoon",
        "hu",
    }
)

_QUESTION_WORDS_RE = re.compile(r"\b(?:kya|kaun|kab|kahan|kaise|kyun|what|who|when|where|why|which)\b", re.IGNORECASE)
_CLAUSE_SPLIT_RE = re.compile(r"\s*(?:[!?.।\n]+|[,;]+|\s+(?:aur|and|but|par|lekin)\s+).*$", re.IGNORECASE)
_TRAILING_PARTICLES_RE = re.compile(r"(?:\s+(?:hai|hain|hoon|hu|ho|tha|thi|na|yaar|ji|is))+$", re.IGNORECASE)


def format_hinglish_list(items: list[str], *, max_items: int = 3) -> str:
    """Join facts with natural Hinglish connectors (commas + final 'aur'), max 3 then 'aur bhi kuch baatein'."""
    cleaned = [str(x).strip() for x in items if str(x).strip()]
    if not cleaned:
        return ""
    overflow = len(cleaned) > max_items
    shown = cleaned[:max_items]
    if overflow:
        return ", ".join(shown) + " aur bhi kuch baatein"
    if len(shown) == 1:
        return shown[0]
    if len(shown) == 2:
        return f"{shown[0]} aur {shown[1]}"
    return ", ".join(shown[:-1]) + f" aur {shown[-1]}"


def sanitize_for_memory(text: str) -> str:
    """Apply ReasoningFilter and API-secret redaction BEFORE inserting any turn or fact."""
    cleaned = strip_reasoning(text or "")
    try:
        from jimmy_desktop.brain.llm_client import scrub_api_secrets

        cleaned = scrub_api_secrets(cleaned)
    except Exception:
        cleaned = _SECRET_SCRUB_RE.sub("[REDACTED]", cleaned)
    cleaned = _GENERIC_BEARER_RE.sub(r"\1 [REDACTED]", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _safe_char_slug(character: str) -> str:
    slug = re.sub(r"[^a-z0-9_-]+", "_", (character or "cutiepie").strip().lower()).strip("_")
    return slug or "cutiepie"


_GARBAGE_MEMORY_PHRASES: frozenset[str] = frozenset(
    {
        "yaad kar lo",
        "yaad karlo",
        "yaad rakhna",
        "yaad rakh lena",
        "yaad rakho",
        "yaad rakh",
        "ke aata hai",
        "ko aata hai",
        "aata hai",
        "remember",
        "remember this",
        "remember that",
        "save karo",
        "save kar",
        "save kar lo",
        "save karlo",
        "note kar lo",
        "note karlo",
        "ye yaad rakh lena",
        "yeh yaad rakh lena",
        "ise yaad rakhna",
        "isko yaad rakhna",
    }
)

_GARBAGE_MEMORY_RE = re.compile(
    r"^(?:please\s+)?(?:ye\s+|yeh\s+|ise\s+|isko\s+|this\s+|that\s+)?"
    r"(?:yaad\s+(?:kar\s*lo|rakh(?:na|o|\s+lena)?)|remember(?:\s+(?:this|that|it))?|"
    r"save\s+kar(?:o|\s*lo)?|note\s+kar(?:o|\s*lo)?|(?:ke|ko)\s+aata\s+hai)\s*[.!?]*$",
    re.IGNORECASE,
)


def is_garbage_memory_value(raw: str) -> bool:
    """Return True if a candidate memory/reminder value is imperative/fragment garbage."""
    s = re.sub(r"\s+", " ", (raw or "").strip().lower()).strip(" .!?,:;-'\"")
    if not s or len(s) < 2:
        return True
    if s in _GARBAGE_MEMORY_PHRASES:
        return True
    if _GARBAGE_MEMORY_RE.match(s):
        return True
    return False


def _clean_slot_value(raw: str, *, max_len: int = MAX_CAPTURED_VALUE_LEN) -> str:
    """Extract, strip trailing Hinglish particles, and reject stopwords/question words, garbage, or >max_len captures."""
    val = sanitize_for_memory(raw)
    val = _CLAUSE_SPLIT_RE.sub("", val).strip(" \t\r\n'\"-:")
    val = _TRAILING_PARTICLES_RE.sub("", val).strip(" \t\r\n'\"-:")
    if not val:
        return ""
    if len(val) > max_len:
        return ""
    low = val.lower()
    if low in _REJECT_CAPTURED_WORDS or is_garbage_memory_value(val):
        return ""
    if _QUESTION_WORDS_RE.search(val):
        return ""
    if re.search(r"\bnahi[n]?\b", low):
        return ""
    return val


# Rule-based Hinglish & English slot extractors (0 tokens)
_RE_REMEMBER_CMD = re.compile(
    r"^\s*(?:please\s+)?(?:yaad\s+rakhna|yaad\s+rakho|remember(?:\s+that)?)\s*[:,-]?\s+(.+)$",
    re.IGNORECASE,
)
_RE_FORGET_CMD = re.compile(
    r"^\s*(?:please\s+)?(?:bhool\s+jao?|forget(?:\s+about)?)\s*[:,-]?\s+(.+)$",
    re.IGNORECASE,
)
_RE_RECALL_CMD = re.compile(
    r"\b(?:mere\s+baare\s+mein\s+kya\s+yaad\s+hai|mere\s+bare\s+me\s+kya\s+yaad\s+hai|"
    r"what\s+do\s+you\s+remember(?:\s+about\s+me)?|tumhe\s+mere\s+baare\s+mein\s+kya\s+yaad)\b",
    re.IGNORECASE,
)

# Negation detectors to prevent inverted slot captures
_RE_NEG_NAME = re.compile(r"\b(?:mera\s+naam\s+.+\s+nahi[n]?(?:\s+hai)?|my\s+name\s+is\s+not\b)", re.IGNORECASE)
_RE_NEG_WORK = re.compile(r"\b(?:main\s+(?:kaam|study|padhai|job)?\s*nahi[n]?\s+(?:karta|karti|padhta|padhti)|i\s+(?:do\s+not|don't)\s+(?:work|study))\b", re.IGNORECASE)
_RE_NEG_LOC = re.compile(r"\b(?:main\s+.+\s+nahi[n]?\s+reht[aei]|i\s+(?:do\s+not|don't)\s+live\s+in)\b", re.IGNORECASE)
_RE_NEG_BDAY = re.compile(r"\b(?:mera\s+(?:birthday|bday|janamdin)\s+.+\s+nahi[n]?|my\s+birthday\s+is\s+not\b)", re.IGNORECASE)

_RE_NAME = (
    re.compile(r"\bmera\s+naam\s+([A-Za-z][A-Za-z0-9_.\- ]{0,60}?)(?:\s+hai\b|[!?,.\n]|$)", re.IGNORECASE),
    re.compile(r"\bmy\s+name\s+is\s+([A-Za-z][A-Za-z0-9_.\- ]{0,60}?)(?:[!?,.\n]|$)", re.IGNORECASE),
    re.compile(r"\b(?:call\s+me\s+([A-Za-z][A-Za-z0-9_.\- ]{0,60}?)|mujhe\s+(?P<nick>[A-Za-z][A-Za-z0-9_.\- ]{0,60}?)\s+bulao)\b", re.IGNORECASE),
    re.compile(r"\b(?:i\s+am|i'm)\s+(?!from\b|living\b|working\b|studying\b|not\b)([A-Za-z][A-Za-z0-9_.\- ]{1,60}?)(?:[!?,.\n]|$)", re.IGNORECASE),
)
_RE_DISLIKE = (
    re.compile(r"\bmujhe\s+([^!?.\n]{1,80}?)\s+pasand\s+nahi[n]?(?:\s+hai)?\b", re.IGNORECASE),
    re.compile(r"\bmujhe\s+([^!?.\n]{1,80}?)\s+se\s+nafrat\s+hai\b", re.IGNORECASE),
    re.compile(r"\bi\s+(?:hate|dislike|do\s+not\s+like|don't\s+like)\s+(?!you\b|u\b)([^!?.\n]{1,80}?)(?:[!?,.\n]|$)", re.IGNORECASE),
)
_RE_LIKE = (
    re.compile(r"\bmujhe\s+(?!.+?\bpasand\s+nahi)([^!?.\n]{1,80}?)\s+(?:bahut\s+)?(?:pasand\s+hai|acch[aei]\s+lagt[aei]\s+hai)\b", re.IGNORECASE),
    re.compile(r"\bi\s+(?:really\s+)?(?:like|love)\s+(?!you\b|u\b)([^!?.\n]{1,80}?)(?:[!?,.\n]|$)", re.IGNORECASE),
)
_RE_LOCATION = (
    re.compile(r"\bmain\s+([^!?.\n]{1,80}?)\s+mein\s+reht[aei]\s+(?:hoon|hu)\b", re.IGNORECASE),
    re.compile(r"\b(?:i\s+live\s+in|i\s+am\s+from|i'm\s+from)\s+([^!?.\n]{1,80}?)(?:[!?,.\n]|$)", re.IGNORECASE),
)
_RE_BIRTHDAY = (
    re.compile(r"\bmera\s+(?:birthday|bday|janamdin|date\s+of\s+birth|dob)\s+([^!?.\n]{1,60}?)(?:\s+ko)?\s+hai\b", re.IGNORECASE),
    re.compile(r"\bmy\s+(?:birthday|date\s+of\s+birth|dob)\s+is\s+(?:on\s+)?([^!?.\n]{1,60}?)(?:[!?,.\n]|$)", re.IGNORECASE),
)
_RE_OCCUPATION = (
    re.compile(r"\bmain\s+([A-Za-z][A-Za-z0-9_.\-&/ ]{1,60}?)\s+(?:karta|karti|padhta|padhti)\s+(?:hoon|hu)\b", re.IGNORECASE),
    re.compile(r"\bi\s+(?:study|work\s+as|work\s+at|work\s+in)\s+([^!?.\n]{1,60}?)(?:[!?,.\n]|$)", re.IGNORECASE),
)
_RE_RELATION = (
    re.compile(
        r"\bmere?\s+(?:best\s+)?(dost|friend|bhai|brother|behen|sister|papa|dad|mummy|mom)\s+k[ai]\s+naam\s+([A-Za-z][A-Za-z0-9_.\- ]{0,60}?)(?:\s+hai\b|[!?,.\n]|$)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bmeri\s+(?:best\s+)?(dost|friend|behen|sister|mummy|mom)\s+k[ai]\s+naam\s+([A-Za-z][A-Za-z0-9_.\- ]{0,60}?)(?:\s+hai\b|[!?,.\n]|$)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bmy\s+(?:best\s+)?(friend|brother|sister|mom|dad)'?s?\s+name\s+is\s+([A-Za-z][A-Za-z0-9_.\- ]{0,60}?)(?:[!?,.\n]|$)",
        re.IGNORECASE,
    ),
)

_LEGACY_USER_PREFIXES: tuple[str, ...] = (
    "# core memory",
    "- user name:",
    "- name:",
    "- likes:",
    "- dislikes:",
    "- location:",
    "- birthday:",
    "- occupation:",
    "- close people:",
    "- fact:",
)


@dataclass
class CharacterNotesData:
    """Per-character relationship notes (<character>.md, capped <= 800 chars)."""

    notes: list[str] = field(default_factory=list)

    def render_markdown(self, char_display: str = "CutiePie", max_chars: int = MAX_CHARACTER_MEMORY_CHARS) -> str:
        def _build() -> str:
            lines = [f"# Character Notes ({char_display})"]
            for n in self.notes:
                lines.append(f"- Note: {n}")
            return "\n".join(lines).strip()

        out = _build()
        while len(out) > max_chars and self.notes:
            self.notes.pop(0)
            out = _build()
        if len(out) > max_chars:
            out = out[:max_chars].rstrip()
        return out

    @classmethod
    def parse_markdown(cls, raw_md: str) -> "CharacterNotesData":
        data = cls()
        for raw_line in (raw_md or "").splitlines():
            line = raw_line.strip()
            if not line.startswith("- "):
                continue
            body = line[2:].strip()
            if ":" in body:
                k, v = body.split(":", 1)
                if k.strip().lower() in ("note", "relationship"):
                    val = sanitize_for_memory(v)[:120].strip()
                    if val and val.lower() not in {x.lower() for x in data.notes}:
                        data.notes.append(val)
        return data


@dataclass
class CoreMemoryData:
    """Shared cross-character user profile (user_profile.md, capped <= 1,500 chars)."""

    user_name: str = ""
    likes: list[str] = field(default_factory=list)
    dislikes: list[str] = field(default_factory=list)
    location: str = ""
    birthday: str = ""
    occupation: str = ""
    people: dict[str, str] = field(default_factory=dict)
    facts: list[str] = field(default_factory=list)

    @staticmethod
    def _dedupe_append(lst: list[str], item: str) -> bool:
        clean = item.strip()
        if not clean:
            return False
        low = clean.lower()
        for existing in lst:
            if existing.lower() == low:
                return False
        lst.append(clean)
        return True

    @staticmethod
    def _remove_ci(lst: list[str], item: str) -> bool:
        low = item.strip().lower()
        before = len(lst)
        lst[:] = [x for x in lst if x.lower() != low]
        return len(lst) < before

    def merge_from(self, other: "CoreMemoryData") -> bool:
        """Merge user facts from another CoreMemoryData with dedupe; returns True if changed."""
        changed = False
        if other.user_name and not self.user_name:
            self.user_name = other.user_name
            changed = True
        for item in other.likes:
            self._remove_ci(self.dislikes, item)
            if self._dedupe_append(self.likes, item):
                changed = True
        for item in other.dislikes:
            self._remove_ci(self.likes, item)
            if self._dedupe_append(self.dislikes, item):
                changed = True
        if other.location and not self.location:
            self.location = other.location
            changed = True
        if other.birthday and not self.birthday:
            self.birthday = other.birthday
            changed = True
        if other.occupation and not self.occupation:
            self.occupation = other.occupation
            changed = True
        for rel, nm in other.people.items():
            if rel and nm and rel not in self.people:
                self.people[rel] = nm
                changed = True
        for fct in other.facts:
            if self._dedupe_append(self.facts, fct):
                changed = True
        return changed

    def render_markdown(self, char_display: str = "User Profile", max_chars: int = MAX_USER_PROFILE_CHARS) -> str:
        """Render User Profile Markdown strictly <= max_chars."""
        def _build() -> str:
            lines = ["# User Profile"]
            if self.user_name:
                lines.append(f"- User name: {self.user_name}")
            if self.likes:
                lines.append(f"- Likes: {', '.join(self.likes)}")
            if self.dislikes:
                lines.append(f"- Dislikes: {', '.join(self.dislikes)}")
            if self.location:
                lines.append(f"- Location: {self.location}")
            if self.birthday:
                lines.append(f"- Birthday: {self.birthday}")
            if self.occupation:
                lines.append(f"- Occupation: {self.occupation}")
            if self.people:
                p_str = ", ".join(f"{rel} {name}" for rel, name in self.people.items() if name)
                if p_str:
                    lines.append(f"- Close people: {p_str}")
            for fct in self.facts:
                lines.append(f"- Fact: {fct}")
            return "\n".join(lines).strip()

        out = _build()
        while len(out) > max_chars:
            if self.facts:
                self.facts.pop(0)
            elif len(self.likes) > 1:
                self.likes.pop(0)
            elif len(self.dislikes) > 1:
                self.dislikes.pop(0)
            elif len(self.people) > 1:
                first_k = next(iter(self.people))
                self.people.pop(first_k, None)
            elif self.likes:
                self.likes.pop(0)
            elif self.dislikes:
                self.dislikes.pop(0)
            elif self.people:
                first_k = next(iter(self.people))
                self.people.pop(first_k, None)
            else:
                out = out[:max_chars].rstrip()
                break
            out = _build()
        return out

    @classmethod
    def parse_markdown(cls, raw_md: str) -> "CoreMemoryData":
        data = cls()
        for raw_line in (raw_md or "").splitlines():
            line = raw_line.strip()
            if not line.startswith("- "):
                continue
            body = line[2:].strip()
            if ":" not in body:
                cls._dedupe_append(data.facts, sanitize_for_memory(body))
                continue
            key, val = body.split(":", 1)
            k = key.strip().lower()
            v = sanitize_for_memory(val)
            if not v or k in ("note", "relationship"):
                continue
            if k in ("user name", "name"):
                data.user_name = v[:MAX_CAPTURED_VALUE_LEN].strip()
            elif k == "likes":
                for it in v.split(","):
                    cls._dedupe_append(data.likes, it)
            elif k == "dislikes":
                for it in v.split(","):
                    cls._dedupe_append(data.dislikes, it)
            elif k == "location":
                data.location = v[:MAX_CAPTURED_VALUE_LEN].strip()
            elif k == "birthday":
                data.birthday = v[:MAX_CAPTURED_VALUE_LEN].strip()
            elif k == "occupation":
                data.occupation = v[:MAX_CAPTURED_VALUE_LEN].strip()
            elif k == "close people":
                for it in v.split(","):
                    parts = it.strip().split(" ", 1)
                    if len(parts) == 2 and parts[0] and parts[1]:
                        data.people[parts[0].strip().lower()] = parts[1].strip()
            else:
                cls._dedupe_append(data.facts, v)
        return data

    def fact_phrases(self, *, for_prompt: bool = False) -> list[str]:
        bits: list[str] = []
        if self.user_name:
            if for_prompt:
                bits.append(f"User's name is {self.user_name}")
            else:
                bits.append(f"tumhara naam {self.user_name} hai")
        if self.likes:
            bits.append(f"tumhe {format_hinglish_list(self.likes, max_items=4)} pasand hai")
        if self.location:
            bits.append(f"tum {self.location} mein rehte ho")
        if self.birthday:
            bits.append(f"tumhara birthday {self.birthday} ko hai")
        if self.occupation:
            bits.append(f"tum {self.occupation} karte ho")
        if self.dislikes:
            bits.append(f"tumhe {format_hinglish_list(self.dislikes, max_items=3)} pasand nahi")
        if self.people:
            rel_txt = ", ".join(f"{rel} {nm}" for rel, nm in self.people.items())
            bits.append(f"close people mein {rel_txt} hain")
        for fct in self.facts:
            bits.append(fct)
        return bits

    def summary_hinglish(self, *, max_items: int = 3, for_prompt: bool = False) -> str:
        return format_hinglish_list(self.fact_phrases(for_prompt=for_prompt), max_items=max_items)

    def apply_local_rules(self, text: str) -> tuple[bool, list[str]]:
        """Extract Hinglish/English facts safely; reject negations, questions, stopwords, and >40-char captures."""
        clean = sanitize_for_memory(text)
        if not clean:
            return (False, [])

        low = clean.lower().strip()
        if "?" in low or low.startswith(
            ("kya ", "what ", "what's ", "whats ", "when ", "where ", "who ", "who's ", "how ", "why ", "tumhara ", "tera ", "apna ", "aapka ", "your ")
        ):
            return (False, [])

        changed = False
        notes: list[str] = []

        rem_m = _RE_REMEMBER_CMD.match(clean)
        explicit_fact = ""
        target_text = clean
        if rem_m:
            explicit_fact = sanitize_for_memory(rem_m.group(1)).strip(" .!?,")
            if not explicit_fact or "?" in explicit_fact:
                return (False, [])
            target_text = explicit_fact

        # 1. Relationships
        for pat in _RE_RELATION:
            m = pat.search(target_text)
            if m:
                rel = m.group(1).strip().lower()
                nm = _clean_slot_value(m.group(2))
                if rel and nm:
                    if self.people.get(rel) != nm:
                        self.people[rel] = nm
                        changed = True
                        notes.append(f"{rel} {nm}")
                break

        # 2. User Name (guard negations + relationship phrases)
        if not _RE_NEG_NAME.search(target_text) and not re.search(
            r"\b(?:dost|friend|bhai|brother|behen|sister|papa|dad|mummy|mom)\s+k[ai]\s+naam\b",
            target_text,
            re.IGNORECASE,
        ):
            for pat in _RE_NAME:
                m = pat.search(target_text)
                if m:
                    raw_nm = m.group("nick") if "nick" in pat.groupindex and m.group("nick") else m.group(1)
                    nm = _clean_slot_value(raw_nm)
                    if nm and not re.search(r"\b(?:karta|karti|rehta|rehti|pasand)\b", nm, re.IGNORECASE):
                        if self.user_name != nm:
                            self.user_name = nm
                            changed = True
                            notes.append(f"name={nm}")
                        break

        # 3. Dislikes FIRST (so "mujhe X pasand nahi" never lands in likes)
        has_dislike_match = False
        for pat in _RE_DISLIKE:
            m = pat.search(target_text)
            if m:
                val = _clean_slot_value(m.group(1))
                if val:
                    has_dislike_match = True
                    self._remove_ci(self.likes, val)
                    if self._dedupe_append(self.dislikes, val):
                        changed = True
                        notes.append(f"dislike={val}")
                break

        # 4. Likes (never run on explicit pasand nahi / hate / don't like)
        if not has_dislike_match and not re.search(r"\b(?:pasand\s+nahi[n]?|don't\s+like|do\s+not\s+like|hate|dislike)\b", target_text, re.IGNORECASE):
            for pat in _RE_LIKE:
                m = pat.search(target_text)
                if m:
                    val = _clean_slot_value(m.group(1))
                    if val and val.lower() not in ("you", "u"):
                        self._remove_ci(self.dislikes, val)
                        if self._dedupe_append(self.likes, val):
                            changed = True
                            notes.append(f"like={val}")
                    break

        # 5. Location
        if not _RE_NEG_LOC.search(target_text):
            for pat in _RE_LOCATION:
                m = pat.search(target_text)
                if m:
                    val = _clean_slot_value(m.group(1))
                    if val and val.lower() != "yahan":
                        if self.location != val:
                            self.location = val
                            changed = True
                            notes.append(f"location={val}")
                    break

        # 6. Birthday
        if not _RE_NEG_BDAY.search(target_text):
            for pat in _RE_BIRTHDAY:
                m = pat.search(target_text)
                if m:
                    val = _clean_slot_value(m.group(1))
                    if val:
                        if self.birthday != val:
                            self.birthday = val
                            changed = True
                            notes.append(f"birthday={val}")
                    break

        # 7. Occupation / Study
        if not _RE_NEG_WORK.search(target_text):
            for pat in _RE_OCCUPATION:
                m = pat.search(target_text)
                if m:
                    val = _clean_slot_value(m.group(1))
                    if val and val.lower() not in ("baat", "wait", "timepass"):
                        if self.occupation != val:
                            self.occupation = val
                            changed = True
                            notes.append(f"occupation={val}")
                    break

        # Explicit "yaad rakhna <fact>" custom item
        if rem_m and explicit_fact and not changed:
            fact_val = _clean_slot_value(explicit_fact, max_len=100)
            if fact_val and self._dedupe_append(self.facts, fact_val):
                changed = True
                notes.append(f"fact={fact_val}")

        return (changed, notes)

    def forget_closest(self, query: str) -> str | None:
        """Remove closest matching fact/item across slots and return removed description if any."""
        q = sanitize_for_memory(query).strip(" .!?,")
        if not q:
            return None
        q_low = q.lower()
        q_toks = {t for t in re.findall(r"[^\s\W_]+", q_low, flags=re.UNICODE) if t not in _STOP_WORDS}

        candidates: list[tuple[float, str, str, str]] = []
        if self.user_name:
            candidates.append((self._sim(q_low, q_toks, f"name naam {self.user_name}"), "user_name", "", self.user_name))
        if self.location:
            candidates.append((self._sim(q_low, q_toks, f"location city jagah {self.location}"), "location", "", self.location))
        if self.birthday:
            candidates.append((self._sim(q_low, q_toks, f"birthday bday janamdin {self.birthday}"), "birthday", "", self.birthday))
        if self.occupation:
            candidates.append((self._sim(q_low, q_toks, f"occupation work study kaam padhai {self.occupation}"), "occupation", "", self.occupation))
        for item in self.likes:
            candidates.append((self._sim(q_low, q_toks, item), "likes", item, item))
        for item in self.dislikes:
            candidates.append((self._sim(q_low, q_toks, item), "dislikes", item, item))
        for rel, nm in self.people.items():
            candidates.append((self._sim(q_low, q_toks, f"{rel} {nm}"), "people", rel, f"{rel} {nm}"))
        for fct in self.facts:
            candidates.append((self._sim(q_low, q_toks, fct), "facts", fct, fct))

        if not candidates:
            return None
        candidates.sort(key=lambda c: c[0], reverse=True)
        best_score, slot, key, label = candidates[0]
        if best_score <= 0.0:
            return None

        if slot == "user_name":
            self.user_name = ""
        elif slot == "location":
            self.location = ""
        elif slot == "birthday":
            self.birthday = ""
        elif slot == "occupation":
            self.occupation = ""
        elif slot == "likes":
            self._remove_ci(self.likes, key)
        elif slot == "dislikes":
            self._remove_ci(self.dislikes, key)
        elif slot == "people":
            self.people.pop(key, None)
        elif slot == "facts":
            self._remove_ci(self.facts, key)
        return label

    @staticmethod
    def _sim(q_low: str, q_toks: set[str], cand: str) -> float:
        c_low = cand.lower()
        if not c_low:
            return 0.0
        if q_low in c_low or c_low in q_low:
            return 2.0 + len(q_low) / max(1, len(c_low))
        c_toks = {t for t in re.findall(r"[^\s\W_]+", c_low, flags=re.UNICODE) if t not in _STOP_WORDS}
        if not q_toks or not c_toks:
            return 0.0
        overlap = len(q_toks & c_toks)
        return overlap / float(max(len(q_toks), len(c_toks)))


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            if tmp.exists():
                tmp.unlink()
        except Exception:
            pass
        raise


def _parse_version_tuple(ver_str: str) -> tuple[int, int, int]:
    parts = [int(p) for p in re.findall(r"\d+", ver_str)[:3]]
    while len(parts) < 3:
        parts.append(0)
    return (parts[0], parts[1], parts[2])


def _extract_query_terms(query: str) -> list[str]:
    tokens = re.findall(r"[^\s\W_]+", query or "", flags=re.UNICODE)
    content = [t for t in tokens if t.lower() not in _STOP_WORDS and len(t) >= 2]
    if not content:
        content = [t for t in tokens if len(t) >= 2]
    deduped: list[str] = []
    seen: set[str] = set()
    for t in content:
        tl = t.lower()
        if tl not in seen:
            seen.add(tl)
            deduped.append(t)
    return deduped[:6]


class LongTermMemory:
    """Offline-first shared user_profile.md + per-character relationship notes + SQLite FTS5 turn store."""

    SCHEMA_VERSION = "1"

    def __init__(
        self,
        db_path: Path | None = None,
        *,
        memory_dir: Path | None = None,
        enabled: bool = True,
        smart_memory_online: bool = False,
        llm_client: Any = None,
        smart_online_fn: Callable[[], bool] | None = None,
        clock_fn: Callable[[], float] | None = None,
        use_thread_pool: bool = True,
        sqlite_version_override: tuple[int, int, int] | None = None,
    ) -> None:
        from jimmy_desktop.config import AppPaths

        paths = AppPaths.from_root() if (db_path is None or memory_dir is None) else None
        self.db_path = Path(db_path) if db_path is not None else paths.memory_db  # type: ignore[union-attr]
        self.memory_dir = Path(memory_dir) if memory_dir is not None else paths.memory_dir  # type: ignore[union-attr]
        self.enabled = bool(enabled)
        self.smart_memory_online = bool(smart_memory_online)
        self.llm_client = llm_client
        self._smart_online_fn = smart_online_fn or (lambda: self.smart_memory_online)
        self._clock = clock_fn or time.time
        self._use_thread_pool = bool(use_thread_pool)
        self._sqlite_version_override = sqlite_version_override

        self._db_lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        self._fts_tokenizer: str = "unicode61"
        self._sqlite_version_str: str = ""
        self._logged_init = False

        self._queue_lock = threading.Lock()
        self._pending_jobs: deque[Callable[[], None]] = deque()
        self._worker_active = False
        self._worker_idle = threading.Event()
        self._worker_idle.set()

        self._profile_cache: CoreMemoryData | None = None
        self._notes_cache: dict[str, CharacterNotesData] = {}
        self._session_turns: dict[str, deque[tuple[str, str, float]]] = {}
        self._turns_since_extract: dict[str, int] = {}
        self._last_extract_ts: dict[str, float] = {}
        self._extract_inflight: set[str] = set()
        self._last_checkpoint_ts: float = float(self._clock())
        self._migrated: bool = False

        self.migrate_legacy_character_memories()
        self.sanitize_corrupted_entries()
        self.ensure_default_profile()
        self.prune_ephemeral_chat_rows()

    @property
    def fts_tokenizer(self) -> str:
        self._ensure_conn()
        return self._fts_tokenizer

    @property
    def sqlite_version_str(self) -> str:
        self._ensure_conn()
        return self._sqlite_version_str

    def _ensure_conn(self) -> "sqlite3.Connection":
        with self._db_lock:
            if self._conn is not None:
                return self._conn

            import sqlite3

            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA busy_timeout=3000")
            conn.execute("PRAGMA temp_store=MEMORY")

            ver_str = (
                ".".join(str(x) for x in self._sqlite_version_override)
                if self._sqlite_version_override is not None
                else sqlite3.sqlite_version
            )
            self._sqlite_version_str = ver_str
            ver = self._sqlite_version_override or _parse_version_tuple(sqlite3.sqlite_version)
            desired_tok = "trigram" if ver >= (3, 34, 0) else "unicode61"

            with conn:
                conn.execute("CREATE TABLE IF NOT EXISTS schema_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS turns ("
                    "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                    "ts REAL NOT NULL, "
                    "character TEXT NOT NULL, "
                    "role TEXT NOT NULL, "
                    "text TEXT NOT NULL"
                    ")"
                )
                conn.execute("CREATE INDEX IF NOT EXISTS idx_turns_char_ts ON turns(character, ts)")

                row = conn.execute("SELECT value FROM schema_meta WHERE key = 'fts_tokenizer'").fetchone()
                existing_tok = str(row[0]) if row else ""
                if existing_tok and existing_tok != desired_tok:
                    conn.execute("DROP TRIGGER IF EXISTS turns_ai")
                    conn.execute("DROP TRIGGER IF EXISTS turns_ad")
                    conn.execute("DROP TRIGGER IF EXISTS turns_au")
                    conn.execute("DROP TABLE IF EXISTS turns_fts")

                chosen_tok = desired_tok
                try:
                    conn.execute(
                        f"CREATE VIRTUAL TABLE IF NOT EXISTS turns_fts USING fts5("
                        f"text, character UNINDEXED, role UNINDEXED, "
                        f"content='turns', content_rowid='id', tokenize='{chosen_tok}'"
                        f")"
                    )
                except Exception:
                    chosen_tok = "unicode61"
                    conn.execute(
                        "CREATE VIRTUAL TABLE IF NOT EXISTS turns_fts USING fts5("
                        "text, character UNINDEXED, role UNINDEXED, "
                        "content='turns', content_rowid='id', tokenize='unicode61')"
                    )

                conn.execute(
                    "CREATE TRIGGER IF NOT EXISTS turns_ai AFTER INSERT ON turns BEGIN "
                    "INSERT INTO turns_fts(rowid, text, character, role) VALUES (new.id, new.text, new.character, new.role); "
                    "END;"
                )
                conn.execute(
                    "CREATE TRIGGER IF NOT EXISTS turns_ad AFTER DELETE ON turns BEGIN "
                    "INSERT INTO turns_fts(turns_fts, rowid, text, character, role) VALUES('delete', old.id, old.text, old.character, old.role); "
                    "END;"
                )
                conn.execute(
                    "CREATE TRIGGER IF NOT EXISTS turns_au AFTER UPDATE ON turns BEGIN "
                    "INSERT INTO turns_fts(turns_fts, rowid, text, character, role) VALUES('delete', old.id, old.text, old.character, old.role); "
                    "INSERT INTO turns_fts(rowid, text, character, role) VALUES (new.id, new.text, new.character, new.role); "
                    "END;"
                )
                conn.execute(
                    "INSERT OR REPLACE INTO schema_meta(key, value) VALUES ('schema_version', ?)",
                    (self.SCHEMA_VERSION,),
                )
                conn.execute(
                    "INSERT OR REPLACE INTO schema_meta(key, value) VALUES ('fts_tokenizer', ?)",
                    (chosen_tok,),
                )

            self._fts_tokenizer = chosen_tok
            self._conn = conn
            if not self._logged_init:
                self._logged_init = True
                log.debug(
                    "SQLite long-term memory initialized: sqlite=%s fts5_tokenizer=%s db=%s profile=%s",
                    self._sqlite_version_str,
                    self._fts_tokenizer,
                    self.db_path,
                    self.user_profile_path(),
                )
            return conn

    def _enqueue(self, fn: Callable[[], None]) -> None:
        if not self._use_thread_pool:
            fn()
            return
        from PySide6.QtCore import QRunnable, QThreadPool

        parent = self

        class _SerialWorker(QRunnable):
            def run(self) -> None:
                while True:
                    with parent._queue_lock:
                        if not parent._pending_jobs:
                            parent._worker_active = False
                            parent._worker_idle.set()
                            return
                        job = parent._pending_jobs.popleft()
                    try:
                        job()
                    except Exception:
                        pass

        with self._queue_lock:
            self._pending_jobs.append(fn)
            if self._worker_active:
                return
            self._worker_active = True
            self._worker_idle.clear()
        QThreadPool.globalInstance().start(_SerialWorker())

    def wait_idle(self, timeout_sec: float = 3.0) -> bool:
        return self._worker_idle.wait(timeout=max(0.05, float(timeout_sec)))

    def wal_checkpoint(self, mode: str = "TRUNCATE") -> bool:
        """Execute PRAGMA wal_checkpoint(<mode>) cleanly if DB connection is open."""
        m = mode.strip().upper()
        if m not in ("PASSIVE", "FULL", "RESTART", "TRUNCATE"):
            m = "TRUNCATE"
        with self._db_lock:
            if self._conn is None:
                return False
            try:
                self._conn.execute(f"PRAGMA wal_checkpoint({m})")
                self._last_checkpoint_ts = float(self._clock())
                return True
            except Exception:
                return False

    def maybe_checkpoint(self, now_ts: float | None = None) -> bool:
        """Checkpoint WAL at most every 5 minutes (300 s)."""
        cur = float(now_ts if now_ts is not None else self._clock())
        if (cur - self._last_checkpoint_ts) < WAL_CHECKPOINT_INTERVAL_SEC:
            return False
        return self.wal_checkpoint("TRUNCATE")

    def close(self) -> None:
        """Drain pending turn writes, checkpoint WAL (TRUNCATE), and close the SQLite connection."""
        self.wait_idle(timeout_sec=4.0)
        with self._db_lock:
            if self._conn is not None:
                try:
                    self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                except Exception:
                    pass
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None

    # ------------------------------------------------------------------
    # Paths, Caching, and Legacy Core Memory Migration
    # ------------------------------------------------------------------

    def user_profile_path(self) -> Path:
        return self.memory_dir / USER_PROFILE_FILENAME

    def core_memory_path(self, character: str = "") -> Path:
        """Return shared user_profile.md when character omitted, else per-character relationship notes path."""
        if not character:
            return self.user_profile_path()
        return self.memory_dir / f"{_safe_char_slug(character)}.md"

    def invalidate_cache(self, character: str | None = None) -> None:
        """Invalidate profile and per-character notes caches (e.g. on character switch or external edit)."""
        self._profile_cache = None
        if character is None:
            self._notes_cache.clear()
        else:
            self._notes_cache.pop(_safe_char_slug(character), None)

    def migrate_legacy_character_memories(self) -> int:
        """Idempotently migrate user facts from legacy <char>.md files into shared user_profile.md with .bak."""
        if not self.memory_dir.exists():
            self._migrated = True
            return 0

        profile = self._read_user_profile_uncached()
        profile_changed = False
        migrated_files = 0

        for md_file in sorted(self.memory_dir.glob("*.md")):
            if md_file.name == USER_PROFILE_FILENAME:
                continue
            try:
                raw_txt = md_file.read_text(encoding="utf-8")
            except Exception:
                continue
            low_txt = raw_txt.lower()
            has_legacy_user_data = any(pref in low_txt for pref in _LEGACY_USER_PREFIXES)
            if not has_legacy_user_data:
                continue

            bak_path = md_file.with_name(f"{md_file.name}.bak")
            if not bak_path.exists():
                _atomic_write_text(bak_path, raw_txt)

            legacy_core = CoreMemoryData.parse_markdown(raw_txt)
            if profile.merge_from(legacy_core):
                profile_changed = True

            notes = CharacterNotesData.parse_markdown(raw_txt)
            slug = md_file.stem
            _atomic_write_text(md_file, notes.render_markdown(slug, max_chars=MAX_CHARACTER_MEMORY_CHARS))
            migrated_files += 1

        if profile_changed:
            self.save_user_profile(profile)
        if migrated_files:
            self.invalidate_cache()
        self._migrated = True
        return migrated_files

    def _read_user_profile_uncached(self) -> CoreMemoryData:
        p = self.user_profile_path()
        if p.exists():
            try:
                return CoreMemoryData.parse_markdown(p.read_text(encoding="utf-8"))
            except Exception:
                pass
        return CoreMemoryData()

    def load_user_profile(self, *, character_for_log: str = "") -> CoreMemoryData:
        """Load shared user_profile.md (logged at DEBUG with file/DB paths)."""
        log.debug(
            "memory lookup: profile=%s db=%s char=%s",
            self.user_profile_path(),
            self.db_path,
            character_for_log or "*",
        )
        if self._profile_cache is not None:
            return self._profile_cache
        data = self._read_user_profile_uncached()
        self._profile_cache = data
        return data

    def save_user_profile(self, data: CoreMemoryData) -> Path:
        """Synchronously persist shared user_profile.md (atomic temp + os.replace, <= 1,500 chars)."""
        self._profile_cache = data
        path = self.user_profile_path()
        rendered = data.render_markdown("User Profile", max_chars=MAX_USER_PROFILE_CHARS)
        _atomic_write_text(path, rendered)
        return path

    def load_character_notes(self, character: str) -> CharacterNotesData:
        slug = _safe_char_slug(character)
        path = self.memory_dir / f"{slug}.md"
        log.debug("memory lookup: notes=%s profile=%s db=%s", path, self.user_profile_path(), self.db_path)
        cached = self._notes_cache.get(slug)
        if cached is not None:
            return cached
        if path.exists():
            try:
                notes = CharacterNotesData.parse_markdown(path.read_text(encoding="utf-8"))
                self._notes_cache[slug] = notes
                return notes
            except Exception:
                pass
        notes = CharacterNotesData()
        self._notes_cache[slug] = notes
        return notes

    def save_character_notes(self, character: str, notes: CharacterNotesData, *, char_display: str | None = None) -> Path:
        slug = _safe_char_slug(character)
        self._notes_cache[slug] = notes
        path = self.memory_dir / f"{slug}.md"
        rendered = notes.render_markdown(char_display or slug, max_chars=MAX_CHARACTER_MEMORY_CHARS)
        _atomic_write_text(path, rendered)
        return path

    # Backward-compatible aliases routed to shared user_profile.md
    def load_core_memory(self, character: str = "") -> CoreMemoryData:
        return self.load_user_profile(character_for_log=character)

    def save_core_memory(self, character: str, data: CoreMemoryData, *, char_display: str | None = None) -> Path:
        return self.save_user_profile(data)

    def read_core_memory_text(self, character: str = "") -> str:
        """Read combined editable text or shared user_profile.md."""
        p = self.user_profile_path()
        if p.exists():
            try:
                return p.read_text(encoding="utf-8")[:MAX_USER_PROFILE_CHARS]
            except Exception:
                pass
        return self.load_user_profile(character_for_log=character).render_markdown(max_chars=MAX_USER_PROFILE_CHARS)

    def write_core_memory_text(self, character: str, raw_md: str) -> Path:
        parsed = CoreMemoryData.parse_markdown(raw_md)
        return self.save_user_profile(parsed)

    def read_character_notes_text(self, character: str) -> str:
        slug = _safe_char_slug(character)
        p = self.memory_dir / f"{slug}.md"
        if p.exists():
            try:
                return p.read_text(encoding="utf-8")[:MAX_CHARACTER_MEMORY_CHARS]
            except Exception:
                pass
        return self.load_character_notes(slug).render_markdown(character or slug, max_chars=MAX_CHARACTER_MEMORY_CHARS)

    def write_character_notes_text(self, character: str, raw_md: str) -> Path:
        parsed = CharacterNotesData.parse_markdown(raw_md)
        return self.save_character_notes(character, parsed)

    def get_user_name(self, character: str = "") -> str:
        return self.load_user_profile(character_for_log=character).user_name

    def ensure_default_profile(self) -> Path:
        """Create a clean generic blank user_profile.md on a fresh PC without touching existing user data."""
        p = self.user_profile_path()
        if not p.exists():
            _atomic_write_text(p, "# User Profile\n")
        return p

    def sanitize_corrupted_entries(self) -> int:
        """One-time startup hygiene: remove proven corrupted lines (e.g. '- Birthday: yaad kar lo') while preserving all valid facts."""
        p = self.user_profile_path()
        if not p.exists():
            return 0
        try:
            raw = p.read_text(encoding="utf-8")
        except Exception:
            return 0
        profile = CoreMemoryData.parse_markdown(raw)
        removed = 0
        if profile.birthday and is_garbage_memory_value(profile.birthday):
            profile.birthday = ""
            removed += 1
        if profile.user_name and is_garbage_memory_value(profile.user_name):
            profile.user_name = ""
            removed += 1
        if profile.location and is_garbage_memory_value(profile.location):
            profile.location = ""
            removed += 1
        if profile.occupation and is_garbage_memory_value(profile.occupation):
            profile.occupation = ""
            removed += 1
        clean_likes = [x for x in profile.likes if not is_garbage_memory_value(x)]
        if len(clean_likes) != len(profile.likes):
            removed += len(profile.likes) - len(clean_likes)
            profile.likes = clean_likes
        clean_dislikes = [x for x in profile.dislikes if not is_garbage_memory_value(x)]
        if len(clean_dislikes) != len(profile.dislikes):
            removed += len(profile.dislikes) - len(clean_dislikes)
            profile.dislikes = clean_dislikes
        clean_facts = []
        for f in profile.facts:
            val_part = f.split(":", 1)[1].strip() if ":" in f else f
            if is_garbage_memory_value(f) or is_garbage_memory_value(val_part):
                removed += 1
            else:
                clean_facts.append(f)
        profile.facts = clean_facts
        if removed > 0:
            self.save_user_profile(profile)
            self.invalidate_cache()
        return removed

    def save_memory_fact(
        self,
        character: str,
        key: str,
        value: str,
        *,
        category: str = "profile",
    ) -> tuple[bool, str]:
        """Validate and upsert a verified personal fact into BOTH user_profile.md AND SQLite turns."""
        if not self.enabled:
            return False, "Memory disabled."
        k_clean = sanitize_for_memory(key or "").strip(" \t\r\n:-")
        v_clean = sanitize_for_memory(value or "").strip(" \t\r\n:-")
        if not k_clean or not v_clean or is_garbage_memory_value(v_clean) or is_garbage_memory_value(k_clean):
            return False, "Invalid or placeholder memory value rejected."
        if len(v_clean) > 120:
            v_clean = v_clean[:120].strip()

        slug = _safe_char_slug(character)
        profile = self.load_user_profile(character_for_log=slug)
        k_low = k_clean.lower()
        display_key = k_clean.title()

        if k_low in ("user name", "name", "naam"):
            profile.user_name = v_clean[:MAX_CAPTURED_VALUE_LEN].strip()
            display_key = "User name"
        elif k_low in ("birthday", "bday", "birth date", "birthdate", "date of birth", "dob", "janamdin"):
            profile.birthday = v_clean[:MAX_CAPTURED_VALUE_LEN].strip()
            display_key = "Birthday"
        elif k_low in ("location", "city", "home", "hometown", "address"):
            profile.location = v_clean[:MAX_CAPTURED_VALUE_LEN].strip()
            display_key = "Location"
        elif k_low in ("occupation", "work", "job", "profession", "study", "role"):
            profile.occupation = v_clean[:MAX_CAPTURED_VALUE_LEN].strip()
            display_key = "Occupation"
        elif k_low in ("like", "likes", "favorite", "favourite", "hobby", "hobbies", "preference"):
            profile._remove_ci(profile.dislikes, v_clean)
            profile._dedupe_append(profile.likes, v_clean[:MAX_CAPTURED_VALUE_LEN].strip())
            display_key = "Likes"
        elif k_low in ("dislike", "dislikes", "hate"):
            profile._remove_ci(profile.likes, v_clean)
            profile._dedupe_append(profile.dislikes, v_clean[:MAX_CAPTURED_VALUE_LEN].strip())
            display_key = "Dislikes"
        else:
            fact_entry = f"{display_key}: {v_clean}"
            prefix_low = f"{display_key.lower()}:"
            profile.facts = [f for f in profile.facts if not f.lower().startswith(prefix_low)]
            profile._dedupe_append(profile.facts, fact_entry)

        self.save_user_profile(profile)

        # Also persist into SQLite turns table so Studio Memories tab displays it immediately!
        mem_text = f"{display_key}: {v_clean}"
        now_ts = float(self._clock())
        conn = self._ensure_conn()
        with self._db_lock:
            existing = conn.execute(
                "SELECT id FROM turns WHERE character = ? AND role = ? AND lower(text) = lower(?) LIMIT 1",
                (slug, "memory", mem_text),
            ).fetchone()
            if existing is None:
                with conn:
                    conn.execute(
                        "INSERT INTO turns(ts, character, role, text) VALUES (?, ?, ?, ?)",
                        (now_ts, slug, "memory", mem_text),
                    )
        return True, mem_text

    def recent_turns(self, character: str, *, limit: int = 50) -> list[dict[str, str]]:
        """Return ONLY persisted durable facts (role in fact/memory/profile) for Studio Memories tab."""
        from datetime import datetime as _dt

        slug = _safe_char_slug(character)
        conn = self._ensure_conn()
        with self._db_lock:
            rows = conn.execute(
                "SELECT role, text, ts FROM turns "
                "WHERE character = ? AND role IN ('fact', 'memory', 'profile') "
                "ORDER BY id DESC LIMIT ?",
                (slug, max(1, int(limit))),
            ).fetchall()
        out: list[dict[str, str]] = []
        for role, text, ts in rows:
            try:
                created = _dt.fromtimestamp(float(ts)).strftime("%Y-%m-%d %H:%M:%S")
            except Exception:
                created = ""
            out.append({"role": str(role), "content": str(text), "created_at": created})
        return out

    def prune_ephemeral_chat_rows(self) -> int:
        """One-time safe hygiene: remove raw user/assistant chatter from memory.sqlite while preserving all saved facts."""
        if not self.db_path.exists():
            return 0
        try:
            conn = self._ensure_conn()
            with self._db_lock:
                with conn:
                    cur = conn.execute("DELETE FROM turns WHERE role IN ('user', 'assistant')")
                    return int(cur.rowcount or 0)
        except Exception:
            return 0

    def session_buffer(self, character: str) -> list[tuple[str, str]]:
        """Return active in-memory session turns (max 12, never persisted to memory.sqlite)."""
        slug = _safe_char_slug(character)
        buf = self._session_turns.get(slug)
        return [(r, t) for r, t, _ts in buf] if buf else []

    def end_session(self, character: str | None = None) -> int:
        """Clear in-memory session chat buffer immediately on session end (zero RAM buildup)."""
        if character is None:
            cleared = sum(len(b) for b in self._session_turns.values())
            self._session_turns.clear()
            return cleared
        slug = _safe_char_slug(character)
        buf = self._session_turns.pop(slug, None)
        return len(buf) if buf else 0

    # ------------------------------------------------------------------
    # Synchronous Profile Extraction + Queued SQLite Turn Persistence
    # ------------------------------------------------------------------

    def record_turn(
        self,
        character: str,
        role: str,
        text: str,
        *,
        ts: float | None = None,
        extract_facts: bool = True,
    ) -> int:
        """Synchronously update shared user_profile.md on local matches and insert sanitized turn into SQLite."""
        if not self.enabled:
            return 0
        safe_text = sanitize_for_memory(text)
        if not safe_text:
            return 0
        slug = _safe_char_slug(character)
        norm_role = (role or "user").strip().lower()
        now_ts = float(ts if ts is not None else self._clock())

        if extract_facts and norm_role == "user":
            if not _RE_FORGET_CMD.match(safe_text) and not _RE_RECALL_CMD.search(safe_text):
                profile = self.load_user_profile(character_for_log=slug)
                changed, _notes = profile.apply_local_rules(safe_text)
                if changed:
                    self.save_user_profile(profile)

        # Keep raw user/assistant chatter ONLY in the bounded 12-turn in-memory session buffer (never flood memory.sqlite)
        if norm_role in ("user", "assistant"):
            buf = self._session_turns.get(slug)
            if buf is None:
                buf = deque(maxlen=12)
                self._session_turns[slug] = buf
            buf.append((norm_role, safe_text, now_ts))
            if extract_facts and norm_role == "user":
                self._maybe_schedule_online_extract(slug, now_ts)
            return 0

        conn = self._ensure_conn()
        with self._db_lock:
            with conn:
                cur = conn.execute(
                    "INSERT INTO turns(ts, character, role, text) VALUES (?, ?, ?, ?)",
                    (now_ts, slug, norm_role, safe_text),
                )
                row_id = int(cur.lastrowid or 0)

        self.maybe_checkpoint(now_ts)
        return row_id

    def record_turn_async(
        self,
        character: str,
        role: str,
        text: str,
        *,
        ts: float | None = None,
        extract_facts: bool = True,
    ) -> None:
        """Write extracted user_profile.md synchronously NOW; queue only SQLite turn insert onto worker."""
        if not self.enabled:
            return
        safe_text = sanitize_for_memory(text)
        if not safe_text:
            return
        slug = _safe_char_slug(character)
        norm_role = (role or "user").strip().lower()
        now_ts = float(ts if ts is not None else self._clock())

        if extract_facts and norm_role == "user":
            if not _RE_FORGET_CMD.match(safe_text) and not _RE_RECALL_CMD.search(safe_text):
                profile = self.load_user_profile(character_for_log=slug)
                changed, _notes = profile.apply_local_rules(safe_text)
                if changed:
                    # Synchronous atomic write (<1.5KB) prevents quit-loss of profile facts
                    self.save_user_profile(profile)

        # Keep raw user/assistant chatter ONLY in the bounded 12-turn in-memory session buffer (never flood memory.sqlite)
        if norm_role in ("user", "assistant"):
            buf = self._session_turns.get(slug)
            if buf is None:
                buf = deque(maxlen=12)
                self._session_turns[slug] = buf
            buf.append((norm_role, safe_text, now_ts))
            return

        def _insert_only() -> None:
            conn = self._ensure_conn()
            with self._db_lock:
                with conn:
                    conn.execute(
                        "INSERT INTO turns(ts, character, role, text) VALUES (?, ?, ?, ?)",
                        (now_ts, slug, norm_role, safe_text),
                    )
            if (now_ts - self._last_checkpoint_ts) >= WAL_CHECKPOINT_INTERVAL_SEC:
                self.wal_checkpoint("TRUNCATE")

        self._enqueue(_insert_only)

    def handle_explicit_command(self, character: str, raw_text: str) -> str | None:
        """Handle explicit offline memory commands on shared user_profile.md."""
        if not self.enabled:
            return None
        clean = sanitize_for_memory(raw_text)
        if not clean:
            return None
        slug = _safe_char_slug(character)

        if _RE_RECALL_CMD.search(clean):
            profile = self.load_user_profile(character_for_log=slug)
            summary = profile.summary_hinglish(max_items=3)
            if not summary:
                return "Abhi mujhe tumhare baare mein kuch khaas yaad nahi — apna naam ya pasand batao!"
            return f"Mujhe yaad hai ki {summary}."

        m_forget = _RE_FORGET_CMD.match(clean)
        if m_forget:
            target = m_forget.group(1)
            profile = self.load_user_profile(character_for_log=slug)
            removed = profile.forget_closest(target)
            if removed:
                self.save_user_profile(profile)
                return f"Theek hai, main '{removed}' bhool gayi!"
            return "Is naam ka koi saved fact nahi mila jo bhoolna ho."

        m_rem = _RE_REMEMBER_CMD.match(clean)
        if m_rem:
            profile = self.load_user_profile(character_for_log=slug)
            changed, _notes = profile.apply_local_rules(clean)
            if changed:
                self.save_user_profile(profile)
                return "Yaad rakh liya! User profile update ho gaya hai."
            return "Ismein koi valid fact samajh nahi aaya — thoda saaf likho please!"

        return None

    # ------------------------------------------------------------------
    # FTS5 Search & Context Injection (<= 400 chars, <= 5 ms target)
    # ------------------------------------------------------------------

    def fts_search(self, character: str, query: str, *, limit: int = 3) -> list[tuple[str, str]]:
        """Return top FTS5 snippets as (role, text) using trigram or unicode61 (+ short-token fallback)."""
        if not self.enabled:
            return []
        slug = _safe_char_slug(character)
        terms = _extract_query_terms(query)
        if not terms:
            return []

        conn = self._ensure_conn()
        log.debug("memory fts_search: db=%s char=%s tokenizer=%s", self.db_path, slug, self._fts_tokenizer)
        with self._db_lock:
            rows: list[tuple[str, str]] = []
            tok_mode = self._fts_tokenizer
            fts_terms = [t for t in terms if len(t) >= 3] if tok_mode == "trigram" else list(terms)
            if fts_terms:
                match_expr = " OR ".join(f'"{t.replace(chr(34), "")}"' for t in fts_terms)
                try:
                    raw = conn.execute(
                        "SELECT t.role, t.text FROM turns_fts f "
                        "JOIN turns t ON t.id = f.rowid "
                        "WHERE turns_fts MATCH ? AND t.character = ? "
                        "ORDER BY bm25(turns_fts), t.id DESC LIMIT ?",
                        (match_expr, slug, int(limit)),
                    ).fetchall()
                    rows = [(str(r[0]), str(r[1])) for r in raw]
                except Exception:
                    rows = []

            if len(rows) < limit:
                seen_txt = {r[1] for r in rows}
                for term in terms:
                    if len(rows) >= limit:
                        break
                    like = f"%{term}%"
                    fallback = conn.execute(
                        "SELECT role, text FROM turns WHERE character = ? AND text LIKE ? ORDER BY id DESC LIMIT ?",
                        (slug, like, int(limit)),
                    ).fetchall()
                    for r_role, r_txt in fallback:
                        txt_s = str(r_txt)
                        if txt_s not in seen_txt:
                            rows.append((str(r_role), txt_s))
                            seen_txt.add(txt_s)
                            if len(rows) >= limit:
                                break
            return rows[:limit]

    def build_prompt_context(
        self,
        character: str,
        query: str = "",
        *,
        max_chars: int = PROMPT_SNIPPETS_MAX_CHARS,
    ) -> str:
        """Build <= 400 char prompt snippet: shared user_profile + char relationship notes + top 3 FTS5 hits."""
        if not self.enabled:
            return ""
        slug = _safe_char_slug(character)
        profile = self.load_user_profile(character_for_log=slug)
        notes = self.load_character_notes(slug)
        summary = profile.summary_hinglish(max_items=4, for_prompt=True)
        snippets = self.fts_search(slug, query, limit=3) if query else []

        parts: list[str] = []
        if summary:
            parts.append(f"User: {summary}")
        if notes.notes:
            parts.append(f"Bond: {'; '.join(notes.notes[:2])}")
        if snippets:
            snip_txt = " | ".join(f"{r}: {txt[:80]}" for r, txt in snippets)
            parts.append(f"History: {snip_txt}")
        out = " | ".join(parts).strip()
        if len(out) > max_chars:
            out = out[: max(0, max_chars - 3)].rstrip() + "..."
        return out

    # ------------------------------------------------------------------
    # Maintenance: 90-day Prune + At-Most-Monthly VACUUM + Clear + Count
    # ------------------------------------------------------------------

    def turn_count(self, character: str | None = None) -> int:
        conn = self._ensure_conn()
        with self._db_lock:
            if character:
                slug = _safe_char_slug(character)
                row = conn.execute("SELECT COUNT(*) FROM turns WHERE character = ?", (slug,)).fetchone()
            else:
                row = conn.execute("SELECT COUNT(*) FROM turns").fetchone()
            return int(row[0]) if row else 0

    def schema_version(self) -> str:
        conn = self._ensure_conn()
        with self._db_lock:
            row = conn.execute("SELECT value FROM schema_meta WHERE key = 'schema_version'").fetchone()
            return str(row[0]) if row else "0"

    def clear_character_memory(self, character: str, *, clear_profile: bool = True) -> None:
        slug = _safe_char_slug(character)
        conn = self._ensure_conn()
        with self._db_lock:
            with conn:
                conn.execute("DELETE FROM turns WHERE character = ?", (slug,))
        self._notes_cache.pop(slug, None)
        notes_path = self.memory_dir / f"{slug}.md"
        if notes_path.exists():
            try:
                notes_path.unlink()
            except Exception:
                pass
        if clear_profile:
            self._profile_cache = None
            p = self.user_profile_path()
            if p.exists():
                try:
                    p.unlink()
                except Exception:
                    pass
        self.wal_checkpoint("TRUNCATE")

    def prune_old_turns(
        self,
        *,
        max_age_days: int = DEFAULT_PRUNE_DAYS,
        now_ts: float | None = None,
        allow_vacuum: bool = True,
    ) -> tuple[int, bool]:
        """Delete turns older than max_age_days and VACUUM at most once per 30 days."""
        cur_ts = float(now_ts if now_ts is not None else self._clock())
        cutoff = cur_ts - float(max(1, int(max_age_days))) * 86400.0
        conn = self._ensure_conn()
        vacuumed = False
        with self._db_lock:
            with conn:
                cur = conn.execute("DELETE FROM turns WHERE ts < ?", (cutoff,))
                deleted = int(cur.rowcount or 0)
            row = conn.execute("SELECT value FROM schema_meta WHERE key = 'last_vacuum_ts'").fetchone()
            last_vac = float(row[0]) if row and row[0] else 0.0
            if allow_vacuum and (last_vac <= 0.0 or (cur_ts - last_vac) >= VACUUM_MIN_INTERVAL_SEC):
                conn.execute("VACUUM")
                with conn:
                    conn.execute(
                        "INSERT OR REPLACE INTO schema_meta(key, value) VALUES ('last_vacuum_ts', ?)",
                        (str(cur_ts),),
                    )
                vacuumed = True
        return (deleted, vacuumed)

    def schedule_startup_maintenance(self) -> None:
        self._enqueue(lambda: self.prune_old_turns(max_age_days=DEFAULT_PRUNE_DAYS, allow_vacuum=True))

    # ------------------------------------------------------------------
    # Optional Online LLM Fact Extraction (Smart memory (online), default OFF)
    # ------------------------------------------------------------------

    def is_online_extract_due(self, character: str, *, now_ts: float | None = None) -> bool:
        if not self.enabled or not bool(self._smart_online_fn()):
            return False
        if self.llm_client is None:
            return False
        slug = _safe_char_slug(character)
        if slug in self._extract_inflight:
            return False
        turns_n = self._turns_since_extract.get(slug, 0)
        if turns_n < ONLINE_EXTRACT_MIN_TURNS:
            return False
        cur_ts = float(now_ts if now_ts is not None else self._clock())
        last_ts = self._last_extract_ts.get(slug, 0.0)
        if last_ts > 0.0 and (cur_ts - last_ts) < ONLINE_EXTRACT_MIN_INTERVAL_SEC:
            return False
        return True

    def _maybe_schedule_online_extract(self, slug: str, now_ts: float) -> None:
        self._turns_since_extract[slug] = self._turns_since_extract.get(slug, 0) + 1
        if not self.is_online_extract_due(slug, now_ts=now_ts):
            return
        self._extract_inflight.add(slug)
        self._enqueue(lambda: self.run_online_extract(slug, now_ts=now_ts))

    def run_online_extract(self, character: str, *, now_ts: float | None = None) -> bool:
        """Execute one non-streaming LLM JSON update against shared user_profile.md."""
        slug = _safe_char_slug(character)
        cur_ts = float(now_ts if now_ts is not None else self._clock())
        try:
            if not self.enabled or not bool(self._smart_online_fn()) or self.llm_client is None:
                return False
            from jimmy_desktop.brain.local_replies import all_providers_unavailable

            if all_providers_unavailable(self.llm_client):
                return False

            buf = self._session_turns.get(slug)
            if buf:
                recent = [(r, txt) for r, txt, _ts in list(buf)[-6:]]
            else:
                conn = self._ensure_conn()
                with self._db_lock:
                    rows = conn.execute(
                        "SELECT role, text FROM turns WHERE character = ? ORDER BY id DESC LIMIT 6",
                        (slug,),
                    ).fetchall()
                recent = list(reversed(rows))
            if not recent:
                return False
            recent_lines = "\n".join(f"{r}: {txt}" for r, txt in recent)
            profile = self.load_user_profile(character_for_log=slug)
            cur_summary = profile.summary_hinglish() or "(none)"

            prompt = (
                "Return STRICT JSON only: {\"add\": [\"short fact\"], \"remove\": [\"obsolete fact\"]}. "
                "Max 3 concise user facts (no secrets/passwords/API keys). "
                f"Existing memory: {cur_summary}\nRecent turns:\n{recent_lines}"
            )
            res = self.llm_client.chat(prompt)
            raw = strip_reasoning(getattr(res, "text", str(res)))
            m_json = re.search(r"\{.*\}", raw, re.DOTALL)
            if not m_json:
                return False
            obj = json.loads(m_json.group(0))
            if not isinstance(obj, dict):
                return False

            adds = obj.get("add", [])
            removes = obj.get("remove", [])
            if not isinstance(adds, list) or not isinstance(removes, list):
                return False

            changed = False
            for rem_item in removes:
                if isinstance(rem_item, str) and rem_item.strip():
                    if profile.forget_closest(rem_item):
                        changed = True
            for add_item in adds[:5]:
                if isinstance(add_item, str):
                    safe_item = sanitize_for_memory(add_item)[:110].strip()
                    if not safe_item or "[REDACTED]" in safe_item:
                        continue
                    slot_changed, _ = profile.apply_local_rules(safe_item)
                    if slot_changed:
                        changed = True
                    elif CoreMemoryData._dedupe_append(profile.facts, safe_item):
                        changed = True

            if changed:
                self.save_user_profile(profile)
            self._turns_since_extract[slug] = 0
            self._last_extract_ts[slug] = cur_ts
            return True
        except Exception:
            return False
        finally:
            self._extract_inflight.discard(slug)


__all__ = [
    "CharacterNotesData",
    "CoreMemoryData",
    "DEFAULT_PRUNE_DAYS",
    "LongTermMemory",
    "MAX_CAPTURED_VALUE_LEN",
    "MAX_CHARACTER_MEMORY_CHARS",
    "MAX_CORE_MEMORY_CHARS",
    "MAX_USER_PROFILE_CHARS",
    "ONLINE_EXTRACT_MIN_INTERVAL_SEC",
    "ONLINE_EXTRACT_MIN_TURNS",
    "PROMPT_SNIPPETS_MAX_CHARS",
    "USER_PROFILE_FILENAME",
    "VACUUM_MIN_INTERVAL_SEC",
    "WAL_CHECKPOINT_INTERVAL_SEC",
    "format_hinglish_list",
    "is_garbage_memory_value",
    "sanitize_for_memory",
]
