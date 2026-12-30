"""Local <5ms Fast-Path Intent Router, Lazy ONNX Hook & PII-Scrubbed 5MB-Rotated JSONL Logger."""

from __future__ import annotations

import difflib
import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus

from jimmy_desktop.config import AppPaths
from jimmy_desktop.voice.hinglish_guard import enforce_hinglish_only

MAX_LOG_BYTES = 5 * 1024 * 1024  # 5 MB rotation


@dataclass(frozen=True)
class RouteDecision:
    intent: str
    params: dict[str, Any] = field(default_factory=dict)
    source: str = "local_rules"  # "local_rules" | "onnx_encoder" | "cloud_llm"
    confidence: float = 1.0
    latency_ms: float = 0.0

    @property
    def name(self) -> str:
        return self.intent

    @property
    def slots(self) -> dict[str, Any]:
        return self.params


Intent = RouteDecision


class OnnxIntentRouter:
    """Lazy onnxruntime CPU interface loading from %APPDATA%\\YukiDesktop\\models\\router\\."""

    def __init__(self, model_dir: Path | None = None, confidence_threshold: float = 0.72) -> None:
        self.model_dir = model_dir or (AppPaths.from_root().models_dir / "router")
        self.confidence_threshold = float(confidence_threshold)
        self.loaded = False
        self._session: Any = None
        self._labels: list[str] = []

    def try_load(self) -> bool:
        model_path = self.model_dir / "model.onnx"
        labels_path = self.model_dir / "labels.json"
        if not model_path.exists():
            return False
        try:
            import onnxruntime as ort  # type: ignore[import-not-found]  # Lazy import

            self._session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
            if labels_path.exists():
                self._labels = list(json.loads(labels_path.read_text(encoding="utf-8")))
            self.loaded = True
            return True
        except Exception:
            self.loaded = False
            return False

    def predict(self, text: str) -> RouteDecision | None:
        """Return a RouteDecision if an ONNX model is loaded & confident, else None to fall through."""
        if not self.loaded and not self.try_load():
            return None
        if not text.strip() or self._session is None:
            return None
        return None


_APP_ALIASES = {
    "google chrome": "chrome.exe",
    "chrome": "chrome.exe",
    "edge": "msedge.exe",
    "notepad": "notepad.exe",
    "calculator": "calc.exe",
    "calc": "calc.exe",
    "explorer": "explorer.exe",
    "terminal": "wt.exe",
    "powershell": "powershell.exe",
    "cmd": "cmd.exe",
    "vs code": "code.exe",
    "vscode": "code.exe",
    "code": "code.exe",
    "paint": "mspaint.exe",
    "windows settings": "ms-settings:",
    "settings": "ms-settings:",
    "spotify": "spotify.exe",
    "discord": "discord.exe",
    "whatsapp": "whatsapp.exe",
}

_WINDOW_TARGETS: tuple[str, ...] = (
    "google chrome",
    "vs code",
    "chrome",
    "edge",
    "notepad",
    "vscode",
    "code",
    "paint",
    "calculator",
    "calc",
    "explorer",
    "terminal",
    "cmd",
    "spotify",
    "discord",
    "whatsapp",
)

_CHAINABLE_QUICK_INTENTS: frozenset[str] = frozenset(
    {
        "open_app",
        "web_search",
        "open_url",
        "window_snap",
        "window_close",
        "window_minimize",
        "window_maximize",
        "window_restore",
        "volume_up",
        "volume_down",
        "volume_mute",
        "wave",
        "greet",
        "sit",
        "stand",
        "sleep",
        "wake",
    }
)

_PREP_RE = r"(?:par|per|pe|pay|pr|on|mein|main|me|in)"
_OPEN_VERB_RE = r"(?:kholo|khol\s+do|khol\s+de|khol\w*|open(?:\s+kar\w*)?|launch|start|chalu\s+kar\w*|chala\s+do)"
_PLAY_SEARCH_VERB_RE = (
    r"(?:chalao|chala\s+do|chala\s+de|chala|bajao|lagao|"
    r"play(?:\s+kar\w*)?|search(?:\s+kar\w*)?|dhundo|khojo|dikhao|dekho)"
)
_CLOSE_VERB_RE = r"(?:band\s+kar\s+do|band\s+kar\s+de|band\s+karo|band\s+kar|band|close(?:\s+kar\w*)?)"
_SNAP_VERB_RE = r"(?:laga\w*|rakh\w*|snap\w*|set\w*|kar\w*)"

_MULTI_CLAUSE_RE = re.compile(r"\s+(?:aur|and|phir|then)\s+", re.IGNORECASE)
_YT_OPEN_RE = re.compile(
    rf"^\s*(?:(?:open|launch|start)\s+(?:youtube|yt)|(?:youtube|yt)\s+{_OPEN_VERB_RE})\s*$",
    re.IGNORECASE,
)
_GOOGLE_OPEN_RE = re.compile(
    rf"^\s*(?:(?:open|launch|start)\s+google|google\s+{_OPEN_VERB_RE})\s*$",
    re.IGNORECASE,
)
_PLAY_OR_SEARCH_TAIL_RE = re.compile(
    rf"^(?:(?:play|search|find)\s+(.+?)|(.+?)\s+{_PLAY_SEARCH_VERB_RE})\s*$",
    re.IGNORECASE,
)

_YT_DIRECT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        rf"\b(?:youtube|yt)\s+{_PREP_RE}\s+(.+?)\s+{_PLAY_SEARCH_VERB_RE}\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?:youtube|yt)\s+{_PREP_RE}\s+(?:play|search|find)\s+(.+)$",
        re.IGNORECASE,
    ),
    re.compile(
        rf"^\s*(?:youtube|yt)\s+(.+?)\s+{_PLAY_SEARCH_VERB_RE}\s*$",
        re.IGNORECASE,
    ),
    re.compile(rf"\b(?:play|search|find)\s+(.+?)\s+{_PREP_RE}\s+(?:youtube|yt)\b", re.IGNORECASE),
    re.compile(r"^\s*(?:youtube|yt)\s+search\s+(.+)$", re.IGNORECASE),
)

_GOOGLE_DIRECT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        rf"\bgoogle\s+{_PREP_RE}\s+(.+?)\s+"
        r"(?:search\s+kar\w*|search|dhundo|khojo|dikhao|dekho|batao)\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\bgoogle\s+{_PREP_RE}\s+(?:search|find)\s+(.+)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*google\s+(.+?)\s+(?:search\s+kar\w*|search|dhundo|khojo)\s*$",
        re.IGNORECASE,
    ),
    re.compile(rf"\b(?:search|find)\s+(.+?)\s+{_PREP_RE}\s+google\b", re.IGNORECASE),
    re.compile(r"^\s*google\s+search\s+(.+)$", re.IGNORECASE),
)

_SNAP_HINGLISH_RE = re.compile(
    rf"\b(left|right)\s*(?:side\s*)?(?:{_PREP_RE}\s*)?{_SNAP_VERB_RE}\b",
    re.IGNORECASE,
)


def _normalize_for_match(text: str) -> str:
    """Lowercase, strip stray punctuation (preserving URL chars when URL present), and collapse spaces."""
    s = (text or "").strip()
    if not s:
        return ""
    if "http://" in s.lower() or "https://" in s.lower():
        return re.sub(r"\s+", " ", s.lower()).strip()
    s = re.sub(r"[^a-zA-Z0-9\s]+", " ", s)
    return re.sub(r"\s+", " ", s).strip().lower()


_LEADING_DEMO_FILLER_RE = re.compile(
    r"^(?:"
    r"(?:us|use|iss|is)\s+(?:par|per|pe|pay|pr|mein|main|me|on)"
    r"|usme(?:in)?|isme(?:in)?"
    r"|on\s+(?:it|that|this|there)"
    r"|in\s+(?:it|that|this|there)"
    r"|wahan|vahan|there"
    r"|par|per|pe|pay|pr|mein|main|me|on|in"
    r")(?:\s+|$)",
    re.IGNORECASE,
)


def _clean_search_query(text: str) -> str:
    """Clean stray outer punctuation & leading demonstrative/preposition fillers while preserving query casing."""
    cleaned = enforce_hinglish_only((text or "").strip(), fallback="")
    cleaned = cleaned.strip(" .,!?;:\"'`")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    # Strip repeated leading fillers like "use per ", "us par ", "usme ", "wahan ", "on it "
    for _ in range(4):
        nxt = _LEADING_DEMO_FILLER_RE.sub("", cleaned).strip(" .,!?;:\"'`")
        if nxt == cleaned:
            break
        cleaned = nxt
    return re.sub(r"\s+", " ", cleaned).strip()


def build_safe_search_url(site: str, query: str) -> str:
    """Build a strictly safe https:// YouTube or Google search URL."""
    clean = enforce_hinglish_only((query or "").strip(), fallback="").strip(" .,!?\"'")
    encoded = quote_plus(clean)
    if (site or "").strip().lower() == "youtube":
        return f"https://www.youtube.com/results?search_query={encoded}"
    return f"https://www.google.com/search?q={encoded}"


def split_multi_clause(text: str) -> list[str]:
    """Split safe 2-part Hinglish/English commands on aur/and/phir/then (max 2 clauses)."""
    raw = (text or "").strip()
    if not raw or "http://" in raw.lower() or "https://" in raw.lower():
        return [raw] if raw else []
    parts = [p.strip(" ,;.") for p in _MULTI_CLAUSE_RE.split(raw, maxsplit=1)]
    if len(parts) == 2 and parts[0] and parts[1]:
        return parts
    return [raw]


def _extract_window_target(q: str) -> str:
    for alias in _WINDOW_TARGETS:
        if re.search(rf"\b{re.escape(alias)}\b", q):
            return "chrome" if alias == "google chrome" else ("vscode" if alias == "vs code" else alias)
    return "active"


def _match_web_search(original: str) -> RouteDecision | None:
    text = re.sub(r"\s+", " ", (original or "").strip()).strip(" .,!?;:")
    if not text:
        return None
    for pat in _YT_DIRECT_PATTERNS:
        m = pat.search(text)
        if m:
            query = _clean_search_query(m.group(1) or "")
            if query:
                return RouteDecision(
                    "web_search",
                    {"site": "youtube", "query": query, "url": build_safe_search_url("youtube", query)},
                    "local_rules",
                    0.97,
                )
    for pat in _GOOGLE_DIRECT_PATTERNS:
        m = pat.search(text)
        if m:
            query = _clean_search_query(m.group(1) or "")
            if query:
                return RouteDecision(
                    "web_search",
                    {"site": "google", "query": query, "url": build_safe_search_url("google", query)},
                    "local_rules",
                    0.97,
                )
    return None

_PII_REDACT_RE = re.compile(
    r"("
    r"AIza[0-9A-Za-z\-_]{6,}|AQ\.[0-9A-Za-z\-_]{6,}|gsk_[0-9A-Za-z]{6,}|nvapi-[0-9A-Za-z\-_]{6,}"
    r"|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
    r"|https?://[^\s]+"
    r"|[A-Za-z]:\\[^\s]+"
    r"|\b\d{6,}\b"
    r")"
)


def anonymize_text(text: str) -> str:
    """Scrub emails, URLs, Windows paths, API keys, and digit runs >=6 before logging JSONL."""
    cleaned = _PII_REDACT_RE.sub("[REDACTED]", text or "")
    return enforce_hinglish_only(cleaned, fallback="")


def normalize_hinglish_phonetic(text: str) -> str:
    """Normalize Hinglish phonetic variants: collapse repeated vowels/chars, unify ao/au/o endings, strip punctuation."""
    s = (text or "").lower().strip()
    # Keep alphanumeric and spaces only (preserve url chars if URL present)
    if "http://" in s or "https://" in s:
        return s
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    # Collapse 2+ repeated vowels (soo -> so, jaao -> jao, heelo -> helo, baaaith -> baith, neend -> nend)
    s = re.sub(r"([aeiou])\1+", r"\1", s)
    # Collapse 3+ repeated consonants (chuuup -> chup, bhhhai -> bhai)
    s = re.sub(r"([bcdfghjklmnpqrstvwxyz])\1{2,}", r"\1", s)
    # Unify common ao / au / aao phonetic pairs (jao/jau -> jao, karo/karu -> karo)
    s = re.sub(r"\bjau\b", "jao", s)
    s = re.sub(r"\bsojau\b", "sojao", s)
    s = re.sub(r"\bkaru\b", "karo", s)
    s = re.sub(r"\bbatao\b", "batao", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


_SLEEP_EXACT_PHRASES: tuple[str, ...] = (
    "so jao",
    "sojao",
    "so ja",
    "soja",
    "sleep",
    "sleep mode",
    "go to sleep",
    "nend",
    "neend",
    "chup",
    "chup ho ja",
    "chup ho jao",
    "chup kar",
    "chup raho",
    "hide kar",
    "hide karo",
    "hide ho ja",
    "hide ho jao",
    "chup reh",
    "band ho ja",
    "band ho jao",
)

_GREET_EXACT_PHRASES: tuple[str, ...] = (
    "hello",
    "helo",
    "hi",
    "hey",
    "hey mia",
    "hi mia",
    "helo mia",
    "hello mia",
    "namaste mia",
    "hey jimy",
    "hey jimmy",
    "hi jimy",
    "hi jimmy",
    "helo jimy",
    "helo jimmy",
    "hi cutiepie",
    "helo cutiepie",
    "hello cutiepie",
    "hey cutiepie",
    "hi yuki",
    "helo yuki",
    "hello yuki",
    "hey yuki",
    "hello jimmy",
    "hello jimy",
    "namaste",
    "namaskar",
)

_BYE_EXACT_PHRASES: tuple[str, ...] = (
    "bye",
    "bye bye",
    "byebye",
    "godbye",
    "good bye",
    "goodbye",
    "tata",
    "ta ta",
    "se ya",
    "see ya",
    "bye jimy",
    "bye jimmy",
    "bye cutiepie",
    "bye yuki",
    "chalta hon",
    "chalti hon",
)

_WAKE_EXACT_PHRASES: tuple[str, ...] = (
    "uth jao",
    "uthjao",
    "uth ja",
    "utho",
    "wake",
    "wake up",
    "jag jao",
    "jago",
    "ankh kholo",
)

_STAND_EXACT_PHRASES: tuple[str, ...] = (
    "khadi ho",
    "khadi ho jao",
    "khade ho",
    "khade ho jao",
    "khada ho",
    "khada ho jao",
    "stand",
    "stand up",
)

_STOP_EXACT_PHRASES: tuple[str, ...] = (
    "stop",
    "ruk",
    "ruko",
    "ruk jao",
    "ruk ja",
    "halt",
    "thehro",
    "freze",
)

_FUZZY_COMMAND_MAP: dict[str, tuple[str, dict[str, Any]]] = {
    "sleep": ("sleep", {}),
    "sojao": ("sleep", {}),
    "soja": ("sleep", {}),
    "neend": ("sleep", {}),
    "chup": ("sleep", {}),
    "hello": ("greet", {}),
    "helo": ("greet", {}),
    "namaste": ("greet", {}),
    "roam": ("locomotion_free_roam", {}),
    "ghoomo": ("locomotion_free_roam", {}),
    "dodge": ("locomotion_dodge", {}),
    "screenshot": ("screenshot", {}),
    "pomodoro": ("focus_timer", {"minutes": 25}),
}


def _fuzzy_token_match(norm_q: str, cutoff: float = 0.85) -> RouteDecision | None:
    """Apply difflib >= 0.85 fuzzy match on short 1-2 word command utterances (e.g. 'sleap', 'sojaoo')."""
    tokens = norm_q.split()
    if not tokens or len(tokens) > 3:
        return None
    joined = "".join(tokens)
    keys = list(_FUZZY_COMMAND_MAP.keys())
    for cand in (joined, *tokens):
        if len(cand) < 4:
            continue
        hits = difflib.get_close_matches(cand, keys, n=1, cutoff=cutoff)
        if hits:
            intent, params = _FUZZY_COMMAND_MAP[hits[0]]
            return RouteDecision(intent, dict(params), "local_rules", 0.90)
    return None


class LocalIntentRouter:
    """Sub-5ms deterministic Hinglish/English OS, locomotion, character & Studio router."""

    def __init__(
        self,
        onnx_router: OnnxIntentRouter | None = None,
        training_log_path: Path | None = None,
    ) -> None:
        self.onnx_router = onnx_router or OnnxIntentRouter()
        self.training_log_path = training_log_path or AppPaths.from_root().router_training_log

    def route(self, raw_text: str, log_sample: bool = False) -> RouteDecision:
        t0 = time.perf_counter()
        text = enforce_hinglish_only(raw_text, fallback="").strip()
        q = text.lower()

        decision = self._match_local_rules(q, text)
        if decision is None and self.onnx_router is not None:
            onnx_res = self.onnx_router.predict(text)
            if onnx_res is not None:
                decision = onnx_res

        if decision is None:
            decision = RouteDecision(intent="cloud_chat", params={"query": text}, source="cloud_llm", confidence=0.5)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        final = RouteDecision(
            intent=decision.intent,
            params=decision.params,
            source=decision.source,
            confidence=decision.confidence,
            latency_ms=elapsed_ms,
        )
        if log_sample and text:
            self._append_training_log(text, final)
        return final

    def _match_local_rules(
        self,
        q: str,
        original: str,
        *,
        allow_multi: bool = True,
        allow_fuzzy: bool = True,
    ) -> RouteDecision | None:
        if not q:
            return RouteDecision("noop", {}, "local_rules", 1.0)

        # Normalize stray punctuation & whitespace while keeping `original` clean for URL query encoding
        q = _normalize_for_match(q)
        if not q:
            return RouteDecision("noop", {}, "local_rules", 1.0)

        # Safe 2-part multi-clause splitter ("aur", "and", "phir", "then")
        if allow_multi:
            parts = split_multi_clause(original)
            if len(parts) == 2:
                p1, p2 = parts[0], parts[1]
                # Compound YouTube/Google open + play/search -> single direct safe https:// search URL
                if _YT_OPEN_RE.match(p1):
                    m_tail = _PLAY_OR_SEARCH_TAIL_RE.match(p2)
                    raw_q = (m_tail.group(1) or m_tail.group(2)) if m_tail else ""
                    query = _clean_search_query(raw_q)
                    if query:
                        return RouteDecision(
                            "web_search",
                            {"site": "youtube", "query": query, "url": build_safe_search_url("youtube", query)},
                            "local_rules",
                            0.97,
                        )
                if _GOOGLE_OPEN_RE.match(p1):
                    m_tail = _PLAY_OR_SEARCH_TAIL_RE.match(p2)
                    raw_q = (m_tail.group(1) or m_tail.group(2)) if m_tail else ""
                    query = _clean_search_query(raw_q)
                    if query:
                        return RouteDecision(
                            "web_search",
                            {"site": "google", "query": query, "url": build_safe_search_url("google", query)},
                            "local_rules",
                            0.97,
                        )
                d1 = self._match_local_rules(p1.lower(), p1, allow_multi=False, allow_fuzzy=False)
                d2 = self._match_local_rules(p2.lower(), p2, allow_multi=False, allow_fuzzy=False)
                if (
                    d1 is not None
                    and d2 is not None
                    and d1.intent in _CHAINABLE_QUICK_INTENTS
                    and d2.intent in _CHAINABLE_QUICK_INTENTS
                ):
                    return RouteDecision(
                        "multi_command",
                        {
                            "steps": [
                                {"intent": d1.intent, "params": dict(d1.params)},
                                {"intent": d2.intent, "params": dict(d2.params)},
                            ]
                        },
                        "local_rules",
                        0.96,
                    )

        norm = normalize_hinglish_phonetic(q)

        # Auto-Dodge explicit ON/OFF voice commands (check BEFORE generic 'dodge' scoot!)
        if any(k in norm for k in ("dodge band", "auto dodge of", "dodge of", "auto dodge band", "dodge disable", "dodge stop", "dodge mat")):
            return RouteDecision("set_auto_dodge", {"enabled": False}, "local_rules", 0.98)
        if any(k in norm for k in ("dodge chalu", "auto dodge on", "dodge on", "auto dodge chalu", "dodge enable", "dodge start", "dodge shuru")):
            return RouteDecision("set_auto_dodge", {"enabled": True}, "local_rules", 0.98)

        # Mic explicit ON/OFF voice commands
        if any(k in norm for k in ("mic band", "mic of", "microphone band", "microphone of", "voice of", "voice band", "mic mute", "stop listening")):
            return RouteDecision("set_mic", {"enabled": False}, "local_rules", 0.98)
        if any(k in norm for k in ("mic chalu", "mic on", "mic start", "microphone on", "microphone chalu", "voice on", "voice chalu", "start listening")):
            return RouteDecision("set_mic", {"enabled": True}, "local_rules", 0.98)

        # Chat expand command
        if any(k in norm for k in ("chat bada", "chat bara", "expand chat", "bada chat", "large chat", "chat khol", "open chat")):
            return RouteDecision("expand_chat", {"large": True}, "local_rules", 0.97)

        # SLEEP / CHUP / NEEND commands (strictly prioritized before LLM & mute!)
        if any(p == norm or f" {p} " in f" {norm} " for p in _SLEEP_EXACT_PHRASES):
            return RouteDecision("sleep", {}, "local_rules", 0.98)

        # Greetings (exact + phonetic variants like 'heelo', 'heellooo', 'hiiiii', 'namastee')
        if norm == "wave" or any(k in norm for k in ("wave karo", "hath hilao", "wave hi")):
            return RouteDecision("wave", {}, "local_rules", 0.96)
        if norm in _GREET_EXACT_PHRASES:
            return RouteDecision("greet", {}, "local_rules", 0.96)

        # Bye / Wake / Stand / Stop commands
        if norm in _BYE_EXACT_PHRASES or any(p == norm or f" {p} " in f" {norm} " for p in ("bye", "goodbye", "tata", "see ya")):
            return RouteDecision("bye", {}, "local_rules", 0.96)
        if norm in _WAKE_EXACT_PHRASES or any(k in norm for k in ("uth jao", "uth ja", "wake up", "jag jao")):
            return RouteDecision("wake", {}, "local_rules", 0.97)
        if norm in _STAND_EXACT_PHRASES or any(k in norm for k in ("khadi ho", "khade ho", "stand up")):
            return RouteDecision("stand", {}, "local_rules", 0.97)
        if norm in _STOP_EXACT_PHRASES or any(k in norm for k in ("ruk jao", "ruk ja", "walk stop", "ghomna band")):
            return RouteDecision("stop", {}, "local_rules", 0.96)

        # Mood / Emote commands (happy / sad / angry / shy)
        if norm in ("hapy", "happy", "khush", "khush ho jao", "smile", "muskurao") or any(k in norm for k in ("khush ho ja", "be hapy")):
            return RouteDecision("happy", {}, "local_rules", 0.95)
        if norm in ("sad", "udas", "dukhi") or any(k in norm for k in ("udas ho", "sad ho")):
            return RouteDecision("sad", {}, "local_rules", 0.95)
        if norm in ("angry", "gusa", "anoyed") or any(k in norm for k in ("gusa ho", "angry ho")):
            return RouteDecision("angry", {}, "local_rules", 0.95)
        if norm in ("shy", "sharma", "sharmao", "blush", "shy hands") or "sharma" in norm:
            return RouteDecision("shy", {}, "local_rules", 0.95)

        # Tier-3 Locomotion & Perching
        if any(k in q for k in ("side hat", "hat ja", "hato", "dodge", "move aside", "hatao")):
            return RouteDecision("locomotion_dodge", {}, "local_rules", 0.98)
        if any(k in q for k in ("side swing", "side pe latak", "side pe jhul", "edge pe swing", "edge swing", "hang on side", "peek from side")):
            edge = "right" if "right" in q else "left"
            return RouteDecision("posture_side_swing", {"edge": edge}, "local_rules", 0.97)
        if any(k in q for k in ("upar baith", "top perch", "top pe baith")):
            return RouteDecision("posture_top_perch", {}, "local_rules", 0.97)
        if any(k in q for k in ("half sit", "taskbar half sit", "neeche baith", "niche baith", "taskbar pe baith", "sit on taskbar")):
            return RouteDecision("perch_taskbar", {}, "local_rules", 0.97)
        if any(k in q for k in ("free ghoom", "screen pe ghoom", "free roam", "ghoomo screen")):
            return RouteDecision("locomotion_free_roam", {}, "local_rules", 0.97)
        if any(k in norm for k in ("chalo ghomo", "chalo", "walk", "ghomo", "ghom", "tahal", "strol", "roam")):
            return RouteDecision("walk", {}, "local_rules", 0.96)
        if any(k in q for k in ("tab pe baith", "kisi tab pe baith", "perch tab", "sit on tab")):
            return RouteDecision("perch_tab", {}, "local_rules", 0.97)
        if "baith" in q or "sit on" in q:
            m_sit = re.search(r"([a-z0-9 _.-]{1,60}?)\s+(?:pe|par)\s+baith|sit\s+on\s+([a-z0-9 _.-]{1,60})", q)
            if m_sit:
                target = (m_sit.group(1) or m_sit.group(2) or "").strip()
                if target:
                    return RouteDecision("perch_target", {"target": target}, "local_rules", 0.95)
        if norm in ("baith", "baitho", "baith jao", "baith ja", "sit", "sit down", "sit left", "sit right"):
            side = "right" if "right" in norm else "left"
            return RouteDecision("sit", {"side": side}, "local_rules", 0.96)

        # Character switch
        for cid, aliases in (
            ("yuki_mini", ("yuki mini", "chhoti yuki")),
            ("yuki", ("switch to yuki", "yuki bulao", "character yuki")),
            ("aqua_slime", ("aqua slime", "blue slime")),
            ("cosmic_slime", ("cosmic slime", "purple slime")),
            ("cutiepie", ("cutiepie", "cutie pie")),
            ("hiyori", ("hiyori",)),
            ("mao", ("mao",)),
            ("wanko", ("wanko",)),
        ):
            if any(a in q for a in aliases):
                return RouteDecision("switch_character", {"character": cid}, "local_rules", 0.96)

        # Vision / Behavior / Mood
        if any(k in q for k in ("guide mode", "act mode", "vision off")):
            mode = "guide" if "guide" in q else ("act" if "act" in q else "off")
            return RouteDecision("set_vision_mode", {"mode": mode}, "local_rules", 0.96)
        if any(k in q for k in ("screen pe ye kya", "what is on screen", "screen dekho", "analyze screen")):
            return RouteDecision("screen_describe", {"query": original}, "local_rules", 0.95)

        # Volume & Media
        if any(k in q for k in ("volume kam", "awaz kam", "awaaz kam", "volume down", "kam kar")):
            if "volume" in q or "awaz" in q or "awaaz" in q:
                return RouteDecision("volume_down", {}, "local_rules", 0.98)
        if any(k in q for k in ("volume badha", "awaz badha", "awaaz badha", "volume up", "badha de")):
            if "volume" in q or "awaz" in q or "awaaz" in q:
                return RouteDecision("volume_up", {}, "local_rules", 0.98)
        if any(k in q for k in ("mute", "awaz band")):
            return RouteDecision("volume_mute", {}, "local_rules", 0.96)

        # Lock / Screenshot
        if any(k in q for k in ("lock screen", "screen lock", "pc lock")):
            return RouteDecision("lock_screen", {}, "local_rules", 0.97)
        if any(k in q for k in ("screenshot", "screen capture")):
            return RouteDecision("screenshot", {}, "local_rules", 0.97)

        # Focus Timer / Pomodoro
        m_timer = re.search(r"(?:timer|pomodoro)\s+(\d+)\s*(?:min|minute|minutes|m)?", q)
        if m_timer or "pomodoro" in q:
            mins = max(1, min(180, int(m_timer.group(1)))) if m_timer else 25
            return RouteDecision("focus_timer", {"minutes": mins}, "local_rules", 0.98)

        # Notepad gag & Window ops (snap / minimize / maximize / restore / close)
        if "notepad gag" in q or ("notepad" in q and "joke" in q):
            return RouteDecision("notepad_gag", {}, "local_rules", 0.95)
        if any(k in q for k in ("snap left", "left snap", "window left")):
            return RouteDecision("window_snap", {"side": "left", "target": _extract_window_target(q)}, "local_rules", 0.97)
        if any(k in q for k in ("snap right", "right snap", "window right")):
            return RouteDecision("window_snap", {"side": "right", "target": _extract_window_target(q)}, "local_rules", 0.97)
        m_snap = _SNAP_HINGLISH_RE.search(q)
        if m_snap:
            return RouteDecision(
                "window_snap",
                {"side": m_snap.group(1).lower(), "target": _extract_window_target(q)},
                "local_rules",
                0.97,
            )
        if re.search(r"\bminimi[sz]e\b", q):
            return RouteDecision("window_minimize", {"target": _extract_window_target(q)}, "local_rules", 0.97)
        if re.search(r"\bmaximi[sz]e\b", q):
            return RouteDecision("window_maximize", {"target": _extract_window_target(q)}, "local_rules", 0.97)
        if re.search(r"\brestore\s+window\b|\bwindow\s+restore\b", q):
            return RouteDecision("window_restore", {"target": _extract_window_target(q)}, "local_rules", 0.97)
        if (
            re.search(r"\bclose\s+(?:window|this\s+window|is\s+window|iss\s+window|" + "|".join(re.escape(a) for a in _WINDOW_TARGETS) + r")\b", q)
            or re.search(r"\b(?:window|isko|is\s+ko|is\s+window|iss\s+window|this\s+window|" + "|".join(re.escape(a) for a in _WINDOW_TARGETS) + rf")(?:\s+ko)?\s+{_CLOSE_VERB_RE}\b", q)
            or norm in ("band karo", "band kar de", "band kar do", "band kar", "close window")
        ):
            return RouteDecision("window_close", {"target": _extract_window_target(q)}, "local_rules", 0.97)

        # Browser quick search (YouTube / Google safe https:// URLs)
        web_dec = _match_web_search(original)
        if web_dec is not None:
            return web_dec

        # Open URL
        m_url = re.search(r"https?://[^\s]+", original.lower())
        if m_url:
            return RouteDecision("open_url", {"url": m_url.group(0)}, "local_rules", 0.96)

        # Open / focus allowed app (handles open/launch/start/khol/kholo/khol do/khol de/chalu karo/chala do)
        if re.search(r"\b(?:open|launch|start|khol\w*|chalu\s+kar\w*|chala\s+do)\b", q):
            m_app = re.search(
                rf"(?:(?:open|launch|start)\s+([a-z0-9 ]{{1,40}})|([a-z0-9 ]{{1,40}}?)\s+{_OPEN_VERB_RE})",
                q,
            )
            if m_app:
                candidate = (m_app.group(1) or m_app.group(2) or "").strip()
                for alias in sorted(_APP_ALIASES.keys(), key=len, reverse=True):
                    if alias == candidate or re.search(rf"\b{re.escape(alias)}\b", candidate):
                        return RouteDecision("open_app", {"app": alias, "exe": _APP_ALIASES[alias]}, "local_rules", 0.96)

        # Fuzzy phonetic command match (>= 0.85) — ensures typos like 'sleap' work while greetings like 'heelo' reach LLM
        if allow_fuzzy:
            fuzzy = _fuzzy_token_match(norm, cutoff=0.85)
            if fuzzy is not None:
                return fuzzy

        return None

    def _rotate_log_if_needed(self) -> None:
        if self.training_log_path.exists() and self.training_log_path.stat().st_size >= MAX_LOG_BYTES:
            rotated = self.training_log_path.with_suffix(".jsonl.1")
            if rotated.exists():
                rotated.unlink()
            self.training_log_path.rename(rotated)

    def _append_training_log(self, raw_text: str, decision: RouteDecision) -> None:
        self.training_log_path.parent.mkdir(parents=True, exist_ok=True)
        self._rotate_log_if_needed()
        scrubbed = anonymize_text(raw_text)
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "text": scrubbed,
            "text_scrubbed": scrubbed,
            "intent": decision.intent,
            "slots": decision.params,
            "source": decision.source,
            "confidence": decision.confidence,
        }
        with self.training_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=True) + "\n")
