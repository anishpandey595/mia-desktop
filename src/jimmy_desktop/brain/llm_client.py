"""Unified Multi-Provider Client (Gemini AIza+AQ Vertex Express, Groq, NVIDIA NIM), Failover, Circuit Breaker & Redaction."""

from __future__ import annotations

import base64
import json
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import requests

from jimmy_desktop.brain.reasoning_filter import ReasoningFilter, strip_reasoning
from jimmy_desktop.config import (
    DEFAULT_GEMINI_LIVE_MODELS,
    DEFAULT_MODELS,
    SUPPORTED_PROVIDERS,
    AppPaths,
)
from jimmy_desktop.security.vault import SecretVault
from jimmy_desktop.voice.hinglish_guard import enforce_hinglish_only, inject_hinglish_system_prompt

log = logging.getLogger(__name__)

GEMINI_CHAT_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
GEMINI_MODELS_URL = "https://generativelanguage.googleapis.com/v1beta/models"
GEMINI_VERTEX_EXPRESS_URL = "https://aiplatform.googleapis.com/v1/publishers/google/models/{model}:generateContent"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODELS_URL = "https://api.groq.com/openai/v1/models"
GROQ_STT_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
NVIDIA_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
NVIDIA_MODELS_URL = "https://integrate.api.nvidia.com/v1/models"

DEFAULT_TIMEOUT = (10.0, 30.0)  # 10s connect, 30s read
GEMINI_MODEL_PREFS = ["gemini-2.5-flash", "gemini-2.5-pro"]
GROQ_MODEL_PREFS = ["llama-3.3-70b-versatile"]
NVIDIA_VISION_MODELS = [
    "meta/llama-3.2-11b-vision-instruct",
    "nvidia/nemotron-nano-12b-v2-vl",
    "microsoft/phi-4-multimodal-instruct",
]

# Models that MUST NEVER be auto-selected for chat completions
NON_CHAT_MODEL_BLACKLIST: tuple[str, ...] = (
    "safeguard",
    "guard",
    "whisper",
    "tts",
    "audio",
    "speech",
    "embed",
    "rerank",
    "clip",
    "bge",
    "flux",
    "sdxl",
    "stable-diffusion",
    "moderation",
    "transcrib",
    "playai",
    "orpheus",
    "shield",
    "deplot",
    "ocr",
    "reward",
    "safety",
    "parse",
    "kosmos",
    "neva",
    "nemotron-safety",
    "nemoguard",
    "nemoretriever",
    "retriever",
    "nvclip",
    "gliner",
    "video-detector",
    "riva-translate",
    "calibration",
    "imagen",
    "veo",
    "lyria",
    "aqa",
)


def is_blacklisted_chat_model(model_id: str) -> bool:
    """Return True if a model ID is a moderation/guard/safety/audio/embedding/image model unsuitable for chat."""
    low = (model_id or "").strip().lower()
    if not low:
        return True
    return any(tok in low for tok in NON_CHAT_MODEL_BLACKLIST)

_SECRET_SCRUB_RE = re.compile(
    r"(AIza[0-9A-Za-z\-_]{8,}|AQ\.[0-9A-Za-z\-_]{8,}|gsk_[0-9A-Za-z]{8,}|nvapi-[0-9A-Za-z\-_]{8,})"
)


def scrub_api_secrets(text: str) -> str:
    return _SECRET_SCRUB_RE.sub("[REDACTED_KEY]", text or "")


class SecretRedactionFilter(logging.Filter):
    """Root logging filter redacting API keys and enforcing zero-Devanagari in log output."""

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


def install_root_redaction_filter() -> SecretRedactionFilter:
    root = logging.getLogger()
    for f in root.filters:
        if isinstance(f, SecretRedactionFilter):
            return f
    flt = SecretRedactionFilter()
    root.addFilter(flt)
    return flt


def detect_key_prefix(key: str) -> str:
    k = (key or "").strip()
    if k.startswith("AIza"):
        return "gemini_aiza"
    if k.startswith("AQ."):
        return "gemini_aq"
    if k.startswith("gsk_"):
        return "groq_gsk"
    if k.startswith("nvapi-"):
        return "nvidia_nvapi"
    return "unknown"


def check_key_provider_mismatch(provider: str, key: str) -> str | None:
    """Return a clear diagnostic error if a key prefix belongs to a different provider."""
    kind = detect_key_prefix(key)
    prov = provider.strip().lower()
    expected = {
        "gemini": {"gemini_aiza", "gemini_aq"},
        "groq": {"groq_gsk"},
        "nvidia": {"nvidia_nvapi"},
    }.get(prov, set())
    if kind != "unknown" and expected and kind not in expected:
        owner = {
            "gemini_aiza": "Gemini AI Studio (AIza...)",
            "gemini_aq": "Gemini Vertex AI Express (AQ....)",
            "groq_gsk": "Groq (gsk_...)",
            "nvidia_nvapi": "NVIDIA NIM (nvapi-...)",
        }.get(kind, kind)
        return f"Wrong provider field: this key belongs to {owner}, not {prov.upper()}."
    return None


class LLMFailoverError(Exception):
    """Raised when all configured LLM providers fail."""


@dataclass
class ChatResult:
    text: str
    provider: str
    model: str
    used_failover: bool
    status_code: int = 200


@dataclass(frozen=True)
class ProviderResult:
    ok: bool
    provider: str
    status_code: int = 0
    parsed_error: str = ""
    fix_hint: str = ""
    data: Any = None


@dataclass(frozen=True)
class KeyValidationResult:
    ok: bool
    provider: str
    key_kind: str
    status_code: int
    diagnostic: str
    selected_model: str = ""
    parsed_error: str = ""
    fix_hint: str = ""
    models: list[str] = field(default_factory=list)


def _extract_http_error(resp: Any) -> str:
    try:
        body = resp.json()
        if isinstance(body, dict):
            err = body.get("error")
            if isinstance(err, dict):
                return scrub_api_secrets(str(err.get("message") or err.get("status") or body))[:220]
            if err:
                return scrub_api_secrets(str(err))[:220]
            if "detail" in body:
                return scrub_api_secrets(str(body["detail"]))[:220]
    except Exception:
        pass
    txt = getattr(resp, "text", "") or ""
    return scrub_api_secrets(txt.strip())[:220] or f"HTTP {resp.status_code}"


def _retry_after_from_resp(resp: Any) -> str:
    headers = getattr(resp, "headers", None)
    if isinstance(headers, dict):
        return str(headers.get("Retry-After") or headers.get("retry-after") or "").strip()
    return ""


def _fix_hint_for_status(
    provider: str,
    status_code: int,
    *,
    endpoint: str = "",
    model: str = "",
    retry_after: str = "",
) -> str:
    prov_low = (provider or "").strip().lower()
    if status_code == 403 and prov_low == "gemini":
        if "aiplatform.googleapis.com" in endpoint:
            return (
                "Gemini Vertex Express (AQ.) returned HTTP 403: enable Vertex AI API / billing in Google Cloud Console, "
                "or paste a free Google AI Studio key (AIza...) from aistudio.google.com, "
                "or move Groq/NVIDIA above Gemini in Failover Priority."
            )
        return (
            "Gemini API returned HTTP 403 (Permission Denied / API disabled): enable Generative Language API in Google Cloud, "
            "verify your AIza key at aistudio.google.com, or move Groq/NVIDIA above Gemini in Failover Priority."
        )
    if status_code in (401, 403):
        return f"Wrong, disabled, or revoked {provider.upper()} key — verify permissions and paste the full key."
    if status_code == 404:
        ctx = f"endpoint '{endpoint}' / model '{model}'" if (endpoint or model) else "endpoint/model"
        return f"404 not found for {ctx} — verify model availability or key type (AQ. uses Vertex Express)."
    if status_code == 429:
        ra = f" (Retry-After: {retry_after}s)" if retry_after else ""
        return f"{provider.upper()} rate limit reached{ra} — wait or fail over to next provider."
    if 500 <= status_code < 600:
        return f"{provider.upper()} provider outage (HTTP {status_code}) — temporary server issue, failing over."
    if status_code == 400:
        return f"Bad request payload or unsupported parameter for {provider.upper()} ({model or 'default'})."
    return f"Network or timeout issue contacting {provider.upper()} — check internet/firewall."


def _model_rank_key(provider: str, model_id: str) -> tuple[int, int, str]:
    """Score a candidate live chat model (lower tuple = higher priority)."""
    prov = (provider or "").strip().lower()
    low = model_id.strip().lower()

    if prov == "gemini":
        for idx, pref in enumerate(GEMINI_MODEL_PREFS):
            if low == pref:
                return (idx, len(low), low)
        if "gemini-2.5" in low:
            tier = 10
        elif "gemini-2.0" in low:
            tier = 11
        elif "gemini-1.5" in low:
            tier = 12
        elif "gemini" in low:
            tier = 20
        else:
            tier = 60
        penalty = 5 if ("pro" in low or "thinking" in low) else 0
        return (tier + penalty, len(low), low)

    if prov == "groq":
        for idx, pref in enumerate(GROQ_MODEL_PREFS):
            if low == pref:
                return (idx, len(low), low)

    # Shared fast instruct/chat family ranking across Groq & NVIDIA (tier * 10 keeps family priority strict)
    family_tiers: tuple[tuple[str, int], ...] = (
        ("llama-4", 100),
        ("llama-3.3", 110),
        ("llama-3.2", 120),
        ("llama-3.1", 130),
        ("qwen", 140),
        ("mistral", 150),
        ("mixtral", 150),
        ("deepseek", 160),
        ("gemma", 170),
        ("gpt-oss", 180),
        ("nemotron", 190),
    )
    tier = 500
    for tok, score in family_tiers:
        if tok in low:
            tier = score
            break
    if tier == 500 and any(tok in low for tok in ("kimi", "minimax")):
        tier = 220

    # Prefer general instruct/chat/flash/lightning models over code-only/omni/decision variants
    penalty = 0
    if any(tok in low for tok in ("-omni-", "-vl-", "-decision-", "cosmos-reason", "starcoder", "codellama")):
        penalty += 200
    if any(tok in low for tok in ("instruct", "versatile", "instant", "-it", "lightning", "flash", "chat")):
        penalty -= 2
    if "120b" in low and "gpt-oss" in low:
        penalty -= 1  # Prefer larger gpt-oss when both 20b and 120b exist
    return (tier + penalty, len(low), low)


def rank_chat_models(
    provider: str,
    model_ids: list[str],
    *,
    dead_models: set[str] | None = None,
) -> list[str]:
    """Filter non-chat/dead models and sort remaining live models by chat suitability."""
    dead_low = {m.strip().lower() for m in (dead_models or set()) if m and m.strip()}
    seen: dict[str, str] = {}
    for raw in model_ids:
        if not isinstance(raw, str):
            continue
        cid = raw.strip()
        if not cid:
            continue
        if is_blacklisted_chat_model(cid):
            continue
        if cid.lower() in dead_low:
            continue
        if cid.lower() not in seen:
            seen[cid.lower()] = cid
    ranked = sorted(seen.values(), key=lambda m: _model_rank_key(provider, m))
    return ranked


def select_best_chat_model(provider: str, model_ids: list[str]) -> str:
    """Select the highest-ranked live chat model for any provider."""
    ranked = rank_chat_models(provider, model_ids)
    if ranked:
        return ranked[0]
    return DEFAULT_MODELS.get((provider or "").strip().lower(), DEFAULT_MODELS["groq"])


def select_best_groq_model(model_ids: list[str]) -> str:
    """Prefer llama-3.3-70b-versatile, then llama-3.1-8b-instant, then top ranked live chat model."""
    return select_best_chat_model("groq", model_ids)


def format_short_llm_error(exc: BaseException | str) -> str:
    """Build a concise <=130-char Hinglish-safe speech-bubble error summary (full trace goes to logs)."""
    raw = scrub_api_secrets(str(exc or "")).strip()
    low = raw.lower()
    if "no api keys" in low or "vault" in low:
        msg = "API keys configured nahi hain — Studio -> API Vault mein key add karo."
    elif "circuit-breaker" in low or "cooldown" in low:
        msg = "Saare LLM providers cooldown mein hain — thodi der mein try karo."
    elif "401" in low or "403" in low:
        msg = "LLM provider key invalid/disabled hai (401/403) — API Vault check karo."
    elif "404" in low or "410" in low:
        msg = "LLM model unavailable tha (404/410) — live models refresh karke dubara try karo."
    elif "429" in low:
        msg = "LLM rate limit aa gaya (429) — 10s baad dubara bolo."
    elif "timeout" in low or "timed out" in low or "connection" in low:
        msg = "Internet/LLM timeout ho gaya — network check karo."
    else:
        msg = f"LLM offline hai ({raw[:70]})." if raw else "LLM abhi offline hai."
    safe = enforce_hinglish_only(msg, fallback="LLM abhi offline hai — API Vault check karo.")
    return safe[:130]


class ProviderCircuitBreaker:
    """Exponential cooldown (30s -> 60s -> ... -> max 300s) + 10-min instant auth (401/403) bypass."""

    BASE_COOLDOWN_SEC = 30.0
    MAX_COOLDOWN_SEC = 300.0
    AUTH_COOLDOWN_SEC = 600.0

    def __init__(self, clock_fn: Callable[[], float] | None = None) -> None:
        self._clock = clock_fn or time.monotonic
        self._failures: dict[str, int] = {}
        self._open_until: dict[str, float] = {}

    def is_open(self, provider: str) -> bool:
        until = self._open_until.get(provider, 0.0)
        return self._clock() < until

    def remaining_sec(self, provider: str) -> float:
        return max(0.0, self._open_until.get(provider, 0.0) - self._clock())

    def record_failure(self, provider: str) -> float:
        cnt = self._failures.get(provider, 0) + 1
        self._failures[provider] = cnt
        cooldown = min(self.MAX_COOLDOWN_SEC, self.BASE_COOLDOWN_SEC * (2 ** (cnt - 1)))
        self._open_until[provider] = self._clock() + cooldown
        return cooldown

    def record_auth_failure(self, provider: str) -> float:
        """Immediately open a 10-minute session circuit-breaker on HTTP 401/403 auth/API failures."""
        self._failures[provider] = self._failures.get(provider, 0) + 1
        self._open_until[provider] = self._clock() + self.AUTH_COOLDOWN_SEC
        return self.AUTH_COOLDOWN_SEC

    def record_success(self, provider: str) -> None:
        self._failures.pop(provider, None)
        self._open_until.pop(provider, None)


class _HTTPStatusError(RuntimeError):
    def __init__(self, status_code: int, message: str, retry_after: str = "") -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after


class MultiProviderLLMClient:
    """Cloud LLM + Vision + STT client with live /models discovery, 404/410 model rotation, 401/403 10-min breaker & failover."""

    MODEL_CACHE_TTL_SEC = 600.0
    MAX_MODEL_RETRIES_PER_PROVIDER = 3

    def __init__(
        self,
        vault: SecretVault,
        memory: Any = None,
        provider_priority: list[str] | None = None,
        models: dict[str, str] | None = None,
        persona_prompt: str = "You are Mia, a friendly Windows desktop AI companion.",
        language_mode: str = "hinglish",
        timeout_sec: float | tuple[float, float] = DEFAULT_TIMEOUT,
        http_post: Callable[..., Any] | None = None,
        http_get: Callable[..., Any] | None = None,
        clock_fn: Callable[[], float] | None = None,
        mood_prompt_provider: Callable[[], str] | None = None,
        long_term_memory: Any = None,
        active_character_provider: Callable[[], str] | None = None,
    ) -> None:
        self.vault = vault
        self.memory = memory
        self.provider_priority = list(provider_priority) if provider_priority else list(SUPPORTED_PROVIDERS)
        self.models = {**DEFAULT_MODELS, **(models or {})}
        for _prov in ("groq", "nvidia"):
            if is_blacklisted_chat_model(self.models.get(_prov, "")):
                self.models[_prov] = DEFAULT_MODELS[_prov]
        self.persona_prompt = persona_prompt
        self.language_mode = language_mode
        self.timeout_sec = timeout_sec
        self._post = http_post or requests.post
        self._get = http_get or requests.get
        self._clock = clock_fn or time.monotonic
        self.mood_prompt_provider = mood_prompt_provider
        self.long_term_memory = long_term_memory
        self.active_character_provider = active_character_provider
        self._allow_live_discovery_in_chat = (http_get is not None) or (http_post is None)
        self._lock = threading.RLock()
        self._model_cache: dict[str, tuple[float, list[str]]] = {}
        self._gemini_live_cache: tuple[float, list[str]] | None = None
        self._dead_models: dict[str, set[str]] = {p: set() for p in SUPPORTED_PROVIDERS}
        self._unsupported_params: dict[tuple[str, str], set[str]] = {}
        self.active_discovered_models: dict[str, str] = {}
        self.breaker = ProviderCircuitBreaker(clock_fn=self._clock)
        install_root_redaction_filter()

    def mark_model_dead(self, provider: str, model_id: str) -> None:
        """Mark a stale/404/410 model ID dead for this session and evict it from the live discovery cache."""
        prov = (provider or "").strip().lower()
        mid = (model_id or "").strip()
        if not prov or not mid:
            return
        with self._lock:
            self._dead_models.setdefault(prov, set()).add(mid)
            cached = self._model_cache.get(prov)
            if cached is not None:
                ts, mods = cached
                filtered = [m for m in mods if m.lower() != mid.lower()]
                self._model_cache[prov] = (ts, filtered)
                if self.active_discovered_models.get(prov, "").lower() == mid.lower():
                    if filtered:
                        self.active_discovered_models[prov] = filtered[0]
                        self.models[prov] = filtered[0]
                    else:
                        self.active_discovered_models.pop(prov, None)

    def is_model_dead(self, provider: str, model_id: str) -> bool:
        prov = (provider or "").strip().lower()
        mid = (model_id or "").strip().lower()
        with self._lock:
            return any(m.lower() == mid for m in self._dead_models.get(prov, set()))

    @staticmethod
    def split_gemini_models_catalog(payload: dict[str, Any]) -> tuple[list[str], list[str]]:
        """Split a /v1beta/models JSON payload into (standard_generate_models, live_bidi_models)."""
        standard: list[str] = []
        live_bidi: list[str] = []
        seen_std: set[str] = set()
        seen_live: set[str] = set()
        for m in ((payload or {}).get("models") or []):
            if not isinstance(m, dict):
                continue
            name = str(m.get("name", "")).replace("models/", "").strip()
            if not name:
                continue
            methods = m.get("supportedGenerationMethods")
            if isinstance(methods, list) and methods:
                if "bidiGenerateContent" in methods and name not in seen_live:
                    live_bidi.append(name)
                    seen_live.add(name)
                if "generateContent" in methods and name not in seen_std:
                    standard.append(name)
                    seen_std.add(name)
            elif name not in seen_std:
                standard.append(name)
                seen_std.add(name)
        return standard, live_bidi

    @staticmethod
    def rank_gemini_live_models(model_ids: list[str]) -> list[str]:
        """Rank discovered bidiGenerateContent models (prefer gemini-4-live / native-audio / flash live)."""
        def _key(mid: str) -> tuple[int, int, str]:
            low = (mid or "").lower()
            if "gemini-4-live" in low:
                tier = 0
            elif "gemini-3.8-live" in low:
                tier = 1
            elif "native-audio" in low:
                tier = 2
            elif "live" in low and "flash" in low:
                tier = 3
            elif "2.5" in low and "flash" in low:
                tier = 4
            elif "2.0" in low and "flash" in low:
                tier = 5
            else:
                tier = 6
            exp_pen = 1 if ("exp" in low or "preview" in low) else 0
            return (tier, exp_pen, low)

        uniq = list(dict.fromkeys(m.strip() for m in model_ids if str(m).strip()))
        return sorted(uniq, key=_key)

    @classmethod
    def merge_with_default_live_models(cls, discovered: list[str]) -> list[str]:
        """Merge discovered bidiGenerateContent models on top of built-in defaults (never returns empty)."""
        ordered_disc = cls.rank_gemini_live_models(discovered)
        merged: list[str] = []
        seen: set[str] = set()
        for m in (*ordered_disc, *DEFAULT_GEMINI_LIVE_MODELS):
            clean = str(m or "").strip()
            if clean and clean.lower() not in seen:
                merged.append(clean)
                seen.add(clean.lower())
        return merged

    def gemini_key_kind(self) -> str:
        """Return 'ai_studio_aiza' | 'vertex_aq' | 'missing' | 'unknown' for saved Gemini key."""
        key = (self.vault.get_key_safe("gemini") or "").strip()
        if not key:
            return "missing"
        if key.startswith("AQ."):
            return "vertex_aq"
        if key.startswith("AIza"):
            return "ai_studio_aiza"
        return "unknown"

    def discover_gemini_models_split(self, *, force_refresh: bool = False) -> tuple[list[str], list[str]]:
        """Query /v1beta/models (x-goog-api-key header, ?key= fallback); merges discovered Live models with defaults."""
        now = self._clock()
        with self._lock:
            std_cached = self._model_cache.get("gemini")
            live_cached = self._gemini_live_cache
            if (
                not force_refresh
                and std_cached is not None
                and live_cached is not None
                and (now - std_cached[0]) < self.MODEL_CACHE_TTL_SEC
                and (now - live_cached[0]) < self.MODEL_CACHE_TTL_SEC
            ):
                return list(std_cached[1]), list(live_cached[1])

        key = self.vault.get_key_safe("gemini")
        if not key or check_key_provider_mismatch("gemini", key):
            return [], list(DEFAULT_GEMINI_LIVE_MODELS)

        payload: dict[str, Any] = {}
        try:
            try:
                resp = self._get(
                    GEMINI_MODELS_URL,
                    headers={"x-goog-api-key": key},
                    timeout=self.timeout_sec,
                )
                if resp.status_code in (400, 401, 403):
                    # Retry with ?key= (Jiwa auth pattern) for keys requiring query param
                    resp = self._get(f"{GEMINI_MODELS_URL}?key={key}", timeout=self.timeout_sec)
            except TypeError:
                resp = self._get(f"{GEMINI_MODELS_URL}?key={key}", timeout=self.timeout_sec)
            if resp.status_code in (401, 403):
                self.breaker.record_auth_failure("gemini")
                return (list(GEMINI_MODEL_PREFS) if key.startswith("AQ.") else []), list(DEFAULT_GEMINI_LIVE_MODELS)
            if resp.status_code == 200:
                payload = resp.json() or {}
        except Exception as exc:
            log.debug("discover_gemini_models_split failed: %s", scrub_api_secrets(str(exc)))
            return (list(GEMINI_MODEL_PREFS) if key.startswith("AQ.") else []), list(DEFAULT_GEMINI_LIVE_MODELS)

        raw_std, raw_live = self.split_gemini_models_catalog(payload)
        if not raw_std and key.startswith("AQ."):
            raw_std = list(GEMINI_MODEL_PREFS)
        with self._lock:
            dead = set(self._dead_models.get("gemini", set()))
            ranked_std = rank_chat_models("gemini", raw_std, dead_models=dead)
            merged_live = self.merge_with_default_live_models(raw_live)
            ts = self._clock()
            if ranked_std:
                self._model_cache["gemini"] = (ts, ranked_std)
                self.active_discovered_models["gemini"] = ranked_std[0]
            self._gemini_live_cache = (ts, merged_live)
            return list(ranked_std), list(merged_live)

    def discover_live_bidi_models(self, *, force_refresh: bool = False) -> list[str]:
        """Return ranked discovered Gemini Live models merged on top of built-in defaults."""
        _std, live = self.discover_gemini_models_split(force_refresh=force_refresh)
        return live or list(DEFAULT_GEMINI_LIVE_MODELS)

    def discover_live_chat_models(self, provider: str, *, force_refresh: bool = False) -> list[str]:
        """Fetch and rank live chat models from provider /models endpoint, caching for 10 min."""
        prov = (provider or "").strip().lower()
        if prov not in SUPPORTED_PROVIDERS:
            return []

        now = self._clock()
        with self._lock:
            dead = set(self._dead_models.get(prov, set()))
            cached = self._model_cache.get(prov)
            if not force_refresh and cached is not None:
                cached_ts, cached_models = cached
                if (now - cached_ts) < self.MODEL_CACHE_TTL_SEC:
                    return [m for m in cached_models if m not in dead and not is_blacklisted_chat_model(m)]

        key = self.vault.get_key_safe(prov)
        if not key or check_key_provider_mismatch(prov, key):
            return []

        raw_ids: list[str] = []
        try:
            if prov == "groq":
                resp = self._get(
                    GROQ_MODELS_URL,
                    headers={"Authorization": f"Bearer {key}"},
                    timeout=self.timeout_sec,
                )
                if resp.status_code in (401, 403):
                    self.breaker.record_auth_failure(prov)
                    return []
                if resp.status_code == 200:
                    raw_ids = [str(m.get("id", "")) for m in ((resp.json() or {}).get("data") or [])]
            elif prov == "nvidia":
                resp = self._get(
                    NVIDIA_MODELS_URL,
                    headers={"Authorization": f"Bearer {key}"},
                    timeout=self.timeout_sec,
                )
                if resp.status_code in (401, 403):
                    self.breaker.record_auth_failure(prov)
                    return []
                if resp.status_code == 200:
                    raw_ids = [str(m.get("id", "")) for m in ((resp.json() or {}).get("data") or [])]
            elif prov == "gemini":
                if key.startswith("AQ."):
                    raw_ids = list(GEMINI_MODEL_PREFS)
                else:
                    try:
                        resp = self._get(
                            GEMINI_MODELS_URL,
                            headers={"x-goog-api-key": key},
                            timeout=self.timeout_sec,
                        )
                    except TypeError:
                        resp = self._get(f"{GEMINI_MODELS_URL}?key={key}", timeout=self.timeout_sec)
                    if resp.status_code in (401, 403):
                        self.breaker.record_auth_failure(prov)
                        return []
                    if resp.status_code == 200:
                        raw_std, raw_live = self.split_gemini_models_catalog(resp.json() or {})
                        raw_ids.extend(raw_std)
                        with self._lock:
                            self._gemini_live_cache = (self._clock(), self.rank_gemini_live_models(raw_live))
        except Exception as exc:
            log.debug("discover_live_chat_models(%s) failed: %s", prov, scrub_api_secrets(str(exc)))
            return []

        with self._lock:
            dead = set(self._dead_models.get(prov, set()))
            ranked = rank_chat_models(prov, raw_ids, dead_models=dead)
            if ranked:
                self._model_cache[prov] = (self._clock(), ranked)
                self.active_discovered_models[prov] = ranked[0]
                if (
                    is_blacklisted_chat_model(self.models.get(prov, ""))
                    or self.models.get(prov, "") not in ranked
                    or self.is_model_dead(prov, self.models.get(prov, ""))
                ):
                    self.models[prov] = ranked[0]
            return ranked

    def _candidate_models_for_provider(self, prov: str, *, force_refresh: bool = False) -> list[str]:
        """Build ordered list of live chat model candidates (up to MAX_MODEL_RETRIES_PER_PROVIDER)."""
        discovered: list[str] = []
        if self._allow_live_discovery_in_chat or force_refresh:
            discovered = self.discover_live_chat_models(prov, force_refresh=force_refresh)

        cands: list[str] = []
        seen_low: set[str] = set()
        configured = (self.models.get(prov) or "").strip()

        if discovered:
            # Prefer configured model first ONLY if it exists in the live catalog and is alive
            if configured and configured in discovered and not self.is_model_dead(prov, configured) and not is_blacklisted_chat_model(configured):
                cands.append(configured)
                seen_low.add(configured.lower())
            for m in discovered:
                if m.lower() not in seen_low and not self.is_model_dead(prov, m):
                    cands.append(m)
                    seen_low.add(m.lower())
            return cands

        # Fallback when live discovery is unavailable (e.g. offline unit test mocking only http_post)
        fallback_pool: list[str] = []
        if configured and not is_blacklisted_chat_model(configured) and not self.is_model_dead(prov, configured):
            fallback_pool.append(configured)
        default_m = DEFAULT_MODELS.get(prov, "")
        if default_m and not self.is_model_dead(prov, default_m):
            fallback_pool.append(default_m)
        if prov == "gemini":
            fallback_pool.extend(GEMINI_MODEL_PREFS)
        elif prov == "groq":
            fallback_pool.extend(GROQ_MODEL_PREFS)
        for m in fallback_pool:
            if m and m.lower() not in seen_low and not self.is_model_dead(prov, m) and not is_blacklisted_chat_model(m):
                cands.append(m)
                seen_low.add(m.lower())
        return cands

    def _call_gemini(
        self,
        key: str,
        model: str,
        system: str,
        user_prompt: str,
        *,
        image_jpeg: bytes | None = None,
    ) -> str:
        is_vertex = key.startswith("AQ.")
        models_to_try = [model] + [m for m in GEMINI_MODEL_PREFS if m != model] if is_vertex else [model]
        parts: list[dict[str, Any]] = [{"text": user_prompt}]
        if image_jpeg is not None:
            parts.append({"inlineData": {"mimeType": "image/jpeg", "data": base64.b64encode(image_jpeg).decode("ascii")}})

        last_err: Exception | None = None
        for cand_model in models_to_try:
            if is_vertex:
                url = GEMINI_VERTEX_EXPRESS_URL.format(model=cand_model) + f"?key={key}"
                headers = {"Content-Type": "application/json"}
            else:
                url = GEMINI_CHAT_URL.format(model=cand_model) + f"?key={key}"
                headers = {"Content-Type": "application/json"}

            resp = self._post(
                url,
                headers=headers,
                json={
                    "systemInstruction": {"parts": [{"text": system}]},
                    "contents": [{"role": "user", "parts": parts}],
                    "generationConfig": {"temperature": 0.6, "maxOutputTokens": 400},
                },
                timeout=self.timeout_sec,
            )
            if resp.status_code == 404 and is_vertex and cand_model != models_to_try[-1]:
                self.mark_model_dead("gemini", cand_model)
                last_err = _HTTPStatusError(404, f"Gemini AQ 404 on {cand_model}")
                continue
            if resp.status_code >= 400:
                raise _HTTPStatusError(
                    resp.status_code,
                    f"Gemini HTTP {resp.status_code}: {_extract_http_error(resp)}",
                    _retry_after_from_resp(resp),
                )
            data = resp.json()
            out_parts = (data.get("candidates") or [{}])[0].get("content", {}).get("parts") or []
            txt = strip_reasoning("".join(p.get("text", "") for p in out_parts))
            if not txt:
                raise RuntimeError("Gemini empty response")
            self.models["gemini"] = cand_model
            return txt

        raise last_err or RuntimeError("Gemini request failed")

    def _reasoning_extra_params(self, prov: str, model: str) -> dict[str, Any]:
        """Return provider-specific reasoning suppression parameters unless known unsupported for this model."""
        p = (prov or "").strip().lower()
        m = (model or "").strip().lower()
        extra: dict[str, Any] = {}
        if p == "groq" and any(tok in m for tok in ("qwen", "deepseek", "qwq", "gpt-oss")):
            extra = {"reasoning_format": "hidden", "reasoning_effort": "none"}
        elif p == "nvidia" and ("qwen" in m or "qwq" in m):
            extra = {"chat_template_kwargs": {"enable_thinking": False}}
        if not extra:
            return extra
        with self._lock:
            blocked = self._unsupported_params.get((p, m), set())
        return {k: v for k, v in extra.items() if k not in blocked}

    def _post_openai_compat(
        self,
        url: str,
        prov: str,
        key: str,
        model: str,
        base_payload: dict[str, Any],
        *,
        stream: bool = False,
    ) -> Any:
        """POST OpenAI-compatible payload, retrying without rejected reasoning parameters on HTTP 400."""
        p_key = (prov or "").strip().lower()
        m_key = (model or "").strip().lower()
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
        post_kwargs: dict[str, Any] = {"headers": headers, "timeout": self.timeout_sec}
        if stream:
            post_kwargs["stream"] = True

        extra = self._reasoning_extra_params(p_key, m_key)
        for _ in range(len(extra) + 1):
            payload = {**base_payload, **extra}
            resp = self._post(url, json=payload, **post_kwargs)
            code = int(getattr(resp, "status_code", 500))
            if code == 400 and extra:
                err_txt = _extract_http_error(resp)
                err_low = err_txt.lower()
                rejected = {k for k in extra if k.lower() in err_low}
                if not rejected:
                    rejected = set(extra.keys())
                close_fn = getattr(resp, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass
                with self._lock:
                    self._unsupported_params.setdefault((p_key, m_key), set()).update(rejected)
                extra = {k: v for k, v in extra.items() if k not in rejected}
                log.info(
                    "%s(%s) returned HTTP 400; remembering unsupported params %s and retrying cleanly",
                    prov,
                    model,
                    sorted(rejected),
                )
                continue
            if code >= 400:
                raise _HTTPStatusError(
                    code,
                    f"{prov} HTTP {code}: {_extract_http_error(resp)}",
                    _retry_after_from_resp(resp),
                )
            return resp
        raise _HTTPStatusError(400, f"{prov} HTTP 400: reasoning parameter fallback exhausted")

    def _call_openai_compat(
        self,
        url: str,
        prov: str,
        key: str,
        model: str,
        system: str,
        user_prompt: str,
        *,
        image_jpeg: bytes | None = None,
    ) -> str:
        user_content: Any = user_prompt
        if image_jpeg is not None:
            b64 = base64.b64encode(image_jpeg).decode("ascii")
            user_content = [
                {"type": "text", "text": user_prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
            ]

        resp = self._post_openai_compat(
            url,
            prov,
            key,
            model,
            {
                "model": model,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user_content}],
                "temperature": 0.6,
                "max_tokens": 400,
            },
            stream=False,
        )
        data = resp.json()
        txt = ((data.get("choices") or [{}])[0].get("message", {}).get("content") or "").strip()
        txt = strip_reasoning(txt)
        if not txt:
            raise RuntimeError(f"{prov} empty response")
        return txt

    def _build_system_prompt(self, user_prompt: str = "") -> str:
        system = inject_hinglish_system_prompt(self.persona_prompt, self.language_mode)
        system = (
            f"{system}\n"
            "You are an embodied animated desktop companion with real on-screen poses (wave, sit, stand, walk, sleep). "
            "NEVER break character by saying 'I am an AI so I don't actually sleep' or 'I don't sleep'. "
            "When the user says 'go to sleep', 'so jao', 'take a nap', or 'good night', reply warmly and concisely "
            "in their language that you are curling up to sleep on the side until they call you."
        )
        if callable(self.mood_prompt_provider):
            try:
                mood_line = str(self.mood_prompt_provider() or "").replace("\n", " ").strip()
                if mood_line:
                    system = f"{system}\n{mood_line[:160]}"
            except Exception:
                pass
        active_char_id = (
            str(self.active_character_provider() or "cutiepie")
            if callable(self.active_character_provider)
            else ""
        )
        if active_char_id:
            try:
                from jimmy_desktop.characters.manager import clean_speaker_name

                speaker_name = clean_speaker_name("", active_char_id)
                if speaker_name and speaker_name != "Companion":
                    system = f"{system}\nYour active character name is {speaker_name} (never confuse your name with the user's name)."
            except Exception:
                pass
        if self.long_term_memory is not None:
            try:
                char_id = active_char_id or "cutiepie"
                ltm_ctx = self.long_term_memory.build_prompt_context(char_id, query=user_prompt, max_chars=400)
                if ltm_ctx:
                    system = f"{system}\nLong-term memory: {ltm_ctx}"
            except Exception:
                pass
        if self.memory:
            ctx = self.memory.context_within_budget(max_chars=900)
            if ctx:
                system = f"{system}\nMemory context: {ctx}"
        return system

    def chat(self, user_prompt: str) -> ChatResult:
        clean_user = enforce_hinglish_only(user_prompt, fallback="Hi!")
        system = self._build_system_prompt(clean_user)

        available = self.vault.ordered_available_providers(self.provider_priority)
        if not available:
            raise LLMFailoverError("No API keys configured in DPAPI vault.")

        candidates = [p for p in available if not self.breaker.is_open(p)]
        if not candidates:
            raise LLMFailoverError("All providers are currently in circuit-breaker cooldown.")

        errors: list[str] = []
        for idx, prov in enumerate(candidates):
            key = self.vault.get_key_safe(prov)
            if not key:
                continue

            cand_queue = self._candidate_models_for_provider(prov)
            if self.breaker.is_open(prov):
                errors.append(f"{prov}: auth circuit-breaker tripped")
                continue

            tried_models: set[str] = set()
            refreshed = False
            attempts = 0
            exhausted_404_410 = False
            while attempts < self.MAX_MODEL_RETRIES_PER_PROVIDER:
                next_model = ""
                for m in cand_queue:
                    if m.lower() not in tried_models and not self.is_model_dead(prov, m):
                        next_model = m
                        break
                if not next_model and not refreshed and self._allow_live_discovery_in_chat:
                    refreshed = True
                    cand_queue = self._candidate_models_for_provider(prov, force_refresh=True)
                    for m in cand_queue:
                        if m.lower() not in tried_models and not self.is_model_dead(prov, m):
                            next_model = m
                            break
                if not next_model:
                    break

                tried_models.add(next_model.lower())
                attempts += 1
                try:
                    if prov == "gemini":
                        raw = self._call_gemini(key, next_model, system, clean_user)
                        used_model = self.models.get("gemini", next_model)
                    elif prov == "groq":
                        raw = self._call_openai_compat(GROQ_URL, "groq", key, next_model, system, clean_user)
                        used_model = next_model
                    else:
                        raw = self._call_openai_compat(NVIDIA_URL, "nvidia", key, next_model, system, clean_user)
                        used_model = next_model
                    self.breaker.record_success(prov)
                    self.models[prov] = used_model
                    self.active_discovered_models[prov] = used_model
                    safe = enforce_hinglish_only(strip_reasoning(raw))
                    if not safe:
                        raise RuntimeError(f"{prov} empty response after filtering")
                    if self.memory:
                        self.memory.add("user", clean_user)
                        self.memory.add("assistant", safe)
                    return ChatResult(text=safe, provider=prov, model=used_model, used_failover=(idx > 0))
                except Exception as exc:
                    code = getattr(exc, "status_code", 0)
                    err_txt = scrub_api_secrets(str(exc))
                    errors.append(f"{prov}({next_model}): {err_txt}")
                    if code in (401, 403):
                        self.breaker.record_auth_failure(prov)
                        break
                    if code in (404, 410):
                        exhausted_404_410 = True
                        self.mark_model_dead(prov, next_model)
                        if not refreshed and self._allow_live_discovery_in_chat:
                            refreshed = True
                            cand_queue = self._candidate_models_for_provider(prov, force_refresh=True)
                        continue
                    if code in (429, 500, 502, 503, 504) or isinstance(exc, (TimeoutError, ConnectionError, OSError)):
                        self.breaker.record_failure(prov)
                    break

            if exhausted_404_410 and not self.breaker.is_open(prov):
                self.breaker.record_failure(prov)

        joined = " | ".join(errors)
        log.warning("LLM chat failover exhausted: %s", joined)
        raise LLMFailoverError("All providers failed: " + joined)

    def _stream_openai_compat(self, url: str, prov: str, key: str, model: str, system: str, clean_user: str):
        """Stream cleaned SSE deltas from an OpenAI-compatible endpoint, raising _HTTPStatusError on HTTP >= 400."""
        resp = self._post_openai_compat(
            url,
            prov,
            key,
            model,
            {
                "model": model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": clean_user},
                ],
                "temperature": 0.6,
                "max_tokens": 220,
                "stream": True,
            },
            stream=True,
        )
        if not hasattr(resp, "iter_lines"):
            raise RuntimeError(f"{prov} stream response missing iter_lines")

        rfilter = ReasoningFilter()
        collected: list[str] = []
        for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            line = raw_line.decode("utf-8", errors="ignore") if isinstance(raw_line, bytes) else str(raw_line)
            line = line.strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
                delta = ((obj.get("choices") or [{}])[0].get("delta") or {}).get("content") or ""
            except Exception:
                delta = ""
            if delta:
                clean = rfilter.feed(delta)
                if clean:
                    collected.append(clean)
                    yield clean
        tail = rfilter.flush()
        if tail:
            collected.append(tail)
            yield tail
        if not collected:
            raise RuntimeError(f"{prov} empty stream response")

    def stream_chat(self, user_prompt: str):
        """Stream SSE tokens with dynamic live model discovery, 404/410 model retry & 401/403 instant failover."""
        clean_user = enforce_hinglish_only(user_prompt, fallback="Hi!")
        system = self._build_system_prompt(clean_user)

        available = self.vault.ordered_available_providers(self.provider_priority)
        if not available:
            raise LLMFailoverError("No API keys configured in DPAPI vault.")
        candidates = [p for p in available if not self.breaker.is_open(p)]
        if not candidates:
            raise LLMFailoverError("All providers are currently in circuit-breaker cooldown.")

        errors: list[str] = []
        for prov in candidates:
            key = self.vault.get_key_safe(prov)
            if not key:
                continue

            cand_queue = self._candidate_models_for_provider(prov)
            if self.breaker.is_open(prov):
                errors.append(f"{prov}: auth circuit-breaker tripped")
                continue

            tried_models: set[str] = set()
            refreshed = False
            attempts = 0
            exhausted_404_410 = False
            while attempts < self.MAX_MODEL_RETRIES_PER_PROVIDER:
                next_model = ""
                for m in cand_queue:
                    if m.lower() not in tried_models and not self.is_model_dead(prov, m):
                        next_model = m
                        break
                if not next_model and not refreshed and self._allow_live_discovery_in_chat:
                    refreshed = True
                    cand_queue = self._candidate_models_for_provider(prov, force_refresh=True)
                    for m in cand_queue:
                        if m.lower() not in tried_models and not self.is_model_dead(prov, m):
                            next_model = m
                            break
                if not next_model:
                    break

                tried_models.add(next_model.lower())
                attempts += 1
                yielded_any = False
                collected: list[str] = []
                try:
                    if prov in ("groq", "nvidia"):
                        url = GROQ_URL if prov == "groq" else NVIDIA_URL
                        stream_filter = ReasoningFilter()
                        for delta in self._stream_openai_compat(url, prov, key, next_model, system, clean_user):
                            clean = stream_filter.feed(delta)
                            if clean:
                                yielded_any = True
                                collected.append(clean)
                                yield clean
                        tail = stream_filter.flush()
                        if tail:
                            yielded_any = True
                            collected.append(tail)
                            yield tail
                        used_model = next_model
                    else:
                        raw = self._call_gemini(key, next_model, system, clean_user)
                        used_model = self.models.get("gemini", next_model)
                        safe_chunk = enforce_hinglish_only(strip_reasoning(raw))
                        if safe_chunk:
                            yielded_any = True
                            collected.append(safe_chunk)
                            yield safe_chunk

                    self.breaker.record_success(prov)
                    self.models[prov] = used_model
                    self.active_discovered_models[prov] = used_model
                    full_safe = enforce_hinglish_only("".join(collected))
                    if self.memory and full_safe:
                        self.memory.add("user", clean_user)
                        self.memory.add("assistant", full_safe)
                    return
                except Exception as exc:
                    if yielded_any:
                        # Already streamed partial reply; persist what we have and return cleanly
                        full_safe = enforce_hinglish_only("".join(collected))
                        if self.memory and full_safe:
                            self.memory.add("user", clean_user)
                            self.memory.add("assistant", full_safe)
                        return
                    code = getattr(exc, "status_code", 0)
                    err_txt = scrub_api_secrets(str(exc))
                    errors.append(f"{prov}({next_model}): {err_txt}")
                    if code in (401, 403):
                        self.breaker.record_auth_failure(prov)
                        break
                    if code in (404, 410):
                        exhausted_404_410 = True
                        self.mark_model_dead(prov, next_model)
                        if not refreshed and self._allow_live_discovery_in_chat:
                            refreshed = True
                            cand_queue = self._candidate_models_for_provider(prov, force_refresh=True)
                        continue
                    if code in (429, 500, 502, 503, 504) or isinstance(exc, (TimeoutError, ConnectionError, OSError)):
                        self.breaker.record_failure(prov)
                    break

            if exhausted_404_410 and not self.breaker.is_open(prov):
                self.breaker.record_failure(prov)

        joined = " | ".join(errors)
        log.warning("LLM stream_chat failover exhausted: %s", joined)
        raise LLMFailoverError("All providers failed: " + joined)

    def _discover_nvidia_vision_models(self, key: str) -> list[str]:
        """Discover live vision-capable NVIDIA NIM models from /models (zero dead hardcoded 90b EOL IDs)."""
        discovered: list[str] = []
        try:
            avail = self.list_models("nvidia", force_refresh=False)
            for mid in avail:
                low = mid.lower()
                if any(tok in low for tok in ("vision", "-vl", "multimodal", "vlm")) and "90b-vision" not in low:
                    if mid not in discovered:
                        discovered.append(mid)
        except Exception:
            pass
        for fb in NVIDIA_VISION_MODELS:
            if fb not in discovered:
                discovered.append(fb)
        return discovered

    def vision(self, prompt: str, image_jpeg: bytes) -> ChatResult:
        """Analyze image via Gemini vision first, NVIDIA NIM vision fallback with 404/410 model rotation."""
        clean_prompt = enforce_hinglish_only(prompt, fallback="Describe this screen.")
        system = inject_hinglish_system_prompt(self.persona_prompt, self.language_mode)
        order = [p for p in ("gemini", "nvidia") if self.vault.has_key(p) and not self.breaker.is_open(p)]
        if not order:
            raise LLMFailoverError("No vision provider (Gemini/NVIDIA) available.")

        errors: list[str] = []
        for idx, prov in enumerate(order):
            key = self.vault.get_key_safe(prov) or ""
            if prov == "gemini":
                try:
                    model = self.models.get("gemini", DEFAULT_MODELS["gemini"])
                    raw = self._call_gemini(key, model, system, clean_prompt, image_jpeg=image_jpeg)
                    self.breaker.record_success(prov)
                    return ChatResult(text=enforce_hinglish_only(raw), provider=prov, model=model, used_failover=(idx > 0))
                except Exception as exc:
                    self.breaker.record_failure(prov)
                    errors.append(f"{prov}: {scrub_api_secrets(str(exc))}")
            else:
                candidates = self._discover_nvidia_vision_models(key)
                last_exc: Exception | None = None
                for model in candidates[:4]:
                    try:
                        raw = self._call_openai_compat(NVIDIA_URL, "nvidia", key, model, system, clean_prompt, image_jpeg=image_jpeg)
                        self.breaker.record_success(prov)
                        return ChatResult(text=enforce_hinglish_only(raw), provider=prov, model=model, used_failover=(idx > 0))
                    except Exception as exc:
                        last_exc = exc
                        err_s = str(exc)
                        if "404" in err_s or "410" in err_s or "not found" in err_s.lower() or "gone" in err_s.lower():
                            continue
                        break
                self.breaker.record_failure(prov)
                errors.append(f"{prov}: {scrub_api_secrets(str(last_exc or 'vision error'))}")
        raise LLMFailoverError("Vision failed: " + " | ".join(errors))

    def transcribe(self, wav_bytes: bytes) -> ProviderResult:
        """Transcribe WAV via Groq whisper-large-v3-turbo (Hinglish bias), Gemini fallback."""
        from jimmy_desktop.voice.stt_tts import VoiceEngine

        eng = VoiceEngine(self.vault, http_post=self._post)
        txt = eng.transcribe_wav(wav_bytes)
        if txt:
            return ProviderResult(ok=True, provider="stt", status_code=200, data=txt)
        return ProviderResult(ok=False, provider="stt", status_code=0, parsed_error="Transcription failed")

    def list_models(self, provider: str) -> ProviderResult:
        res = self.validate_key_detailed(provider)
        return ProviderResult(
            ok=res.ok,
            provider=res.provider,
            status_code=res.status_code,
            parsed_error=res.parsed_error,
            fix_hint=res.fix_hint,
            data=res.models,
        )

    def validate(self, provider: str) -> ProviderResult:
        res = self.validate_key_detailed(provider)
        return ProviderResult(
            ok=res.ok,
            provider=res.provider,
            status_code=res.status_code,
            parsed_error=res.parsed_error,
            fix_hint=res.fix_hint,
            data={"selected_model": res.selected_model, "diagnostic": res.diagnostic},
        )

    def validate_key_detailed(self, provider: str) -> KeyValidationResult:
        """Diagnostic key validator for Groq, Gemini (AIza & AQ.), and NVIDIA NIM."""
        prov = provider.strip().lower()
        key = self.vault.get_key_safe(prov)
        if not key:
            return KeyValidationResult(False, prov, "none", 0, "No API key stored in DPAPI vault.", fix_hint="Paste API key and click Save.")

        mismatch = check_key_provider_mismatch(prov, key)
        if mismatch:
            return KeyValidationResult(
                False,
                prov,
                detect_key_prefix(key),
                0,
                f"{mismatch} | Fix: Paste this key into the matching provider field.",
                parsed_error=mismatch,
                fix_hint="Paste this key into the matching provider field.",
            )

        try:
            if prov == "groq":
                resp = self._get(
                    GROQ_MODELS_URL,
                    headers={"Authorization": f"Bearer {key}"},
                    timeout=self.timeout_sec,
                )
                if resp.status_code == 200:
                    models_list = [str(m.get("id", "")) for m in ((resp.json() or {}).get("data") or [])]
                    chat_models = rank_chat_models("groq", models_list)
                    chosen = chat_models[0] if chat_models else select_best_groq_model(models_list)
                    self.models["groq"] = chosen
                    self.active_discovered_models["groq"] = chosen
                    if chat_models:
                        with self._lock:
                            self._model_cache["groq"] = (self._clock(), chat_models)
                    return KeyValidationResult(
                        True,
                        "groq",
                        "gsk_bearer",
                        200,
                        f"Groq verified! {len(chat_models)} chat models accessible via /openai/v1/models (selected {chosen}).",
                        selected_model=chosen,
                        models=chat_models or models_list,
                    )
                err = _extract_http_error(resp)
                hint = _fix_hint_for_status("groq", resp.status_code, endpoint=GROQ_MODELS_URL, retry_after=_retry_after_from_resp(resp))
                return KeyValidationResult(False, "groq", "gsk_bearer", resp.status_code, f"Groq HTTP {resp.status_code}: {err} | Fix: {hint}", parsed_error=err, fix_hint=hint)

            if prov == "gemini":
                if key.startswith("AQ."):
                    base_model = self.models.get("gemini", DEFAULT_MODELS["gemini"])
                    prefs = [base_model] + [m for m in GEMINI_MODEL_PREFS if m != base_model]
                    last_resp = None
                    last_url = ""
                    for cand_model in prefs:
                        url = GEMINI_VERTEX_EXPRESS_URL.format(model=cand_model) + f"?key={key}"
                        last_url = GEMINI_VERTEX_EXPRESS_URL.format(model=cand_model)
                        resp = self._post(
                            url,
                            headers={"Content-Type": "application/json"},
                            json={"contents": [{"role": "user", "parts": [{"text": "hi"}]}]},
                            timeout=self.timeout_sec,
                        )
                        last_resp = resp
                        if resp.status_code == 200:
                            self.models["gemini"] = cand_model
                            return KeyValidationResult(
                                True,
                                "gemini",
                                "vertex_express_aq",
                                200,
                                f"Gemini Vertex Express (AQ.) verified with {cand_model}!",
                                selected_model=cand_model,
                                models=prefs,
                            )
                        if resp.status_code != 404:
                            break
                    assert last_resp is not None
                    err = _extract_http_error(last_resp)
                    hint = _fix_hint_for_status("gemini", last_resp.status_code, endpoint=last_url, model=prefs[-1], retry_after=_retry_after_from_resp(last_resp))
                    return KeyValidationResult(False, "gemini", "vertex_express_aq", last_resp.status_code, f"Gemini Vertex Express HTTP {last_resp.status_code}: {err} | Fix: {hint}", parsed_error=err, fix_hint=hint)

                # AIza... -> generativelanguage.googleapis.com ONLY
                resp = self._get(f"{GEMINI_MODELS_URL}?key={key}", timeout=self.timeout_sec)
                if resp.status_code == 200:
                    models_list = [str(m.get("name", "")).replace("models/", "") for m in ((resp.json() or {}).get("models") or [])]
                    ranked_gem = rank_chat_models("gemini", models_list)
                    chosen = ranked_gem[0] if ranked_gem else (models_list[0] if models_list else DEFAULT_MODELS["gemini"])
                    self.models["gemini"] = chosen
                    self.active_discovered_models["gemini"] = chosen
                    if ranked_gem:
                        with self._lock:
                            self._model_cache["gemini"] = (self._clock(), ranked_gem)
                    return KeyValidationResult(
                        True,
                        "gemini",
                        "ai_studio_aiza",
                        200,
                        f"Gemini AI Studio (AIza) verified! {len(models_list)} models available (selected {chosen}).",
                        selected_model=chosen,
                        models=ranked_gem or models_list,
                    )
                err = _extract_http_error(resp)
                hint = _fix_hint_for_status("gemini", resp.status_code, endpoint=GEMINI_MODELS_URL, retry_after=_retry_after_from_resp(resp))
                return KeyValidationResult(False, "gemini", "ai_studio_aiza", resp.status_code, f"Gemini AI Studio HTTP {resp.status_code}: {err} | Fix: {hint}", parsed_error=err, fix_hint=hint)

            if prov == "nvidia":
                resp = self._get(
                    NVIDIA_MODELS_URL,
                    headers={"Authorization": f"Bearer {key}"},
                    timeout=self.timeout_sec,
                )
                if resp.status_code == 200:
                    models_list = [str(m.get("id", "")) for m in ((resp.json() or {}).get("data") or [])]
                    ranked = rank_chat_models("nvidia", models_list)
                    chosen = ranked[0] if ranked else DEFAULT_MODELS["nvidia"]
                    self.models["nvidia"] = chosen
                    self.active_discovered_models["nvidia"] = chosen
                    if ranked:
                        with self._lock:
                            self._model_cache["nvidia"] = (self._clock(), ranked)
                    return KeyValidationResult(
                        True,
                        "nvidia",
                        "nvapi_bearer",
                        200,
                        f"NVIDIA NIM verified! {len(ranked)} chat models accessible (selected {chosen}).",
                        selected_model=chosen,
                        models=ranked or models_list,
                    )
                err = _extract_http_error(resp)
                hint = _fix_hint_for_status("nvidia", resp.status_code, endpoint=NVIDIA_MODELS_URL, retry_after=_retry_after_from_resp(resp))
                return KeyValidationResult(False, "nvidia", "nvapi_bearer", resp.status_code, f"NVIDIA NIM HTTP {resp.status_code}: {err} | Fix: {hint}", parsed_error=err, fix_hint=hint)

            return KeyValidationResult(False, prov, "unknown", 0, f"Unsupported provider: {prov}")
        except Exception as exc:
            err = scrub_api_secrets(str(exc))
            hint = _fix_hint_for_status(prov, 0)
            return KeyValidationResult(False, prov, "exception", 0, f"Network/Timeout error: {err} | Fix: {hint}", parsed_error=err, fix_hint=hint)

    def test_key(self, provider: str) -> tuple[bool, str]:
        res = self.validate_key_detailed(provider)
        return (res.ok, res.diagnostic)


def export_memories_jsonl(memory: Any, out_path: Path | None = None, limit: int = 500) -> str:
    """Export scrubbed, zero-Devanagari memory records as JSONL from LongTermMemory or duck-typed store."""
    lines: list[str] = []
    if memory is not None and hasattr(memory, "list_rows"):
        rows = memory.list_rows(limit=limit)
        for row_id, role, content, created_at in reversed(rows):
            rec = {
                "id": int(row_id),
                "role": str(role),
                "content": enforce_hinglish_only(scrub_api_secrets(content), fallback=""),
                "created_at": str(created_at),
            }
            lines.append(json.dumps(rec, ensure_ascii=True))
    elif memory is not None and hasattr(memory, "db_path"):
        db_p = Path(memory.db_path)
        if db_p.exists():
            import sqlite3

            try:
                conn = sqlite3.connect(str(db_p))
                try:
                    cur = conn.execute(
                        "SELECT id, role, text, ts FROM turns ORDER BY id DESC LIMIT ?",
                        (int(limit),),
                    )
                    rows = cur.fetchall()
                finally:
                    conn.close()
                for row_id, role, content, ts_val in reversed(rows):
                    rec = {
                        "id": int(row_id),
                        "role": str(role),
                        "content": enforce_hinglish_only(scrub_api_secrets(str(content)), fallback=""),
                        "created_at": str(ts_val),
                    }
                    lines.append(json.dumps(rec, ensure_ascii=True))
            except Exception:
                pass
    payload = "\n".join(lines) + ("\n" if lines else "")
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload, encoding="utf-8")
    return payload
