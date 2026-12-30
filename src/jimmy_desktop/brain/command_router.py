"""Unified Command Router & Audio Output Mutual-Exclusion Coordinator.

Enforces ONE deterministic routing policy for all typed inputs across:
- Floating Command Bar (Ctrl+Space)
- Edge Dock Quick Chat
- Mia Studio Chat / Command Box
- Overlay Commands

Guarantees:
1. Explicit local OS/pose commands execute immediately with zero legacy TTS spam when Gemini Live is active.
2. Conversational greetings ("hello", "hi", "namaste", etc.) may trigger a non-blocking visual wave animation
   WITHOUT firing LocalReplyEngine / edge-tts when Gemini Live or an online Standard LLM is active.
3. LocalReplyEngine is used ONLY when offline, keyless, or when all cloud LLM providers fail/circuit-break.
4. Strict audio output mutual exclusion: Gemini Live and Standard edge-tts NEVER overlap.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from typing import Any, Callable

from jimmy_desktop.brain.local_replies import (
    ACTION_INTENTS,
    LocalReplyEngine,
    all_providers_unavailable,
    get_local_reply_engine,
)
from jimmy_desktop.voice.hinglish_guard import enforce_hinglish_only

CONVERSATIONAL_GREET_INTENTS: frozenset[str] = frozenset({"greet", "bye"})
CONVERSATIONAL_SLEEP_INTENTS: frozenset[str] = frozenset({"sleep"})
EXPLICIT_LOCAL_ACTION_INTENTS: frozenset[str] = ACTION_INTENTS - CONVERSATIONAL_GREET_INTENTS
NO_API_KEY_HINT = "Tip: Add your API key in Settings -> AI & Keys for live AI voice & chat."

_EXPLICIT_VISION_RE = re.compile(
    r"\b(?:screen\s+pe\s+ye\s+kya|what\s+is\s+on\s+(?:my\s+)?screen|screen\s+dekho|analyze\s+screen|"
    r"look\s+at\s+(?:my\s+)?screen|guide\s+me|highlight\s+|click\s+on\s+|click\s+the\s+|"
    r"press\s+the\s+button|screen\s+capture|find\s+on\s+screen)\b",
    re.IGNORECASE,
)


def is_explicit_screen_vision_request(text: str) -> bool:
    """Return True ONLY for explicit screen-inspection or visual-guide commands (NEVER greetings/normal chat)."""
    return bool(_EXPLICIT_VISION_RE.search(text or ""))


def is_explicit_local_action_intent(intent: str | None) -> bool:
    """Return True for OS/pose/control actions that execute locally (excludes conversational greet/bye)."""
    return (intent or "").strip().lower() in EXPLICIT_LOCAL_ACTION_INTENTS


def is_conversational_greeting_intent(intent: str | None) -> bool:
    """Return True for greetings/farewells that should trigger visual wave + route to active AI engine."""
    return (intent or "").strip().lower() in CONVERSATIONAL_GREET_INTENTS


@dataclass(frozen=True)
class RouteOutcome:
    """Structured result of UnifiedCommandRouter.route_text()."""

    route: str  # "empty" | "local_action" | "gemini_live" | "standard_llm" | "local_offline"
    text: str
    entrypoint: str
    intent: str = ""
    visual_wave_triggered: bool = False
    used_local_reply_engine: bool = False
    spoke_standard_tts: bool = False
    reply_text: str = ""
    hint_text: str = ""


class AudioOutputCoordinator:
    """Thread-safe mutual-exclusion coordinator between Gemini Live PCM playback and Standard edge-tts."""

    def __init__(
        self,
        *,
        voice_engine_mode_getter: Callable[[], str] | None = None,
        has_gemini_key_getter: Callable[[], bool] | None = None,
        gemini_live_ctrl: Any = None,
        voice_engine: Any = None,
        voice_ctrl: Any = None,
        standard_speak_fn: Callable[[str, Callable[[], None] | None], None] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._voice_engine_mode_getter = voice_engine_mode_getter or (lambda: "standard")
        self._has_gemini_key_getter = has_gemini_key_getter or (lambda: False)
        self._gemini_live_ctrl = gemini_live_ctrl
        self._voice_engine = voice_engine
        self._voice_ctrl = voice_ctrl
        self._standard_speak_fn = standard_speak_fn

    def bind(
        self,
        *,
        gemini_live_ctrl: Any = None,
        voice_engine: Any = None,
        voice_ctrl: Any = None,
        standard_speak_fn: Callable[[str, Callable[[], None] | None], None] | None = None,
    ) -> None:
        with self._lock:
            if gemini_live_ctrl is not None:
                self._gemini_live_ctrl = gemini_live_ctrl
            if voice_engine is not None:
                self._voice_engine = voice_engine
            if voice_ctrl is not None:
                self._voice_ctrl = voice_ctrl
            if standard_speak_fn is not None:
                self._standard_speak_fn = standard_speak_fn

    def is_gemini_live_selected(self) -> bool:
        try:
            mode = str(self._voice_engine_mode_getter() or "standard").strip().lower()
        except Exception:
            mode = "standard"
        if mode != "gemini_live":
            return False
        try:
            return bool(self._has_gemini_key_getter())
        except Exception:
            return False

    def is_gemini_live_playing(self) -> bool:
        ctrl = self._gemini_live_ctrl
        if ctrl is None:
            return False
        pq = getattr(ctrl, "playback_queue", None)
        if pq is not None and bool(getattr(pq, "is_playing", False)):
            return True
        return bool(getattr(ctrl, "is_playing", False))

    def is_gemini_live_running(self) -> bool:
        ctrl = self._gemini_live_ctrl
        if ctrl is None:
            return False
        return bool(getattr(ctrl, "running", False))

    def cancel_standard_tts(self) -> None:
        """Immediately abort any in-flight edge-tts / LocalReplyAudioCache playback."""
        with self._lock:
            vc = self._voice_ctrl
            ve = self._voice_engine
        if vc is not None:
            cancel = getattr(vc, "cancel_playback", None)
            if callable(cancel):
                try:
                    cancel()
                except Exception:
                    pass
        if ve is not None:
            for meth in ("stop_speaking", "stop_playback"):
                fn = getattr(ve, meth, None)
                if callable(fn):
                    try:
                        fn()
                    except Exception:
                        pass

    def prepare_for_gemini_live(self) -> None:
        """Called before Gemini Live handles a text turn or plays incoming 24kHz PCM audio."""
        self.cancel_standard_tts()

    def can_speak_standard(self, *, allow_when_gemini_selected: bool = False) -> bool:
        """Return True strictly when Standard edge-tts is allowed without colliding with Gemini Live."""
        if self.is_gemini_live_playing():
            return False
        if not allow_when_gemini_selected and self.is_gemini_live_selected():
            return False
        if self.is_gemini_live_running() and not allow_when_gemini_selected:
            return False
        return True

    def speak_standard(
        self,
        text: str,
        *,
        reveal_fn: Callable[[], None] | None = None,
        allow_when_gemini_selected: bool = False,
    ) -> bool:
        """Speak via Standard edge-tts ONLY if Gemini Live is not active/playing.

        Returns True if Standard TTS was dispatched, False if suppressed for mutual exclusion.
        Always invokes `reveal_fn` when suppressed so visual bubbles/HUD still update cleanly.
        """
        clean = enforce_hinglish_only((text or "").strip(), fallback="")
        if not clean or not self.can_speak_standard(allow_when_gemini_selected=allow_when_gemini_selected):
            if callable(reveal_fn):
                try:
                    reveal_fn()
                except Exception:
                    pass
            return False
        with self._lock:
            fn = self._standard_speak_fn
        if callable(fn):
            fn(clean, reveal_fn)
            return True
        if callable(reveal_fn):
            try:
                reveal_fn()
            except Exception:
                pass
        return False


class UnifiedCommandRouter:
    """Single deterministic router for all typed inputs across Floating Bar, Quick Chat, Studio Chat & Overlay."""

    def __init__(
        self,
        *,
        router: Any,
        llm_client: Any = None,
        local_engine: LocalReplyEngine | None = None,
        audio_coordinator: AudioOutputCoordinator | None = None,
        gemini_live_ctrl: Any = None,
        voice_engine_mode_getter: Callable[[], str] | None = None,
        has_gemini_key_getter: Callable[[], bool] | None = None,
        has_any_api_key_getter: Callable[[], bool] | None = None,
        smart_replies_online_getter: Callable[[], bool] | None = None,
        vision_mode_getter: Callable[[], str] | None = None,
        char_name_getter: Callable[[], str] | None = None,
        char_id_getter: Callable[[], str] | None = None,
        long_term_memory: Any = None,
        on_local_action: Callable[[str, dict[str, Any], str, bool, str], str] | None = None,
        on_visual_wave: Callable[[], None] | None = None,
        on_online_llm: Callable[[str, str], None] | None = None,
        on_offline_reply: Callable[[str, str, str], None] | None = None,
        on_no_key_hint: Callable[[str], None] | None = None,
        capture_jpeg_fn: Callable[[], bytes | None] | None = None,
        on_gemini_live_waking: Callable[[], None] | None = None,
        on_wake_from_sleep: Callable[[], None] | None = None,
        on_sleep_requested: Callable[[], None] | None = None,
        mic_is_on_getter: Callable[[], bool] | None = None,
    ) -> None:
        self.router = router
        self.llm_client = llm_client
        self.local_engine = local_engine or get_local_reply_engine()
        self._voice_engine_mode_getter = voice_engine_mode_getter or (lambda: "standard")
        self._has_gemini_key_getter = has_gemini_key_getter or (lambda: False)
        self._has_any_api_key_getter = has_any_api_key_getter
        self._smart_replies_online_getter = smart_replies_online_getter or (lambda: True)
        self._vision_mode_getter = vision_mode_getter or (lambda: "off")
        self._char_name_getter = char_name_getter or (lambda: "Mia")
        self._char_id_getter = char_id_getter or (lambda: "cutiepie")
        self.long_term_memory = long_term_memory
        self.gemini_live_ctrl = gemini_live_ctrl
        self.audio = audio_coordinator or AudioOutputCoordinator(
            voice_engine_mode_getter=self._voice_engine_mode_getter,
            has_gemini_key_getter=self._has_gemini_key_getter,
            gemini_live_ctrl=gemini_live_ctrl,
        )
        self._on_local_action = on_local_action
        self._on_visual_wave = on_visual_wave
        self._on_online_llm = on_online_llm
        self._on_offline_reply = on_offline_reply
        self._on_no_key_hint = on_no_key_hint
        self._capture_jpeg_fn = capture_jpeg_fn
        self._on_gemini_live_waking = on_gemini_live_waking
        self._on_wake_from_sleep = on_wake_from_sleep
        self._on_sleep_requested = on_sleep_requested
        self._mic_is_on_getter = mic_is_on_getter
        self._hint_shown = False

    def _has_any_api_key(self) -> bool:
        if callable(self._has_any_api_key_getter):
            try:
                return bool(self._has_any_api_key_getter())
            except Exception:
                return False
        if self._has_gemini_key_getter():
            return True
        return not all_providers_unavailable(self.llm_client)

    def _send_to_gemini_live(self, clean: str) -> bool:
        ctrl = self.gemini_live_ctrl
        if ctrl is None:
            return False
        send_fn = getattr(ctrl, "send_text_command", None)
        if not callable(send_fn):
            return False
        self.audio.prepare_for_gemini_live()
        jpg = self._capture_jpeg_fn() if callable(self._capture_jpeg_fn) else None
        was_running = bool(getattr(ctrl, "running", False))
        mic_on = bool(self._mic_is_on_getter()) if callable(self._mic_is_on_getter) else True
        try:
            ok = bool(send_fn(clean, jpeg_bytes=jpg, auto_start=True, mic_enabled=mic_on))
        except TypeError:
            try:
                ok = bool(send_fn(clean, jpeg_bytes=jpg, auto_start=True))
            except TypeError:
                if not was_running:
                    start_fn = getattr(ctrl, "start", None)
                    if callable(start_fn):
                        try:
                            if not start_fn():
                                return False
                        except Exception:
                            return False
                ok = bool(send_fn(clean, jpeg_bytes=jpg))
        if ok and callable(self._on_gemini_live_waking):
            try:
                self._on_gemini_live_waking()
            except Exception:
                pass
        return ok

    def route_text(self, text: str, *, entrypoint: str = "studio_chat") -> RouteOutcome:
        """Deterministically route typed text from any UI entrypoint."""
        clean = enforce_hinglish_only((text or "").strip(), fallback="")
        if not clean:
            return RouteOutcome(route="empty", text="", entrypoint=entrypoint)

        dec = self.router.route(clean, log_sample=True) if self.router is not None else None
        intent = dec.intent if dec is not None else ""
        params = dict(dec.params) if dec is not None else {}

        # Explicit non-sleep typed command wakes Mia from locked sleep cleanly
        if intent not in CONVERSATIONAL_SLEEP_INTENTS and callable(self._on_wake_from_sleep):
            try:
                self._on_wake_from_sleep()
            except Exception:
                pass

        # Sleep request in active Gemini Live mode: let Mia reply warmly in persona, then park & lock sleep on turnComplete
        if intent in CONVERSATIONAL_SLEEP_INTENTS and self.audio.is_gemini_live_selected():
            if self._send_to_gemini_live(clean):
                if callable(self._on_sleep_requested):
                    try:
                        self._on_sleep_requested()
                    except Exception:
                        pass
                return RouteOutcome(
                    route="gemini_live",
                    text=clean,
                    entrypoint=entrypoint,
                    intent=intent,
                    visual_wave_triggered=False,
                    used_local_reply_engine=False,
                    spoke_standard_tts=False,
                )

        # 1. Explicit local OS/pose commands execute immediately with zero legacy TTS spam when Gemini Live is active
        if is_explicit_local_action_intent(intent):
            speak_local = self.audio.can_speak_standard()
            reply_txt = ""
            if callable(self._on_local_action):
                reply_txt = str(self._on_local_action(intent, params, clean, speak_local, entrypoint) or "")
            return RouteOutcome(
                route="local_action",
                text=clean,
                entrypoint=entrypoint,
                intent=intent,
                visual_wave_triggered=(intent == "wave"),
                used_local_reply_engine=False,
                spoke_standard_tts=speak_local,
                reply_text=reply_txt,
            )

        # 2. Conversational greetings ("hello", "hi", "namaste", "bye"): trigger non-blocking visual wave ONLY
        visual_wave = False
        if is_conversational_greeting_intent(intent):
            visual_wave = True
            if callable(self._on_visual_wave):
                try:
                    self._on_visual_wave()
                except Exception:
                    pass

        # 3. Vision mode (guide/act) routes through ScreenAgent ONLY on explicit screen-inspection requests
        vision_mode = str(self._vision_mode_getter() or "off").strip().lower()
        if (
            vision_mode in ("guide", "act")
            and not visual_wave
            and is_explicit_screen_vision_request(clean)
            and callable(self._on_online_llm)
        ):
            self._on_online_llm(clean, entrypoint)
            return RouteOutcome(
                route="standard_llm",
                text=clean,
                entrypoint=entrypoint,
                intent=intent,
                visual_wave_triggered=visual_wave,
                used_local_reply_engine=False,
                spoke_standard_tts=False,
            )

        # 4. Active Gemini Live mode with Gemini key: ALWAYS route directly to Gemini Live (never LocalReplyEngine)
        if self.audio.is_gemini_live_selected():
            if self._send_to_gemini_live(clean):
                return RouteOutcome(
                    route="gemini_live",
                    text=clean,
                    entrypoint=entrypoint,
                    intent=intent,
                    visual_wave_triggered=visual_wave,
                    used_local_reply_engine=False,
                    spoke_standard_tts=False,
                )

        # 5. Active Standard mode with online cloud LLM key: route directly to live LLM (never canned LocalReplyEngine)
        smart_online = bool(self._smart_replies_online_getter())
        if smart_online and not all_providers_unavailable(self.llm_client):
            if callable(self._on_online_llm):
                self._on_online_llm(clean, entrypoint)
            return RouteOutcome(
                route="standard_llm",
                text=clean,
                entrypoint=entrypoint,
                intent=intent,
                visual_wave_triggered=visual_wave,
                used_local_reply_engine=False,
                spoke_standard_tts=False,
            )

        # 6. Offline / zero API keys / Smart Replies OFF: concise status fallback (NO canned greeting chatter)
        char_id = str(self._char_id_getter() or "cutiepie")
        char_name = str(self._char_name_getter() or "Mia")
        reason = "smart_replies_off" if not smart_online else "offline"
        reply_txt = self.local_engine.fallback_reply(char_name=char_name, reason=reason)

        if self.long_term_memory is not None:
            try:
                self.long_term_memory.record_turn_async(char_id, "user", clean, extract_facts=not visual_wave)
                self.long_term_memory.record_turn_async(char_id, "assistant", reply_txt, extract_facts=False)
            except Exception:
                pass

        hint_text = ""
        if not self._has_any_api_key() and not self._hint_shown:
            self._hint_shown = True
            hint_text = NO_API_KEY_HINT
            if callable(self._on_no_key_hint):
                try:
                    self._on_no_key_hint(hint_text)
                except Exception:
                    pass

        spoke_std = False
        if callable(self._on_offline_reply):
            self._on_offline_reply(reply_txt, clean, entrypoint)
            spoke_std = self.audio.can_speak_standard()

        return RouteOutcome(
            route="local_offline",
            text=clean,
            entrypoint=entrypoint,
            intent=intent,
            visual_wave_triggered=visual_wave,
            used_local_reply_engine=True,
            spoke_standard_tts=spoke_std,
            reply_text=reply_txt,
            hint_text=hint_text,
        )


__all__ = [
    "AudioOutputCoordinator",
    "CONVERSATIONAL_GREET_INTENTS",
    "EXPLICIT_LOCAL_ACTION_INTENTS",
    "NO_API_KEY_HINT",
    "RouteOutcome",
    "UnifiedCommandRouter",
    "is_conversational_greeting_intent",
    "is_explicit_local_action_intent",
    "is_explicit_screen_vision_request",
]
