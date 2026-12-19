"""CompanionStateBus: single QObject source of truth across overlay, dock, studio, voice, and vision."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime

from PySide6.QtCore import QObject, Signal

VALID_VOICE_ACTIVITIES = ("off", "idle", "listening", "thinking", "speaking")
VALID_CAMERA_STATES = ("CAMERA_OFF", "MASTER_VERIFIED", "DISTRACTED_AWAY", "STRANGER_LOCK")
VALID_VISION_MODES = ("off", "guide", "act")
VALID_BEHAVIORS = ("FREE_ROAM", "PERCH", "SLEEP")
VALID_POSTURE_MODES = ("TASKBAR_HALF_SIT", "SIDE_SWING", "TOP_PERCH", "FREE_ROAM")


@dataclass(frozen=True)
class BusEvent:
    ts_iso: str
    kind: str
    value: str


class CompanionStateBus(QObject):
    """Single source of truth for companion runtime state across all phases."""

    voice_on_changed = Signal(bool)
    voice_activity_changed = Signal(str)
    audio_rms_changed = Signal(float)
    camera_state_changed = Signal(str)
    camera_gestures_changed = Signal(bool)
    gesture_status_changed = Signal(str)
    presence_changed = Signal(str)
    vision_mode_changed = Signal(str)
    behavior_changed = Signal(str)
    posture_mode_changed = Signal(str)
    auto_dodge_changed = Signal(bool)
    active_character_changed = Signal(str)
    mood_changed = Signal(str)
    busy_state_changed = Signal(bool)
    locked_changed = Signal(bool)
    user_transcript_changed = Signal(str)
    assistant_reply_changed = Signal(str)
    voice_status_changed = Signal(str)
    voice_mode_changed = Signal(str)
    latency_trace_updated = Signal(object)
    chat_expand_requested = Signal()
    live2d_quality_changed = Signal(str)
    foot_offset_changed = Signal(str, int)
    smart_replies_online_changed = Signal(bool)
    google_stt_fallback_changed = Signal(bool)
    wake_word_enabled_changed = Signal(bool)
    offline_tts_fallback_changed = Signal(bool)
    proactive_popups_enabled_changed = Signal(bool)
    voice_engine_mode_changed = Signal(str)
    selected_provider_changed = Signal(str)
    selected_model_changed = Signal(str, str)  # (provider, model_id)
    gemini_live_model_changed = Signal(str)
    live_echo_guard_changed = Signal(bool)
    desktop_approval_mode_changed = Signal(str)
    pointer_takeover_mode_changed = Signal(str)
    mia_scale_changed = Signal(float)
    brain_snapshot_changed = Signal(object)
    command_feedback = Signal(str, str)
    event_logged = Signal(object)

    def __init__(
        self,
        *,
        voice_on: bool = False,
        vision_mode: str = "off",
        behavior: str = "FREE_ROAM",
        posture_mode: str = "FREE_ROAM",
        auto_dodge_enabled: bool = False,
        active_character: str = "cutiepie",
        mood: str = "idle",
        camera_gestures_enabled: bool = False,
        smart_replies_online: bool = True,
        google_stt_fallback: bool = True,
        wake_word_enabled: bool = False,
        offline_tts_fallback: bool = False,
        proactive_popups_enabled: bool = False,
        voice_engine_mode: str = "gemini_live",
        selected_provider: str = "gemini",
        gemini_live_model: str = "gemini-4-live",
        live_echo_guard: bool = True,
        desktop_approval_mode: str = "hands_free",
        pointer_takeover_mode: str = "standard",
        mia_scale: float = 1.0,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._voice_on: bool = bool(voice_on)
        self._voice_activity: str = "idle" if self._voice_on else "off"
        self._audio_rms: float = 0.0
        self._camera_state: str = "CAMERA_OFF"
        self._camera_gestures_enabled: bool = bool(camera_gestures_enabled)
        self._gesture_status: str = "Gestures OFF"
        self._presence: str = "UNKNOWN"
        self._vision_mode: str = vision_mode if vision_mode in VALID_VISION_MODES else "off"
        self._behavior: str = behavior if behavior in VALID_BEHAVIORS else "FREE_ROAM"
        pm = (posture_mode or "FREE_ROAM").strip().upper()
        self._posture_mode: str = pm if pm in VALID_POSTURE_MODES else "FREE_ROAM"
        self._auto_dodge_enabled: bool = bool(auto_dodge_enabled)
        self._active_character: str = active_character or "cutiepie"
        self._mood: str = mood or "idle"
        self._busy_state: bool = False
        self._locked: bool = False
        self._user_transcript: str = ""
        self._assistant_reply: str = ""
        self._voice_status: str = ""
        self._voice_mode: str = "always_listening"
        self._smart_replies_online: bool = bool(smart_replies_online)
        self._google_stt_fallback: bool = bool(google_stt_fallback)
        self._wake_word_enabled: bool = bool(wake_word_enabled)
        self._offline_tts_fallback: bool = bool(offline_tts_fallback)
        self._proactive_popups_enabled: bool = bool(proactive_popups_enabled)
        vm = str(voice_engine_mode or "gemini_live").strip().lower()
        self._voice_engine_mode: str = vm if vm in ("standard", "gemini_live") else "gemini_live"
        sp = str(selected_provider or "gemini").strip().lower()
        self._selected_provider: str = sp if sp in ("gemini", "groq", "nvidia") else "gemini"
        self._gemini_live_model: str = str(gemini_live_model or "").strip() or "gemini-4-live"
        self._live_echo_guard: bool = bool(live_echo_guard)
        am = str(desktop_approval_mode or "hands_free").strip().lower()
        self._desktop_approval_mode: str = am if am in ("sensitive", "hands_free", "all") else "hands_free"
        ptm = str(pointer_takeover_mode or "standard").strip().lower()
        self._pointer_takeover_mode: str = ptm if ptm in ("sensitive", "standard", "controller") else "standard"
        self._mia_scale: float = round(max(0.60, min(1.50, float(mia_scale))), 2)
        self._brain_snapshot: dict = {}
        self._events: deque[BusEvent] = deque(maxlen=200)

    def _record(self, kind: str, value: object) -> None:
        ev = BusEvent(
            ts_iso=datetime.now().strftime("%H:%M:%S"),
            kind=kind,
            value=str(value),
        )
        self._events.append(ev)
        self.event_logged.emit(ev)

    def recent_events(self, limit: int = 200) -> list[BusEvent]:
        items = list(self._events)
        return items[-max(1, limit) :]

    # -- Properties & setters --
    @property
    def voice_on(self) -> bool:
        return self._voice_on

    def set_voice_on(self, val: bool) -> None:
        b = bool(val)
        if b != self._voice_on:
            self._voice_on = b
            self._record("voice_on", b)
            self.voice_on_changed.emit(b)
        if not b and self._voice_activity != "off":
            self.set_voice_activity("off")
        elif b and self._voice_activity == "off":
            self.set_voice_activity("idle")

    @property
    def voice_activity(self) -> str:
        return self._voice_activity

    def set_voice_activity(self, val: str) -> None:
        norm = val if val in VALID_VOICE_ACTIVITIES else "off"
        if norm != self._voice_activity:
            self._voice_activity = norm
            self._record("voice_activity", norm)
            self.voice_activity_changed.emit(norm)

    @property
    def audio_rms(self) -> float:
        return self._audio_rms

    def set_audio_rms(self, rms: float) -> None:
        clamped = max(0.0, min(1.0, float(rms)))
        if abs(clamped - self._audio_rms) > 1e-4:
            self._audio_rms = clamped
            self.audio_rms_changed.emit(clamped)

    @property
    def camera_state(self) -> str:
        return self._camera_state

    def set_camera_state(self, val: str) -> None:
        norm = val if val in VALID_CAMERA_STATES else "CAMERA_OFF"
        if norm != self._camera_state:
            self._camera_state = norm
            self._record("camera_state", norm)
            self.camera_state_changed.emit(norm)

    @property
    def presence(self) -> str:
        return self._presence

    def set_presence(self, val: str) -> None:
        norm = (val or "UNKNOWN").strip()
        if norm != self._presence:
            self._presence = norm
            self._record("presence", norm)
            self.presence_changed.emit(norm)

    @property
    def vision_mode(self) -> str:
        return self._vision_mode

    def set_vision_mode(self, val: str) -> None:
        norm = (val or "off").strip().lower()
        if norm not in VALID_VISION_MODES:
            norm = "off"
        if norm != self._vision_mode:
            self._vision_mode = norm
            self._record("vision_mode", norm)
            self.vision_mode_changed.emit(norm)

    def cycle_vision_mode(self) -> str:
        order = VALID_VISION_MODES
        nxt = order[(order.index(self._vision_mode) + 1) % len(order)]
        self.set_vision_mode(nxt)
        return nxt

    @property
    def behavior(self) -> str:
        return self._behavior

    def set_behavior(self, val: str) -> None:
        norm = (val or "FREE_ROAM").strip().upper()
        if norm not in VALID_BEHAVIORS:
            norm = "FREE_ROAM"
        if norm != self._behavior:
            self._behavior = norm
            self._record("behavior", norm)
            self.behavior_changed.emit(norm)

    def cycle_behavior(self) -> str:
        order = VALID_BEHAVIORS
        nxt = order[(order.index(self._behavior) + 1) % len(order)]
        self.set_behavior(nxt)
        return nxt

    @property
    def active_character(self) -> str:
        return self._active_character

    def set_active_character(self, char_id: str) -> None:
        cid = (char_id or "yuki").strip()
        if cid != self._active_character:
            self._active_character = cid
            self._record("active_character", cid)
            self.active_character_changed.emit(cid)

    @property
    def mood(self) -> str:
        return self._mood

    def set_mood(self, val: str) -> None:
        m = (val or "idle").strip().lower()
        if m != self._mood:
            self._mood = m
            self._record("mood", m)
            self.mood_changed.emit(m)

    @property
    def busy_state(self) -> bool:
        return self._busy_state

    def set_busy_state(self, val: bool) -> None:
        b = bool(val)
        if b != self._busy_state:
            self._busy_state = b
            self._record("busy_state", b)
            self.busy_state_changed.emit(b)

    @property
    def locked(self) -> bool:
        return self._locked

    def set_locked(self, val: bool) -> None:
        b = bool(val)
        if b != self._locked:
            self._locked = b
            self._record("locked", b)
            self.locked_changed.emit(b)

    @property
    def posture_mode(self) -> str:
        return self._posture_mode

    def set_posture_mode(self, val: str) -> None:
        norm = (val or "FREE_ROAM").strip().upper()
        if norm not in VALID_POSTURE_MODES:
            norm = "FREE_ROAM"
        if norm != self._posture_mode:
            self._posture_mode = norm
            self._record("posture_mode", norm)
            self.posture_mode_changed.emit(norm)

    def cycle_posture_mode(self) -> str:
        order = VALID_POSTURE_MODES
        nxt = order[(order.index(self._posture_mode) + 1) % len(order)]
        self.set_posture_mode(nxt)
        return nxt

    @property
    def auto_dodge_enabled(self) -> bool:
        return self._auto_dodge_enabled

    def set_auto_dodge_enabled(self, val: bool) -> None:
        b = bool(val)
        if b != self._auto_dodge_enabled:
            self._auto_dodge_enabled = b
            self._record("auto_dodge", b)
            self.auto_dodge_changed.emit(b)

    @property
    def user_transcript(self) -> str:
        return self._user_transcript

    def set_user_transcript(self, text: str) -> None:
        clean = (text or "").strip()
        self._user_transcript = clean
        if clean:
            self._record("user_transcript", clean[:120])
        self.user_transcript_changed.emit(clean)

    @property
    def assistant_reply(self) -> str:
        return self._assistant_reply

    def set_assistant_reply(self, text: str) -> None:
        clean = (text or "").strip()
        self._assistant_reply = clean
        if clean:
            self._record("assistant_reply", clean[:120])
        self.assistant_reply_changed.emit(clean)

    @property
    def voice_status(self) -> str:
        return self._voice_status

    @property
    def voice_mode(self) -> str:
        return self._voice_mode

    def set_voice_mode(self, mode: str) -> None:
        from jimmy_desktop.voice.live_pipeline import normalize_voice_mode

        norm = normalize_voice_mode(mode)
        if norm != self._voice_mode:
            self._voice_mode = norm
            self._record("voice_mode", norm)
            self.voice_mode_changed.emit(norm)

    def emit_latency_trace(self, trace: object) -> None:
        self.latency_trace_updated.emit(trace)

    def set_voice_status(self, text: str) -> None:
        clean = (text or "").strip()
        if clean != self._voice_status:
            self._voice_status = clean
            self.voice_status_changed.emit(clean)

    @property
    def smart_replies_online(self) -> bool:
        return self._smart_replies_online

    def set_smart_replies_online(self, enabled: bool) -> None:
        b = bool(enabled)
        if b != self._smart_replies_online:
            self._smart_replies_online = b
            self._record("smart_replies_online", b)
            self.smart_replies_online_changed.emit(b)

    @property
    def google_stt_fallback(self) -> bool:
        return self._google_stt_fallback

    def set_google_stt_fallback(self, enabled: bool) -> None:
        b = bool(enabled)
        if b != self._google_stt_fallback:
            self._google_stt_fallback = b
            self._record("google_stt_fallback", b)
            self.google_stt_fallback_changed.emit(b)

    @property
    def wake_word_enabled(self) -> bool:
        return self._wake_word_enabled

    def set_wake_word_enabled(self, enabled: bool) -> None:
        b = bool(enabled)
        if b != self._wake_word_enabled:
            self._wake_word_enabled = b
            self._record("wake_word_enabled", b)
            self.wake_word_enabled_changed.emit(b)

    @property
    def offline_tts_fallback(self) -> bool:
        return self._offline_tts_fallback

    def set_offline_tts_fallback(self, enabled: bool) -> None:
        b = bool(enabled)
        if b != self._offline_tts_fallback:
            self._offline_tts_fallback = b
            self._record("offline_tts_fallback", b)
            self.offline_tts_fallback_changed.emit(b)

    @property
    def proactive_popups_enabled(self) -> bool:
        return self._proactive_popups_enabled

    def set_proactive_popups_enabled(self, enabled: bool) -> None:
        b = bool(enabled)
        if b != self._proactive_popups_enabled:
            self._proactive_popups_enabled = b
            self._record("proactive_popups_enabled", b)
            self.proactive_popups_enabled_changed.emit(b)

    @property
    def voice_engine_mode(self) -> str:
        return self._voice_engine_mode

    def set_voice_engine_mode(self, mode: str) -> None:
        norm = str(mode or "standard").strip().lower()
        if norm not in ("standard", "gemini_live"):
            norm = "standard"
        if norm != self._voice_engine_mode:
            self._voice_engine_mode = norm
            self._record("voice_engine_mode", norm)
            self.voice_engine_mode_changed.emit(norm)

    @property
    def selected_provider(self) -> str:
        return self._selected_provider

    def set_selected_provider(self, provider: str) -> None:
        norm = str(provider or "gemini").strip().lower()
        if norm not in ("gemini", "groq", "nvidia"):
            norm = "gemini"
        if norm != self._selected_provider:
            self._selected_provider = norm
            self._record("selected_provider", norm)
            self.selected_provider_changed.emit(norm)

    @property
    def gemini_live_model(self) -> str:
        return self._gemini_live_model

    def set_gemini_live_model(self, model_id: str) -> None:
        clean = str(model_id or "").strip()
        if clean != self._gemini_live_model:
            self._gemini_live_model = clean
            self._record("gemini_live_model", clean or "auto")
            self.gemini_live_model_changed.emit(clean)

    @property
    def live_echo_guard(self) -> bool:
        return self._live_echo_guard

    def set_live_echo_guard(self, enabled: bool) -> None:
        b = bool(enabled)
        if b != self._live_echo_guard:
            self._live_echo_guard = b
            self._record("live_echo_guard", b)
            self.live_echo_guard_changed.emit(b)

    @property
    def desktop_approval_mode(self) -> str:
        return self._desktop_approval_mode

    def set_desktop_approval_mode(self, mode: str) -> None:
        norm = str(mode or "hands_free").strip().lower()
        norm = {"matters": "sensitive", "never": "hands_free"}.get(norm, norm)
        if norm not in ("sensitive", "hands_free", "all"):
            norm = "hands_free"
        if norm != self._desktop_approval_mode:
            self._desktop_approval_mode = norm
            self._record("desktop_approval_mode", norm)
            self.desktop_approval_mode_changed.emit(norm)

    @property
    def pointer_takeover_mode(self) -> str:
        return self._pointer_takeover_mode

    def set_pointer_takeover_mode(self, mode: str) -> None:
        norm = str(mode or "standard").strip().lower()
        if norm not in ("sensitive", "standard", "controller"):
            norm = "standard"
        if norm != self._pointer_takeover_mode:
            self._pointer_takeover_mode = norm
            self._record("pointer_takeover_mode", norm)
            self.pointer_takeover_mode_changed.emit(norm)

    @property
    def mia_scale(self) -> float:
        return self._mia_scale

    def set_mia_scale(self, val: float) -> None:
        clamped = round(max(0.60, min(1.50, float(val))), 2)
        if abs(clamped - self._mia_scale) > 1e-4:
            self._mia_scale = clamped
            self._record("mia_scale", f"{int(round(clamped * 100))}%")
            self.mia_scale_changed.emit(clamped)

    @property
    def brain_snapshot(self) -> dict:
        return dict(self._brain_snapshot)

    def emit_brain_snapshot(self, snap: dict) -> None:
        self._brain_snapshot = dict(snap or {})
        self.brain_snapshot_changed.emit(self._brain_snapshot)

    @property
    def camera_gestures_enabled(self) -> bool:
        return self._camera_gestures_enabled

    def set_camera_gestures_enabled(self, val: bool) -> None:
        b = bool(val)
        if b != self._camera_gestures_enabled:
            self._camera_gestures_enabled = b
            self._record("camera_gestures_enabled", b)
            self.camera_gestures_changed.emit(b)

    @property
    def gesture_status(self) -> str:
        return self._gesture_status

    def set_gesture_status(self, text: str) -> None:
        clean = (text or "").strip() or "Gestures OFF"
        if clean != self._gesture_status:
            self._gesture_status = clean
            self.gesture_status_changed.emit(clean)

    def emit_command_feedback(self, user_text: str, reply_text: str) -> None:
        self.command_feedback.emit((user_text or "").strip(), (reply_text or "").strip())
