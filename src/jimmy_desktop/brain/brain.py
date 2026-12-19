"""YukiBrain: single-timer (5s GUI tick) circadian + mood + proactive orchestrator."""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from jimmy_desktop.brain.circadian import CircadianController, CircadianDecision, in_sleep_window
from jimmy_desktop.brain.mood import (
    MoodEngine,
    micro_behavior_weights,
    mood_system_prompt_line,
    to_motion_mood,
)
from jimmy_desktop.brain.proactive import ProactiveController
from jimmy_desktop.brain.state import BrainState, BrainStateStore, ensure_kolkata_dt, parse_iso_dt
from jimmy_desktop.brain.telemetry import (
    QUNS_ACCEPTS_NOTIFICATIONS,
    get_user_notification_state,
    get_win32_idle_seconds,
)


@dataclass(frozen=True)
class BrainTickOutcome:
    mood_label: str
    motion_mood: str
    mood_changed: bool
    circadian_phase: str
    circadian_changed: bool
    pose_action: str | None
    ambient_fps: bool
    named_wake_only: bool
    roaming_allowed: bool
    speech_text: str
    speech_kind: str
    micro_weights: dict[str, float]
    tick_elapsed_ms: float


class YukiBrain:
    """Pure-Python companion brain with optional single 5s QTimer (zero background threads)."""

    TICK_INTERVAL_MS = 5000
    PAT_COOLDOWN_SEC = 5.0

    def __init__(
        self,
        *,
        state_path: Path | None = None,
        clock_fn: Callable[[], datetime] | None = None,
        idle_fn: Callable[[], float] | None = None,
        notif_state_fn: Callable[[], int] | None = None,
        fg_process_fn: Callable[[], str] | None = None,
        is_fullscreen_fn: Callable[[], bool] | None = None,
        mid_turn_fn: Callable[[], bool] | None = None,
        is_locked_fn: Callable[[], bool] | None = None,
        char_name_fn: Callable[[], str] | None = None,
        smart_online_fn: Callable[[], bool] | None = None,
        llm_client: Any = None,
        sleep_time: str = "00:00",
        wake_time: str = "07:00",
        proactive_enabled: bool = True,
        proactive_max_per_hour: int = 3,
        proactive_use_llm: bool = False,
        persist_interval_sec: float = 30.0,
        load_persisted: bool = True,
    ) -> None:
        self.store = BrainStateStore(state_path, clock_fn=clock_fn)
        self.state: BrainState = self.store.load() if load_persisted else BrainState()
        self.circadian = CircadianController()
        self.mood_engine = MoodEngine()
        self.proactive = ProactiveController()

        self._idle_fn = idle_fn or get_win32_idle_seconds
        self._notif_state_fn = notif_state_fn or get_user_notification_state
        self._fg_process_fn = fg_process_fn or (lambda: "")
        self._is_fullscreen_fn = is_fullscreen_fn or (lambda: False)
        self._mid_turn_fn = mid_turn_fn or (lambda: False)
        self._is_locked_fn = is_locked_fn or (lambda: False)
        self._char_name_fn = char_name_fn or (lambda: "CutiePie")
        self._smart_online_fn = smart_online_fn or (lambda: True)
        self.llm_client = llm_client

        self.sleep_time = sleep_time
        self.wake_time = wake_time
        self.proactive_enabled = bool(proactive_enabled)
        self.proactive_max_per_hour = max(1, int(proactive_max_per_hour))
        self.proactive_use_llm = bool(proactive_use_llm)
        self._persist_interval_sec = max(0.0, float(persist_interval_sec))

        self._last_tick_dt: datetime | None = parse_iso_dt(self.state.last_tick_iso)
        self._last_persist_dt: datetime | None = None
        self._last_pat_dt: datetime | None = None
        self._latest_fg_process: str = ""
        self._latest_is_fullscreen: bool = False
        self._latest_quns: int = QUNS_ACCEPTS_NOTIFICATIONS
        self._latest_idle_sec: float | None = None

        self._qt_timer: Any = None
        self._listeners: list[Callable[[BrainTickOutcome], None]] = []

    def add_listener(self, cb: Callable[[BrainTickOutcome], None]) -> None:
        if cb not in self._listeners:
            self._listeners.append(cb)

    def _emit_outcome(self, outcome: BrainTickOutcome) -> None:
        for cb in list(self._listeners):
            try:
                cb(outcome)
            except Exception:
                pass

    def update_desktop_hint(
        self,
        *,
        idle_seconds: float | None = None,
        foreground_process: str | None = None,
        is_fullscreen: bool | None = None,
        user_notification_state: int | None = None,
    ) -> None:
        """Accept cached desktop telemetry from OverlayWindow's existing telemetry worker."""
        if idle_seconds is not None:
            self._latest_idle_sec = float(idle_seconds)
        if foreground_process is not None:
            self._latest_fg_process = str(foreground_process)
        if is_fullscreen is not None:
            self._latest_is_fullscreen = bool(is_fullscreen)
        if user_notification_state is not None:
            self._latest_quns = int(user_notification_state)

    def sync_settings(
        self,
        *,
        sleep_time: str | None = None,
        wake_time: str | None = None,
        proactive_enabled: bool | None = None,
        proactive_max_per_hour: int | None = None,
        proactive_use_llm: bool | None = None,
    ) -> None:
        if sleep_time is not None:
            self.sleep_time = str(sleep_time).strip() or "00:00"
        if wake_time is not None:
            self.wake_time = str(wake_time).strip() or "07:00"
        if proactive_enabled is not None:
            self.proactive_enabled = bool(proactive_enabled)
        if proactive_max_per_hour is not None:
            self.proactive_max_per_hour = max(1, min(12, int(proactive_max_per_hour)))
        if proactive_use_llm is not None:
            self.proactive_use_llm = bool(proactive_use_llm)

    def llm_mood_hint(self) -> str:
        """One short system-prompt line describing the companion's current mood."""
        return mood_system_prompt_line(self.state.mood_label, self.state)

    def flush(self) -> Path:
        return self.store.save(self.state)

    def _maybe_persist(self, now_dt: datetime, *, force: bool = False) -> None:
        if not force and self._last_persist_dt is not None:
            if (now_dt - self._last_persist_dt).total_seconds() < self._persist_interval_sec:
                return
        self.store.save(self.state)
        self._last_persist_dt = now_dt

    def _build_outcome(
        self,
        *,
        prev_mood: str,
        prev_phase: str,
        circ: CircadianDecision,
        speech_text: str,
        speech_kind: str,
        t0: float,
    ) -> BrainTickOutcome:
        return BrainTickOutcome(
            mood_label=self.state.mood_label,
            motion_mood=to_motion_mood(self.state.mood_label),
            mood_changed=(self.state.mood_label != prev_mood),
            circadian_phase=self.state.circadian_phase,
            circadian_changed=(self.state.circadian_phase != prev_phase),
            pose_action=circ.pose_action,
            ambient_fps=circ.target_ambient_fps,
            named_wake_only=circ.named_wake_only,
            roaming_allowed=circ.roaming_allowed,
            speech_text=speech_text,
            speech_kind=speech_kind,
            micro_weights=micro_behavior_weights(self.state.mood_label),
            tick_elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    def tick(self, *, persist: bool = True) -> BrainTickOutcome:
        """Advance circadian clock, 4-axis mood scores, and proactive check-in (<1ms)."""
        t0 = time.perf_counter()
        now_dt = self.store.now()
        dt_sec = 5.0
        if self._last_tick_dt is not None:
            dt_sec = max(0.0, min(3600.0, (now_dt - self._last_tick_dt).total_seconds()))
        self._last_tick_dt = now_dt
        self.state.last_tick_iso = now_dt.isoformat()

        prev_mood = self.state.mood_label
        prev_phase = self.state.circadian_phase

        # Read cheap Win32/injected inputs (or fallback cleanly)
        user_idle = float(self._idle_fn()) if self._latest_idle_sec is None or self._idle_fn is not get_win32_idle_seconds else float(get_win32_idle_seconds())
        quns = int(self._notif_state_fn()) if self._notif_state_fn is not get_user_notification_state else int(get_user_notification_state())
        is_fs = bool(self._is_fullscreen_fn() or self._latest_is_fullscreen)
        fg_proc = str(self._fg_process_fn() or self._latest_fg_process)
        mid_turn = bool(self._mid_turn_fn())
        is_locked = bool(self._is_locked_fn())
        char_name = str(self._char_name_fn() or "CutiePie")

        circ = self.circadian.step(
            self.state,
            now_dt,
            user_idle_sec=user_idle,
            sleep_time=self.sleep_time,
            wake_time=self.wake_time,
            char_name=char_name,
        )

        in_win = in_sleep_window(now_dt, self.sleep_time, self.wake_time)
        self.mood_engine.step(self.state, dt_sec, now_dt, in_sleep_win=in_win)

        speech_text = circ.speech_text
        speech_kind = ""
        if circ.pose_action == "wind_down_yawn" and speech_text:
            speech_kind = "circadian_wind_down"
        elif circ.greeting_emitted and speech_text:
            speech_kind = "circadian_greeting"

        if not speech_text and not self.state.manual_sleep:
            proactive_msg = self.proactive.maybe_generate(
                self.state,
                now_dt,
                enabled=self.proactive_enabled,
                user_idle_sec=user_idle,
                user_notification_state=quns,
                is_fullscreen=is_fs,
                mid_turn=mid_turn,
                is_locked=is_locked,
                char_name=char_name,
                max_per_hour=self.proactive_max_per_hour,
                use_llm=self.proactive_use_llm,
                llm_client=self.llm_client,
                smart_online=bool(self._smart_online_fn()),
                foreground_process=fg_proc,
            )
            if proactive_msg:
                speech_text = proactive_msg
                speech_kind = "proactive"

        if persist:
            changed = (self.state.circadian_phase != prev_phase) or bool(speech_kind)
            self._maybe_persist(now_dt, force=changed)

        outcome = self._build_outcome(
            prev_mood=prev_mood,
            prev_phase=prev_phase,
            circ=circ,
            speech_text=speech_text,
            speech_kind=speech_kind,
            t0=t0,
        )
        self._emit_outcome(outcome)
        return outcome

    def record_interaction(
        self,
        kind: str = "chat",
        *,
        explicit_wake: bool = False,
        persist: bool = True,
    ) -> BrainTickOutcome:
        """Process a user interaction (chat/compliment/pat/poke/drag/interruption/wake)."""
        t0 = time.perf_counter()
        now_dt = self.store.now()
        self.state.last_tick_iso = now_dt.isoformat()
        self._last_tick_dt = now_dt

        prev_mood = self.state.mood_label
        prev_phase = self.state.circadian_phase
        char_name = str(self._char_name_fn() or "CutiePie")

        circ = self.circadian.wake_from_user_action(
            self.state,
            now_dt,
            sleep_time=self.sleep_time,
            wake_time=self.wake_time,
            char_name=char_name,
            explicit_wake=explicit_wake,
        )
        norm_kind = (kind or "chat").strip().lower()
        pat_throttled = False
        if norm_kind == "pat":
            if self._last_pat_dt is not None and (now_dt - self._last_pat_dt).total_seconds() < self.PAT_COOLDOWN_SEC:
                pat_throttled = True
            else:
                self._last_pat_dt = now_dt
        if not pat_throttled:
            self.mood_engine.apply_interaction(self.state, kind, now_dt)

        speech_text = circ.speech_text
        speech_kind = ""
        if circ.pose_action == "groggy_wake" and speech_text:
            speech_kind = "circadian_groggy_wake"
        elif circ.greeting_emitted and speech_text:
            speech_kind = "circadian_greeting"

        if persist:
            self._maybe_persist(now_dt, force=True)

        outcome = self._build_outcome(
            prev_mood=prev_mood,
            prev_phase=prev_phase,
            circ=circ,
            speech_text=speech_text,
            speech_kind=speech_kind,
            t0=t0,
        )
        self._emit_outcome(outcome)
        return outcome

    def pat_cooldown_remaining_sec(self) -> float:
        if self._last_pat_dt is None:
            return 0.0
        elapsed = (self.store.now() - self._last_pat_dt).total_seconds()
        return max(0.0, self.PAT_COOLDOWN_SEC - elapsed)

    def record_hair_pat(self, *, persist: bool = True) -> tuple[bool, BrainTickOutcome]:
        """Record a hair-pat interaction with cooldown protection; returns (applied, outcome)."""
        was_throttled = self.pat_cooldown_remaining_sec() > 0.0
        outcome = self.record_interaction("pat", persist=persist)
        return (not was_throttled, outcome)

    def sleep_now(self, *, persist: bool = True) -> BrainTickOutcome:
        """Immediately put the companion into sleep pose + ambient FPS until woken."""
        t0 = time.perf_counter()
        now_dt = self.store.now()
        self._last_tick_dt = now_dt
        self.state.last_tick_iso = now_dt.isoformat()

        prev_mood = self.state.mood_label
        prev_phase = self.state.circadian_phase
        char_name = str(self._char_name_fn() or "CutiePie")

        circ = self.circadian.start_manual_sleep(self.state, now_dt, char_name=char_name)
        self.mood_engine.step(self.state, 0.0, now_dt, in_sleep_win=True)

        if persist:
            self._maybe_persist(now_dt, force=True)

        outcome = self._build_outcome(
            prev_mood=prev_mood,
            prev_phase=prev_phase,
            circ=circ,
            speech_text=circ.speech_text,
            speech_kind="circadian_wind_down",
            t0=t0,
        )
        self._emit_outcome(outcome)
        return outcome

    def wake_up(self, *, persist: bool = True) -> BrainTickOutcome:
        """Explicitly wake the companion up."""
        return self.record_interaction("wake", explicit_wake=True, persist=persist)

    def start_qt_timer(self, parent: Any = None) -> Any:
        """Start ONE 5s QTimer on the GUI thread (no extra threads)."""
        from PySide6.QtCore import Qt, QTimer

        if self._qt_timer is None:
            timer = QTimer(parent)
            timer.setTimerType(Qt.TimerType.CoarseTimer)
            timer.setInterval(self.TICK_INTERVAL_MS)
            timer.timeout.connect(lambda: self.tick(persist=True))
            self._qt_timer = timer
        if not self._qt_timer.isActive():
            self._qt_timer.start()
        return self._qt_timer

    def stop_qt_timer(self) -> None:
        if self._qt_timer is not None:
            try:
                self._qt_timer.stop()
            except Exception:
                pass


__all__ = ["BrainTickOutcome", "YukiBrain"]
