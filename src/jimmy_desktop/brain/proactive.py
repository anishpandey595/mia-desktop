"""Proactive Hinglish check-ins gated on boredom, recent user input, QUNS fullscreen/quiet state, and hard caps."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from jimmy_desktop.brain.state import BrainState, ensure_kolkata_dt, parse_iso_dt
from jimmy_desktop.brain.telemetry import is_notification_suppressed_state
from jimmy_desktop.voice.hinglish_guard import enforce_hinglish_only

BOREDOM_TRIGGER_THRESHOLD = 65.0
ACTIVE_INPUT_WINDOW_SEC = 120.0   # User must have desktop input within 2 min
MIN_PROACTIVE_GAP_SEC = 1200.0    # 20 min minimum gap between check-ins
DEFAULT_MAX_PER_HOUR = 3

PROACTIVE_LOCAL_TEMPLATES: tuple[str, ...] = (
    "Hey! Badi shaanti hai — sab theek chal raha hai na? {name} yahin hai!",
    "Thoda break le lo yaar! Paani pi liya kya?",
    "{name} bore ho rahi hai thodi... koi chhota sa kaam ya joke sunoge?",
    "Kaam mein full focus? Nice! Jab free ho tab {name} ko ek hi bol dena!",
    "Screen pe itni der se lagatar dekh rahe ho — 20 second aankhein rest kar lo!",
    "Hello ji! Bas check kar rahi thi ki aap theek ho, {name} yahin wait kar rahi hai!",
    "Chai ya coffee break ka time lag raha hai kya? Bolo {name} kya help kare?",
    "Main chupchap baithi hoon yahan... kuch interesting chal raha hai kya?",
)


class ProactiveController:
    """Enforces 3/hr cap, 20-min cooldown, active-input check, QUNS quiet/fullscreen guard, and 0-token templates."""

    def __init__(self) -> None:
        self._last_idx: int = -1

    def _pick_template(self, char_name: str) -> str:
        self._last_idx = (self._last_idx + 1) % len(PROACTIVE_LOCAL_TEMPLATES)
        raw = PROACTIVE_LOCAL_TEMPLATES[self._last_idx].format(name=char_name or "Yuki")
        return enforce_hinglish_only(raw)

    @staticmethod
    def _prune_hour(timestamps_iso: list[str], now_dt: datetime) -> list[datetime]:
        cutoff = now_dt - timedelta(seconds=3600.0)
        valid: list[datetime] = []
        for s in timestamps_iso:
            dt = parse_iso_dt(s)
            if dt is not None and cutoff <= dt <= now_dt:
                valid.append(dt)
        valid.sort()
        return valid

    def can_trigger(
        self,
        state: BrainState,
        now_dt: datetime,
        *,
        enabled: bool,
        user_idle_sec: float,
        user_notification_state: int = 5,
        is_fullscreen: bool = False,
        mid_turn: bool = False,
        is_locked: bool = False,
        boredom_threshold: float = BOREDOM_TRIGGER_THRESHOLD,
        max_per_hour: int = DEFAULT_MAX_PER_HOUR,
        min_gap_sec: float = MIN_PROACTIVE_GAP_SEC,
    ) -> tuple[bool, str]:
        if not enabled:
            return (False, "disabled")
        if state.circadian_phase in ("sleeping", "wind_down") or state.manual_sleep:
            return (False, "sleeping")
        if mid_turn:
            return (False, "mid_turn")
        if is_locked:
            return (False, "locked")
        if is_fullscreen or is_notification_suppressed_state(user_notification_state):
            return (False, "fullscreen_or_quiet")
        if float(user_idle_sec) > ACTIVE_INPUT_WINDOW_SEC:
            return (False, "user_inactive")
        if float(state.boredom) < float(boredom_threshold):
            return (False, "boredom_below_threshold")

        dt = ensure_kolkata_dt(now_dt)
        recent = self._prune_hour(state.proactive_timestamps_iso, dt)
        state.proactive_timestamps_iso = [r.isoformat() for r in recent]

        cap = max(1, int(max_per_hour))
        if len(recent) >= cap:
            return (False, "hourly_cap")
        if recent and (dt - recent[-1]).total_seconds() < float(min_gap_sec):
            return (False, "min_gap")
        return (True, "ok")

    def maybe_generate(
        self,
        state: BrainState,
        now_dt: datetime,
        *,
        enabled: bool,
        user_idle_sec: float,
        user_notification_state: int = 5,
        is_fullscreen: bool = False,
        mid_turn: bool = False,
        is_locked: bool = False,
        char_name: str = "Yuki",
        max_per_hour: int = DEFAULT_MAX_PER_HOUR,
        use_llm: bool = False,
        llm_client: Any = None,
        smart_online: bool = True,
        foreground_process: str = "",
        boredom_threshold: float = BOREDOM_TRIGGER_THRESHOLD,
    ) -> str:
        dt = ensure_kolkata_dt(now_dt)
        ok, _reason = self.can_trigger(
            state,
            dt,
            enabled=enabled,
            user_idle_sec=user_idle_sec,
            user_notification_state=user_notification_state,
            is_fullscreen=is_fullscreen,
            mid_turn=mid_turn,
            is_locked=is_locked,
            boredom_threshold=boredom_threshold,
            max_per_hour=max_per_hour,
        )
        if not ok:
            return ""

        reply = ""
        if use_llm and smart_online and llm_client is not None:
            proc_only = (foreground_process or "desktop").strip().split("\\")[-1].split("/")[-1][:48]
            prompt = (
                f"Write 1 short friendly Hinglish check-in line (max 14 words) as {char_name}. "
                f"Active app process only: {proc_only}. Do not ask intrusive questions."
            )
            try:
                res = llm_client.chat(prompt)
                cand = enforce_hinglish_only(getattr(res, "text", str(res)), fallback="")
                if cand:
                    reply = cand
            except Exception:
                reply = ""

        if not reply:
            reply = self._pick_template(char_name)

        state.proactive_timestamps_iso.append(dt.isoformat())
        state.proactive_timestamps_iso = state.proactive_timestamps_iso[-24:]
        state.boredom = max(0.0, state.boredom - 35.0)
        state.normalize()
        return reply


__all__ = [
    "ACTIVE_INPUT_WINDOW_SEC",
    "BOREDOM_TRIGGER_THRESHOLD",
    "DEFAULT_MAX_PER_HOUR",
    "MIN_PROACTIVE_GAP_SEC",
    "PROACTIVE_LOCAL_TEMPLATES",
    "ProactiveController",
]
