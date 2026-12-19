"""Circadian rhythm engine for Asia/Kolkata sleep/wake, wind-down, groggy wake, and daily greeting."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta

from jimmy_desktop.brain.state import BrainState, ensure_kolkata_dt, parse_iso_dt

IDLE_BEFORE_SLEEP_SEC = 600.0   # 10 min of no user input before circadian sleep
GROGGY_STAY_AWAKE_SEC = 1200.0  # 20 min stay awake after last interaction during sleep window
WIND_DOWN_MIN_SEC = 4.5         # Complete yawn wind-down on next 5s tick -> sleeping

_HHMM_RE = re.compile(r"^(\d{1,2}):(\d{2})$")

WIND_DOWN_TEMPLATES: tuple[str, ...] = (
    "*yawn* Neend aa rahi hai... {name} thodi der so jaati hai!",
    "Raat ho gayi yaar... *yawn* chalo {name} sone ki taiyari karti hai.",
    "Aankhein bhaari ho rahi hain... {name} pillow leke sone chali!",
)

GROGGY_WAKE_TEMPLATES: tuple[str, ...] = (
    "Mmm... kya hua? *rubs eyes* 5 minute aur sone do na... achha bolo!",
    "Ughh... neend khul gayi! {name} abhi thodi sleepy hai par sun rahi hoon!",
    "Haan...? *yawn* {name} jaag gayi, batao kya zaroori kaam hai!",
)

GREETING_TEMPLATES: dict[str, tuple[str, ...]] = {
    "morning": (
        "*stretches* Good morning! Nayi subah aur fresh energy — {name} ready hai!",
        "Suprabhat! *yawn-stretch* Chai pi li? Chalo aaj ka din mast banate hain!",
        "Morning ji! {name} uth ke fresh ho gayi — bolo aaj pehla plan kya hai?",
    ),
    "afternoon": (
        "*stretches* Good afternoon! {name} active hai, batao lunch ke baad kya kaam hai?",
        "Hello ji, dopahar ho gayi! {name} bilkul ready hai help karne ke liye!",
    ),
    "evening": (
        "*stretches* Good evening! Sham ke mood mein {name} ready hai!",
        "Evening vibes! Thoda break chahiye ya kaam baaki hai? {name} yahin hai!",
    ),
    "night": (
        "*stretches* Hello ji, raat ko bhi {name} jaag ke ready hai!",
        "Late evening / night check-in! {name} aapke saath hai, bolo kya karein?",
    ),
}


def parse_hhmm_minutes(hhmm: str, default_minutes: int) -> int:
    m = _HHMM_RE.match(str(hhmm or "").strip())
    if not m:
        return default_minutes
    hh, mm = int(m.group(1)), int(m.group(2))
    if 0 <= hh <= 23 and 0 <= mm <= 59:
        return hh * 60 + mm
    return default_minutes


def in_sleep_window(local_dt: datetime, sleep_time: str = "00:00", wake_time: str = "07:00") -> bool:
    """Return True if Asia/Kolkata local time falls within [sleep_time, wake_time)."""
    dt = ensure_kolkata_dt(local_dt)
    cur_m = dt.hour * 60 + dt.minute
    s_m = parse_hhmm_minutes(sleep_time, 0)
    w_m = parse_hhmm_minutes(wake_time, 7 * 60)
    if s_m == w_m:
        return False
    if s_m < w_m:
        return s_m <= cur_m < w_m
    return cur_m >= s_m or cur_m < w_m


def time_of_day_bucket(local_dt: datetime) -> str:
    dt = ensure_kolkata_dt(local_dt)
    h = dt.hour
    if 5 <= h < 12:
        return "morning"
    if 12 <= h < 17:
        return "afternoon"
    if 17 <= h < 21:
        return "evening"
    return "night"


def circadian_energy_target(local_dt: datetime, *, in_sleep_win: bool, is_sleeping: bool) -> float:
    """Baseline target energy 0..100 driven by local Asia/Kolkata clock & sleep state."""
    if is_sleeping:
        return 18.0
    if in_sleep_win:
        return 30.0
    dt = ensure_kolkata_dt(local_dt)
    h = dt.hour + dt.minute / 60.0
    if 6.5 <= h < 12.0:
        return 88.0
    if 12.0 <= h < 17.5:
        return 76.0
    if 17.5 <= h < 21.5:
        return 60.0
    return 42.0


@dataclass(frozen=True)
class CircadianDecision:
    phase: str
    in_sleep_window: bool
    transitioned_to: str | None = None
    pose_action: str | None = None  # "wind_down_yawn" | "sleep" | "groggy_wake" | "stretch_wake" | None
    speech_text: str = ""
    greeting_emitted: bool = False
    target_ambient_fps: bool = False
    named_wake_only: bool = False
    roaming_allowed: bool = True


class CircadianController:
    """Pure-Python circadian state machine using injected timestamps & idle seconds."""

    def __init__(self) -> None:
        self._last_template_idx: dict[str, int] = {}

    def _pick(self, key: str, choices: tuple[str, ...], char_name: str) -> str:
        if not choices:
            return ""
        prev = self._last_template_idx.get(key, -1)
        idx = (prev + 1) % len(choices)
        self._last_template_idx[key] = idx
        return choices[idx].format(name=char_name or "Yuki")

    def maybe_daily_greeting(self, state: BrainState, now_dt: datetime, *, char_name: str) -> str:
        """Emit once-per-day time-of-day greeting if today's IST date has not greeted yet."""
        today_str = ensure_kolkata_dt(now_dt).date().isoformat()
        if state.last_greet_date == today_str:
            return ""
        state.last_greet_date = today_str
        bucket = time_of_day_bucket(now_dt)
        return self._pick(f"greet:{bucket}", GREETING_TEMPLATES[bucket], char_name)

    def start_manual_sleep(self, state: BrainState, now_dt: datetime, *, char_name: str) -> CircadianDecision:
        dt = ensure_kolkata_dt(now_dt)
        state.manual_sleep = True
        state.sleep_override_until_iso = ""
        state.wind_down_started_iso = dt.isoformat()
        state.circadian_phase = "sleeping"
        return CircadianDecision(
            phase="sleeping",
            in_sleep_window=True,
            transitioned_to="sleeping",
            pose_action="sleep",
            speech_text=self._pick("wind_down", WIND_DOWN_TEMPLATES, char_name),
            target_ambient_fps=True,
            named_wake_only=True,
            roaming_allowed=False,
        )

    def wake_from_user_action(
        self,
        state: BrainState,
        now_dt: datetime,
        *,
        sleep_time: str = "00:00",
        wake_time: str = "07:00",
        char_name: str = "Yuki",
        explicit_wake: bool = False,
    ) -> CircadianDecision:
        dt = ensure_kolkata_dt(now_dt)
        in_win = in_sleep_window(dt, sleep_time, wake_time)
        state.last_interaction_iso = dt.isoformat()
        was_asleep = state.circadian_phase in ("wind_down", "sleeping") or state.manual_sleep
        state.manual_sleep = False
        state.wind_down_started_iso = ""

        if in_win:
            state.sleep_override_until_iso = (dt + timedelta(seconds=GROGGY_STAY_AWAKE_SEC)).isoformat()
            if was_asleep:
                state.circadian_phase = "groggy_awake"
                return CircadianDecision(
                    phase="groggy_awake",
                    in_sleep_window=True,
                    transitioned_to="groggy_awake",
                    pose_action="groggy_wake",
                    speech_text=self._pick("groggy_wake", GROGGY_WAKE_TEMPLATES, char_name),
                    target_ambient_fps=False,
                    named_wake_only=False,
                    roaming_allowed=True,
                )
            if state.circadian_phase == "groggy_awake":
                return CircadianDecision(
                    phase="groggy_awake",
                    in_sleep_window=True,
                    target_ambient_fps=False,
                    named_wake_only=False,
                    roaming_allowed=True,
                )
            return CircadianDecision(phase=state.circadian_phase, in_sleep_window=True)

        # Outside sleep window (at/after wake_time)
        state.sleep_override_until_iso = ""
        state.circadian_phase = "awake"
        greeting = self.maybe_daily_greeting(state, dt, char_name=char_name)
        if was_asleep or explicit_wake or greeting:
            return CircadianDecision(
                phase="awake",
                in_sleep_window=False,
                transitioned_to="awake" if was_asleep else None,
                pose_action="stretch_wake" if (was_asleep or explicit_wake or greeting) else None,
                speech_text=greeting,
                greeting_emitted=bool(greeting),
                target_ambient_fps=False,
                named_wake_only=False,
                roaming_allowed=True,
            )
        return CircadianDecision(phase="awake", in_sleep_window=False)

    def step(
        self,
        state: BrainState,
        now_dt: datetime,
        *,
        user_idle_sec: float,
        sleep_time: str = "00:00",
        wake_time: str = "07:00",
        char_name: str = "Yuki",
    ) -> CircadianDecision:
        dt = ensure_kolkata_dt(now_dt)
        in_win = in_sleep_window(dt, sleep_time, wake_time)

        # Explicit user-triggered "Sleep now" holds sleep until user clicks/pokes/wakes.
        if state.manual_sleep:
            state.circadian_phase = "sleeping"
            return CircadianDecision(
                phase="sleeping",
                in_sleep_window=in_win,
                target_ambient_fps=True,
                named_wake_only=True,
                roaming_allowed=False,
            )

        if not in_win:
            state.sleep_override_until_iso = ""
            was_asleep = state.circadian_phase in ("wind_down", "sleeping", "groggy_awake")
            state.circadian_phase = "awake"
            if was_asleep:
                greeting = self.maybe_daily_greeting(state, dt, char_name=char_name)
                return CircadianDecision(
                    phase="awake",
                    in_sleep_window=False,
                    transitioned_to="awake",
                    pose_action="stretch_wake",
                    speech_text=greeting,
                    greeting_emitted=bool(greeting),
                    target_ambient_fps=False,
                    named_wake_only=False,
                    roaming_allowed=True,
                )
            return CircadianDecision(phase="awake", in_sleep_window=False)

        # Inside sleep window [sleep_time, wake_time)
        override_until = parse_iso_dt(state.sleep_override_until_iso)
        if override_until is not None and dt < override_until:
            # Stay awake 20 min after last interaction before retrying sleep.
            if state.circadian_phase in ("wind_down", "sleeping"):
                state.circadian_phase = "groggy_awake"
            elif state.circadian_phase not in ("groggy_awake", "awake"):
                state.circadian_phase = "groggy_awake"
            return CircadianDecision(
                phase=state.circadian_phase,
                in_sleep_window=True,
                target_ambient_fps=False,
                named_wake_only=False,
                roaming_allowed=True,
            )

        if state.circadian_phase == "sleeping":
            return CircadianDecision(
                phase="sleeping",
                in_sleep_window=True,
                target_ambient_fps=True,
                named_wake_only=True,
                roaming_allowed=False,
            )

        if state.circadian_phase == "wind_down":
            started = parse_iso_dt(state.wind_down_started_iso) or dt
            elapsed = (dt - started).total_seconds()
            if elapsed >= WIND_DOWN_MIN_SEC and user_idle_sec >= IDLE_BEFORE_SLEEP_SEC:
                state.circadian_phase = "sleeping"
                state.wind_down_started_iso = ""
                return CircadianDecision(
                    phase="sleeping",
                    in_sleep_window=True,
                    transitioned_to="sleeping",
                    pose_action="sleep",
                    target_ambient_fps=True,
                    named_wake_only=True,
                    roaming_allowed=False,
                )
            if user_idle_sec < 5.0:
                # User moved input while winding down -> abort wind-down and wait.
                state.circadian_phase = "awake"
                state.wind_down_started_iso = ""
                return CircadianDecision(phase="awake", in_sleep_window=True, transitioned_to="awake")
            return CircadianDecision(
                phase="wind_down",
                in_sleep_window=True,
                target_ambient_fps=False,
                named_wake_only=False,
                roaming_allowed=False,
            )

        # Currently awake or groggy_awake after 20-min override expired:
        if user_idle_sec >= IDLE_BEFORE_SLEEP_SEC:
            state.circadian_phase = "wind_down"
            state.wind_down_started_iso = dt.isoformat()
            return CircadianDecision(
                phase="wind_down",
                in_sleep_window=True,
                transitioned_to="wind_down",
                pose_action="wind_down_yawn",
                speech_text=self._pick("wind_down", WIND_DOWN_TEMPLATES, char_name),
                target_ambient_fps=False,
                named_wake_only=False,
                roaming_allowed=False,
            )

        return CircadianDecision(phase=state.circadian_phase, in_sleep_window=True)


__all__ = [
    "CircadianController",
    "CircadianDecision",
    "GREETING_TEMPLATES",
    "GROGGY_STAY_AWAKE_SEC",
    "GROGGY_WAKE_TEMPLATES",
    "IDLE_BEFORE_SLEEP_SEC",
    "WIND_DOWN_TEMPLATES",
    "circadian_energy_target",
    "in_sleep_window",
    "parse_hhmm_minutes",
    "time_of_day_bucket",
]
