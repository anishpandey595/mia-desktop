"""Four-dimension Mood model (energy, affection, annoyance, boredom) with MotionEngine & LLM hooks."""

from __future__ import annotations

from datetime import datetime, timedelta

from jimmy_desktop.brain.circadian import circadian_energy_target
from jimmy_desktop.brain.state import BrainState, ensure_kolkata_dt, parse_iso_dt

# Decay / drift rates per second
ENERGY_LERP_PER_SEC = 1.0 / 900.0        # Converges smoothly toward circadian target (~15 min tau)
AFFECTION_DECAY_PER_SEC = 1.5 / 3600.0   # Slow decay: ~1.5 pts / hour toward baseline 50
ANNOYANCE_DECAY_PER_SEC = 3.0 / 60.0     # Fast decay: ~3.0 pts / minute toward 0
BOREDOM_RISE_PER_SEC = 3.0 / 60.0        # ~3.0 pts / minute of awake silence -> crosses 70 in ~20-25 min

POKE_BURST_WINDOW_SEC = 15.0             # Rapid pokes inside 15s spike annoyance


def derive_mood_label(state: BrainState) -> str:
    """Derive one of: happy | sleepy | annoyed | playful | bored | neutral."""
    if state.circadian_phase in ("sleeping", "wind_down", "groggy_awake") or state.energy < 25.0:
        return "sleepy"
    if state.annoyance >= 50.0:
        return "annoyed"
    if state.affection >= 72.0 and state.energy >= 55.0 and state.boredom < 45.0:
        return "playful"
    if state.affection >= 60.0 and state.annoyance < 30.0 and state.energy >= 40.0:
        return "happy"
    if state.boredom >= 65.0:
        return "bored"
    return "neutral"


def to_motion_mood(mood_label: str) -> str:
    """Map derived Brain mood label to MotionEngine / StateBus mood key."""
    norm = (mood_label or "neutral").strip().lower()
    if norm == "neutral":
        return "idle"
    if norm in ("happy", "sleepy", "annoyed", "playful", "bored"):
        return norm
    return "idle"


def micro_behavior_weights(mood_label: str) -> dict[str, float]:
    """Return Layer-2 MotionEngine micro-behavior weights & interval scale for the current mood."""
    norm = (mood_label or "neutral").strip().lower()
    tables: dict[str, dict[str, float]] = {
        "playful": {
            "tail_wag": 0.32,
            "hair_touch": 0.14,
            "side_switch": 0.10,
            "stand_sit": 0.10,
            "walk": 0.22,
            "wave": 0.12,
            "interval_scale": 0.72,
        },
        "happy": {
            "tail_wag": 0.30,
            "hair_touch": 0.16,
            "side_switch": 0.12,
            "stand_sit": 0.12,
            "walk": 0.20,
            "wave": 0.10,
            "interval_scale": 0.85,
        },
        "bored": {
            "tail_wag": 0.10,
            "hair_touch": 0.32,
            "side_switch": 0.26,
            "stand_sit": 0.18,
            "walk": 0.12,
            "wave": 0.02,
            "interval_scale": 1.25,
        },
        "annoyed": {
            "tail_wag": 0.14,
            "hair_touch": 0.24,
            "side_switch": 0.32,
            "stand_sit": 0.20,
            "walk": 0.08,
            "wave": 0.02,
            "interval_scale": 1.20,
        },
        "sleepy": {
            "tail_wag": 0.10,
            "hair_touch": 0.25,
            "side_switch": 0.30,
            "stand_sit": 0.25,
            "walk": 0.05,
            "wave": 0.05,
            "interval_scale": 1.60,
        },
        "neutral": {
            "tail_wag": 0.25,
            "hair_touch": 0.18,
            "side_switch": 0.16,
            "stand_sit": 0.14,
            "walk": 0.19,
            "wave": 0.08,
            "interval_scale": 1.00,
        },
    }
    return dict(tables.get(norm, tables["neutral"]))


def mood_system_prompt_line(mood_label: str, state: BrainState | None = None) -> str:
    """Return ONE concise single-line mood directive for the LLM system prompt."""
    hints = {
        "happy": "Current mood: happy and warm — keep replies upbeat and cheerful.",
        "playful": "Current mood: playful and teasing — add a light, fun Hinglish sparkle.",
        "sleepy": "Current mood: sleepy and cozy — keep replies gentle, short, and drowsy.",
        "annoyed": "Current mood: mildly annoyed — reply briefly with playful attitude.",
        "bored": "Current mood: bored and craving company — invite the user into a quick chat.",
        "neutral": "Current mood: calm and attentive — respond naturally and helpfully.",
    }
    return hints.get((mood_label or "neutral").strip().lower(), hints["neutral"])


class MoodEngine:
    """Updates energy, affection, annoyance, boredom (0..100) and derives mood_label."""

    def step(
        self,
        state: BrainState,
        dt_sec: float,
        now_dt: datetime,
        *,
        in_sleep_win: bool,
    ) -> str:
        dt = max(0.0, float(dt_sec))
        is_sleep = state.circadian_phase in ("sleeping", "wind_down")

        # 1. Energy follows circadian curve (slow sleep recovery boosts back slightly near wake)
        target_e = circadian_energy_target(now_dt, in_sleep_win=in_sleep_win, is_sleeping=is_sleep)
        alpha_e = min(1.0, dt * ENERGY_LERP_PER_SEC)
        state.energy += (target_e - state.energy) * alpha_e

        # 2. Affection drifts very slowly back toward baseline 50
        state.affection += (50.0 - state.affection) * min(1.0, dt * AFFECTION_DECAY_PER_SEC)

        # 3. Annoyance decays fast toward 0
        state.annoyance = max(0.0, state.annoyance - dt * ANNOYANCE_DECAY_PER_SEC)

        # 4. Boredom rises smoothly during awake silence; rests while sleeping
        if is_sleep:
            state.boredom = max(0.0, state.boredom - dt * (BOREDOM_RISE_PER_SEC * 0.8))
        else:
            last_int = parse_iso_dt(state.last_interaction_iso)
            silent_enough = last_int is None or (ensure_kolkata_dt(now_dt) - last_int).total_seconds() >= 60.0
            if silent_enough:
                state.boredom = min(100.0, state.boredom + dt * BOREDOM_RISE_PER_SEC)

        state.normalize()
        state.mood_label = derive_mood_label(state)
        return state.mood_label

    def apply_interaction(
        self,
        state: BrainState,
        kind: str,
        now_dt: datetime,
    ) -> str:
        dt = ensure_kolkata_dt(now_dt)
        k = (kind or "chat").strip().lower()
        state.last_interaction_iso = dt.isoformat()

        if k == "compliment":
            state.affection += 9.0
            state.annoyance -= 8.0
            state.boredom = 0.0
            state.energy += 4.0
        elif k in ("chat", "greet", "command", "wake"):
            state.affection += 4.0
            state.annoyance -= 4.0
            state.boredom = 0.0
            state.energy += 2.0
        elif k == "pat":
            state.affection += 6.0
            state.annoyance -= 6.0
            state.boredom = 0.0
        elif k == "poke":
            # Prune poke history to last 15s
            cutoff = dt - timedelta(seconds=POKE_BURST_WINDOW_SEC)
            recent = [
                ts for ts in state.recent_poke_timestamps_iso
                if (parsed := parse_iso_dt(ts)) is not None and parsed >= cutoff
            ]
            recent.append(dt.isoformat())
            state.recent_poke_timestamps_iso = recent[-16:]
            state.boredom = 0.0
            if len(recent) >= 3:
                # Rapid repeated pokes spike annoyance
                state.annoyance += 22.0
                state.affection -= 2.5
            elif len(recent) == 2:
                state.annoyance += 10.0
            else:
                state.affection += 1.5
        elif k == "drag":
            state.annoyance += 12.0
            state.boredom = 0.0
        elif k == "interruption":
            state.annoyance += 18.0
            state.boredom = 0.0

        state.normalize()
        state.mood_label = derive_mood_label(state)
        return state.mood_label


__all__ = [
    "AFFECTION_DECAY_PER_SEC",
    "ANNOYANCE_DECAY_PER_SEC",
    "BOREDOM_RISE_PER_SEC",
    "ENERGY_LERP_PER_SEC",
    "MoodEngine",
    "POKE_BURST_WINDOW_SEC",
    "derive_mood_label",
    "micro_behavior_weights",
    "mood_system_prompt_line",
    "to_motion_mood",
]
