"""Character registry for Mia (primary built-in hybrid anime companion) & state fallback chains."""

from __future__ import annotations

from dataclasses import dataclass, field

CHARACTER_STATES: tuple[str, ...] = (
    "idle",
    "blink",
    "speaking",
    "annoyed",
    "sleepy",
    "thinking",
    "happy",
    "listening",
)

MIA_CHAR_ID = "cutiepie"
CUTIEPIE_CHAR_ID = MIA_CHAR_ID  # Backward-compatible alias so settings.json & memory/ never break

STATE_FALLBACKS: dict[str, tuple[str, ...]] = {
    "idle": ("idle",),
    "blink": ("blink", "idle"),
    "speaking": ("speaking", "idle"),
    "happy": ("happy", "idle"),
    "listening": ("listening", "idle"),
    "thinking": ("thinking", "idle"),
    "annoyed": ("annoyed", "thinking", "idle"),
    "sleepy": ("sleepy", "blink", "idle"),
}


@dataclass(frozen=True)
class CharacterPhysicsParams:
    stiffness: float = 180.0
    damping: float = 14.0
    breath_amp: float = 0.012
    breath_period_sec: float = 3.6
    is_slime: bool = False


@dataclass(frozen=True)
class CharacterSpec:
    char_id: str
    display_name: str
    persona: str
    default_voice: str
    footprint: tuple[int, int]  # logical (width, height)
    anchor_norm: tuple[float, float]  # (0.5, 1.0) = bottom-center
    seat_norm: tuple[float, float]  # relative point aligned to perch target top edge
    states: tuple[str, ...] = CHARACTER_STATES
    state_files: dict[str, str] = field(default_factory=dict)
    physics: CharacterPhysicsParams = field(default_factory=CharacterPhysicsParams)


def _default_state_files() -> dict[str, str]:
    return {st: f"{st}.png" for st in CHARACTER_STATES}


CHARACTER_REGISTRY: tuple[CharacterSpec, ...] = (
    CharacterSpec(
        char_id=MIA_CHAR_ID,
        display_name="Mia",
        persona="Warm, witty Roman Hinglish 2D anime desktop companion with 3-layer hybrid motion & real-time lip-sync.",
        default_voice="en-IN-NeerjaNeural",
        footprint=(240, 320),
        anchor_norm=(0.5, 1.0),
        seat_norm=(0.5, 0.88),
        state_files=_default_state_files(),
        physics=CharacterPhysicsParams(stiffness=180.0, damping=15.0, breath_amp=0.012, is_slime=False),
    ),
)

REGISTRY_BY_ID: dict[str, CharacterSpec] = {spec.char_id: spec for spec in CHARACTER_REGISTRY}


def get_character_spec(char_id: str) -> CharacterSpec:
    return REGISTRY_BY_ID.get(char_id, CHARACTER_REGISTRY[0])


def ordered_character_ids() -> list[str]:
    return [spec.char_id for spec in CHARACTER_REGISTRY]


def resolve_state_fallback(state: str) -> tuple[str, ...]:
    norm = (state or "idle").strip().lower()
    return STATE_FALLBACKS.get(norm, (norm, "idle") if norm != "idle" else ("idle",))
