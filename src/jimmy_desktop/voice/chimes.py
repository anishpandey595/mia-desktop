"""Soft in-memory 24 kHz mono Int16 sine-envelope chimes (zero external audio files)."""

from __future__ import annotations

import array
import logging
import math
import threading
from typing import Any

log = logging.getLogger(__name__)

CHIME_SAMPLE_RATE = 24000
VALID_CHIMES: tuple[str, ...] = ("wake", "done", "stop", "error")

# (freq_hz, duration_ms, amplitude) — freq_hz <= 0 produces silence gap
_CHIME_PATTERNS: dict[str, tuple[tuple[float, float, float], ...]] = {
    "wake": (
        (523.25, 80.0, 0.17),   # C5 gentle rise
        (0.0, 18.0, 0.0),
        (659.25, 110.0, 0.19),  # E5 warm resolve
    ),
    "done": (
        (587.33, 65.0, 0.15),   # D5 soft confirmation
        (0.0, 14.0, 0.0),
        (783.99, 85.0, 0.16),   # G5
    ),
    "stop": (
        (523.25, 70.0, 0.16),   # C5 soft descend
        (0.0, 15.0, 0.0),
        (392.00, 95.0, 0.15),   # G4
    ),
    "error": (
        (329.63, 65.0, 0.14),   # E4 muted double-blip
        (0.0, 42.0, 0.0),
        (293.66, 85.0, 0.14),   # D4
    ),
}

_CHIME_CACHE: dict[str, bytes] = {}
_CACHE_LOCK = threading.Lock()


def _synth_tone_int16(freq_hz: float, duration_ms: float, amplitude: float, sample_rate: int = CHIME_SAMPLE_RATE) -> array.array:
    n = max(1, int(round(sample_rate * (duration_ms / 1000.0))))
    samples = array.array("h", [0] * n)
    if freq_hz <= 0.0 or amplitude <= 0.0:
        return samples

    fade_n = max(1, min(n // 3, int(round(sample_rate * 0.014))))
    two_pi_f = 2.0 * math.pi * float(freq_hz) / float(sample_rate)
    two_pi_f2 = 2.0 * two_pi_f  # subtle warm second harmonic (12%)
    scale = max(0.0, min(0.85, float(amplitude))) * 32767.0

    for i in range(n):
        if i < fade_n:
            env = 0.5 * (1.0 - math.cos(math.pi * i / float(fade_n)))
        elif i >= n - fade_n:
            env = 0.5 * (1.0 - math.cos(math.pi * (n - 1 - i) / float(fade_n)))
        else:
            env = 1.0
        # Gentle exponential decay across the note body so it sounds bell-like, never harsh
        decay = math.exp(-2.2 * (i / float(n)))
        val = (0.88 * math.sin(two_pi_f * i) + 0.12 * math.sin(two_pi_f2 * i)) * env * decay * scale
        iv = int(round(val))
        if iv > 32767:
            iv = 32767
        elif iv < -32768:
            iv = -32768
        samples[i] = iv
    return samples


def generate_chime_pcm(kind: str, sample_rate: int = CHIME_SAMPLE_RATE) -> bytes:
    """Generate 24 kHz mono Int16 PCM bytes for a named chime without caching."""
    key = (kind or "").strip().lower()
    pattern = _CHIME_PATTERNS.get(key)
    if pattern is None:
        raise ValueError(f"Unknown chime kind: {kind!r}. Expected one of {VALID_CHIMES}.")
    out = array.array("h")
    for freq, dur_ms, amp in pattern:
        out.extend(_synth_tone_int16(freq, dur_ms, amp, sample_rate=sample_rate))
    return out.tobytes()


def get_chime_pcm_bytes(kind: str) -> bytes:
    """Return cached 24 kHz mono Int16 PCM bytes for 'wake' | 'done' | 'stop' | 'error'."""
    key = (kind or "").strip().lower()
    if key not in _CHIME_PATTERNS:
        raise ValueError(f"Unknown chime kind: {kind!r}. Expected one of {VALID_CHIMES}.")
    with _CACHE_LOCK:
        cached = _CHIME_CACHE.get(key)
        if cached is not None:
            return cached
        pcm = generate_chime_pcm(key, sample_rate=CHIME_SAMPLE_RATE)
        _CHIME_CACHE[key] = pcm
        return pcm


def play_chime(
    kind: str,
    *,
    enabled: bool = True,
    blocking: bool = False,
    sd_module: Any = None,
) -> bool:
    """Play a cached soft chime non-blockingly via lazy sounddevice; silently no-ops if muted/unavailable."""
    if not enabled:
        return False
    key = (kind or "").strip().lower()
    if key not in _CHIME_PATTERNS:
        return False

    pcm_bytes = get_chime_pcm_bytes(key)

    def _play_sync() -> bool:
        try:
            sd = sd_module
            if sd is None:
                import sounddevice as sd  # Lazy import

            import numpy as np  # Lazy import

            pcm_i16 = np.frombuffer(pcm_bytes, dtype=np.int16)
            pcm_f32 = (pcm_i16.astype(np.float32) / 32768.0).reshape(-1, 1)
            with sd.OutputStream(samplerate=CHIME_SAMPLE_RATE, channels=1, dtype="float32") as stream:
                stream.write(pcm_f32)
            return True
        except Exception as exc:
            log.debug("Chime playback skipped (%s): %s", key, exc)
            return False

    if blocking:
        return _play_sync()
    threading.Thread(target=_play_sync, name=f"YukiChime-{key}", daemon=True).start()
    return True


__all__ = [
    "CHIME_SAMPLE_RATE",
    "VALID_CHIMES",
    "generate_chime_pcm",
    "get_chime_pcm_bytes",
    "play_chime",
]
