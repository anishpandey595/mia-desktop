"""Offline Windows SAPI5 TTS fallback synthesizing UTF-8 stdin text to mono float32 PCM via PowerShell."""

from __future__ import annotations

import base64
import io
import logging
import re
import subprocess
import sys
import time
import wave
from pathlib import Path
from typing import Any, Callable

from jimmy_desktop.voice.hinglish_guard import enforce_hinglish_only
from jimmy_desktop.voice.wake_word import build_minimal_powershell_env

log = logging.getLogger(__name__)

MAX_SAPI_CHARS = 450
DEFAULT_SAPI_TIMEOUT_SEC = 4.0
DEFAULT_SPEAK_SCRIPT = Path(__file__).resolve().with_name("speak_sapi.ps1")

_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
_CTRL_WS_RE = re.compile(r"[\x00-\x1f\x7f]+")
_MULTI_SPACE_RE = re.compile(r"\s+")


def sanitize_sapi_text(text: str, *, max_chars: int = MAX_SAPI_CHARS) -> str:
    """Enforce Roman Hinglish, remove control chars, and cap length to <= 450 chars."""
    guarded = enforce_hinglish_only(text or "", fallback="")
    cleaned = _CTRL_WS_RE.sub(" ", guarded)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()
    limit = max(1, min(MAX_SAPI_CHARS, int(max_chars)))
    if len(cleaned) <= limit:
        return cleaned
    cut = cleaned[:limit].rsplit(" ", 1)[0].strip()
    return cut if len(cut) >= int(limit * 0.6) else cleaned[:limit].strip()


def decode_wav_bytes_to_pcm(wav_bytes: bytes) -> tuple[Any, int] | None:
    """Decode RIFF WAV bytes into (float32 mono numpy array in [-1, 1], sample_rate)."""
    if not wav_bytes or len(wav_bytes) < 44 or not wav_bytes.startswith(b"RIFF"):
        return None
    try:
        import numpy as np  # Lazy import

        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            nch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        if not raw or sr <= 0:
            return None
        if sw == 2:
            arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        elif sw == 1:
            arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        else:
            return None
        if nch > 1:
            arr = arr.reshape(-1, nch).mean(axis=1).astype(np.float32)
        else:
            arr = arr.reshape(-1)
        return arr, int(sr)
    except Exception as exc:
        log.debug("SAPI5 WAV decode failed: %s", exc)
        return None


def synthesize_to_wav_bytes(
    text: str,
    *,
    timeout_sec: float = DEFAULT_SAPI_TIMEOUT_SEC,
    max_chars: int = MAX_SAPI_CHARS,
    script_path: Path | None = None,
    runner: Callable[..., Any] | None = None,
) -> bytes | None:
    """Render Roman Hinglish text to WAV bytes using offline Windows SAPI5 (System.Speech)."""
    if sys.platform != "win32" and runner is None:
        return None

    safe_text = sanitize_sapi_text(text, max_chars=max_chars)
    if not safe_text:
        return None

    script = Path(script_path) if script_path is not None else DEFAULT_SPEAK_SCRIPT
    if runner is None and not script.exists():
        log.debug("SAPI5 script missing: %s", script)
        return None

    cap_timeout = max(0.2, min(DEFAULT_SAPI_TIMEOUT_SEC, float(timeout_sec)))
    cmd = [
        "powershell.exe",
        "-NoProfile",
        "-NonInteractive",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(script),
    ]
    env = build_minimal_powershell_env()
    kwargs: dict[str, Any] = {
        "input": safe_text,
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "timeout": cap_timeout,
        "env": env,
        "check": False,
    }
    if sys.platform == "win32":
        kwargs["creationflags"] = _CREATE_NO_WINDOW

    t0 = time.perf_counter()
    try:
        run_fn = runner or subprocess.run
        proc = run_fn(cmd, **kwargs)
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if getattr(proc, "returncode", 1) != 0:
            log.debug("SAPI5 TTS subprocess failed: rc=%s latency_ms=%.1f", getattr(proc, "returncode", None), lat_ms)
            return None
        b64 = (getattr(proc, "stdout", "") or "").strip()
        if not b64:
            log.debug("SAPI5 TTS returned empty payload: latency_ms=%.1f", lat_ms)
            return None
        wav_bytes = base64.b64decode(b64, validate=False)
        if not wav_bytes.startswith(b"RIFF"):
            log.debug("SAPI5 TTS returned non-WAV payload: latency_ms=%.1f", lat_ms)
            return None
        log.debug("SAPI5 TTS synthesized WAV: bytes=%d latency_ms=%.1f", len(wav_bytes), lat_ms)
        return wav_bytes
    except subprocess.TimeoutExpired:
        log.debug("SAPI5 TTS timeout (>%.2fs)", cap_timeout)
        return None
    except Exception as exc:
        log.debug("SAPI5 TTS error: %s", exc)
        return None


def synthesize_to_pcm(
    text: str,
    *,
    timeout_sec: float = DEFAULT_SAPI_TIMEOUT_SEC,
    max_chars: int = MAX_SAPI_CHARS,
    script_path: Path | None = None,
    runner: Callable[..., Any] | None = None,
) -> tuple[Any, int] | None:
    """Render Roman Hinglish text to (float32 mono PCM, sample_rate) via offline Windows SAPI5."""
    wav_bytes = synthesize_to_wav_bytes(
        text,
        timeout_sec=timeout_sec,
        max_chars=max_chars,
        script_path=script_path,
        runner=runner,
    )
    if not wav_bytes:
        return None
    return decode_wav_bytes_to_pcm(wav_bytes)


__all__ = [
    "DEFAULT_SAPI_TIMEOUT_SEC",
    "DEFAULT_SPEAK_SCRIPT",
    "MAX_SAPI_CHARS",
    "decode_wav_bytes_to_pcm",
    "sanitize_sapi_text",
    "synthesize_to_pcm",
    "synthesize_to_wav_bytes",
]
