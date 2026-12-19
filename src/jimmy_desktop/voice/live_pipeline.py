"""Stage C Low-Latency Live Voice Primitives: Latency Trace, Echo Gate, Hallucination Filter, Name Gate, Sentence Splitter & Ack Cache."""

from __future__ import annotations

import json
import logging
import math
import re
import threading
import time
import wave
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np

from jimmy_desktop.voice.hinglish_guard import enforce_hinglish_only

log = logging.getLogger(__name__)

VALID_VOICE_MODES: tuple[str, ...] = ("push_to_talk", "hands_free_named", "always_listening")

PRE_SYNTH_ACKS: dict[str, str] = {
    "haan": "Haan!",
    "ek_second": "Ek second...",
    "theek_hai": "Theek hai!",
    "ho_gaya": "Ho gaya!",
}

_WHISPER_HALLUCINATION_EXACT: frozenset[str] = frozenset(
    {
        "",
        "you",
        "thank you",
        "thank you.",
        "thanks",
        "thanks for watching",
        "thank you for watching",
        "thanks for watching!",
        "subscribe",
        "like and subscribe",
        "please subscribe",
        "subtitles by",
        "amara.org",
        "bye",
        "bye bye",
        "goodbye",
        "see you next time",
        "music",
        "applause",
        "laughter",
        "silence",
        "uh",
        "um",
        "hm",
        "hmm",
        "okay",
        "ok",
        "so",
        "the",
        "a",
    }
)

_WAKE_WORDS: frozenset[str] = frozenset(
    {"mia", "miya", "miyan", "meeya", "bohemia", "yuki", "jimmy", "jimi"}
)

_PHONETIC_WAKE_PREFIX_RE = re.compile(
    r"^\s*(?:"
    r"(?:hey|he|hay|hello|hi|okay|ok)\s+(?:mia|miya|miyan|meeya)"
    r"|mia\s+wake\s+up"
    r"|bohemia"
    r")\b[\s,.!?:;-]*",
    re.IGNORECASE,
)


def normalize_voice_mode(mode: str) -> str:
    m = (mode or "always_listening").strip().lower()
    return m if m in VALID_VOICE_MODES else "always_listening"


# ==============================================================================
# 1. Whisper Hallucination Filter
# ==============================================================================
def is_whisper_hallucination(text: str) -> bool:
    """Return True if transcript is empty, a known Whisper phantom phrase, or repeated single-token noise."""
    raw = (text or "").strip()
    if not raw:
        return True
    cleaned = re.sub(r"[^a-z0-9\s]", " ", raw.lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return True
    if cleaned in _WHISPER_HALLUCINATION_EXACT:
        return True
    if cleaned.startswith("thanks for watching") or cleaned.startswith("thank you for watching"):
        return True
    if "subtitles by" in cleaned or "amara org" in cleaned or "captioned by" in cleaned:
        return True
    tokens = cleaned.split()
    # Reject repeated single-token hallucinations like "you you you", "haan haan haan", "oh oh oh oh"
    if len(tokens) >= 2 and len(set(tokens)) == 1:
        return True
    # Reject ultra-short single 1-char noise
    if len(tokens) == 1 and len(tokens[0]) <= 1:
        return True
    return False


# ==============================================================================
# 2. Hinglish Name Gate ('jimmy' / 'jimi' in first 3 words + 10s follow-up window)
# ==============================================================================
class HinglishNameGate:
    """Enforces wake-word gating for hands_free_named mode with a 10s follow-up window."""

    def __init__(self, *, follow_up_sec: float = 10.0, clock_fn: Callable[[], float] | None = None) -> None:
        self.follow_up_sec = max(1.0, float(follow_up_sec))
        self._clock = clock_fn or time.monotonic
        self._last_assistant_done_ts: float = -1e9

    def reset(self) -> None:
        self._last_assistant_done_ts = -1e9

    def mark_assistant_finished(self) -> None:
        self._last_assistant_done_ts = self._clock()

    def in_follow_up_window(self) -> bool:
        return (self._clock() - self._last_assistant_done_ts) <= self.follow_up_sec

    def check(self, transcript: str, *, mode: str = "hands_free_named") -> tuple[bool, str]:
        """Return (accepted, cleaned_query). In hands_free_named requires jimmy/jimi in first 3 words unless in follow-up window."""
        norm_mode = normalize_voice_mode(mode)
        raw = enforce_hinglish_only(transcript, fallback="").strip()
        if not raw:
            return False, ""
        if norm_mode != "hands_free_named":
            return True, raw

        m_phon = _PHONETIC_WAKE_PREFIX_RE.match(raw)
        if m_phon:
            remainder = raw[m_phon.end() :].strip(" ,.!?:;-")
            return True, (remainder if remainder else "hey mia")

        words_orig = raw.split()
        first3 = [re.sub(r"[^a-z0-9]", "", w.lower()) for w in words_orig[:3]]
        wake_idx = -1
        for idx, tok in enumerate(first3):
            if tok in _WAKE_WORDS:
                wake_idx = idx
                break

        if wake_idx >= 0:
            # Strip leading filler + wake word so downstream router/LLM sees clean command
            remainder = " ".join(words_orig[wake_idx + 1 :]).strip(" ,.!?:;-")
            return True, (remainder if remainder else raw)

        if self.in_follow_up_window():
            return True, raw

        return False, ""


# ==============================================================================
# 3. Half-Duplex Echo Control + Per-Device 1s Calibration Gain + Headset Barge-In
# ==============================================================================
class EchoCalibrationStore:
    """Persists per-device acoustic coupling gain in %APPDATA%\\YukiDesktop\\echo_calibration.json."""

    def __init__(self, path: Path | None = None) -> None:
        if path is None:
            from jimmy_desktop.config import AppPaths

            path = AppPaths.from_root().root / "echo_calibration.json"
        self.path = Path(path)
        self._gains: dict[str, float] = {}
        self.load()

    def load(self) -> dict[str, float]:
        self._gains = {}
        if self.path.exists():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    for k, v in raw.items():
                        self._gains[str(k)] = max(0.05, min(4.0, float(v)))
            except Exception:
                self._gains = {}
        return dict(self._gains)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._gains, indent=2, sort_keys=True), encoding="utf-8")

    def get_gain(self, device_name: str, default: float = 0.65) -> float:
        return float(self._gains.get((device_name or "default").strip().lower(), default))

    def set_gain(self, device_name: str, gain: float) -> float:
        key = (device_name or "default").strip().lower()
        val = round(max(0.05, min(4.0, float(gain))), 4)
        self._gains[key] = val
        self.save()
        return val


def generate_calibration_tone(sample_rate: int = 16000, duration_sec: float = 1.0, amplitude: float = 0.22) -> np.ndarray:
    """Generate a gentle 1s swept calibration tone for measuring speaker-to-mic acoustic coupling gain."""
    n = max(160, int(round(sample_rate * duration_sec)))
    t = np.linspace(0.0, duration_sec, n, endpoint=False, dtype=np.float32)
    # Soft cosine-tapered 520 Hz tone so it never clicks
    env = np.ones(n, dtype=np.float32)
    fade = min(n // 8, int(sample_rate * 0.05))
    if fade > 1:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fade, dtype=np.float32)))
        env[:fade] = ramp
        env[-fade:] = ramp[::-1]
    return (amplitude * env * np.sin(2.0 * math.pi * 520.0 * t)).astype(np.float32)


def compute_coupling_gain(played_pcm: np.ndarray, recorded_pcm: np.ndarray, ambient_floor: float = 0.004) -> float:
    """Compute acoustic coupling gain = max(0, recorded_rms - ambient_floor) / played_rms."""
    if played_pcm.size == 0 or recorded_pcm.size == 0:
        return 0.65
    p_rms = float(np.sqrt(np.mean(np.square(played_pcm.astype(np.float32)))))
    r_rms = float(np.sqrt(np.mean(np.square(recorded_pcm.astype(np.float32)))))
    if p_rms < 1e-4:
        return 0.65
    net_r = max(0.0, r_rms - max(0.0, float(ambient_floor)))
    return round(max(0.10, min(3.0, net_r / p_rms)), 4)


class HalfDuplexEchoGate:
    """Half-duplex echo gate for speakers (ignores mic during TTS unless mic_rms > expected_echo * margin for 250ms) + full-duplex on headsets."""

    def __init__(
        self,
        *,
        is_headset: bool = False,
        coupling_gain: float = 0.65,
        margin_mult: float = 1.8,
        margin_abs: float = 0.018,
        sustain_ms: float = 250.0,
    ) -> None:
        self.is_headset = bool(is_headset)
        self.coupling_gain = max(0.05, min(4.0, float(coupling_gain)))
        self.margin_mult = max(1.1, float(margin_mult))
        self.margin_abs = max(0.005, float(margin_abs))
        self.sustain_ms = max(40.0, float(sustain_ms))
        self._exceed_ms: float = 0.0

    def reset(self) -> None:
        self._exceed_ms = 0.0

    def expected_echo_rms(self, played_rms: float) -> float:
        return max(0.0, float(played_rms)) * self.coupling_gain

    def should_allow_frame(
        self,
        *,
        mic_rms: float,
        played_rms: float,
        tts_playing: bool,
        frame_ms: float = 20.0,
    ) -> tuple[bool, bool]:
        """Return (pass_to_vad, barge_in_triggered)."""
        if not tts_playing:
            self._exceed_ms = 0.0
            return True, False

        # Full-duplex barge-in on headset devices detected by name
        if self.is_headset:
            if mic_rms >= max(0.015, self.margin_abs):
                self._exceed_ms += frame_ms
                if self._exceed_ms >= min(120.0, self.sustain_ms):
                    return True, True
            else:
                self._exceed_ms = 0.0
            return True, False

        # Speaker half-duplex: ignore mic unless energy exceeds expected_echo by margin for >= 250ms
        exp_echo = self.expected_echo_rms(played_rms)
        barge_threshold = exp_echo * self.margin_mult + self.margin_abs
        if mic_rms > barge_threshold:
            self._exceed_ms += frame_ms
            if self._exceed_ms >= self.sustain_ms:
                return True, True
            return False, False

        self._exceed_ms = 0.0
        return False, False


# ==============================================================================
# 4. Streaming Token Sentence Splitter
# ==============================================================================
class SentenceStreamSplitter:
    """Incrementally splits streamed LLM tokens into complete speakable sentences for low-latency TTS."""

    _BOUNDARY_RE = re.compile(r"([.!?]+|\n+)(?:\s+|$)")

    def __init__(self, *, min_chars: int = 12) -> None:
        self.min_chars = max(4, int(min_chars))
        self._buf = ""

    def feed(self, token: str) -> list[str]:
        if not token:
            return []
        self._buf += token
        emitted: list[str] = []
        while True:
            m = self._BOUNDARY_RE.search(self._buf)
            if m is None:
                break
            end = m.end()
            cand = self._buf[:end].strip()
            if len(cand) < self.min_chars and "\n" not in m.group(1):
                # Wait for more text after short abbreviations like "Dr." or "Mr."
                nxt = self._BOUNDARY_RE.search(self._buf, pos=end)
                if nxt is None:
                    break
                end = nxt.end()
                cand = self._buf[:end].strip()
            self._buf = self._buf[end:].lstrip()
            clean = enforce_hinglish_only(cand, fallback="").strip()
            if clean:
                emitted.append(clean)
        return emitted

    def flush(self) -> str:
        rem = enforce_hinglish_only(self._buf.strip(), fallback="").strip()
        self._buf = ""
        return rem


# ==============================================================================
# 5. Per-Turn Latency Trace (Logged WITHOUT Transcript Text!)
# ==============================================================================
@dataclass
class TurnLatencyTrace:
    turn_id: int
    speech_end_ts: float = 0.0
    stt_done_ts: float = 0.0
    llm_first_token_ts: float = 0.0
    tts_first_audio_ts: float = 0.0
    reply_text_ready_ts: float = 0.0
    subtitle_shown_ts: float = 0.0
    tts_synth_start_ts: float = 0.0
    tts_first_byte_ts: float = 0.0
    playback_started_ts: float = 0.0
    source: str = "router"  # "router" | "local_reply" | "llm_stream" | "llm_sync" | "cancelled" | "error"
    tts_provider: str = ""  # "cache" | "edge_tts" | "sapi5_offline" | ""
    cancelled: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def stt_ms(self) -> float:
        if self.speech_end_ts <= 0.0 or self.stt_done_ts <= 0.0:
            return 0.0
        return round(max(0.0, (self.stt_done_ts - self.speech_end_ts) * 1000.0), 1)

    @property
    def llm_first_token_ms(self) -> float:
        if self.stt_done_ts <= 0.0 or self.llm_first_token_ts <= 0.0:
            return 0.0
        return round(max(0.0, (self.llm_first_token_ts - self.stt_done_ts) * 1000.0), 1)

    @property
    def tts_first_audio_ms(self) -> float:
        base = self.llm_first_token_ts if self.llm_first_token_ts > 0.0 else self.stt_done_ts
        audio_ts = self.playback_started_ts if self.playback_started_ts > 0.0 else self.tts_first_audio_ts
        if base <= 0.0 or audio_ts <= 0.0:
            return 0.0
        return round(max(0.0, (audio_ts - base) * 1000.0), 1)

    @property
    def total_to_first_audio_ms(self) -> float:
        audio_ts = self.playback_started_ts if self.playback_started_ts > 0.0 else self.tts_first_audio_ts
        if self.speech_end_ts <= 0.0 or audio_ts <= 0.0:
            return 0.0
        return round(max(0.0, (audio_ts - self.speech_end_ts) * 1000.0), 1)

    @property
    def synth_start_delay_ms(self) -> float:
        if self.reply_text_ready_ts <= 0.0 or self.tts_synth_start_ts <= 0.0:
            return 0.0
        return round(max(0.0, (self.tts_synth_start_ts - self.reply_text_ready_ts) * 1000.0), 1)

    @property
    def synth_first_byte_ms(self) -> float:
        if self.tts_synth_start_ts <= 0.0 or self.tts_first_byte_ts <= 0.0:
            return 0.0
        return round(max(0.0, (self.tts_first_byte_ts - self.tts_synth_start_ts) * 1000.0), 1)

    @property
    def playback_start_delay_ms(self) -> float:
        audio_ts = self.playback_started_ts if self.playback_started_ts > 0.0 else self.tts_first_audio_ts
        if self.reply_text_ready_ts <= 0.0 or audio_ts <= 0.0:
            return 0.0
        return round(max(0.0, (audio_ts - self.reply_text_ready_ts) * 1000.0), 1)

    @property
    def text_to_audio_gap_ms(self) -> float:
        """Signed ms from subtitle_shown_ts to playback_started_ts (>0 means audio started after subtitle)."""
        audio_ts = self.playback_started_ts if self.playback_started_ts > 0.0 else self.tts_first_audio_ts
        if self.subtitle_shown_ts <= 0.0 or audio_ts <= 0.0:
            return 0.0
        return round((audio_ts - self.subtitle_shown_ts) * 1000.0, 1)

    def to_privacy_safe_record(self) -> dict[str, Any]:
        """Serialize ONLY timing & stage metadata — NEVER any transcript or reply text!"""
        return {
            "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "turn_id": self.turn_id,
            "source": self.source,
            "tts_provider": self.tts_provider,
            "cancelled": self.cancelled,
            "stt_ms": self.stt_ms,
            "llm_first_token_ms": self.llm_first_token_ms,
            "tts_first_audio_ms": self.tts_first_audio_ms,
            "total_to_first_audio_ms": self.total_to_first_audio_ms,
            "reply_text_ready_ts": round(self.reply_text_ready_ts, 6),
            "subtitle_shown_ts": round(self.subtitle_shown_ts, 6),
            "tts_synth_start_ts": round(self.tts_synth_start_ts, 6),
            "tts_first_byte_ts": round(self.tts_first_byte_ts, 6),
            "playback_started_ts": round(self.playback_started_ts, 6),
            "synth_start_delay_ms": self.synth_start_delay_ms,
            "synth_first_byte_ms": self.synth_first_byte_ms,
            "playback_start_delay_ms": self.playback_start_delay_ms,
            "text_to_audio_gap_ms": self.text_to_audio_gap_ms,
        }

    def format_hud_summary(self) -> str:
        return (
            f"Turn #{self.turn_id} [{self.source}] | "
            f"STT: {self.stt_ms:.0f}ms | LLM 1st: {self.llm_first_token_ms:.0f}ms | "
            f"TTS 1st: {self.tts_first_audio_ms:.0f}ms | Gap: {self.text_to_audio_gap_ms:+.0f}ms | "
            f"Total: {self.total_to_first_audio_ms:.0f}ms"
        )


class LocalReplyAudioCache:
    """In-memory bounded LRU cache of synthesized (pcm, sr) for short local replies."""

    def __init__(self, max_entries: int = 48) -> None:
        self._max_entries = max(4, int(max_entries))
        self._items: dict[tuple[str, str], tuple[Any, int]] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _key(voice_id: str, text: str) -> tuple[str, str]:
        import hashlib

        digest = hashlib.sha1((text or "").strip().encode("utf-8")).hexdigest()[:16]
        return (voice_id or "", digest)

    def get(self, voice_id: str, text: str) -> tuple[Any, int] | None:
        k = self._key(voice_id, text)
        with self._lock:
            hit = self._items.get(k)
            if hit is not None:
                del self._items[k]
                self._items[k] = hit
            return hit

    def put(self, voice_id: str, text: str, pcm: Any, sr: int) -> None:
        if pcm is None or not text or len(text) > 220:
            return
        k = self._key(voice_id, text)
        with self._lock:
            if k in self._items:
                del self._items[k]
            self._items[k] = (pcm, int(sr))
            while len(self._items) > self._max_entries:
                oldest = next(iter(self._items))
                del self._items[oldest]

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)


def log_turn_latency(trace: TurnLatencyTrace, log_path: Path | None = None) -> Path:
    """Append privacy-safe latency trace JSONL (strictly zero transcript/reply text)."""
    if log_path is None:
        from jimmy_desktop.config import AppPaths

        log_path = AppPaths.from_root().root / "logs" / "voice_latency.jsonl"
    p = Path(log_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    rec = trace.to_privacy_safe_record()
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=True) + "\n")
    return p


# ==============================================================================
# 6. Pre-Synthesized Hinglish Acknowledgements Cache (%APPDATA%\YukiDesktop\voice_cache\)
# ==============================================================================
class VoiceAckCache:
    """Caches pre-synthesized short Hinglish acknowledgements (haan, ek second, theek hai, ho gaya) as WAV."""

    def __init__(self, cache_dir: Path | None = None) -> None:
        if cache_dir is None:
            from jimmy_desktop.config import AppPaths

            cache_dir = AppPaths.from_root().root / "voice_cache"
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def wav_path(self, ack_key: str, voice_id: str) -> Path:
        safe_v = re.sub(r"[^a-zA-Z0-9_-]", "_", voice_id or "default")
        safe_k = re.sub(r"[^a-zA-Z0-9_-]", "_", ack_key)
        return self.cache_dir / f"ack_{safe_k}_{safe_v}.wav"

    def save_pcm(self, ack_key: str, voice_id: str, pcm: np.ndarray, sample_rate: int = 24000) -> Path:
        p = self.wav_path(ack_key, voice_id)
        p.parent.mkdir(parents=True, exist_ok=True)
        arr = (np.clip(pcm, -1.0, 1.0) * 32767.0).astype(np.int16)
        with wave.open(str(p), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(sample_rate))
            wf.writeframes(arr.tobytes())
        return p

    def load_pcm(self, ack_key: str, voice_id: str) -> tuple[np.ndarray, int] | None:
        p = self.wav_path(ack_key, voice_id)
        if not p.exists():
            return None
        try:
            with wave.open(str(p), "rb") as wf:
                sr = wf.getframerate()
                raw = wf.readframes(wf.getnframes())
            pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            return pcm, sr
        except Exception:
            return None

    def warm_all(self, synth_fn: Callable[[str, str], tuple[np.ndarray, int] | None], voice_id: str) -> int:
        """Synthesize any missing acknowledgements in background without overwriting existing cache files."""
        created = 0
        for key, phrase in PRE_SYNTH_ACKS.items():
            if self.wav_path(key, voice_id).exists():
                continue
            try:
                res = synth_fn(phrase, voice_id)
                if res is not None and res[0].size > 0:
                    self.save_pcm(key, voice_id, res[0], res[1])
                    created += 1
            except Exception:
                continue
        return created


def stream_llm_to_sentences(
    llm_client: Any,
    prompt: str,
    *,
    cancel_check: Callable[[], bool] | None = None,
    on_first_token: Callable[[float], None] | None = None,
) -> tuple[list[str], str]:
    """Stream LLM via dynamic live-discovered models (stream_chat -> chat fallback) into speakable sentences.

    Returns (sentences, source) where source is 'llm_stream' | 'llm_sync' | 'cancelled' | 'error'.
    Full multi-provider errors are logged; any returned error text is concise and Hinglish-safe.
    """
    from jimmy_desktop.brain.llm_client import format_short_llm_error

    splitter = SentenceStreamSplitter()
    spoken_parts: list[str] = []
    first_sent = False
    stream_fn = getattr(llm_client, "stream_chat", None)
    try:
        if callable(stream_fn):
            for tok in stream_fn(prompt):
                if cancel_check is not None and cancel_check():
                    return spoken_parts, "cancelled"
                if tok and not first_sent:
                    first_sent = True
                    if on_first_token is not None:
                        on_first_token(time.perf_counter())
                for sent in splitter.feed(tok):
                    spoken_parts.append(sent)
            rem = splitter.flush()
            if rem:
                spoken_parts.append(rem)
            return spoken_parts, "llm_stream"

        res = llm_client.chat(prompt)
        if on_first_token is not None:
            on_first_token(time.perf_counter())
        txt = enforce_hinglish_only(res.text if hasattr(res, "text") else str(res))
        if txt:
            spoken_parts.append(txt)
        return spoken_parts, "llm_sync"
    except Exception as exc:
        log.warning("Stage C stream_llm_to_sentences failed: %s", exc)
        return [format_short_llm_error(exc)], "error"


__all__ = [
    "EchoCalibrationStore",
    "HalfDuplexEchoGate",
    "HinglishNameGate",
    "PRE_SYNTH_ACKS",
    "SentenceStreamSplitter",
    "TurnLatencyTrace",
    "VALID_VOICE_MODES",
    "VoiceAckCache",
    "compute_coupling_gain",
    "generate_calibration_tone",
    "is_whisper_hallucination",
    "log_turn_latency",
    "normalize_voice_mode",
    "stream_llm_to_sentences",
]
