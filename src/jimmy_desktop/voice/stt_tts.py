"""Non-blocking Voice Pipeline: EnergyVAD, Ctrl+Space PTT, Groq Whisper + Gemini STT, edge-tts + QAudioDecoder + 20ms RMS."""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import os
import queue
import sys
import tempfile
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import requests

from jimmy_desktop.security.vault import SecretVault
from jimmy_desktop.voice.hinglish_guard import enforce_hinglish_only

log = logging.getLogger(__name__)

GROQ_STT_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
GEMINI_STT_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
HINGLISH_WHISPER_PROMPT = "haan, theek hai, kya haal hai, kaam, bhai, achha, kal, aaj"

_HEADSET_TOKENS = ("headset", "headphone", "earphone", "airpods", "buds", "bluetooth", "hands-free", "usb audio", "jabra", "plantronics")

DEFAULT_WARM_LOCAL_REPLIES: tuple[str, ...] = (
    "Hii! Mia ready hai — bolo kya kaam hai?",
    "Chrome khol diya!",
    "Notepad khol diya!",
    "Calculator khol diya!",
    "VS Code khol diya!",
    "Window ko left side mein laga diya!",
    "Window ko right side mein laga diya!",
    "Volume badha diya!",
    "Volume kam kar diya!",
    "Ho gaya!",
)


def is_network_reachable(host: str = "speech.platform.bing.com", port: int = 443, timeout: float = 0.6) -> bool:
    """Quick DNS/TCP check so robotic offline SAPI5 never triggers during a transient slow connection."""
    try:
        import socket

        with socket.create_connection((host, int(port)), timeout=float(timeout)):
            return True
    except OSError:
        return False


def resample_to_16k_mono(samples: np.ndarray, src_rate: int, dst_rate: int = 16000) -> np.ndarray:
    """Convert arbitrary channel count & native sample rate (e.g. 44.1/48 kHz) to 16 kHz mono float32 in numpy."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float32)
    if np.issubdtype(np.asarray(samples).dtype, np.integer):
        arr = arr / 32768.0
    if arr.ndim > 1:
        arr = arr.mean(axis=1).astype(np.float32)
    else:
        arr = arr.reshape(-1)
    sr_in = max(1000, int(src_rate))
    sr_out = max(1000, int(dst_rate))
    if sr_in == sr_out or arr.size < 2:
        return arr
    out_len = max(1, int(round(arr.size * (sr_out / float(sr_in)))))
    x_old = np.linspace(0.0, 1.0, num=arr.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=out_len, endpoint=False)
    return np.interp(x_new, x_old, arr).astype(np.float32)


def is_headset_device_name(name: str) -> bool:
    low = (name or "").lower()
    return any(tok in low for tok in _HEADSET_TOKENS)


def check_windows_mic_privacy() -> tuple[bool, str]:
    """Check HKCU Windows Microphone privacy consent store (Allow vs Deny) with actionable fix hint."""
    if sys.platform != "win32":
        return True, "Allow"
    try:
        import winreg

        base = r"Software\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\microphone"
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, base, 0, winreg.KEY_READ) as key:
            val, _ = winreg.QueryValueEx(key, "Value")
            val_str = str(val or "Allow")
            if val_str.strip().lower() == "deny":
                return (
                    False,
                    "Windows Mic Privacy is DENY. Open Settings -> Privacy -> Microphone -> turn ON 'Allow apps to access your microphone'.",
                )
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, base + r"\NonPackaged", 0, winreg.KEY_READ) as nk:
                nval, _ = winreg.QueryValueEx(nk, "Value")
                if str(nval or "Allow").strip().lower() == "deny":
                    return (
                        False,
                        "Windows Desktop App Mic Privacy is DENY. Enable 'Allow desktop apps to access your microphone' in Settings -> Privacy -> Microphone.",
                    )
        except OSError:
            pass
        return True, "Allow"
    except Exception:
        return True, "Unknown"


def list_input_devices(sd_module: Any = None) -> list[dict[str, Any]]:
    """Enumerate sounddevice input devices safely (lazy sounddevice import)."""
    try:
        sd = sd_module
        if sd is None:
            import sounddevice as sd  # Lazy import

        devs = sd.query_devices()
        default_in = -1
        try:
            def_dev = sd.default.device
            if isinstance(def_dev, (list, tuple)) and len(def_dev) >= 1 and def_dev[0] is not None:
                default_in = int(def_dev[0])
        except Exception:
            default_in = -1

        out: list[dict[str, Any]] = []
        for idx, d in enumerate(devs):
            max_in = int(d.get("max_input_channels", 0) or 0)
            if max_in <= 0:
                continue
            name = str(d.get("name", f"Input {idx}"))
            rate = int(round(float(d.get("default_samplerate", 44100.0) or 44100.0)))
            out.append(
                {
                    "index": idx,
                    "name": name,
                    "channels": max_in,
                    "default_samplerate": rate,
                    "is_default": idx == default_in,
                    "is_headset": is_headset_device_name(name),
                }
            )
        return out
    except Exception as exc:
        log.debug("list_input_devices failed: %s", exc)
        return []


def pick_default_input_device(preferred_name: str = "", sd_module: Any = None) -> dict[str, Any] | None:
    """Pick preferred input device by name, else Windows default input device, else first real input."""
    devices = list_input_devices(sd_module=sd_module)
    if not devices:
        return None
    pref = (preferred_name or "").strip().lower()
    if pref:
        for d in devices:
            if d["name"].lower() == pref:
                return d
        for d in devices:
            if pref in d["name"].lower():
                return d
    for d in devices:
        if d["is_default"]:
            return d
    # Avoid Stereo Mix if real microphone exists
    for d in devices:
        if "stereo mix" not in d["name"].lower():
            return d
    return devices[0]


@dataclass(frozen=True)
class MicTestResult:
    ok: bool
    device_name: str
    native_rate: int
    privacy_status: str
    peak_rms: float
    transcript: str
    stt_latency_ms: float
    error_hint: str = ""
    kws_matched: str = ""
    kws_checked: bool = False


def compute_rms(samples: np.ndarray) -> float:
    if samples.size == 0:
        return 0.0
    arr = samples.astype(np.float32)
    if np.issubdtype(samples.dtype, np.integer):
        arr = arr / 32768.0
    return float(np.sqrt(np.mean(np.square(arr))))


def is_speech(samples: np.ndarray, threshold: float = 0.015) -> bool:
    return compute_rms(samples) >= threshold


def encode_wav_bytes(samples: np.ndarray, sample_rate: int = 16000) -> bytes:
    if samples.dtype != np.int16:
        pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    else:
        pcm = samples
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def iter_rms_blocks(samples: np.ndarray, sample_rate: int, block_ms: int = 20) -> list[float]:
    """Compute normalized RMS per 20ms block in [0.0, 1.0]."""
    blk = max(1, int(round(sample_rate * (block_ms / 1000.0))))
    arr = samples.astype(np.float32)
    if np.issubdtype(samples.dtype, np.integer):
        arr = arr / 32768.0
    out: list[float] = []
    for i in range(0, len(arr), blk):
        chunk = arr[i : i + blk]
        if chunk.size > 0:
            out.append(min(1.0, float(np.sqrt(np.mean(chunk * chunk))) * 2.5))
    return out


@dataclass
class VADResult:
    utterance_ready: bool
    samples: np.ndarray | None = None
    reason: str = ""


class EnergyVAD:
    """Lightweight adaptive-noise-floor energy VAD (1.5s calibration, 300ms pre-roll, adaptive 400-700ms hangover, low-SNR & <300ms reject)."""

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        frame_ms: int = 20,
        hangover_ms: int = 600,
        min_hangover_ms: int = 400,
        max_hangover_ms: int = 700,
        adaptive_hangover: bool = False,
        pre_roll_ms: int = 300,
        min_utterance_ms: int = 300,
        max_utterance_ms: int = 20000,
        base_threshold: float = 0.008,
        min_snr: float = 1.5,
        calibrate_ms: int = 0,
        sensitivity: float = 1.0,
    ) -> None:
        from collections import deque

        self.sample_rate = int(sample_rate)
        self.frame_ms = int(frame_ms)
        self.hangover_frames = max(1, int(round(hangover_ms / frame_ms)))
        self.min_hangover_frames = max(1, int(round(min_hangover_ms / frame_ms)))
        self.max_hangover_frames = max(self.min_hangover_frames, int(round(max_hangover_ms / frame_ms)))
        self.adaptive_hangover = bool(adaptive_hangover)
        self.pre_roll_frames = max(0, int(round(pre_roll_ms / frame_ms)))
        self.min_frames = max(1, int(round(min_utterance_ms / frame_ms)))
        self.max_frames = max(self.min_frames, int(round(max_utterance_ms / frame_ms)))
        self.base_threshold = max(0.002, float(base_threshold))
        self.min_snr = max(1.0, float(min_snr))
        self.sensitivity = max(0.4, min(2.5, float(sensitivity)))
        self.calibrate_frames = max(0, int(round(calibrate_ms / frame_ms)))
        self.noise_floor = self.base_threshold * 0.35
        self._calib_samples: list[float] = []
        self._calibrated = self.calibrate_frames == 0

        self._pre_roll: deque[np.ndarray] = deque(maxlen=max(1, self.pre_roll_frames))
        self._in_speech = False
        self._hangover = 0
        self._active_hangover_target = self.hangover_frames
        self._speech_frame_count = 0
        self._speech_rms_sum = 0.0
        self._frames: list[np.ndarray] = []

    @property
    def calibrated(self) -> bool:
        return self._calibrated

    @property
    def current_threshold(self) -> float:
        # Higher sensitivity -> lower threshold; baseline = max(3 * floor, base_threshold)
        raw = max(3.0 * self.noise_floor, self.base_threshold)
        return max(0.004, raw / self.sensitivity)

    def _compute_hangover_frames(self) -> int:
        if not self.adaptive_hangover:
            return self.hangover_frames
        speech_ms = self._speech_frame_count * self.frame_ms
        if speech_ms <= 1000:
            return self.min_hangover_frames
        if speech_ms >= 2600:
            return self.max_hangover_frames
        frac = (speech_ms - 1000.0) / 1600.0
        return int(round(self.min_hangover_frames + frac * (self.max_hangover_frames - self.min_hangover_frames)))

    def set_sensitivity(self, val: float) -> None:
        self.sensitivity = max(0.4, min(2.5, float(val)))

    def reset(self, *, recalibrate: bool = False) -> None:
        self._in_speech = False
        self._hangover = 0
        self._active_hangover_target = self.hangover_frames
        self._speech_frame_count = 0
        self._speech_rms_sum = 0.0
        self._frames.clear()
        self._pre_roll.clear()
        if recalibrate and self.calibrate_frames > 0:
            self._calib_samples.clear()
            self._calibrated = False

    def process_frame(self, frame: np.ndarray) -> VADResult:
        rms = compute_rms(frame)
        if not self._calibrated:
            self._calib_samples.append(rms)
            if len(self._calib_samples) >= self.calibrate_frames:
                self.noise_floor = float(np.median(self._calib_samples))
                self._calibrated = True
            else:
                self.noise_floor = float(np.median(self._calib_samples))
            if self.pre_roll_frames > 0:
                self._pre_roll.append(frame.copy())
            if rms < max(0.025, 4.0 * self.noise_floor):
                return VADResult(False)

        thresh = self.current_threshold
        voiced = rms >= thresh

        if not self._in_speech:
            if not voiced:
                self.noise_floor = 0.92 * self.noise_floor + 0.08 * rms
                if self.pre_roll_frames > 0:
                    self._pre_roll.append(frame.copy())
                return VADResult(False)
            self._in_speech = True
            self._speech_frame_count = 1
            self._speech_rms_sum = rms
            self._active_hangover_target = self._compute_hangover_frames()
            self._hangover = self._active_hangover_target
            # Prepend up to 300ms pre-roll so the opening consonant is never clipped
            self._frames = (list(self._pre_roll) if self.pre_roll_frames > 0 else []) + [frame.copy()]
            self._pre_roll.clear()
            return VADResult(False)

        # Already in speech
        self._frames.append(frame.copy())
        if len(self._frames) >= self.max_frames:
            pcm = np.concatenate(self._frames)
            self.reset()
            return VADResult(True, pcm, reason="max_utterance")

        if voiced:
            self._speech_frame_count += 1
            self._speech_rms_sum += rms
            self._active_hangover_target = self._compute_hangover_frames()
            self._hangover = self._active_hangover_target
            return VADResult(False)

        self._hangover -= 1
        if self._hangover > 0:
            return VADResult(False)

        # End of utterance after hangover
        if self._speech_frame_count < self.min_frames:
            self.reset()
            return VADResult(False, reason="too_short")

        avg_speech_rms = self._speech_rms_sum / max(1, self._speech_frame_count)
        snr = avg_speech_rms / max(self.noise_floor, 1e-4)
        if snr < self.min_snr:
            self.reset()
            return VADResult(False, reason="low_snr")

        pcm = np.concatenate(self._frames)
        self.reset()
        return VADResult(True, pcm, reason="hangover_end")


def decode_mp3_to_pcm_qt(mp3_path: str) -> tuple[np.ndarray, int] | None:
    """Decode MP3 -> float32 mono PCM using PySide6 QAudioDecoder (fallback: optional miniaudio)."""
    try:
        from PySide6.QtCore import QCoreApplication, QEventLoop, QUrl
        from PySide6.QtMultimedia import QAudioDecoder, QAudioFormat

        owns_app = QCoreApplication.instance() is None
        app = QCoreApplication.instance() or QCoreApplication([])

        fmt = QAudioFormat()
        fmt.setSampleRate(24000)
        fmt.setChannelCount(1)
        fmt.setSampleFormat(QAudioFormat.SampleFormat.Int16)

        dec = QAudioDecoder()
        dec.setAudioFormat(fmt)
        dec.setSource(QUrl.fromLocalFile(mp3_path))

        chunks: list[bytes] = []
        loop = QEventLoop()

        def _on_ready() -> None:
            while dec.bufferAvailable():
                buf = dec.read()
                if buf.isValid():
                    chunks.append(bytes(buf.data()))

        dec.bufferReady.connect(_on_ready)
        dec.finished.connect(loop.quit)
        dec.error.connect(lambda _e: loop.quit())
        dec.start()
        loop.exec()
        _on_ready()
        if owns_app:
            app.quit()

        if chunks:
            pcm_i16 = np.frombuffer(b"".join(chunks), dtype=np.int16)
            return (pcm_i16.astype(np.float32) / 32768.0, 24000)
    except Exception as exc:
        log.debug("QAudioDecoder fallback triggered: %s", exc)

    try:
        import miniaudio  # type: ignore[import-not-found]

        decoded = miniaudio.decode_file(mp3_path, output_format=miniaudio.SampleFormat.SIGNED16, nchannels=1, sample_rate=24000)
        pcm_i16 = np.frombuffer(decoded.samples, dtype=np.int16)
        return (pcm_i16.astype(np.float32) / 32768.0, 24000)
    except Exception:
        return None


class VoiceEngine:
    """Thread-safe STT (Groq Whisper + Gemini audio fallback) and edge-tts + 20ms RMS playback with barge-in."""

    def __init__(
        self,
        vault: SecretVault,
        voice_id: str = "en-IN-NeerjaNeural",
        sample_rate: int = 16000,
        vad_threshold: float = 0.015,
        http_post: Callable[..., Any] | None = None,
        tts_player: Callable[[str, str], None] | None = None,
        on_rms: Callable[[float], None] | None = None,
        *,
        google_stt_fallback: bool = True,
        google_stt_getter: Callable[[], bool] | None = None,
        offline_tts_fallback: bool = False,
        offline_tts_getter: Callable[[], bool] | None = None,
        sapi_synthesizer: Callable[[str], tuple[np.ndarray, int] | None] | None = None,
        network_check_fn: Callable[[], bool] | None = None,
        stt_breaker: Any | None = None,
        clock_fn: Callable[[], float] | None = None,
        google_recognizer_factory: Callable[[], Any] | None = None,
        stt_total_budget_sec: float = 2.5,
        google_breaker_failure_threshold: int = 2,
    ) -> None:
        self.vault = vault
        self.voice_id = voice_id
        self.sample_rate = sample_rate
        self.vad_threshold = vad_threshold
        self._post = http_post or requests.post
        self._tts_player = tts_player
        self._on_rms = on_rms
        self._lock = threading.Lock()
        self._abort_event = threading.Event()
        self.is_speaking = False
        self.current_played_rms = 0.0
        self.google_stt_fallback = bool(google_stt_fallback)
        self._google_stt_getter = google_stt_getter
        self.offline_tts_fallback = bool(offline_tts_fallback)
        self._offline_tts_getter = offline_tts_getter
        self._sapi_synthesizer = sapi_synthesizer
        self._network_check_fn = network_check_fn
        self._google_recognizer_factory = google_recognizer_factory
        self.stt_total_budget_sec = max(0.5, float(stt_total_budget_sec))
        self._google_breaker_threshold = max(1, int(google_breaker_failure_threshold))
        self._google_fail_streak = 0
        self.last_stt_provider = ""
        self.last_tts_provider = ""
        if stt_breaker is not None:
            self.stt_breaker = stt_breaker
        else:
            from jimmy_desktop.brain.llm_client import ProviderCircuitBreaker

            self.stt_breaker = ProviderCircuitBreaker(clock_fn=clock_fn)

        from jimmy_desktop.voice.live_pipeline import LocalReplyAudioCache

        self._reply_cache = LocalReplyAudioCache(max_entries=48)
        self._warmup_lock = threading.Lock()
        self._last_warmup_ts = 0.0

    def _is_google_stt_enabled(self) -> bool:
        if self._google_stt_getter is not None:
            try:
                return bool(self._google_stt_getter())
            except Exception:
                return bool(self.google_stt_fallback)
        return bool(self.google_stt_fallback)

    def _is_offline_tts_enabled(self) -> bool:
        if self._offline_tts_getter is not None:
            try:
                return bool(self._offline_tts_getter())
            except Exception:
                return bool(self.offline_tts_fallback)
        return bool(self.offline_tts_fallback)

    def stop_speaking(self) -> None:
        """Interruptible barge-in: immediately abort current TTS playback (<100ms) and zero RMS."""
        self._abort_event.set()
        self.current_played_rms = 0.0
        try:
            if "sounddevice" in sys.modules:
                sys.modules["sounddevice"].stop()
        except Exception:
            pass
        if self._on_rms:
            self._on_rms(0.0)

    stop_playback = stop_speaking

    def _post_with_wall_cap(self, url: str, *, wall_cap_sec: float, **kwargs: Any) -> Any:
        """Run `_post` guarded by a strict wall-clock cap so hung mocks/sockets cannot exceed total STT budget."""
        done = threading.Event()
        holder: dict[str, Any] = {"resp": None, "exc": None}

        def _invoke() -> None:
            try:
                holder["resp"] = self._post(url, **kwargs)
            except BaseException as exc:  # noqa: BLE001
                holder["exc"] = exc
            finally:
                done.set()

        t = threading.Thread(target=_invoke, name="YukiSttHttpCall", daemon=True)
        t.start()
        if not done.wait(timeout=max(0.05, float(wall_cap_sec))):
            raise TimeoutError(f"STT HTTP timeout (>{wall_cap_sec:.2f}s)")
        if holder["exc"] is not None:
            raise holder["exc"]
        return holder["resp"]

    def transcribe_wav_detailed(self, wav_bytes: bytes) -> tuple[str, str]:
        """Transcribe 16 kHz mono WAV via Groq Whisper (primary) -> Google Free Web Speech fallback -> Gemini fallback.

        Reuses ProviderCircuitBreaker per provider, enforces strict ~2.5s total budget,
        logs only provider/latency/status at DEBUG (never audio bytes or transcript text).
        Returns (guarded_text, error_detail). error_detail is empty on success.
        """
        t_total_0 = time.perf_counter()
        budget = max(0.5, float(self.stt_total_budget_sec))
        errors: list[str] = []
        self.last_stt_provider = ""

        def _remaining() -> float:
            return budget - (time.perf_counter() - t_total_0)

        google_enabled = self._is_google_stt_enabled() and not self.stt_breaker.is_open("google_free")
        groq_key = self.vault.get_key_safe("groq")
        if groq_key:
            if self.stt_breaker.is_open("groq"):
                errors.append("Groq STT circuit breaker open")
                log.debug("STT primary skipped: provider=groq outcome=breaker_open")
            else:
                rem = _remaining()
                # Reserve >= 1.15s for fallback inside the ~2.5s total budget when Google fallback is eligible.
                groq_cap = min(1.3, max(0.25, rem - (1.15 if google_enabled else 0.0)))
                t0 = time.perf_counter()
                try:
                    resp = self._post_with_wall_cap(
                        GROQ_STT_URL,
                        wall_cap_sec=groq_cap,
                        headers={"Authorization": f"Bearer {groq_key}"},
                        files={"file": ("audio.wav", wav_bytes, "audio/wav")},
                        data={
                            "model": "whisper-large-v3-turbo",
                            "language": "en",
                            "prompt": HINGLISH_WHISPER_PROMPT,
                        },
                        timeout=(min(0.8, groq_cap), groq_cap),
                    )
                    if resp.status_code < 400:
                        text = (resp.json().get("text") or "").strip()
                        if text:
                            self.stt_breaker.record_success("groq")
                            self.last_stt_provider = "groq"
                            return enforce_hinglish_only(text, fallback=""), ""
                        errors.append("Groq STT empty transcript")
                    elif resp.status_code in (401, 403):
                        self.stt_breaker.record_auth_failure("groq")
                        errors.append(f"Groq STT HTTP {resp.status_code}")
                    else:
                        self.stt_breaker.record_failure("groq")
                        errors.append(f"Groq STT HTTP {resp.status_code}")
                except Exception as exc:
                    self.stt_breaker.record_failure("groq")
                    errors.append(f"Groq STT error: {exc}")
                log.debug(
                    "STT primary attempt failed: provider=groq latency_ms=%.1f outcome=error",
                    round((time.perf_counter() - t0) * 1000.0, 1),
                )

        # Fallback 1: Free unofficial Google Web Speech endpoint (ONLY after Groq fails/skips/unconfigured)
        rem_google = _remaining()
        if self._is_google_stt_enabled():
            if self.stt_breaker.is_open("google_free"):
                errors.append("Google STT circuit breaker open")
                log.debug(
                    "STT fallback activation: provider=google_free latency_ms=0.0 outcome=breaker_open"
                )
            elif rem_google > 0.12:
                from jimmy_desktop.voice.stt_providers.google_free import GoogleFreeSttProvider  # Lazy import

                g_provider = GoogleFreeSttProvider(
                    timeout_sec=min(2.0, rem_google),
                    recognizer_factory=self._google_recognizer_factory,
                )
                g_res = g_provider.transcribe_wav_result(wav_bytes, timeout_sec=min(2.0, rem_google))
                if g_res.text:
                    self._google_fail_streak = 0
                    self.stt_breaker.record_success("google_free")
                    self.last_stt_provider = "google_free"
                    log.debug(
                        "STT fallback activation: provider=google_free latency_ms=%.1f outcome=success",
                        g_res.latency_ms,
                    )
                    return g_res.text, ""
                if g_res.retryable:
                    self._google_fail_streak += 1
                    if self._google_fail_streak >= self._google_breaker_threshold:
                        self.stt_breaker.record_failure("google_free")
                errors.append(g_res.error or "Google STT failed")
                log.debug(
                    "STT fallback activation: provider=google_free latency_ms=%.1f outcome=%s",
                    g_res.latency_ms,
                    "timeout" if g_res.timed_out else ("unclear" if not g_res.retryable else "failure"),
                )

        # Fallback 2: Gemini multimodal STT (only if remaining ~2.5s budget permits and breaker closed)
        gemini_key = self.vault.get_key_safe("gemini")
        rem_gem = _remaining()
        if gemini_key and rem_gem > 0.25:
            if self.stt_breaker.is_open("gemini"):
                errors.append("Gemini STT circuit breaker open")
                log.debug("STT fallback activation: provider=gemini latency_ms=0.0 outcome=breaker_open")
            else:
                t_gem = time.perf_counter()
                try:
                    b64 = base64.b64encode(wav_bytes).decode("ascii")
                    resp = self._post_with_wall_cap(
                        f"{GEMINI_STT_URL}?key={gemini_key}",
                        wall_cap_sec=rem_gem,
                        headers={"Content-Type": "application/json"},
                        json={
                            "contents": [
                                {
                                    "parts": [
                                        {"text": "Transcribe strictly in Roman Hinglish or English. NEVER use Devanagari."},
                                        {"inlineData": {"mimeType": "audio/wav", "data": b64}},
                                    ]
                                }
                            ]
                        },
                        timeout=(min(0.8, rem_gem * 0.5), rem_gem),
                    )
                    gem_ms = round((time.perf_counter() - t_gem) * 1000.0, 1)
                    if resp.status_code < 400:
                        parts = (resp.json().get("candidates") or [{}])[0].get("content", {}).get("parts") or []
                        text = "".join(p.get("text", "") for p in parts).strip()
                        if text:
                            self.stt_breaker.record_success("gemini")
                            self.last_stt_provider = "gemini"
                            log.debug(
                                "STT fallback activation: provider=gemini latency_ms=%.1f outcome=success",
                                gem_ms,
                            )
                            return enforce_hinglish_only(text, fallback=""), ""
                        errors.append("Gemini STT empty transcript")
                    elif resp.status_code in (401, 403):
                        self.stt_breaker.record_auth_failure("gemini")
                        errors.append(f"Gemini STT HTTP {resp.status_code}")
                    else:
                        self.stt_breaker.record_failure("gemini")
                        errors.append(f"Gemini STT HTTP {resp.status_code}")
                    log.debug(
                        "STT fallback activation: provider=gemini latency_ms=%.1f outcome=failure",
                        gem_ms,
                    )
                except Exception as exc:
                    self.stt_breaker.record_failure("gemini")
                    gem_ms = round((time.perf_counter() - t_gem) * 1000.0, 1)
                    errors.append(f"Gemini STT error: {exc}")
                    log.debug(
                        "STT fallback activation: provider=gemini latency_ms=%.1f outcome=failure",
                        gem_ms,
                    )

        if not groq_key and not gemini_key and not self._is_google_stt_enabled():
            return "", "Add Groq or Gemini API key in API Vault for voice STT."
        return "", "; ".join(errors) or "STT failed across all providers"

    def transcribe_wav(self, wav_bytes: bytes) -> str:
        """Transcribe 16 kHz mono WAV via Groq whisper-large-v3-turbo (language='en', Hinglish bias) -> guard -> Gemini fallback."""
        text, _err = self.transcribe_wav_detailed(wav_bytes)
        return text

    def transcribe_pcm(self, samples: np.ndarray) -> str:
        if not is_speech(samples, self.vad_threshold):
            return ""
        return self.transcribe_wav(encode_wav_bytes(samples, self.sample_rate))

    def record_and_transcribe(self, duration_sec: float = 3.5, *, device_name: str = "") -> str:
        res = self.test_microphone(duration_sec=duration_sec, device_name=device_name)
        return res.transcript

    def test_microphone(
        self,
        duration_sec: float = 3.0,
        *,
        device_name: str = "",
        sd_module: Any = None,
    ) -> MicTestResult:
        """Record 3s at device native sample rate, resample to 16k mono, check peak RMS, run STT & report latency."""
        priv_ok, priv_msg = check_windows_mic_privacy()
        if not priv_ok:
            return MicTestResult(False, "", 0, "Deny", 0.0, "", 0.0, error_hint=priv_msg)

        dev = pick_default_input_device(device_name, sd_module=sd_module)
        if dev is None:
            return MicTestResult(
                False,
                "None",
                0,
                priv_msg,
                0.0,
                "",
                0.0,
                error_hint="No microphone input device detected. Connect a mic and retry.",
            )

        native_rate = int(dev["default_samplerate"])
        dev_idx = int(dev["index"])
        dev_name = str(dev["name"])
        try:
            sd = sd_module
            if sd is None:
                import sounddevice as sd  # Lazy import

            frames = int(max(0.5, float(duration_sec)) * native_rate)
            audio = sd.rec(frames, samplerate=native_rate, channels=1, dtype="float32", device=dev_idx)
            sd.wait()
            mono_16k = resample_to_16k_mono(audio, native_rate, self.sample_rate)
            peak = float(np.max(np.abs(mono_16k))) if mono_16k.size > 0 else 0.0
            rms = compute_rms(mono_16k)
        except Exception as exc:
            return MicTestResult(
                False,
                dev_name,
                native_rate,
                priv_msg,
                0.0,
                "",
                0.0,
                error_hint=f"Failed recording from {dev_name} @ {native_rate}Hz: {exc}",
            )

        if peak < 0.002 and rms < 0.001:
            return MicTestResult(
                False,
                dev_name,
                native_rate,
                priv_msg,
                peak,
                "",
                0.0,
                error_hint="Mic muted ya bahut low (peak < 0.002). Check Windows Sound input volume / mute key.",
            )

        kws_matched = ""
        kws_checked = False
        try:
            from jimmy_desktop.voice.neural_wake import NeuralWakeEngine

            kws_eng = NeuralWakeEngine()
            if kws_eng.is_model_installed():
                kws_checked = True
                hit = kws_eng.detect_buffer(mono_16k, sample_rate=self.sample_rate)
                kws_matched = str(hit or "")
        except Exception:
            pass

        t0 = time.perf_counter()
        transcript, err = self.transcribe_wav_detailed(encode_wav_bytes(mono_16k, self.sample_rate))
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if err and not transcript:
            return MicTestResult(
                False,
                dev_name,
                native_rate,
                priv_msg,
                peak,
                "",
                lat_ms,
                error_hint=err,
                kws_matched=kws_matched,
                kws_checked=kws_checked,
            )
        return MicTestResult(
            True,
            dev_name,
            native_rate,
            priv_msg,
            peak,
            transcript,
            lat_ms,
            error_hint="",
            kws_matched=kws_matched,
            kws_checked=kws_checked,
        )

    def warm_connection(self, *, force: bool = False, timeout: float = 1.5) -> bool:
        """Pre-warm DNS/TLS socket to edge-tts endpoint so post-idle TTS avoids cold handshake delay."""
        now = time.monotonic()
        with self._warmup_lock:
            if not force and (now - self._last_warmup_ts) < 45.0:
                return False
            self._last_warmup_ts = now
        try:
            import socket
            import ssl

            ctx = ssl.create_default_context()
            with socket.create_connection(("speech.platform.bing.com", 443), timeout=float(timeout)) as sock:
                with ctx.wrap_socket(sock, server_hostname="speech.platform.bing.com"):
                    return True
        except Exception as exc:
            log.debug("TTS idle connection warm-up skipped/failed: %s", exc)
            return False

    def warm_connection_async(self, *, force: bool = False) -> None:
        threading.Thread(
            target=lambda: self.warm_connection(force=force),
            name="YukiTtsWarmup",
            daemon=True,
        ).start()

    def warm_local_replies_async(self, phrases: list[str], *, voice_id: str | None = None) -> None:
        """Pre-synthesize common short local reply phrases into the in-memory PCM cache at idle."""
        vid = voice_id or self.voice_id
        clean = [p.strip() for p in phrases if p and len(p.strip()) <= 160]
        if not clean or self._tts_player is not None:
            return

        def _worker() -> None:
            for phrase in clean:
                if self._abort_event.is_set():
                    break
                if self._reply_cache.get(vid, phrase) is not None:
                    continue
                self.synthesize_to_pcm(phrase, vid, use_cache=True)

        threading.Thread(target=_worker, name="YukiLocalTtsCacheWarm", daemon=True).start()

    def synthesize_to_pcm(
        self,
        text: str,
        voice_id: str | None = None,
        *,
        on_synth_start: Callable[[], None] | None = None,
        on_first_byte: Callable[[], None] | None = None,
        use_cache: bool = True,
    ) -> tuple[np.ndarray, int] | None:
        """Synthesize text via edge-tts (primary) or offline SAPI5 fallback to float32 mono PCM."""
        vid = voice_id or self.voice_id
        self.last_tts_provider = ""
        if on_synth_start is not None:
            on_synth_start()
        if use_cache:
            cached = self._reply_cache.get(vid, text)
            if cached is not None:
                self.last_tts_provider = "cache"
                if on_first_byte is not None:
                    on_first_byte()
                return cached
        tmp_mp3: str | None = None
        first_byte_emitted = [False]

        def _mark_first_byte() -> None:
            if not first_byte_emitted[0]:
                first_byte_emitted[0] = True
                if on_first_byte is not None:
                    on_first_byte()

        decoded: tuple[np.ndarray, int] | None = None
        last_edge_err = ""
        for attempt in range(2):
            if self._abort_event.is_set():
                return None
            tmp_mp3 = None
            try:
                import edge_tts  # Lazy import

                with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tf:
                    tmp_mp3 = tf.name

                async def _run() -> None:
                    comm = edge_tts.Communicate(text, vid)
                    if hasattr(comm, "stream"):
                        wrote_any = False
                        with open(tmp_mp3, "wb") as mp3_fh:
                            async for chunk in comm.stream():
                                if self._abort_event.is_set():
                                    break
                                if isinstance(chunk, dict) and chunk.get("type") == "audio":
                                    data = chunk.get("data") or b""
                                    if data:
                                        _mark_first_byte()
                                        mp3_fh.write(data)
                                        wrote_any = True
                        if not wrote_any and not self._abort_event.is_set() and hasattr(comm, "save"):
                            await comm.save(tmp_mp3)
                            _mark_first_byte()
                    else:
                        await comm.save(tmp_mp3)
                        _mark_first_byte()

                asyncio.run(asyncio.wait_for(_run(), timeout=5.0))
                if self._abort_event.is_set():
                    return None
                decoded = decode_mp3_to_pcm_qt(tmp_mp3)
                if decoded is not None:
                    self.last_tts_provider = "edge_tts"
                    if use_cache:
                        self._reply_cache.put(vid, text, decoded[0], decoded[1])
                    return decoded
                last_edge_err = "decode_empty"
                break
            except Exception as exc:
                last_edge_err = type(exc).__name__
                log.debug(
                    "TTS primary failed: provider=edge_tts attempt=%d reason=%s",
                    attempt + 1,
                    last_edge_err,
                )
            finally:
                if tmp_mp3 and os.path.exists(tmp_mp3):
                    try:
                        os.remove(tmp_mp3)
                    except OSError:
                        pass

        # Offline Windows SAPI5 fallback -> ONLY when opted in AND network is actually unreachable (or mock injected)
        if not self._abort_event.is_set() and self._is_offline_tts_enabled():
            if self._sapi_synthesizer is None:
                net_ok = self._network_check_fn() if self._network_check_fn is not None else is_network_reachable()
                if net_ok:
                    log.debug(
                        "TTS offline fallback skipped (internet reachable): edge_reason=%s",
                        last_edge_err or "unknown",
                    )
                    return None
            t_sapi = time.perf_counter()
            try:
                if self._sapi_synthesizer is not None:
                    sapi_decoded = self._sapi_synthesizer(text)
                else:
                    from jimmy_desktop.voice.sapi_tts import synthesize_to_pcm as sapi_synthesize_to_pcm  # Lazy import

                    sapi_decoded = sapi_synthesize_to_pcm(text)
                if sapi_decoded is not None and not self._abort_event.is_set():
                    self.last_tts_provider = "sapi5_offline"
                    _mark_first_byte()
                    log.debug(
                        "TTS fallback activated: provider=sapi5_offline latency_ms=%.1f outcome=success",
                        round((time.perf_counter() - t_sapi) * 1000.0, 1),
                    )
                    return sapi_decoded
            except Exception as exc:
                log.debug(
                    "TTS fallback failed: provider=sapi5_offline latency_ms=%.1f error=%s",
                    round((time.perf_counter() - t_sapi) * 1000.0, 1),
                    type(exc).__name__,
                )
        return None

    def play_pcm_sync(
        self,
        pcm: np.ndarray,
        sr: int,
        *,
        on_first_audio: Callable[[], None] | None = None,
        stream_factory: Callable[..., Any] | None = None,
    ) -> bool:
        """Play float32 mono PCM in 20ms blocks with <30ms abort latency & live played_rms tracking."""
        if pcm.size == 0 or self._abort_event.is_set():
            return False
        blk_len = max(1, int(round(sr * 0.020)))
        first_emitted = False
        try:
            if stream_factory is not None:
                ctx = stream_factory(samplerate=sr, channels=1, dtype="float32")
            else:
                import sounddevice as sd  # Lazy import

                ctx = sd.OutputStream(samplerate=sr, channels=1, dtype="float32")
            with ctx as stream:
                for i in range(0, len(pcm), blk_len):
                    if self._abort_event.is_set():
                        return False
                    chunk = pcm[i : i + blk_len]
                    raw_rms = compute_rms(chunk)
                    self.current_played_rms = raw_rms
                    if self._on_rms:
                        self._on_rms(min(1.0, raw_rms * 2.5))
                    if not first_emitted:
                        first_emitted = True
                        if on_first_audio is not None:
                            on_first_audio()
                    stream.write(chunk.reshape(-1, 1))
            return True
        except Exception as exc:
            log.debug("play_pcm_sync error: %s", exc)
            return False
        finally:
            self.current_played_rms = 0.0
            if self._on_rms:
                self._on_rms(0.0)

    def calibrate_echo_gain(
        self,
        *,
        device_name: str = "",
        duration_sec: float = 1.0,
        sd_module: Any = None,
    ) -> float:
        """Play a 1s calibration tone while recording mic to compute speaker-to-mic acoustic coupling gain."""
        from jimmy_desktop.voice.live_pipeline import (
            EchoCalibrationStore,
            compute_coupling_gain,
            generate_calibration_tone,
        )

        tone = generate_calibration_tone(sample_rate=16000, duration_sec=duration_sec)
        try:
            sd = sd_module
            if sd is None:
                import sounddevice as sd  # Lazy import

            dev = pick_default_input_device(device_name, sd_module=sd)
            dev_name = str(dev["name"]) if dev else (device_name or "default")
            native_rate = int(dev["default_samplerate"]) if dev else 16000
            tone_native = resample_to_16k_mono(tone, 16000, native_rate) if native_rate != 16000 else tone
            rec = sd.playrec(
                tone_native.reshape(-1, 1),
                samplerate=native_rate,
                channels=1,
                dtype="float32",
                device=(dev["index"] if dev else None, None),
            )
            sd.wait()
            rec_16k = resample_to_16k_mono(rec, native_rate, 16000)
            gain = compute_coupling_gain(tone, rec_16k)
            EchoCalibrationStore().set_gain(dev_name, gain)
            return gain
        except Exception as exc:
            log.debug("calibrate_echo_gain fallback: %s", exc)
            return 0.65

    def _default_tts_player(self, text: str, voice_id: str) -> None:
        decoded = self.synthesize_to_pcm(text, voice_id)
        if decoded is not None:
            pcm, sr = decoded
            self.play_pcm_sync(pcm, sr)
            return
        if self._abort_event.is_set():
            return
        tmp_mp3: str | None = None
        try:
            import ctypes
            import edge_tts  # Lazy import

            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tf:
                tmp_mp3 = tf.name

            async def _run() -> None:
                await edge_tts.Communicate(text, voice_id).save(tmp_mp3)

            asyncio.run(_run())
            if self._abort_event.is_set():
                return
            winmm = ctypes.windll.winmm
            alias = f"jimmy_tts_{threading.get_ident()}"
            winmm.mciSendStringW(f'open "{tmp_mp3}" type mpegvideo alias {alias}', None, 0, None)
            try:
                winmm.mciSendStringW(f"play {alias} wait", None, 0, None)
            finally:
                winmm.mciSendStringW(f"close {alias}", None, 0, None)
        except Exception as exc:
            log.debug("TTS fallback error: %s", exc)
        finally:
            self.current_played_rms = 0.0
            if self._on_rms:
                self._on_rms(0.0)
            if tmp_mp3 and os.path.exists(tmp_mp3):
                try:
                    os.remove(tmp_mp3)
                except OSError:
                    pass

    def speak_sync(
        self,
        text: str,
        *,
        on_first_audio: Callable[[], None] | None = None,
        on_synth_start: Callable[[], None] | None = None,
        on_first_byte: Callable[[], None] | None = None,
    ) -> str:
        safe = enforce_hinglish_only(text, fallback="Haan bhai!")
        self._abort_event.clear()
        with self._lock:
            self.is_speaking = True
            try:
                if self._tts_player is not None:
                    if on_synth_start is not None:
                        on_synth_start()
                    if on_first_byte is not None:
                        on_first_byte()
                    if on_first_audio is not None:
                        on_first_audio()
                    self._tts_player(safe, self.voice_id)
                else:
                    try:
                        decoded = self.synthesize_to_pcm(
                            safe,
                            self.voice_id,
                            on_synth_start=on_synth_start,
                            on_first_byte=on_first_byte,
                        )
                    except TypeError:
                        if on_synth_start is not None:
                            on_synth_start()
                        decoded = self.synthesize_to_pcm(safe, self.voice_id)
                        if decoded is not None and on_first_byte is not None:
                            on_first_byte()
                    if decoded is not None and not self._abort_event.is_set():
                        self.play_pcm_sync(decoded[0], decoded[1], on_first_audio=on_first_audio)
                    elif not self._abort_event.is_set():
                        if on_first_audio is not None:
                            on_first_audio()
                        self._default_tts_player(safe, self.voice_id)
            finally:
                self.is_speaking = False
                self.current_played_rms = 0.0
                if self._on_rms:
                    self._on_rms(0.0)
        return safe


class PushToTalkController:
    """Ctrl+Space push-to-talk via pynput press/release opening sounddevice ONLY while held or hands-free ON."""

    def __init__(
        self,
        on_utterance: Callable[[np.ndarray], None],
        *,
        sample_rate: int = 16000,
        on_cancel_playback: Callable[[], None] | None = None,
    ) -> None:
        self.on_utterance = on_utterance
        self.sample_rate = int(sample_rate)
        self.on_cancel_playback = on_cancel_playback
        self._listener: Any = None
        self._ctrl_down = False
        self._ptt_active = False
        self._hands_free = False
        self._buffers: list[np.ndarray] = []
        self._stream: Any = None
        self._vad = EnergyVAD(sample_rate=self.sample_rate)

    @staticmethod
    def check_ime_conflict() -> bool:
        """Return True if multiple keyboard layouts (IME Ctrl+Space conflict) appear active."""
        try:
            import ctypes

            return int(ctypes.windll.user32.GetKeyboardLayoutList(0, None)) > 1
        except Exception:
            return False

    def set_hands_free(self, enabled: bool) -> None:
        self._hands_free = bool(enabled)
        if enabled:
            self._open_mic()
        elif not self._ptt_active:
            self._close_mic()

    def _open_mic(self) -> None:
        if self._stream is not None:
            return
        try:
            import sounddevice as sd  # Lazy import

            def _cb(indata, _frames, _time_info, _status) -> None:
                chunk = indata[:, 0].copy()
                if self._ptt_active:
                    self._buffers.append(chunk)
                elif self._hands_free:
                    res = self._vad.process_frame(chunk)
                    if res.utterance_ready and res.samples is not None:
                        self.on_utterance(res.samples)

            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=int(self.sample_rate * 0.020),
                callback=_cb,
            )
            self._stream.start()
        except Exception as exc:
            log.warning("Microphone input failed: %s", exc)
            self._stream = None

    def _close_mic(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

    def start(self) -> None:
        if self._listener is not None:
            return
        try:
            from pynput import keyboard

            def _on_press(key) -> None:
                if key == keyboard.Key.esc and self.on_cancel_playback is not None:
                    self.on_cancel_playback()
                    return
                if key in (keyboard.Key.ctrl_l, keyboard.Key.ctrl_r, keyboard.Key.ctrl):
                    self._ctrl_down = True
                elif key == keyboard.Key.space and self._ctrl_down and not self._ptt_active:
                    if self.on_cancel_playback is not None:
                        self.on_cancel_playback()
                    self._ptt_active = True
                    self._buffers.clear()
                    self._open_mic()

            def _on_release(key) -> None:
                if key in (keyboard.Key.ctrl_l, keyboard.Key.ctrl_r, keyboard.Key.ctrl):
                    self._ctrl_down = False
                if key == keyboard.Key.space and self._ptt_active:
                    self._ptt_active = False
                    if not self._hands_free:
                        self._close_mic()
                    if self._buffers:
                        pcm = np.concatenate(self._buffers)
                        self._buffers.clear()
                        self.on_utterance(pcm)

            self._listener = keyboard.Listener(on_press=_on_press, on_release=_on_release)
            self._listener.daemon = True
            self._listener.start()
        except Exception as exc:
            log.debug("PTT listener skipped: %s", exc)

    def stop(self) -> None:
        self._ptt_active = False
        self._hands_free = False
        self._close_mic()
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception:
                pass
            self._listener = None


class ContinuousVoiceController:
    """Real non-blocking hands-free VAD + PTT voice loop: Mic -> EnergyVAD -> STT -> Router/LLM -> TTS + RMS."""

    def __init__(
        self,
        voice_engine: VoiceEngine,
        router: Any,
        llm_client: Any,
        *,
        sample_rate: int = 16000,
        vad: EnergyVAD | None = None,
        mic_device_name: str = "",
        vad_sensitivity: float = 1.0,
        voice_mode: str = "always_listening",
        silence_warn_sec: float = 5.0,
        stream_factory: Callable[..., Any] | None = None,
        on_activity: Callable[[str], None] | None = None,
        on_rms: Callable[[float], None] | None = None,
        on_transcript: Callable[[str], None] | None = None,
        on_reply: Callable[[str], None] | None = None,
        on_status: Callable[[str], None] | None = None,
        on_error: Callable[[str], None] | None = None,
        on_command: Callable[[str, dict[str, Any]], None] | None = None,
        on_latency_trace: Callable[[Any], None] | None = None,
        latency_log_path: Path | None = None,
        ack_cache_dir: Path | None = None,
        enable_ptt_hotkey: bool = False,
        smart_replies_online_getter: Callable[[], bool] | None = None,
        char_name_getter: Callable[[], str] | None = None,
        char_id_getter: Callable[[], str] | None = None,
        long_term_memory: Any = None,
    ) -> None:
        from jimmy_desktop.voice.live_pipeline import (
            EchoCalibrationStore,
            HalfDuplexEchoGate,
            HinglishNameGate,
            VoiceAckCache,
            normalize_voice_mode,
        )

        self.voice_engine = voice_engine
        self.router = router
        self.llm_client = llm_client
        self.sample_rate = int(sample_rate)
        self.vad = vad or EnergyVAD(
            sample_rate=self.sample_rate,
            calibrate_ms=1500,
            base_threshold=0.008,
            pre_roll_ms=300,
            adaptive_hangover=True,
            min_hangover_ms=400,
            max_hangover_ms=700,
            sensitivity=vad_sensitivity,
        )
        self._mic_device_name = mic_device_name
        self._voice_mode = normalize_voice_mode(voice_mode)
        self._native_sample_rate = self.sample_rate
        self._active_device_name = ""
        self._silence_warn_sec = max(1.0, float(silence_warn_sec))
        self._stream_factory = stream_factory
        self._on_activity = on_activity
        self._on_rms = on_rms
        self._on_transcript = on_transcript
        self._on_reply = on_reply
        self._on_status = on_status
        self._on_error = on_error
        self._on_command = on_command
        self._on_latency_trace = on_latency_trace
        self._latency_log_path = latency_log_path
        self._enable_ptt_hotkey = bool(enable_ptt_hotkey)
        self._smart_replies_online_getter = smart_replies_online_getter
        self._char_name_getter = char_name_getter
        self._char_id_getter = char_id_getter
        self.long_term_memory = long_term_memory
        self._local_replies: Any = None

        self.echo_store = EchoCalibrationStore()
        self.echo_gate = HalfDuplexEchoGate(
            is_headset=is_headset_device_name(mic_device_name),
            coupling_gain=self.echo_store.get_gain(mic_device_name),
        )
        self.name_gate = HinglishNameGate(follow_up_sec=10.0)
        self.ack_cache = VoiceAckCache(cache_dir=ack_cache_dir)
        self._turn_seq = 0
        self._last_trace: Any = None

        self._enabled = False
        self._stream: Any = None
        self._ptt_ctrl: PushToTalkController | None = None
        self._queue: queue.Queue[tuple[np.ndarray, float] | None] = queue.Queue(maxsize=4)
        self._worker_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._processing = threading.Event()
        self._cancel_turn = threading.Event()
        self._last_rms_emit = 0.0
        self._listen_started_ts = 0.0
        self._last_signal_ts = 0.0
        self._silence_warned = False
        self._last_stt_notice_ts = -1e9
        self._last_samajh_ts = -1e9
        self._bypass_name_gate = False
        self._lock = threading.Lock()

        prev_rms = voice_engine._on_rms

        def _forward_tts_rms(val: float) -> None:
            if prev_rms is not None:
                prev_rms(val)
            if self._on_rms is not None:
                self._on_rms(val)

        voice_engine._on_rms = _forward_tts_rms

    @property
    def voice_mode(self) -> str:
        return self._voice_mode

    def set_voice_mode(self, mode: str) -> str:
        from jimmy_desktop.voice.live_pipeline import normalize_voice_mode

        norm = normalize_voice_mode(mode)
        self._voice_mode = norm
        if self._enabled:
            with self._lock:
                if norm == "push_to_talk":
                    self._close_stream_locked()
                    self._emit_status("Push-to-Talk ready (hold Ctrl+Space)")
                elif self._stream is None:
                    self._open_stream_locked()
        return norm

    def set_bypass_name_gate(self, bypass: bool) -> None:
        """Disable name-gate filtering (e.g., when triggered by 'Hey Mia' wake word or direct Listen)."""
        self._bypass_name_gate = bool(bypass)

    def cancel_playback(self) -> float:
        """Immediately cancel active TTS playback (Ctrl+Space / Esc / barge-in); returns cancel duration in ms."""
        t0 = time.perf_counter()
        self._cancel_turn.set()
        self.voice_engine.stop_speaking()
        return round((time.perf_counter() - t0) * 1000.0, 2)

    @property
    def last_latency_trace(self) -> Any:
        return self._last_trace

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def stream_open(self) -> bool:
        return self._stream is not None

    def _emit_activity(self, act: str) -> None:
        if self._on_activity is not None:
            self._on_activity(act)

    def _emit_status(self, txt: str) -> None:
        if self._on_status is not None:
            self._on_status(txt)

    def _emit_error(self, msg: str) -> None:
        safe = enforce_hinglish_only(msg, fallback="Voice error")
        log.warning("ContinuousVoiceController error: %s", safe)
        if self._on_error is not None:
            self._on_error(safe)

    def _ensure_worker(self) -> None:
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return
        self._stop_event.clear()
        t = threading.Thread(target=self._worker_loop, name="JimmyVoiceWorker", daemon=True)
        self._worker_thread = t
        t.start()

    def _listening_status_text(self) -> str:
        name = ""
        if self._char_name_getter is not None:
            try:
                name = str(self._char_name_getter() or "").strip()
            except Exception:
                name = ""
        if name.endswith(" (Live2D)"):
            name = name[: -len(" (Live2D)")].strip()
        if not name or name == "Companion":
            return "Listening..."
        return f"{name} is listening..."

    def set_enabled(self, enabled: bool) -> bool:
        """Start or stop real continuous hands-free mic capture + VAD loop."""
        want = bool(enabled)
        with self._lock:
            if want == self._enabled and (not want or self._stream is not None):
                return self._enabled
            if not want:
                self._enabled = False
                self._close_stream_locked()
                self.vad.reset()
                self.voice_engine.stop_speaking()
                self._emit_activity("off")
                self._emit_status("Mic OFF")
                if self._on_rms is not None:
                    self._on_rms(0.0)
                return False

            # Turning Mic ON -> verify input stream actually opens!
            self.vad.reset()
            self._ensure_worker()
            ok, err = self._open_stream_locked()
            if not ok:
                self._enabled = False
                self._emit_activity("off")
                self._emit_error(err or "No microphone available")
                return False

            self._enabled = True
            self._emit_activity("listening")
            self._emit_status(self._listening_status_text())
            if self._stream_factory is None:
                self.voice_engine.warm_connection_async()
            if self._enable_ptt_hotkey and self._ptt_ctrl is None:
                self._ptt_ctrl = PushToTalkController(
                    self.submit_utterance,
                    sample_rate=self.sample_rate,
                    on_cancel_playback=self.cancel_playback,
                )
                self._ptt_ctrl.start()
            return True

    def set_sensitivity(self, val: float) -> None:
        self.vad.set_sensitivity(val)

    def set_mic_device(self, name: str) -> None:
        self._mic_device_name = (name or "").strip()
        if self._enabled:
            self.set_enabled(False)
            self.set_enabled(True)

    @property
    def active_device_name(self) -> str:
        return self._active_device_name

    @property
    def native_sample_rate(self) -> int:
        return self._native_sample_rate

    def _open_stream_locked(self) -> tuple[bool, str]:
        if self._stream is not None:
            return True, ""

        # Check Windows mic privacy before attempting to open hardware mic
        if self._stream_factory is None:
            priv_ok, priv_msg = check_windows_mic_privacy()
            if not priv_ok:
                return False, priv_msg

        native_rate = int(self._native_sample_rate or self.sample_rate)
        dev_idx: int | None = None
        dev_name = "Synthetic Input"
        if self._stream_factory is None:
            dev = pick_default_input_device(self._mic_device_name)
            if dev is None:
                return False, "No microphone input device found. Connect a mic and check Windows Sound settings."
            native_rate = int(dev["default_samplerate"])
            dev_idx = int(dev["index"])
            dev_name = str(dev["name"])

        self._native_sample_rate = native_rate
        self._active_device_name = dev_name
        self.echo_gate.is_headset = is_headset_device_name(dev_name)
        self.echo_gate.coupling_gain = self.echo_store.get_gain(dev_name)
        blocksize = max(160, int(round(native_rate * 0.020)))
        self._listen_started_ts = time.monotonic()
        self._last_signal_ts = self._listen_started_ts
        self._silence_warned = False

        def _audio_cb(indata, _frames, _time_info, _status) -> None:
            try:
                if _status and getattr(_status, "input_overflow", False) is False and str(_status):
                    # Auto-reopen on device change / stream error
                    threading.Thread(target=self._reopen_stream_async, daemon=True).start()
                    return
                mono_16k = resample_to_16k_mono(indata, native_rate, self.sample_rate)
                self.feed_audio_frame(mono_16k)
            except Exception:
                pass

        try:
            if self._stream_factory is not None:
                stream = self._stream_factory(
                    samplerate=native_rate,
                    channels=1,
                    dtype="float32",
                    blocksize=blocksize,
                    callback=_audio_cb,
                )
            else:
                import sounddevice as sd  # Lazy import

                stream = sd.InputStream(
                    device=dev_idx,
                    samplerate=native_rate,
                    channels=1,
                    dtype="float32",
                    blocksize=blocksize,
                    callback=_audio_cb,
                )
            stream.start()
            self._stream = stream
            return True, ""
        except Exception as exc:
            self._stream = None
            return False, f"Microphone unavailable ({dev_name} @ {native_rate}Hz): {exc}"

    def _close_stream_locked(self) -> None:
        st = self._stream
        self._stream = None
        if st is not None:
            try:
                st.stop()
            except Exception:
                pass
            try:
                st.close()
            except Exception:
                pass

    def _reopen_stream_async(self) -> None:
        with self._lock:
            if not self._enabled or self._voice_mode == "push_to_talk":
                return
            self._close_stream_locked()
            ok, err = self._open_stream_locked()
            if not ok and err:
                self._emit_error(err)

    def feed_audio_frame(self, frame: np.ndarray) -> bool:
        """Feed one 20ms audio frame through Echo Gate -> adaptive EnergyVAD; returns True if an utterance was enqueued."""
        if not self._enabled or self._voice_mode == "push_to_talk":
            return False

        raw_rms = compute_rms(frame)
        tts_now = bool(self.voice_engine.is_speaking)
        pass_vad, barge_in = self.echo_gate.should_allow_frame(
            mic_rms=raw_rms,
            played_rms=float(getattr(self.voice_engine, "current_played_rms", 0.0)),
            tts_playing=tts_now,
            frame_ms=float(self.vad.frame_ms),
        )
        if barge_in:
            self.cancel_playback()
        if not pass_vad or (self._processing.is_set() and not barge_in):
            return False

        rms = min(1.0, raw_rms * 3.5)
        now = time.monotonic()
        if raw_rms >= 0.0015:
            self._last_signal_ts = now
            if self._silence_warned:
                self._silence_warned = False
                self._emit_status(self._listening_status_text())
        elif not self._silence_warned and self._listen_started_ts > 0.0 and (now - self._last_signal_ts) >= self._silence_warn_sec:
            self._silence_warned = True
            self._emit_status("Mic muted ya bahut low — input volume check karo!")

        if self._on_rms is not None and (now - self._last_rms_emit) >= 0.040:
            self._last_rms_emit = now
            self._on_rms(rms)

        res = self.vad.process_frame(frame)
        if res.utterance_ready and res.samples is not None:
            return self.submit_utterance(res.samples)
        return False

    def submit_utterance(self, pcm: np.ndarray) -> bool:
        """Queue a captured speech utterance with exact speech_end timestamp for off-thread pipeline."""
        if pcm is None or getattr(pcm, "size", 0) == 0:
            return False
        self._ensure_worker()
        try:
            self._queue.put_nowait((np.asarray(pcm, dtype=np.float32).reshape(-1), time.perf_counter()))
            return True
        except queue.Full:
            return False

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                item = self._queue.get(timeout=0.15)
            except queue.Empty:
                continue
            if item is None or self._stop_event.is_set():
                break
            pcm, speech_end_ts = item
            self._handle_utterance(pcm, speech_end_ts=speech_end_ts)

    def _speak_sentences_pipelined(
        self,
        sentences: list[str],
        trace: Any,
        *,
        on_playback_started: Callable[[], None] | None = None,
    ) -> None:
        """Speak sentences sequentially while prefetching the next sentence via edge-tts in a worker thread."""
        from concurrent.futures import ThreadPoolExecutor

        if not sentences or self._cancel_turn.is_set():
            return
        first_audio_marked = [False]

        def _mark_synth_start() -> None:
            if getattr(trace, "tts_synth_start_ts", 0.0) <= 0.0:
                trace.tts_synth_start_ts = time.perf_counter()

        def _mark_first_byte() -> None:
            if getattr(trace, "tts_first_byte_ts", 0.0) <= 0.0:
                trace.tts_first_byte_ts = time.perf_counter()

        def _mark_first() -> None:
            if not first_audio_marked[0]:
                first_audio_marked[0] = True
                now = time.perf_counter()
                if trace.tts_first_audio_ts <= 0.0:
                    trace.tts_first_audio_ts = now
                if getattr(trace, "playback_started_ts", 0.0) <= 0.0:
                    trace.playback_started_ts = now
                if on_playback_started is not None:
                    on_playback_started()

        def _synth_with_trace(sent_text: str, vid: str) -> tuple[np.ndarray, int] | None:
            try:
                return self.voice_engine.synthesize_to_pcm(
                    sent_text,
                    vid,
                    on_synth_start=_mark_synth_start,
                    on_first_byte=_mark_first_byte,
                )
            except TypeError:
                _mark_synth_start()
                res = self.voice_engine.synthesize_to_pcm(sent_text, vid)
                if res is not None:
                    _mark_first_byte()
                return res

        # If a custom/mocked tts_player or speak_sync override is installed, use speak_sync directly
        if (
            self.voice_engine._tts_player is not None
            or "speak_sync" in self.voice_engine.__dict__
            or type(self.voice_engine).speak_sync is not VoiceEngine.speak_sync
        ):
            for sent in sentences:
                if self._cancel_turn.is_set() or self._stop_event.is_set():
                    break
                try:
                    self.voice_engine.speak_sync(
                        sent,
                        on_first_audio=_mark_first,
                        on_synth_start=_mark_synth_start,
                        on_first_byte=_mark_first_byte,
                    )
                except TypeError:
                    try:
                        self.voice_engine.speak_sync(sent, on_first_audio=_mark_first)
                    except TypeError:
                        _mark_synth_start()
                        _mark_first_byte()
                        _mark_first()
                        self.voice_engine.speak_sync(sent)
                prov = getattr(self.voice_engine, "last_tts_provider", "")
                if prov and not getattr(trace, "tts_provider", ""):
                    trace.tts_provider = prov
            return

        with ThreadPoolExecutor(max_workers=1) as pool:
            next_fut = pool.submit(_synth_with_trace, sentences[0], self.voice_engine.voice_id)
            for idx, sent in enumerate(sentences):
                if self._cancel_turn.is_set() or self._stop_event.is_set():
                    break
                decoded = next_fut.result()
                prov = getattr(self.voice_engine, "last_tts_provider", "")
                if prov and not getattr(trace, "tts_provider", ""):
                    trace.tts_provider = prov
                if idx + 1 < len(sentences) and not self._cancel_turn.is_set():
                    next_fut = pool.submit(
                        self.voice_engine.synthesize_to_pcm,
                        sentences[idx + 1],
                        self.voice_engine.voice_id,
                    )
                if decoded is not None and not self._cancel_turn.is_set():
                    self.voice_engine.is_speaking = True
                    try:
                        self.voice_engine.play_pcm_sync(decoded[0], decoded[1], on_first_audio=_mark_first)
                    finally:
                        self.voice_engine.is_speaking = False
                elif not self._cancel_turn.is_set():
                    try:
                        self.voice_engine.speak_sync(
                            sent,
                            on_first_audio=_mark_first,
                            on_synth_start=_mark_synth_start,
                            on_first_byte=_mark_first_byte,
                        )
                    except TypeError:
                        try:
                            self.voice_engine.speak_sync(sent, on_first_audio=_mark_first)
                        except TypeError:
                            _mark_first()
                            self.voice_engine.speak_sync(sent)

    def _handle_utterance(self, pcm: np.ndarray, *, speech_end_ts: float | None = None) -> None:
        from jimmy_desktop.voice.live_pipeline import (
            SentenceStreamSplitter,
            TurnLatencyTrace,
            is_whisper_hallucination,
            log_turn_latency,
        )

        self._processing.set()
        self._cancel_turn.clear()
        self._turn_seq += 1
        trace = TurnLatencyTrace(turn_id=self._turn_seq, speech_end_ts=speech_end_ts or time.perf_counter())
        try:
            self._emit_activity("thinking")
            self._emit_status("Transcribing...")
            wav_bytes = encode_wav_bytes(pcm, self.sample_rate)
            transcript, stt_err = self.voice_engine.transcribe_wav_detailed(wav_bytes)
            trace.stt_done_ts = time.perf_counter()
            if not transcript:
                trace.source = "error"
                now_m = time.monotonic()
                stt_ms = (trace.stt_done_ts - (speech_end_ts or trace.speech_end_ts)) * 1000.0
                err_low = (stt_err or "").lower()
                fast_provider_fail = stt_ms < 50.0 and (
                    "breaker open" in err_low
                    or "add groq or gemini" in err_low
                    or "no stt" in err_low
                    or "unconfigured" in err_low
                )
                peak_amp = float(np.max(np.abs(pcm))) if getattr(pcm, "size", 0) else 0.0
                low_energy_ambient = self._voice_mode == "always_listening" and peak_amp < 0.015

                if fast_provider_fail:
                    # Rate-limited HUD notice (20s cooldown); NEVER spam chat history or speak "Samajh nahi aaya"
                    if (now_m - self._last_stt_notice_ts) >= 20.0:
                        self._last_stt_notice_ts = now_m
                        notice = "STT cooldown — Google fallback ON karo ya Gemini Live use karo."
                        self._emit_status(notice)
                        self._emit_error(notice)
                    return

                if low_energy_ambient:
                    # Quiet ambient blip in Always-On mode: ignore silently without spamming chat/TTS
                    return

                if stt_err and (now_m - self._last_stt_notice_ts) >= 20.0:
                    self._last_stt_notice_ts = now_m
                    self._emit_error(stt_err)

                # Zero "Samajh nahi aaya" spoken/chat spam: update status subtly and wait for next utterance
                self._emit_status("Listening...")
                return

            safe_you = enforce_hinglish_only(transcript, fallback="")
            if not safe_you or is_whisper_hallucination(safe_you):
                trace.source = "filtered_hallucination"
                return

            if self._bypass_name_gate:
                accepted, gated_query = True, safe_you
            else:
                accepted, gated_query = self.name_gate.check(safe_you, mode=self._voice_mode)
            if not accepted:
                trace.source = "filtered_name_gate"
                self._emit_status("Say 'Mia ...' to wake (hands-free named)")
                return

            if self._on_transcript is not None:
                self._on_transcript(safe_you)

            from jimmy_desktop.brain.local_replies import (
                LocalReplyEngine,
                all_providers_unavailable,
                is_action_intent,
            )

            if self._local_replies is None:
                self._local_replies = LocalReplyEngine()
            char_name = self._char_name_getter() if self._char_name_getter is not None else "Mia"
            char_id = self._char_id_getter() if self._char_id_getter is not None else char_name
            smart_online = self._smart_replies_online_getter() if self._smart_replies_online_getter is not None else True

            self._emit_status("Thinking...")
            revealed = [False]

            def _reveal_reply_once(reply_text: str) -> None:
                if revealed[0] or not reply_text:
                    return
                revealed[0] = True
                if trace.subtitle_shown_ts <= 0.0:
                    trace.subtitle_shown_ts = time.perf_counter()
                self._emit_activity("speaking")
                self._emit_status("Speaking...")
                if self._on_reply is not None:
                    self._on_reply(reply_text)

            dec = self.router.route(gated_query, log_sample=True) if self.router is not None else None
            if dec is not None and is_action_intent(dec.intent):
                trace.source = "router"
                trace.llm_first_token_ts = time.perf_counter()
                if self._on_command is not None:
                    self._on_command(dec.intent, dict(dec.params))
                safe_reply = self._local_replies.reply_for_action(dec.intent, dict(dec.params), char_name=char_name)
                trace.reply_text_ready_ts = time.perf_counter()
                self._speak_sentences_pipelined(
                    [safe_reply],
                    trace,
                    on_playback_started=lambda: _reveal_reply_once(safe_reply),
                )
                if not self._cancel_turn.is_set():
                    _reveal_reply_once(safe_reply)
                self.name_gate.mark_assistant_finished()
            elif (
                local_hit := self._local_replies.match_chat(
                    gated_query,
                    char_name=char_name,
                    long_term_memory=self.long_term_memory,
                    char_id=char_id,
                )
            ) is not None:
                trace.source = "local_replies"
                trace.llm_first_token_ts = time.perf_counter()
                trace.reply_text_ready_ts = trace.llm_first_token_ts
                if self.long_term_memory is not None:
                    self.long_term_memory.record_turn_async(char_id, "user", gated_query, extract_facts=False)
                    self.long_term_memory.record_turn_async(char_id, "assistant", local_hit, extract_facts=False)
                self._speak_sentences_pipelined(
                    [local_hit],
                    trace,
                    on_playback_started=lambda: _reveal_reply_once(local_hit),
                )
                if not self._cancel_turn.is_set():
                    _reveal_reply_once(local_hit)
                self.name_gate.mark_assistant_finished()
            elif not smart_online or all_providers_unavailable(self.llm_client):
                trace.source = "local_fallback"
                trace.llm_first_token_ts = time.perf_counter()
                if self.long_term_memory is not None:
                    self.long_term_memory.record_turn_async(char_id, "user", gated_query, extract_facts=True)
                fb = self._local_replies.fallback_reply(
                    char_name=char_name,
                    reason="smart_replies_off" if not smart_online else "offline",
                )
                trace.reply_text_ready_ts = time.perf_counter()
                if self.long_term_memory is not None:
                    self.long_term_memory.record_turn_async(char_id, "assistant", fb, extract_facts=False)
                self._speak_sentences_pipelined(
                    [fb],
                    trace,
                    on_playback_started=lambda: _reveal_reply_once(fb),
                )
                if not self._cancel_turn.is_set():
                    _reveal_reply_once(fb)
                self.name_gate.mark_assistant_finished()
            else:
                # Stream LLM tokens -> split into sentences -> speak first sentence & prefetch next!
                from jimmy_desktop.voice.live_pipeline import stream_llm_to_sentences
                if self.long_term_memory is not None:
                    self.long_term_memory.record_turn_async(char_id, "user", gated_query, extract_facts=True)

                def _on_tok(ts: float) -> None:
                    if trace.llm_first_token_ts <= 0.0:
                        trace.llm_first_token_ts = ts

                try:
                    spoken_parts, src = stream_llm_to_sentences(
                        self.llm_client,
                        gated_query,
                        cancel_check=lambda: self._cancel_turn.is_set() or self._stop_event.is_set(),
                        on_first_token=_on_tok,
                    )
                    if src == "cancelled":
                        trace.cancelled = True
                        trace.source = "llm_stream"
                    else:
                        trace.source = src
                    full_reply = enforce_hinglish_only(
                        " ".join(spoken_parts),
                        fallback=self._local_replies.fallback_reply(char_name=char_name, reason="offline"),
                    )
                except Exception:
                    trace.source = "local_fallback"
                    full_reply = self._local_replies.fallback_reply(char_name=char_name, reason="offline")
                    spoken_parts = [full_reply]

                trace.reply_text_ready_ts = time.perf_counter()
                if self.long_term_memory is not None and full_reply:
                    self.long_term_memory.record_turn_async(char_id, "assistant", full_reply, extract_facts=False)

                if not self._cancel_turn.is_set():
                    self._speak_sentences_pipelined(
                        spoken_parts or [full_reply],
                        trace,
                        on_playback_started=lambda: _reveal_reply_once(full_reply),
                    )
                    if not self._cancel_turn.is_set():
                        _reveal_reply_once(full_reply)
                        self.name_gate.mark_assistant_finished()
                    else:
                        trace.cancelled = True
        except Exception as exc:
            trace.source = "error"
            self._emit_error(f"Voice pipeline error: {exc}")
        finally:
            self._last_trace = trace
            try:
                log_turn_latency(trace, log_path=self._latency_log_path)
            except Exception:
                pass
            if self._on_latency_trace is not None:
                self._on_latency_trace(trace)
            self._processing.clear()
            if self._enabled and not self._stop_event.is_set():
                self._emit_activity("listening")
                self._emit_status(self._listening_status_text())
            else:
                self._emit_activity("off")

    def stop(self) -> None:
        self._enabled = False
        self._stop_event.set()
        with self._lock:
            self._close_stream_locked()
        self.voice_engine.stop_speaking()
        if self._ptt_ctrl is not None:
            self._ptt_ctrl.stop()
            self._ptt_ctrl = None
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.5)
        self._worker_thread = None


def run_voice_selftest(
    wav_path: Path,
    *,
    vault: SecretVault | None = None,
    router: Any = None,
    mock_transcript: str | None = None,
) -> dict[str, Any]:
    """Push a WAV file through Resample -> EnergyVAD -> STT -> LocalIntentRouter and return per-stage metrics."""
    p = Path(wav_path)
    if not p.exists():
        return {"ok": False, "error": f"WAV file not found: {p}"}

    t_all = time.perf_counter()
    with wave.open(str(p), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())

    if sw == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if nch > 1:
        arr = arr.reshape(-1, nch).mean(axis=1)
    pcm_16k = resample_to_16k_mono(arr, sr, 16000)

    # Stage 1: EnergyVAD
    t_vad = time.perf_counter()
    vad = EnergyVAD(sample_rate=16000, frame_ms=20, hangover_ms=300, min_utterance_ms=120, base_threshold=0.008)
    utterance: np.ndarray | None = None
    blk = 320
    for i in range(0, len(pcm_16k), blk):
        chunk = pcm_16k[i : i + blk]
        if chunk.size < blk:
            chunk = np.pad(chunk, (0, blk - chunk.size))
        r = vad.process_frame(chunk)
        if r.utterance_ready and r.samples is not None:
            utterance = r.samples
            break
    # Flush tail silence if speech reached end of file
    if utterance is None and vad._in_speech:
        for _ in range(vad.hangover_frames + 2):
            r = vad.process_frame(np.zeros(blk, dtype=np.float32))
            if r.utterance_ready and r.samples is not None:
                utterance = r.samples
                break
    vad_ms = round((time.perf_counter() - t_vad) * 1000.0, 2)

    # Stage 2: STT (real vault provider or deterministic mock)
    t_stt = time.perf_counter()
    stt_mode = "mock"
    stt_err = ""
    transcript = ""
    if utterance is not None:
        if mock_transcript is not None:
            transcript = enforce_hinglish_only(mock_transcript, fallback="")
        elif vault is not None and (vault.has_key("groq") or vault.has_key("gemini")):
            stt_mode = "live"
            eng = VoiceEngine(vault=vault)
            transcript, stt_err = eng.transcribe_wav_detailed(encode_wav_bytes(utterance, 16000))
        else:
            transcript = enforce_hinglish_only("soo jao", fallback="soo jao")
    else:
        stt_err = "No speech utterance detected by VAD"
    stt_ms = round((time.perf_counter() - t_stt) * 1000.0, 2)

    # Stage 3: Router
    t_rt = time.perf_counter()
    from jimmy_desktop.brain.router import LocalIntentRouter

    rtr = router or LocalIntentRouter()
    dec = rtr.route(transcript) if transcript else None
    router_ms = round((time.perf_counter() - t_rt) * 1000.0, 2)

    return {
        "ok": bool(utterance is not None and transcript),
        "wav_path": str(p),
        "input_rate": sr,
        "duration_sec": round(len(pcm_16k) / 16000.0, 2),
        "peak_rms": round(float(np.max(np.abs(pcm_16k))) if pcm_16k.size else 0.0, 4),
        "vad_triggered": utterance is not None,
        "vad_ms": vad_ms,
        "stt_mode": stt_mode,
        "stt_transcript": transcript,
        "stt_error": stt_err,
        "stt_ms": stt_ms,
        "router_intent": dec.intent if dec else "",
        "router_source": dec.source if dec else "",
        "router_ms": router_ms,
        "total_ms": round((time.perf_counter() - t_all) * 1000.0, 2),
    }
