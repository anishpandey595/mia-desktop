"""Free unofficial Google Web Speech STT fallback provider (lazy-importing SpeechRecognition)."""

from __future__ import annotations

import io
import logging
import threading
import time
import wave
from dataclasses import dataclass
from typing import Any, Callable

from jimmy_desktop.voice.hinglish_guard import enforce_hinglish_only

log = logging.getLogger(__name__)

GOOGLE_FREE_PROVIDER_NAME = "google_free"
GOOGLE_FREE_TIMEOUT_SEC = 2.0


@dataclass(frozen=True)
class SttProviderResult:
    """Normalized STT outcome matching Groq Whisper's (text, error) contract plus timing/status metadata."""

    text: str
    error: str = ""
    provider: str = GOOGLE_FREE_PROVIDER_NAME
    latency_ms: float = 0.0
    retryable: bool = True
    auth_error: bool = False
    timed_out: bool = False


def _wav_bytes_to_audio_data(wav_bytes: bytes, sr_mod: Any) -> Any:
    """Convert 16 kHz PCM WAV bytes directly into SpeechRecognition AudioData in memory."""
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            frames = wf.readframes(wf.getnframes())
            sample_rate = int(wf.getframerate() or 16000)
            sample_width = int(wf.getsampwidth() or 2)
        return sr_mod.AudioData(frames, sample_rate, sample_width)
    except Exception:
        with sr_mod.AudioFile(io.BytesIO(wav_bytes)) as src:
            rec = sr_mod.Recognizer()
            return rec.record(src)


class GoogleFreeSttProvider:
    """Fallback-only wrapper around SpeechRecognition's unofficial `recognize_google` endpoint."""

    PROVIDER_NAME = GOOGLE_FREE_PROVIDER_NAME
    MAX_TIMEOUT_SEC = GOOGLE_FREE_TIMEOUT_SEC

    def __init__(
        self,
        *,
        language: str = "en-IN",
        timeout_sec: float = GOOGLE_FREE_TIMEOUT_SEC,
        recognizer_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.language = (language or "en-IN").strip() or "en-IN"
        self.timeout_sec = max(0.1, min(self.MAX_TIMEOUT_SEC, float(timeout_sec)))
        self._recognizer_factory = recognizer_factory

    def transcribe_wav_result(
        self,
        wav_bytes: bytes,
        *,
        timeout_sec: float | None = None,
        language: str | None = None,
    ) -> SttProviderResult:
        """Transcribe WAV bytes via unofficial Google Web Speech within a strict <= 2.0 s timeout."""
        t0 = time.perf_counter()
        bounded = max(
            0.1,
            min(
                self.MAX_TIMEOUT_SEC,
                float(timeout_sec if timeout_sec is not None else self.timeout_sec),
            ),
        )
        lang = (language or self.language).strip() or "en-IN"

        # Strict lazy import so cold boot pays 0 ms unless fallback is actually needed.
        import speech_recognition as sr  # Lazy import

        try:
            audio = _wav_bytes_to_audio_data(wav_bytes, sr)
        except Exception as exc:
            lat = round((time.perf_counter() - t0) * 1000.0, 1)
            return SttProviderResult(
                text="",
                error=f"Google STT audio decode error: {exc}",
                provider=self.PROVIDER_NAME,
                latency_ms=lat,
                retryable=False,
            )

        rec = self._recognizer_factory() if self._recognizer_factory is not None else sr.Recognizer()
        try:
            rec.operation_timeout = bounded
        except Exception:
            pass

        done = threading.Event()
        holder: dict[str, Any] = {"text": "", "exc": None}

        def _invoke() -> None:
            try:
                holder["text"] = rec.recognize_google(audio, language=lang)
            except BaseException as exc:  # noqa: BLE001
                holder["exc"] = exc
            finally:
                done.set()

        worker = threading.Thread(target=_invoke, name="YukiGoogleFreeStt", daemon=True)
        worker.start()

        if not done.wait(timeout=bounded):
            lat = round((time.perf_counter() - t0) * 1000.0, 1)
            return SttProviderResult(
                text="",
                error=f"Google STT timeout (>{bounded:.1f}s)",
                provider=self.PROVIDER_NAME,
                latency_ms=lat,
                retryable=True,
                timed_out=True,
            )

        lat = round((time.perf_counter() - t0) * 1000.0, 1)
        exc = holder.get("exc")
        if exc is not None:
            if isinstance(exc, sr.UnknownValueError):
                return SttProviderResult(
                    text="",
                    error="Google STT unclear audio",
                    provider=self.PROVIDER_NAME,
                    latency_ms=lat,
                    retryable=False,
                )
            if isinstance(exc, TimeoutError):
                return SttProviderResult(
                    text="",
                    error=f"Google STT timeout ({bounded:.1f}s)",
                    provider=self.PROVIDER_NAME,
                    latency_ms=lat,
                    retryable=True,
                    timed_out=True,
                )
            err_msg = f"Google STT error: {exc}"
            low = str(exc).lower()
            is_timeout = "timed out" in low or "timeout" in low
            return SttProviderResult(
                text="",
                error=err_msg,
                provider=self.PROVIDER_NAME,
                latency_ms=lat,
                retryable=True,
                timed_out=is_timeout,
            )

        raw = str(holder.get("text") or "").strip()
        clean = enforce_hinglish_only(raw, fallback="") if raw else ""
        if not clean:
            return SttProviderResult(
                text="",
                error="Google STT empty transcript",
                provider=self.PROVIDER_NAME,
                latency_ms=lat,
                retryable=False,
            )
        return SttProviderResult(
            text=clean,
            error="",
            provider=self.PROVIDER_NAME,
            latency_ms=lat,
            retryable=False,
        )

    def transcribe_wav_detailed(
        self,
        wav_bytes: bytes,
        *,
        timeout_sec: float | None = None,
        language: str | None = None,
    ) -> tuple[str, str]:
        """Normalized (guarded_text, error_detail) matching VoiceEngine/Groq Whisper."""
        res = self.transcribe_wav_result(wav_bytes, timeout_sec=timeout_sec, language=language)
        return res.text, res.error


def transcribe_wav_google_free(
    wav_bytes: bytes,
    *,
    timeout_sec: float = GOOGLE_FREE_TIMEOUT_SEC,
    language: str = "en-IN",
    recognizer_factory: Callable[[], Any] | None = None,
) -> tuple[str, str]:
    """Convenience entry point returning `(guarded_text, error_detail)` for fallback STT."""
    return GoogleFreeSttProvider(
        language=language,
        timeout_sec=timeout_sec,
        recognizer_factory=recognizer_factory,
    ).transcribe_wav_detailed(wav_bytes)
