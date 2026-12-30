"""System-wide WebRTC AEC3 + WASAPI Loopback microphone pipeline.

Strictly lazy-imports `pyaudiowpatch`, `aec_audio_processing`, `sounddevice`, and `numpy`
so cold startup remains instant (`COLD_IMPORT BAD=[]`).
"""

from __future__ import annotations

import array
import collections
import logging
import struct
import threading
from typing import Any, Callable

log = logging.getLogger(__name__)

TARGET_SAMPLE_RATE = 16000
FRAME_10MS_SAMPLES = 160  # 10 ms @ 16 kHz
FRAME_10MS_BYTES = FRAME_10MS_SAMPLES * 2  # 320 bytes mono Int16
BLOCK_20MS_SAMPLES = 320  # 20 ms @ 16 kHz
BLOCK_20MS_BYTES = BLOCK_20MS_SAMPLES * 2  # 640 bytes mono Int16
_ZERO_FRAME_10MS = b"\x00" * FRAME_10MS_BYTES


def downmix_and_resample_to_16k_mono(
    pcm_bytes: bytes,
    *,
    src_rate: int,
    src_channels: int = 1,
    is_float32: bool = False,
    target_rate: int = TARGET_SAMPLE_RATE,
) -> bytes:
    """Convert interleaved PCM (Int16 or Float32, N channels, any rate) to 16 kHz mono Int16 bytes."""
    if not pcm_bytes:
        return b""
    ch = max(1, int(src_channels))
    rate = max(1, int(src_rate))
    tgt = max(1, int(target_rate))

    if is_float32:
        total_floats = len(pcm_bytes) // 4
        if total_floats < ch:
            return b""
        n_frames = total_floats // ch
        floats = struct.unpack(f"<{n_frames * ch}f", pcm_bytes[: n_frames * ch * 4])
        if ch == 1:
            mono = [max(-32768, min(32767, int(round(s * 32767.0)))) for s in floats]
        else:
            inv_ch = 32767.0 / float(ch)
            mono = []
            for i in range(0, n_frames * ch, ch):
                acc = 0.0
                for c in range(ch):
                    acc += floats[i + c]
                mono.append(max(-32768, min(32767, int(round(acc * inv_ch)))))
    else:
        total_samples = len(pcm_bytes) // 2
        if total_samples < ch:
            return b""
        n_frames = total_samples // ch
        if ch == 1 and rate == tgt:
            return pcm_bytes[: n_frames * 2]
        samples = array.array("h")
        samples.frombytes(pcm_bytes[: n_frames * ch * 2])
        if ch == 1:
            mono = list(samples)
        else:
            mono = []
            for i in range(0, n_frames * ch, ch):
                acc = 0
                for c in range(ch):
                    acc += samples[i + c]
                mono.append(int(acc // ch))

    if rate == tgt:
        out_arr = array.array("h", mono)
        return out_arr.tobytes()

    src_len = len(mono)
    if src_len == 0:
        return b""
    dst_len = max(1, int(round(src_len * float(tgt) / float(rate))))
    if src_len == 1:
        return array.array("h", [mono[0]] * dst_len).tobytes()

    # Fast linear interpolation resampler (zero external dependencies)
    ratio = float(src_len - 1) / float(max(1, dst_len - 1)) if dst_len > 1 else 0.0
    out_vals = array.array("h")
    for i in range(dst_len):
        pos = i * ratio
        idx0 = int(pos)
        idx1 = min(src_len - 1, idx0 + 1)
        frac = pos - idx0
        val = mono[idx0] * (1.0 - frac) + mono[idx1] * frac
        out_vals.append(max(-32768, min(32767, int(round(val)))))
    return out_vals.tobytes()


class SystemAecMicPipeline:
    """System-wide WebRTC AEC3 + NS + AGC pipeline fed by WASAPI loopback + 16 kHz mic.

    - Feeds 10 ms (320-byte) loopback frames into `AudioProcessor.process_reverse_stream()`.
    - Automatically feeds zeroed 10 ms reverse frames when speakers are silent so AEC never stalls.
    - Splits each 20 ms (640-byte) mic block into two 10 ms subframes -> `process_stream()`.
    - Bypasses cleanly when `live_echo_guard=False` (Headphone Mode).
    - Falls back gracefully to plain `sounddevice` mic input if WASAPI loopback or APM is unavailable.
    """

    def __init__(
        self,
        *,
        echo_guard_getter: Callable[[], bool] | None = None,
        enable_aec: bool = True,
        enable_ns: bool = True,
        enable_agc: bool = True,
        stream_delay_ms: int = 0,
        max_reverse_frames: int = 60,
        audio_processor: Any = None,
    ) -> None:
        self._echo_guard_getter = echo_guard_getter
        self._enable_aec = bool(enable_aec)
        self._enable_ns = bool(enable_ns)
        self._enable_agc = bool(enable_agc)
        self._stream_delay_ms = max(0, int(stream_delay_ms))

        self._lock = threading.Lock()
        self._lifecycle_lock = threading.RLock()
        self._ap: Any = audio_processor
        self._ap_init_attempted = audio_processor is not None
        self._ap_available = audio_processor is not None

        self._reverse_buf = bytearray()
        self._reverse_frames: collections.deque[bytes] = collections.deque(maxlen=max(10, int(max_reverse_frames)))
        self._silent_reverse_frames_fed = 0
        self._loopback_reverse_frames_fed = 0
        self._processed_blocks = 0
        self._bypassed_blocks = 0

        # Live capture handles (lazy-initialized in start())
        self._running = False
        self._stop_event = threading.Event()
        self._pa: Any = None
        self._loopback_stream: Any = None
        self._mic_stream: Any = None
        self._mic_native_rate: int = TARGET_SAMPLE_RATE
        self._mic_resample_buf = bytearray()
        self._loopback_active = False
        self._on_pcm_20ms: Callable[[bytes], None] | None = None

    @property
    def echo_guard_enabled(self) -> bool:
        if self._echo_guard_getter is None:
            return True
        try:
            return bool(self._echo_guard_getter())
        except Exception:
            return True

    @property
    def aec_active(self) -> bool:
        """True when WebRTC AudioProcessor is initialized and Echo Guard (non-headphone) mode is ON."""
        return self.echo_guard_enabled and self._ensure_audio_processor()

    @property
    def loopback_active(self) -> bool:
        return self._loopback_active

    @property
    def mic_native_rate(self) -> int:
        return self._mic_native_rate

    @property
    def silent_reverse_frames_fed(self) -> int:
        return self._silent_reverse_frames_fed

    @property
    def loopback_reverse_frames_fed(self) -> int:
        return self._loopback_reverse_frames_fed

    @property
    def processed_blocks(self) -> int:
        return self._processed_blocks

    @property
    def bypassed_blocks(self) -> int:
        return self._bypassed_blocks

    def _ensure_audio_processor(self) -> bool:
        with self._lock:
            if self._ap_init_attempted:
                return self._ap_available
            self._ap_init_attempted = True
            try:
                from aec_audio_processing import AudioProcessor  # Lazy import

                ap = AudioProcessor(
                    enable_aec=self._enable_aec,
                    enable_ns=self._enable_ns,
                    enable_agc=self._enable_agc,
                )
                ap.set_stream_format(TARGET_SAMPLE_RATE, 1)
                ap.set_reverse_stream_format(TARGET_SAMPLE_RATE, 1)
                if self._stream_delay_ms > 0 and hasattr(ap, "set_stream_delay"):
                    ap.set_stream_delay(self._stream_delay_ms)
                self._ap = ap
                self._ap_available = True
            except Exception as exc:
                log.debug("WebRTC AudioProcessor unavailable (graceful fallback): %s", type(exc).__name__)
                self._ap = None
                self._ap_available = False
            return self._ap_available

    def feed_loopback_pcm(
        self,
        pcm_bytes: bytes,
        *,
        src_rate: int = TARGET_SAMPLE_RATE,
        src_channels: int = 1,
        is_float32: bool = False,
    ) -> int:
        """Downmix/resample system speaker audio to 16 kHz mono Int16 and enqueue 10 ms (320-byte) frames."""
        if not pcm_bytes:
            return 0
        mono_16k = downmix_and_resample_to_16k_mono(
            pcm_bytes,
            src_rate=src_rate,
            src_channels=src_channels,
            is_float32=is_float32,
            target_rate=TARGET_SAMPLE_RATE,
        )
        if not mono_16k:
            return 0
        added = 0
        with self._lock:
            self._reverse_buf.extend(mono_16k)
            while len(self._reverse_buf) >= FRAME_10MS_BYTES:
                frame = bytes(self._reverse_buf[:FRAME_10MS_BYTES])
                del self._reverse_buf[:FRAME_10MS_BYTES]
                self._reverse_frames.append(frame)
                added += 1
        return added

    def process_mic_block_20ms(
        self,
        mic_pcm_20ms: bytes,
        *,
        bypass: bool | None = None,
    ) -> bytes:
        """Process a 20 ms (640-byte @ 16 kHz mono Int16) mic block through two 10 ms WebRTC AEC3 subframes.

        - If `bypass=True` (or `live_echo_guard=False`), returns `mic_pcm_20ms` untouched.
        - If speakers are silent (no queued loopback frame), feeds a zeroed 10 ms reverse frame so AEC never stalls.
        - If APM is unavailable, falls back gracefully and returns `mic_pcm_20ms`.
        """
        if not mic_pcm_20ms:
            return b""
        should_bypass = (not self.echo_guard_enabled) if bypass is None else bool(bypass)
        if should_bypass:
            self._bypassed_blocks += 1
            return mic_pcm_20ms

        if not self._ensure_audio_processor():
            self._bypassed_blocks += 1
            return mic_pcm_20ms

        # Pad/trim to exact 10 ms multiples (normally 640 bytes = 2 x 320 bytes)
        raw = mic_pcm_20ms
        rem = len(raw) % FRAME_10MS_BYTES
        if rem:
            raw = raw + b"\x00" * (FRAME_10MS_BYTES - rem)

        out = bytearray()
        with self._lock:
            ap = self._ap
            if ap is None:
                self._bypassed_blocks += 1
                return mic_pcm_20ms
            try:
                import array as _arr
                import math as _math
                import time as _time

                def _pcm_rms(buf: bytes) -> float:
                    if not buf:
                        return 0.0
                    a = _arr.array("h")
                    a.frombytes(buf[: (len(buf) // 2) * 2])
                    if not a:
                        return 0.0
                    sq = sum(int(x) * int(x) for x in a) / float(len(a))
                    return min(1.0, _math.sqrt(sq) / 32768.0)

                now_ts = _time.monotonic()
                for offset in range(0, len(raw), FRAME_10MS_BYTES):
                    subframe = raw[offset : offset + FRAME_10MS_BYTES]
                    if self._reverse_frames:
                        rev_frame = self._reverse_frames.popleft()
                        self._loopback_reverse_frames_fed += 1
                    else:
                        rev_frame = _ZERO_FRAME_10MS
                        self._silent_reverse_frames_fed += 1
                    rev_rms = _pcm_rms(rev_frame) if rev_frame is not _ZERO_FRAME_10MS else 0.0
                    if rev_rms >= 0.012:
                        self._speaker_active_until = now_ts + 0.35
                        self._last_speaker_rms = rev_rms
                    ap.process_reverse_stream(rev_frame)
                    cleaned = ap.process_stream(subframe)
                    cleaned_bytes = bytes(cleaned) if isinstance(cleaned, (bytes, bytearray)) else subframe
                    # Residual speaker-bleed gate: when YouTube/system audio is playing on laptop speakers,
                    # suppress residual nonlinear speaker bleed below double-talk threshold so Mia never obeys videos.
                    if now_ts < getattr(self, "_speaker_active_until", 0.0):
                        ref_rms = max(rev_rms, float(getattr(self, "_last_speaker_rms", 0.0)) * 0.7)
                        c_rms = _pcm_rms(cleaned_bytes)
                        if c_rms < max(0.032, ref_rms * 0.45):
                            cleaned_bytes = _ZERO_FRAME_10MS
                    out.extend(cleaned_bytes)
                self._processed_blocks += 1
            except Exception as exc:
                log.debug("WebRTC AEC process_stream fallback: %s", type(exc).__name__)
                self._bypassed_blocks += 1
                return mic_pcm_20ms

        return bytes(out[: len(mic_pcm_20ms)])

    def _start_wasapi_loopback(self) -> bool:
        """Start lazy PyAudioWPatch WASAPI loopback capture of default system output device."""
        try:
            import pyaudiowpatch as pyaudio  # Lazy import

            pa = pyaudio.PyAudio()
            try:
                loopback_dev = pa.get_default_wasapi_loopback()
            except Exception:
                pa.terminate()
                return False

            dev_index = int(loopback_dev["index"])
            dev_rate = int(round(float(loopback_dev.get("defaultSampleRate") or 48000)))
            dev_channels = max(1, int(loopback_dev.get("maxInputChannels") or 2))
            frames_per_buf = max(160, int(round(dev_rate * 0.01)))  # 10 ms loopback chunks

            def _lb_cb(in_data, _frame_count, _time_info, _status):
                if not self._stop_event.is_set() and in_data:
                    try:
                        self.feed_loopback_pcm(
                            bytes(in_data),
                            src_rate=dev_rate,
                            src_channels=dev_channels,
                            is_float32=False,
                        )
                    except Exception:
                        pass
                return (None, pyaudio.paContinue)

            stream = pa.open(
                format=pyaudio.paInt16,
                channels=dev_channels,
                rate=dev_rate,
                input=True,
                input_device_index=dev_index,
                frames_per_buffer=frames_per_buf,
                stream_callback=_lb_cb,
            )
            stream.start_stream()
            self._pa = pa
            self._loopback_stream = stream
            self._loopback_active = True
            return True
        except Exception as exc:
            log.debug("WASAPI loopback unavailable (falling back cleanly): %s", type(exc).__name__)
            self._loopback_active = False
            return False

    def start(
        self,
        on_pcm_20ms: Callable[[bytes], None],
        *,
        mic_device: Any = None,
    ) -> bool:
        """Start live 16 kHz mono 20 ms mic capture with WASAPI loopback + WebRTC AEC3 (falls back to sounddevice)."""
        if self._running:
            return True
        self._on_pcm_20ms = on_pcm_20ms
        self._stop_event.clear()

        # Initialize APM & WASAPI loopback best-effort (never blocks mic startup if unavailable)
        if self.echo_guard_enabled:
            self._ensure_audio_processor()
            self._start_wasapi_loopback()

        try:
            import sounddevice as sd  # Lazy import

            # Query the actual mic device's native sample rate (44100 / 48000 / 16000 Hz)
            # so 44.1 kHz Windows mics never fail or deliver distorted audio to 16 kHz AEC/KWS.
            opened_rate = TARGET_SAMPLE_RATE
            try:
                dev_info = sd.query_devices(mic_device, "input") if mic_device is not None else sd.query_devices(kind="input")
                if isinstance(dev_info, dict):
                    cand_rate = int(round(float(dev_info.get("default_samplerate") or 0)))
                    if cand_rate >= 8000:
                        opened_rate = cand_rate
            except Exception:
                opened_rate = TARGET_SAMPLE_RATE

            self._mic_resample_buf.clear()
            rate_holder = [opened_rate]

            def _mic_cb(indata, _frames, _ti, _st) -> None:
                if self._stop_event.is_set():
                    return
                raw = bytes(indata)
                if not raw:
                    return
                cur_rate = rate_holder[0]
                if cur_rate != TARGET_SAMPLE_RATE:
                    raw_16k = downmix_and_resample_to_16k_mono(
                        raw,
                        src_rate=cur_rate,
                        src_channels=1,
                        is_float32=False,
                        target_rate=TARGET_SAMPLE_RATE,
                    )
                else:
                    raw_16k = raw
                if not raw_16k:
                    return
                self._mic_resample_buf.extend(raw_16k)
                cb = self._on_pcm_20ms
                while len(self._mic_resample_buf) >= BLOCK_20MS_BYTES:
                    blk = bytes(self._mic_resample_buf[:BLOCK_20MS_BYTES])
                    del self._mic_resample_buf[:BLOCK_20MS_BYTES]
                    cleaned = self.process_mic_block_20ms(blk)
                    if cb is not None and cleaned:
                        try:
                            cb(cleaned)
                        except Exception:
                            pass

            def _open_stream(sr: int) -> Any:
                blk_samples = max(160, int(round(sr * 0.02)))  # 20 ms at actual sample rate
                kw: dict[str, Any] = {
                    "samplerate": sr,
                    "channels": 1,
                    "dtype": "int16",
                    "blocksize": blk_samples,
                    "callback": _mic_cb,
                }
                if mic_device is not None:
                    kw["device"] = mic_device
                return sd.RawInputStream(**kw)

            try:
                stream = _open_stream(opened_rate)
            except Exception:
                if opened_rate != TARGET_SAMPLE_RATE:
                    opened_rate = TARGET_SAMPLE_RATE
                    rate_holder[0] = opened_rate
                    stream = _open_stream(TARGET_SAMPLE_RATE)
                else:
                    raise

            actual_sr = int(round(float(getattr(stream, "samplerate", opened_rate) or opened_rate)))
            rate_holder[0] = actual_sr
            self._mic_native_rate = actual_sr
            self._mic_stream = stream
            self._mic_stream.start()
            self._running = True
            return True
        except Exception as exc:
            log.debug("SystemAecMicPipeline mic start failed: %s", type(exc).__name__)
            self.stop()
            return False

    def stop(self) -> None:
        """Stop mic capture and WASAPI loopback streams cleanly (thread-safe, idempotent)."""
        with self._lifecycle_lock:
            self._stop_event.set()
            self._running = False
            self._loopback_active = False
            self._on_pcm_20ms = None

            mic = self._mic_stream
            self._mic_stream = None
            if mic is not None:
                for fn_name in ("stop", "close"):
                    try:
                        getattr(mic, fn_name)()
                    except Exception:
                        pass

            lb = self._loopback_stream
            self._loopback_stream = None
            if lb is not None:
                for fn_name in ("stop_stream", "close"):
                    try:
                        getattr(lb, fn_name)()
                    except Exception:
                        pass

            pa = self._pa
            self._pa = None
            if pa is not None:
                try:
                    pa.terminate()
                except Exception:
                    pass

            with self._lock:
                self._reverse_buf.clear()
                self._reverse_frames.clear()


__all__ = [
    "BLOCK_20MS_BYTES",
    "BLOCK_20MS_SAMPLES",
    "FRAME_10MS_BYTES",
    "FRAME_10MS_SAMPLES",
    "SystemAecMicPipeline",
    "TARGET_SAMPLE_RATE",
    "downmix_and_resample_to_16k_mono",
]
