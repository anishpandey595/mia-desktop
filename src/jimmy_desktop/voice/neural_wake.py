"""Local neural 'Hey Mia' wake-word engine using lazy `sherpa_onnx.KeywordSpotter`.

Model (`sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01`) is stored on-demand in
`%APPDATA%\\YukiDesktop\\models\\kws\\` (never bundled inside the repo or exe).
Audio is cleaned by `SystemAecMicPipeline` (WebRTC AEC3 + NS + AGC) before KWS inference
so YouTube, speakers, fans, and keyboards do not false-trigger.
"""

from __future__ import annotations

import array
import logging
import os
import tarfile
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable

from jimmy_desktop.config import AppPaths

log = logging.getLogger(__name__)

KWS_MODEL_NAME = "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"
KWS_MODEL_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/"
    f"{KWS_MODEL_NAME}.tar.bz2"
)
KWS_SAMPLE_RATE = 16000
DEFAULT_DEBOUNCE_SEC = 1.0
DEFAULT_KEYWORDS_THRESHOLD = 0.16
DEFAULT_KEYWORDS_SCORE = 1.5
DEFAULT_KEYWORD_BOOST = 1.6

NEURAL_WAKE_KEYWORDS: tuple[str, ...] = (
    "hey mia",
    "hey miya",
    "hey miyan",
    "hey me a",
    "he mia",
    "he miya",
    "he miyan",
    "hay mia",
    "hay miya",
    "hello mia",
    "hello miya",
    "hello miyan",
    "hi mia",
    "hi miya",
    "okay mia",
    "ok mia",
    "mia wake up",
    "bohemia",
)
NEURAL_STOP_KEYWORDS: tuple[str, ...] = (
    "mia stop",
    "stop listening",
    "mia ruko",
)
ALL_NEURAL_KEYWORDS: tuple[str, ...] = NEURAL_WAKE_KEYWORDS + NEURAL_STOP_KEYWORDS

# Per-keyword boosting scores tuned for GigaSpeech BPE (English + Indian-English accents)
KEYWORD_BOOST_OVERRIDES: dict[str, float] = {
    "hey mia": 1.8,
    "hey miya": 1.8,
    "hey miyan": 1.8,
    "hey me a": 1.8,
    "he mia": 1.8,
    "he miya": 1.8,
    "he miyan": 1.8,
    "hay mia": 1.8,
    "hay miya": 1.8,
    "hello mia": 1.8,
    "hello miya": 1.8,
    "hello miyan": 1.8,
    "hi mia": 1.8,
    "hi miya": 1.8,
    "okay mia": 1.7,
    "ok mia": 1.7,
    "mia wake up": 1.8,
    "bohemia": 1.8,
    "mia stop": 1.6,
    "stop listening": 1.5,
    "mia ruko": 1.6,
}


def resample_float32_to_16k(
    samples: list[float] | Any,
    src_rate: int,
    target_rate: int = KWS_SAMPLE_RATE,
) -> list[float]:
    """Accurately normalize & resample float32 (or Int16-scaled) mono audio to 16 kHz float32 in [-1.0, 1.0]."""
    if samples is None or len(samples) == 0:
        return []
    raw = [float(s) for s in samples]
    peak = max((abs(s) for s in raw), default=0.0)
    if peak > 1.5:
        raw = [max(-1.0, min(1.0, s / 32768.0)) for s in raw]
    else:
        raw = [max(-1.0, min(1.0, s)) for s in raw]

    sr_in = max(1, int(src_rate))
    sr_out = max(1, int(target_rate))
    if sr_in == sr_out or len(raw) < 2:
        return raw

    src_len = len(raw)
    dst_len = max(1, int(round(src_len * float(sr_out) / float(sr_in))))
    if dst_len == 1:
        return [raw[0]]
    ratio = float(src_len - 1) / float(dst_len - 1)
    out: list[float] = []
    for i in range(dst_len):
        pos = i * ratio
        idx0 = int(pos)
        idx1 = min(src_len - 1, idx0 + 1)
        frac = pos - idx0
        out.append(raw[idx0] * (1.0 - frac) + raw[idx1] * frac)
    return out


def get_kws_model_dir(appdata_root: Path | None = None) -> Path:
    """Return %APPDATA%\\YukiDesktop\\models\\kws (or override root/models/kws)."""
    return AppPaths.from_root(appdata_root).models_dir / "kws"


def _pick_onnx(search_dirs: list[Path], stem_part: str) -> Path | None:
    """Prefer int8 ONNX model matching stem_part, falling back to non-int8."""
    for d in search_dirs:
        if not d.is_dir():
            continue
        int8_hits = sorted(d.glob(f"*{stem_part}*int8*.onnx"))
        if int8_hits:
            return int8_hits[0]
        any_hits = sorted(d.glob(f"*{stem_part}*.onnx"))
        if any_hits:
            return any_hits[0]
    return None


def find_kws_model_files(model_dir: Path | None = None) -> dict[str, Path] | None:
    """Locate tokens.txt, encoder, decoder, and joiner ONNX files in model_dir (or None if not installed)."""
    base = Path(model_dir) if model_dir is not None else get_kws_model_dir()
    if not base.is_dir():
        return None
    candidates = [base, base / KWS_MODEL_NAME]
    # Also check any single extracted subdirectory
    try:
        for child in sorted(base.iterdir()):
            if child.is_dir() and child not in candidates:
                candidates.append(child)
    except Exception:
        pass

    tokens: Path | None = None
    for d in candidates:
        tp = d / "tokens.txt"
        if tp.is_file():
            tokens = tp
            break
    encoder = _pick_onnx(candidates, "encoder")
    decoder = _pick_onnx(candidates, "decoder")
    joiner = _pick_onnx(candidates, "joiner")
    if not (tokens and encoder and decoder and joiner):
        return None
    return {
        "dir": tokens.parent,
        "tokens": tokens,
        "encoder": encoder,
        "decoder": decoder,
        "joiner": joiner,
    }


def _tokenize_word_bpe(word: str, vocab: set[str]) -> list[str]:
    """Greedily segment an uppercase word into SentencePiece (`▁`) tokens present in tokens.txt."""
    w = word.strip().upper()
    if not w:
        return []
    prefixed = "\u2581" + w
    if prefixed in vocab:
        return [prefixed]
    out: list[str] = []
    pos = 0
    first = True
    while pos < len(w):
        matched = ""
        for end in range(len(w), pos, -1):
            piece = ("\u2581" if first else "") + w[pos:end]
            if piece in vocab:
                matched = piece
                pos = end
                break
        if matched:
            out.append(matched)
            first = False
        # Single-char fallback (with or without leading space marker)
        else:
            ch = w[pos]
            if first and ("\u2581" + ch) in vocab:
                out.append("\u2581" + ch)
            elif ch in vocab:
                out.append(ch)
            else:
                # Unmapped character in tokens.txt -> reject incomplete segmentation
                return []
            pos += 1
            first = False
    return out


def build_keywords_file(
    tokens_path: Path,
    out_path: Path,
    keywords: tuple[str, ...] = ALL_NEURAL_KEYWORDS,
    *,
    default_boost: float = DEFAULT_KEYWORD_BOOST,
    boost_overrides: dict[str, float] | None = None,
) -> Path:
    """Generate a validated sherpa-onnx uppercase BPE keywords file with per-keyword boosting scores."""
    vocab: set[str] = set()
    try:
        for line in tokens_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.strip().split()
            if parts:
                vocab.add(parts[0])
    except Exception:
        pass

    overrides = KEYWORD_BOOST_OVERRIDES if boost_overrides is None else boost_overrides
    lines: list[str] = []
    for kw in keywords:
        clean = " ".join(kw.strip().lower().split())
        if not clean:
            continue
        toks: list[str] = []
        word_failed = False
        for word in clean.split():
            wtoks = _tokenize_word_bpe(word, vocab)
            if not wtoks:
                word_failed = True
                break
            toks.extend(wtoks)
        if word_failed:
            log.debug("Skipping KWS keyword with unmapped token(s): %s", clean)
            continue
        # Strict validation: keep ONLY tokens present in tokens.txt (zero unknown/invalid tokens)
        if vocab:
            valid_toks = [t for t in toks if t in vocab]
            if not valid_toks or len(valid_toks) != len(toks):
                log.debug("Skipping KWS keyword with unmapped token(s): %s", clean)
                continue
            toks = valid_toks
        if not toks:
            continue
        tag = clean.replace(" ", "_")
        boost = float(overrides.get(clean, default_boost))
        lines.append(f"{' '.join(toks)} :{boost:.2f} @{tag}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return out_path


def map_keyword_to_action(raw_keyword: str) -> str | None:
    """Map detected KWS keyword string to 'wake', 'stop', or None."""
    norm = " ".join((raw_keyword or "").replace("_", " ").strip().lower().split())
    if not norm:
        return None
    if norm in NEURAL_STOP_KEYWORDS:
        return "stop"
    if norm in NEURAL_WAKE_KEYWORDS:
        return "wake"
    return None


def get_kws_status(model_dir: Path | None = None) -> dict[str, Any]:
    """Return Studio-friendly status dict describing Neural KWS model availability."""
    target = Path(model_dir) if model_dir is not None else get_kws_model_dir()
    files = find_kws_model_files(target)
    installed = files is not None
    return {
        "installed": installed,
        "engine": "neural_kws" if installed else "windows_speech_ps1",
        "model_name": KWS_MODEL_NAME,
        "model_dir": str(target),
        "fallback_active": not installed,
        "status_text": (
            "Neural Wake Word Ready (Sherpa-ONNX 3.3M int8)"
            if installed
            else "Neural KWS model not downloaded — using Windows Speech fallback"
        ),
    }


def download_kws_model(
    model_dir: Path | None = None,
    *,
    url: str = KWS_MODEL_URL,
    progress_cb: Callable[[int, int], None] | None = None,
    timeout_sec: float = 60.0,
) -> tuple[bool, str]:
    """Download and extract the 3.3M int8 Sherpa-ONNX KWS model into %APPDATA%\\YukiDesktop\\models\\kws\\."""
    target = Path(model_dir) if model_dir is not None else get_kws_model_dir()
    if find_kws_model_files(target) is not None:
        return True, "Neural KWS model already installed."

    target.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        fd, tmp_name = tempfile.mkstemp(prefix="mia_kws_", suffix=".tar.bz2", dir=str(target))
        os.close(fd)
        tmp_path = Path(tmp_name)

        req = urllib.request.Request(url, headers={"User-Agent": "MiaDesktop/3.0"})
        with urllib.request.urlopen(req, timeout=float(timeout_sec)) as resp:
            total = int(resp.headers.get("Content-Length") or 0)
            downloaded = 0
            with tmp_path.open("wb") as out_f:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    downloaded += len(chunk)
                    if progress_cb is not None:
                        try:
                            progress_cb(downloaded, total)
                        except Exception:
                            pass

        base_resolved = target.resolve()
        with tarfile.open(tmp_path, mode="r:bz2") as tf:
            for member in tf.getmembers():
                dest = (base_resolved / member.name).resolve()
                if base_resolved != dest and base_resolved not in dest.parents:
                    raise ValueError("Unsafe archive path rejected.")
            tf.extractall(path=base_resolved)

        files = find_kws_model_files(target)
        if files is None:
            return False, "Downloaded archive did not contain expected KWS ONNX files."
        build_keywords_file(files["tokens"], files["dir"] / "keywords_mia.txt")
        return True, f"Neural KWS model installed in {target}."
    except Exception as exc:
        log.debug("Neural KWS model download failed: %s", type(exc).__name__)
        return False, f"Neural KWS download failed: {exc}"
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass


class NeuralWakeEngine:
    """Lazy Sherpa-ONNX KeywordSpotter fed by WebRTC AEC3-cleaned 16 kHz audio."""

    def __init__(
        self,
        *,
        on_wake: Callable[[], None] | None = None,
        on_stop: Callable[[], None] | None = None,
        on_ready: Callable[[], None] | None = None,
        on_error: Callable[[str], None] | None = None,
        model_dir: Path | None = None,
        aec_pipeline: Any = None,
        spotter_factory: Callable[..., Any] | None = None,
        keywords_threshold: float = DEFAULT_KEYWORDS_THRESHOLD,
        keywords_score: float = DEFAULT_KEYWORDS_SCORE,
        debounce_sec: float = DEFAULT_DEBOUNCE_SEC,
        clock_fn: Callable[[], float] | None = None,
        mic_device_getter: Callable[[], str] | None = None,
    ) -> None:
        self._on_wake = on_wake
        self._on_stop = on_stop
        self._on_ready = on_ready
        self._on_error = on_error
        self._model_dir = Path(model_dir) if model_dir is not None else get_kws_model_dir()
        self._aec_pipeline = aec_pipeline
        self._owns_aec_pipeline = aec_pipeline is None
        self._spotter_factory = spotter_factory
        self._keywords_threshold = float(keywords_threshold)
        self._keywords_score = float(keywords_score)
        self._debounce_sec = max(0.1, float(debounce_sec))
        self._clock = clock_fn or time.monotonic
        self._mic_device_getter = mic_device_getter

        self._lock = threading.RLock()
        self._spotter: Any = None
        self._stream: Any = None
        self._running = False
        self._paused = False
        self._last_trigger_ts: float = -1e9

    @property
    def running(self) -> bool:
        with self._lock:
            return self._running and not self._paused

    def is_model_installed(self) -> bool:
        if self._spotter_factory is not None:
            return True
        return find_kws_model_files(self._model_dir) is not None

    def status(self) -> dict[str, Any]:
        return get_kws_status(self._model_dir)

    def _init_spotter(self) -> bool:
        with self._lock:
            if self._spotter is not None and self._stream is not None:
                return True
            if self._spotter_factory is not None:
                spotter = self._spotter_factory()
                self._spotter = spotter
                self._stream = spotter.create_stream()
                return True

            files = find_kws_model_files(self._model_dir)
            if files is None:
                return False

            kw_file = files["dir"] / "keywords_mia.txt"
            build_keywords_file(files["tokens"], kw_file)

            try:
                import sherpa_onnx  # Lazy import

                spotter = sherpa_onnx.KeywordSpotter(
                    tokens=str(files["tokens"]),
                    encoder=str(files["encoder"]),
                    decoder=str(files["decoder"]),
                    joiner=str(files["joiner"]),
                    keywords_file=str(kw_file),
                    num_threads=2,
                    sample_rate=KWS_SAMPLE_RATE,
                    keywords_score=self._keywords_score,
                    keywords_threshold=self._keywords_threshold,
                    provider="cpu",
                )
                self._spotter = spotter
                self._stream = spotter.create_stream()
                return True
            except Exception as exc:
                log.debug("NeuralWakeEngine init failed: %s", type(exc).__name__)
                self._spotter = None
                self._stream = None
                return False

    def feed_float32(self, samples: list[float] | Any, *, sample_rate: int = KWS_SAMPLE_RATE) -> str | None:
        """Feed mono float32 samples (auto-resampled to 16 kHz in [-1.0, 1.0]) into KeywordSpotter."""
        if samples is None or len(samples) == 0:
            return None
        with self._lock:
            if self._paused:
                return None
            if self._spotter is None or self._stream is None:
                if not self._init_spotter():
                    return None
            spotter = self._spotter
            stream = self._stream

        # Always resample & normalize to 16 kHz float32 [-1.0, 1.0] before accept_waveform
        norm_samples = resample_float32_to_16k(samples, src_rate=sample_rate, target_rate=KWS_SAMPLE_RATE)
        if not norm_samples:
            return None

        detected_action: str | None = None
        with self._lock:
            try:
                stream.accept_waveform(KWS_SAMPLE_RATE, norm_samples)
                while spotter.is_ready(stream):
                    spotter.decode_stream(stream)
                raw_kw = str(spotter.get_result(stream) or "").strip()
                if raw_kw:
                    spotter.reset_stream(stream)
                    action = map_keyword_to_action(raw_kw)
                    now = self._clock()
                    if action and (now - self._last_trigger_ts) >= self._debounce_sec:
                        self._last_trigger_ts = now
                        detected_action = action
            except Exception as exc:
                log.debug("NeuralWakeEngine decode error: %s", type(exc).__name__)
                return None

        if detected_action == "wake" and self._on_wake is not None:
            try:
                self._on_wake()
            except Exception:
                pass
        elif detected_action == "stop" and self._on_stop is not None:
            try:
                self._on_stop()
            except Exception:
                pass
        return detected_action

    def feed_pcm16(self, pcm16_bytes: bytes, *, sample_rate: int = KWS_SAMPLE_RATE) -> str | None:
        """Feed mono Int16 PCM (auto-resampled to 16 kHz) into KeywordSpotter; returns 'wake', 'stop', or None."""
        if not pcm16_bytes:
            return None
        n_samples = len(pcm16_bytes) // 2
        if n_samples <= 0:
            return None
        pcm_arr = array.array("h")
        pcm_arr.frombytes(pcm16_bytes[: n_samples * 2])
        samples = [s / 32768.0 for s in pcm_arr]
        return self.feed_float32(samples, sample_rate=sample_rate)

    def detect_buffer(self, samples: list[float] | Any, *, sample_rate: int = KWS_SAMPLE_RATE) -> str | None:
        """Run isolated KWS detection over a recorded audio buffer (returns matched keyword or None)."""
        if samples is None or len(samples) == 0:
            return None
        with self._lock:
            if self._spotter is None:
                if not self._init_spotter():
                    return None
            spotter = self._spotter
        if spotter is None:
            return None

        norm_16k = resample_float32_to_16k(samples, src_rate=sample_rate, target_rate=KWS_SAMPLE_RATE)
        if not norm_16k:
            return None
        # Append 0.35s trailing silence so the streaming Zipformer decoder flushes final tokens
        padded = norm_16k + [0.0] * int(KWS_SAMPLE_RATE * 0.35)
        try:
            stream = spotter.create_stream()
            chunk_sz = 1600  # 100 ms chunks
            for i in range(0, len(padded), chunk_sz):
                stream.accept_waveform(KWS_SAMPLE_RATE, padded[i : i + chunk_sz])
                while spotter.is_ready(stream):
                    spotter.decode_stream(stream)
                raw_kw = str(spotter.get_result(stream) or "").strip()
                if raw_kw:
                    return raw_kw.replace("_", " ")
        except Exception as exc:
            log.debug("NeuralWakeEngine detect_buffer error: %s", type(exc).__name__)
        return None

    def _resolve_mic_device(self) -> Any:
        if self._mic_device_getter is None:
            return None
        try:
            name = (self._mic_device_getter() or "").strip()
            return name or None
        except Exception:
            return None

    def start(self) -> bool:
        """Start listening using WebRTC AEC3-cleaned 16 kHz mic stream. Returns False if model missing."""
        with self._lock:
            if self._running:
                self._paused = False
                return True
            if not self._init_spotter():
                return False
            if self._spotter is not None and self._stream is not None:
                try:
                    self._spotter.reset_stream(self._stream)
                except Exception:
                    pass
            if self._aec_pipeline is None:
                from jimmy_desktop.voice.webrtc_aec import SystemAecMicPipeline

                self._aec_pipeline = SystemAecMicPipeline()
                self._owns_aec_pipeline = True
            mic_dev = self._resolve_mic_device()
            started = bool(self._aec_pipeline.start(on_pcm_20ms=self.feed_pcm16, mic_device=mic_dev))
            if not started and mic_dev is not None:
                # Fallback to system default input if named device is temporarily unavailable
                started = bool(self._aec_pipeline.start(on_pcm_20ms=self.feed_pcm16))
            if not started:
                if self._on_error is not None:
                    try:
                        self._on_error("Neural wake microphone could not start.")
                    except Exception:
                        pass
                return False
            self._running = True
            self._paused = False

        if self._on_ready is not None:
            try:
                self._on_ready()
            except Exception:
                pass
        return True

    def pause_for_voice(self) -> None:
        with self._lock:
            self._paused = True
            if self._owns_aec_pipeline and self._aec_pipeline is not None:
                try:
                    self._aec_pipeline.stop()
                except Exception:
                    pass
            self._running = False

    def stop(self) -> None:
        with self._lock:
            self._running = False
            self._paused = False
            if self._owns_aec_pipeline and self._aec_pipeline is not None:
                try:
                    self._aec_pipeline.stop()
                except Exception:
                    pass
            self._stream = None
            self._spotter = None


__all__ = [
    "ALL_NEURAL_KEYWORDS",
    "DEFAULT_DEBOUNCE_SEC",
    "KWS_MODEL_NAME",
    "KWS_MODEL_URL",
    "KWS_SAMPLE_RATE",
    "NEURAL_STOP_KEYWORDS",
    "NEURAL_WAKE_KEYWORDS",
    "NeuralWakeEngine",
    "build_keywords_file",
    "download_kws_model",
    "find_kws_model_files",
    "get_kws_model_dir",
    "get_kws_status",
    "map_keyword_to_action",
    "resample_float32_to_16k",
]
