"""Probe subtitle/reply reveal vs actual audio playback start across local & online turns.

Runs 5 local-reply turns and 5 online streaming LLM turns through
`ContinuousVoiceController` with realistic simulated TTS synthesis + audio
output initialization latency, reporting:
  - `baseline_ungated_gap_ms`: gap when subtitle/bubble appeared on reply-text-ready
  - `synced_gap_ms`: gap after gating subtitle reveal on actual `playback_started`
"""

from __future__ import annotations

import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np  # noqa: E402

from jimmy_desktop.brain.router import LocalIntentRouter  # noqa: E402
from jimmy_desktop.security.vault import SecretVault  # noqa: E402
from jimmy_desktop.voice.stt_tts import ContinuousVoiceController, VoiceEngine  # noqa: E402


class _FakeOnlineStreamingLlm:
    def __init__(self, first_token_delay_s: float = 0.08, token_delay_s: float = 0.015) -> None:
        self._first = first_token_delay_s
        self._step = token_delay_s

    def is_available(self, *_args, **_kwargs) -> bool:
        return True

    def stream_chat(self, prompt: str, *, cancel_check=None):  # noqa: ARG002
        time.sleep(self._first)
        for tok in ("Haanji! ", "Main ", "yahan ", "hoon ", "aur ", "madad ", "kar ", "sakti ", "hoon."):
            if cancel_check and cancel_check():
                return
            yield tok
            time.sleep(self._step)


class _DummyOutputStream:
    def __init__(self, open_delay_s: float) -> None:
        self._open_delay_s = open_delay_s
        self.writes = 0

    def __enter__(self):
        if self._open_delay_s > 0:
            time.sleep(self._open_delay_s)
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:  # noqa: ARG002
        return False

    def write(self, _chunk) -> None:
        self.writes += 1


class _TimedVoiceEngine(VoiceEngine):
    """VoiceEngine subclass modeling realistic synthesis + sounddevice stream delays."""

    def __init__(self, vault: SecretVault, synth_delays_s: list[float], open_delay_s: float = 0.035) -> None:
        super().__init__(vault=vault, voice_id="en-IN-NeerjaNeural")
        self._synth_delays_s = synth_delays_s
        self._open_delay_s = open_delay_s
        self._idx = 0

    def transcribe_wav_detailed(self, wav_bytes: bytes) -> tuple[str, str]:  # noqa: ARG002
        return "", ""

    def synthesize_to_pcm(
        self,
        text: str,
        voice_id: str | None = None,
        *,
        on_synth_start=None,
        on_first_byte=None,
        use_cache: bool = True,
    ):
        vid = voice_id or self.voice_id
        if on_synth_start is not None:
            on_synth_start()
        if use_cache:
            hit = self._reply_cache.get(vid, text)
            if hit is not None:
                if on_first_byte is not None:
                    on_first_byte()
                return hit
        delay = self._synth_delays_s[self._idx % len(self._synth_delays_s)]
        self._idx += 1
        time.sleep(delay * 0.45)
        if on_first_byte is not None:
            on_first_byte()
        time.sleep(delay * 0.55)
        pcm = np.zeros(2400, dtype=np.float32)  # 100ms @ 24kHz
        if use_cache and len(text) <= 220:
            self._reply_cache.put(vid, text, pcm, 24000)
        return pcm, 24000

    def play_pcm_sync(self, pcm: np.ndarray, sr: int, *, on_first_audio=None, stream_factory=None) -> bool:
        return super().play_pcm_sync(
            pcm,
            sr,
            on_first_audio=on_first_audio,
            stream_factory=lambda **_kw: _DummyOutputStream(self._open_delay_s),
        )


def _run_probe() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    local_prompts = [
        "Yuki, kaise ho",
        "Yuki, tumhara naam kya hai",
        "Yuki, shukriya",
        "Yuki, kaam kar rahi ho kya",
        "Yuki, dinner khaya",
    ]
    online_prompts = [
        "Yuki, aaj mausam kaisa lag raha hai batao",
        "Yuki, python programming kya hoti hai explain karo",
        "Yuki, focus tips de do kaam ke liye",
        "Yuki, coffee ya chai kya better hai",
        "Yuki, ek short motivational line bolo",
    ]

    with tempfile.TemporaryDirectory(prefix="yuki_sync_probe_") as td:
        os.environ["APPDATA"] = td
        td_path = Path(td)
        vault = SecretVault(secrets_path=td_path / "secrets.bin")
        # Local cold-synth turns ~220-290ms + 35ms stream open; repeated cached hits ~0ms synth.
        local_engine = _TimedVoiceEngine(vault, synth_delays_s=[0.24, 0.22, 0.26, 0.21, 0.28], open_delay_s=0.035)
        online_engine = _TimedVoiceEngine(vault, synth_delays_s=[0.19, 0.21, 0.18, 0.22, 0.20], open_delay_s=0.035)

        local_traces = []
        online_traces = []

        # Run 5 local turns
        transcript_iter = iter(local_prompts)
        local_engine.transcribe_wav_detailed = lambda _b: (next(transcript_iter), "")  # type: ignore[method-assign]
        ctrl_local = ContinuousVoiceController(
            voice_engine=local_engine,
            router=LocalIntentRouter(training_log_path=td_path / "router_local.jsonl"),
            llm_client=None,
            voice_mode="always_listening",
            on_latency_trace=local_traces.append,
            char_name_getter=lambda: "CutiePie",
            latency_log_path=td_path / "local_latency.jsonl",
        )
        speech_pcm = np.full(1600, 0.1, dtype=np.float32)
        for _ in local_prompts:
            ctrl_local._handle_utterance(speech_pcm, speech_end_ts=time.perf_counter())

        # Run 5 online turns (non-cached distinct LLM responses via use_cache bypass or varied replies)
        online_iter = iter(online_prompts)
        online_engine.transcribe_wav_detailed = lambda _b: (next(online_iter), "")  # type: ignore[method-assign]
        # Give distinct LLM output per turn so online synthesis measures uncached per-turn TTS work
        turn_counter = [0]

        class _DistinctOnlineLlm(_FakeOnlineStreamingLlm):
            def stream_chat(self, prompt: str, *, cancel_check=None):
                turn_counter[0] += 1
                time.sleep(self._first)
                words = ("Haanji ", f"turn {turn_counter[0]} ", "ki ", "baat ", "bilkul ", "clear ", "hai.")
                for tok in words:
                    if cancel_check and cancel_check():
                        return
                    yield tok
                    time.sleep(self._step)

        ctrl_online = ContinuousVoiceController(
            voice_engine=online_engine,
            router=LocalIntentRouter(training_log_path=td_path / "router_online.jsonl"),
            llm_client=_DistinctOnlineLlm(),
            voice_mode="always_listening",
            on_latency_trace=online_traces.append,
            char_name_getter=lambda: "CutiePie",
            smart_replies_online_getter=lambda: True,
            latency_log_path=td_path / "online_latency.jsonl",
        )
        for _ in online_prompts:
            ctrl_online._handle_utterance(speech_pcm, speech_end_ts=time.perf_counter())

        print("=== Subtitle <-> Audio Playback Sync Probe ===")
        print(f"{'Kind':<8} {'Turn':<4} {'Source':<14} {'BaselineGap(ms)':>16} {'SyncedGap(ms)':>14} {'Synth1stByte(ms)':>17}")
        for label, group in (("LOCAL", local_traces), ("ONLINE", online_traces)):
            for i, tr in enumerate(group, start=1):
                print(
                    f"{label:<8} #{i:<3} {tr.source:<14} "
                    f"{tr.playback_start_delay_ms:>16.1f} "
                    f"{tr.text_to_audio_gap_ms:>14.1f} "
                    f"{tr.synth_first_byte_ms:>17.1f}"
                )

        all_traces = local_traces + online_traces
        base_gaps = [t.playback_start_delay_ms for t in all_traces]
        synced_gaps = [abs(t.text_to_audio_gap_ms) for t in all_traces]
        print("---")
        print(
            f"Baseline (ungated reply_ready -> playback_start): "
            f"mean={statistics.mean(base_gaps):.1f} ms | max={max(base_gaps):.1f} ms"
        )
        print(
            f"Synced   (gated subtitle_shown -> playback_start): "
            f"mean_abs={statistics.mean(synced_gaps):.1f} ms | max_abs={max(synced_gaps):.1f} ms"
        )
        if max(synced_gaps) > 25.0:
            print("FAIL: synced gap exceeded 25ms tolerance", file=sys.stderr)
            return 1
        return 0


if __name__ == "__main__":
    raise SystemExit(_run_probe())
