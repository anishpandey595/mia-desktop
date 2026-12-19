"""End-to-end automated self-verification for Mia Desktop (Part C).

Tests (live, hardware-safe — never moves mouse or clicks anything):
  1. Synthetic Audio Wake Word (`wake_yuki.ps1 -TestAudio` under minimal 7-var env + CREATE_NO_WINDOW).
  2. Real Live Gemini Live Synthetic Voice Round-Trip (`BidiGenerateContent` WebSocket to `gemini-4-live`
     using DPAPI-stored Gemini key — never prints keys, `?key=...`, raw transcripts, or reply text).
  3. Live UIA Snapshot Smoke (`uia_windows.py` with PER_MONITOR_AWARE_V2, privacy-scrubbed labels, <2000 ms).
"""

from __future__ import annotations

import asyncio
import subprocess
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from jimmy_desktop.config import AppPaths, DEFAULT_GEMINI_LIVE_MODEL  # noqa: E402
from jimmy_desktop.security.vault import SecretVault  # noqa: E402
from jimmy_desktop.vision.uia_windows import capture_uia_snapshot, clean_label  # noqa: E402
from jimmy_desktop.voice.gemini_live import (  # noqa: E402
    GeminiLiveWire,
    INPUT_BLOCK_SAMPLES,
    build_gemini_live_ws_url,
    build_mia_live_system_instruction,
    compute_pcm16_rms,
    redact_live_error,
)
from jimmy_desktop.voice.hinglish_guard import contains_devanagari, enforce_hinglish_only  # noqa: E402
from jimmy_desktop.voice.wake_word import build_minimal_powershell_env  # noqa: E402

CREATE_NO_WINDOW = 0x08000000


def _test_1_wake_word_synthetic() -> tuple[bool, str]:
    """Run wake_yuki.ps1 -TestAudio under minimal 7-var env and verify Mia wake phrases."""
    script = _SRC_DIR / "jimmy_desktop" / "voice" / "wake_yuki.ps1"
    if not script.exists():
        return False, f"wake_yuki.ps1 not found at {script}"

    env = build_minimal_powershell_env()
    t0 = time.perf_counter()
    proc = subprocess.run(
        [
            "powershell.exe",
            "-NoLogo",
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(script),
            "-TestAudio",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        creationflags=CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        timeout=30,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        err = redact_live_error((proc.stderr or proc.stdout or "").strip()[:240])
        return False, f"wake_yuki.ps1 exited rc={proc.returncode}: {err}"

    parsed: dict[str, tuple[str, float]] = {}
    for line in (proc.stdout or "").splitlines():
        if "=>" not in line:
            continue
        left, right = line.split("=>", 1)
        src = left.strip().lower()
        parts = right.strip().rsplit(" ", 1)
        if len(parts) == 2:
            rec_txt = parts[0].strip().lower()
            try:
                conf = float(parts[1])
            except ValueError:
                conf = 0.0
            parsed[src] = (rec_txt, conf)

    required = ("hey mia", "hey mia open notepad", "stop listening")
    missing_or_bad: list[str] = []
    details: list[str] = []
    for phrase in required:
        rec = parsed.get(phrase)
        if rec is None:
            missing_or_bad.append(f"{phrase}=<missing>")
        else:
            rec_txt, conf = rec
            details.append(f"'{phrase}'->{rec_txt}({conf:.2f})")
            if rec_txt != phrase or conf < 0.70:
                missing_or_bad.append(f"{phrase}=>{rec_txt}({conf:.2f})")

    if missing_or_bad:
        return False, f"Failed wake recognition ({', '.join(missing_or_bad)}) in {elapsed_ms:.0f}ms"
    return True, f"{', '.join(details)} | {elapsed_ms:.0f}ms"


def _synthesize_sapi5_pcm16_16k(phrase: str) -> bytes:
    """Synthesize a 16 kHz mono Int16 PCM clip via Windows SAPI5 under minimal env."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        wav_path = Path(tf.name)

    ps_script = (
        "$ErrorActionPreference='Stop'; "
        "if ([string]::IsNullOrWhiteSpace($env:windir) -and -not [string]::IsNullOrWhiteSpace($env:SystemRoot)) { "
        "  $env:windir = $env:SystemRoot "
        "}; "
        "Add-Type -AssemblyName System.Speech; "
        "$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo("
        "  16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, "
        "  [System.Speech.AudioFormat.AudioChannel]::Mono"
        "); "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "try { "
        "  $s.Rate = 0; "
        f"  $s.SetOutputToWaveFile('{str(wav_path).replace(chr(39), chr(39)*2)}', $fmt); "
        f"  $s.Speak('{phrase.replace(chr(39), chr(39)*2)}'); "
        "  $s.SetOutputToNull(); "
        "} finally { $s.Dispose() }"
    )
    try:
        proc = subprocess.run(
            [
                "powershell.exe",
                "-NoLogo",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                ps_script,
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=build_minimal_powershell_env(),
            creationflags=CREATE_NO_WINDOW if sys.platform == "win32" else 0,
            timeout=20,
        )
        if proc.returncode != 0 or not wav_path.exists():
            raise RuntimeError(f"SAPI5 synth failed rc={proc.returncode}: {(proc.stderr or '')[:160]}")

        with wave.open(str(wav_path), "rb") as wf:
            if wf.getframerate() != 16000 or wf.getsampwidth() != 2 or wf.getnchannels() != 1:
                raise RuntimeError(
                    f"Unexpected WAV format: rate={wf.getframerate()} width={wf.getsampwidth()} ch={wf.getnchannels()}"
                )
            return wf.readframes(wf.getnframes())
    finally:
        try:
            wav_path.unlink(missing_ok=True)
        except Exception:
            pass


async def _run_live_gemini_voice_roundtrip(api_key: str, model: str, pcm16_16k: bytes) -> dict[str, Any]:
    """Open real BidiGenerateContent WS, send setup + 20ms synthetic PCM chunks, verify audio/transcript/RMS."""
    import aiohttp  # Lazy import

    ws_url = build_gemini_live_ws_url(api_key)
    sys_prompt = build_mia_live_system_instruction(char_name="Mia")
    wire = GeminiLiveWire(model=model, system_instruction=sys_prompt)
    setup_payload = wire.build_setup_payload()

    t0 = time.perf_counter()
    setup_ms = 0.0
    first_audio_ms = 0.0
    total_audio_bytes = 0
    rms_values: list[float] = []
    out_transcript_chunks: list[str] = []
    in_transcript_chunks: list[str] = []
    setup_complete = False
    turn_complete = False
    ws_closed_cleanly = False
    server_err = ""

    timeout = aiohttp.ClientTimeout(total=30, sock_connect=10, sock_read=20)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.ws_connect(ws_url, heartbeat=20.0) as ws:
            await ws.send_json(setup_payload)

            # 1. Wait for setupComplete
            deadline = time.perf_counter() + 10.0
            while time.perf_counter() < deadline:
                try:
                    msg = await ws.receive(timeout=max(0.5, deadline - time.perf_counter()))
                except asyncio.TimeoutError:
                    server_err = "Timed out waiting for setupComplete (10s)"
                    break
                if msg.type in (aiohttp.WSMsgType.TEXT, aiohttp.WSMsgType.BINARY):
                    ev = wire.parse_event(msg.data)
                    if ev.error:
                        server_err = ev.error_message
                        break
                    if ev.ready:
                        setup_complete = True
                        setup_ms = (time.perf_counter() - t0) * 1000.0
                        break
                elif msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                    close_code = getattr(ws, "close_code", msg.data)
                    server_err = redact_live_error(f"WS closed before setupComplete (code={close_code}, extra={msg.extra})")
                    break

            if not setup_complete:
                await ws.close()
                return {
                    "ok": False,
                    "error": server_err or "Did not receive setupComplete within 10s",
                    "setup_complete": False,
                }

            # 2. Stream 20ms (640-byte) PCM16 chunks + 1.4s trailing silence for server VAD turn end
            chunk_bytes = INPUT_BLOCK_SAMPLES * 2  # 640 bytes = 20ms @ 16kHz
            silence_tail = b"\x00" * (16000 * 2 * 14 // 10)  # 1.4s silence
            stream_data = pcm16_16k + silence_tail

            t_send_start = time.perf_counter()

            async def _sender() -> None:
                for offset in range(0, len(stream_data), chunk_bytes):
                    chunk = stream_data[offset : offset + chunk_bytes]
                    if len(chunk) < chunk_bytes:
                        chunk = chunk + b"\x00" * (chunk_bytes - len(chunk))
                    await ws.send_json(wire.encode_audio_input(chunk))
                    await asyncio.sleep(0.012)
                await ws.send_json({"realtimeInput": {"audioStreamEnd": True}})

            send_task = asyncio.create_task(_sender())

            # 3. Receive audio/pcm;rate=24000 & transcriptions until turnComplete
            recv_deadline = time.perf_counter() + 20.0
            try:
                while time.perf_counter() < recv_deadline:
                    rem = max(0.2, recv_deadline - time.perf_counter())
                    try:
                        msg = await ws.receive(timeout=rem)
                    except asyncio.TimeoutError:
                        break
                    if msg.type in (aiohttp.WSMsgType.TEXT, aiohttp.WSMsgType.BINARY):
                        ev = wire.parse_event(msg.data)
                        if ev.error:
                            server_err = ev.error_message
                            break
                        if ev.input_transcript:
                            in_transcript_chunks.append(ev.input_transcript)
                        if ev.output_delta:
                            out_transcript_chunks.append(ev.output_delta)
                        for pcm_out in ev.audio_chunks_24k:
                            if not pcm_out:
                                continue
                            if first_audio_ms <= 0.0:
                                first_audio_ms = (time.perf_counter() - t_send_start) * 1000.0
                            total_audio_bytes += len(pcm_out)
                            rms_values.append(compute_pcm16_rms(pcm_out))
                        if ev.turn_complete:
                            turn_complete = True
                            break
                    elif msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                        close_code = getattr(ws, "close_code", msg.data)
                        server_err = redact_live_error(f"WS closed mid-turn (code={close_code}, extra={msg.extra})")
                        break
            finally:
                if not send_task.done():
                    send_task.cancel()
                    try:
                        await send_task
                    except asyncio.CancelledError:
                        pass
                await ws.close()
                ws_closed_cleanly = bool(ws.closed)

    out_text = "".join(out_transcript_chunks).strip()
    guarded_out = enforce_hinglish_only(out_text, fallback="") if out_text else ""
    max_rms = max(rms_values) if rms_values else 0.0
    avg_rms = (sum(rms_values) / len(rms_values)) if rms_values else 0.0
    total_ms = (time.perf_counter() - t0) * 1000.0

    has_output = (total_audio_bytes > 0) or bool(out_text)
    rms_ok = (max_rms > 0.0) if total_audio_bytes > 0 else True
    ok = bool(setup_complete and has_output and rms_ok and ws_closed_cleanly)
    return {
        "ok": ok,
        "model": model,
        "setup_complete": setup_complete,
        "setup_ms": round(setup_ms, 1),
        "first_audio_ms": round(first_audio_ms, 1),
        "total_ms": round(total_ms, 1),
        "audio_bytes": total_audio_bytes,
        "audio_chunks": len(rms_values),
        "max_rms": round(max_rms, 4),
        "avg_rms": round(avg_rms, 4),
        "has_output_transcription": bool(out_text),
        "output_chars": len(out_text),
        "output_devanagari_after_guard": contains_devanagari(guarded_out),
        "has_input_transcription": bool("".join(in_transcript_chunks).strip()),
        "turn_complete": turn_complete,
        "ws_closed_cleanly": ws_closed_cleanly,
        "error": server_err,
    }


def _test_2_gemini_live_voice() -> tuple[bool, str]:
    """Real live Gemini Live WebSocket synthetic-voice round-trip using DPAPI-saved key."""
    paths = AppPaths.from_root()
    vault = SecretVault(paths.secrets_bin)
    api_key = vault.get_key_safe("gemini")
    if not api_key:
        return False, "No Gemini API key stored in DPAPI SecretVault."

    pcm16 = _synthesize_sapi5_pcm16_16k("Hello Mia, tumhara naam kya hai?")
    if len(pcm16) < 3200:
        return False, f"Synthesized PCM too short ({len(pcm16)} bytes)"

    threads_before = threading.active_count()
    target_model = DEFAULT_GEMINI_LIVE_MODEL
    try:
        res = asyncio.run(_run_live_gemini_voice_roundtrip(api_key, target_model, pcm16))
    except Exception as exc:
        return False, f"model={target_model} exception={type(exc).__name__}: {redact_live_error(repr(exc))}"

    time.sleep(0.1)
    threads_after = threading.active_count()
    leaked_threads = max(0, threads_after - threads_before)

    if not res.get("ok"):
        return (
            False,
            f"model={target_model} setup={res.get('setup_complete')} audio_bytes={res.get('audio_bytes', 0)} "
            f"out_chars={res.get('output_chars', 0)} err={res.get('error', 'unknown')}",
        )
    if leaked_threads > 0:
        return False, f"Leaked {leaked_threads} thread(s) after Gemini Live close"

    return (
        True,
        f"model={res['model']} | setup={res['setup_ms']}ms | first_audio={res['first_audio_ms']}ms | "
        f"audio_bytes={res['audio_bytes']} ({res['audio_chunks']} chunks) | "
        f"max_rms={res['max_rms']} avg_rms={res['avg_rms']} | "
        f"out_transcript_chars={res['output_chars']} | turn_complete={res['turn_complete']} | "
        f"leaked_threads={leaked_threads}",
    )


def _test_3_uia_snapshot_smoke() -> tuple[bool, str]:
    """Run live UIA snapshot on current desktop (no clicks/moves) and assert DPI, scrubbing, and latency."""
    snap = capture_uia_snapshot(timeout_sec=2.0)
    if not snap.dpi_aware:
        return False, f"Expected PER_MONITOR_AWARE_V2 dpi_aware=True, got False (elapsed={snap.elapsed_ms:.0f}ms)"
    if snap.elapsed_ms >= 2000.0:
        return False, f"UIA snapshot exceeded 2000ms budget: {snap.elapsed_ms:.1f}ms"

    dirty_labels: list[str] = []
    for ctrl in snap.controls:
        cleaned = clean_label(ctrl.name)
        if cleaned != ctrl.name:
            dirty_labels.append(ctrl.role)

    if dirty_labels:
        return False, f"Unscrubbed labels found on roles={dirty_labels[:5]}"

    return (
        True,
        f"dpi_aware={snap.dpi_aware} | app={snap.app or '<desktop>'} | "
        f"controls={len(snap.controls)} | elapsed={snap.elapsed_ms:.1f}ms (<2000ms)",
    )


def main() -> int:
    tests = [
        ("test_1_wake_word_synthetic", _test_1_wake_word_synthetic),
        ("test_2_gemini_live_synthetic_voice", _test_2_gemini_live_voice),
        ("test_3_live_uia_snapshot_smoke", _test_3_uia_snapshot_smoke),
    ]
    passed = 0
    for name, fn in tests:
        try:
            ok, detail = fn()
        except Exception as exc:
            ok, detail = False, redact_live_error(f"{type(exc).__name__}: {exc}")
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {name}: {detail}")
        if ok:
            passed += 1

    print(f"MIA_E2E_{'OK' if passed == len(tests) else 'FAILED'} | passed={passed}/{len(tests)}")
    return 0 if passed == len(tests) else 1


if __name__ == "__main__":
    raise SystemExit(main())
