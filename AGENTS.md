# AGENTS.md — Mia Desktop Engineering & Self-Testing Contract

## 1. Target Runtime & Hard Constraints
- **OS & Hardware:** Windows 10/11 64-bit, Intel Core i3-5005U (no GPU), 8 GB RAM, PowerShell 5.1, Python 3.11–3.13.
- **Shell Syntax:** Windows PowerShell 5.1 ONLY — set `[Console]::OutputEncoding = [System.Text.Encoding]::UTF8`, chain commands with `;`, NEVER `&&`, no bash heredocs.
- **Performance & UI Guardrails:**
  - ZERO Win32 Acrylic/Mica blur APIs outside `platform/win32_policy.py`.
  - ZERO eager imports of `QtWebEngineWidgets`, `live2d`, `cv2`, `sounddevice`, `aiohttp`, `sherpa_onnx`, or `mss` at startup.
  - Keep `security/vault.py` DPAPI entropy (`JimmyDesktop-DPAPI-Secrets-v1`) and `%APPDATA%\YukiDesktop\` data compatibility intact.
  - ZERO hardcoded usernames/home paths (`C:\Users\...`), ZERO secrets (`AIza`, `gsk_`, `nvapi-`, `AQ.`, `ghp_`, `sk-`) in code/logs/git.
  - NEVER leave a live GUI process (`run_mia.pyw` / `pythonw.exe`) running at exit. NEVER run `git push` unless explicitly requested.

## 2. Strict Chat (Mic OFF) vs Live Mic (Mic ON) State-Transition Matrix
Every edit touching voice, HUD, Floating Bar, Wake Word, or routing MUST preserve all 6 invariants:
1. **Boot:** `OverlayWindow` starts visible & clamped inside the primary monitor work area (never hidden in persisted `SLEEP`), Active Mic starts **OFF** (`voice_on = False`), physical mic stream CLOSED, local Wake Word (`"Hey Mia"` / `"Hello Mia"`) **ON**, `VoiceSubtitleHUD` hidden.
2. **Persistent Warm Chat While Mic OFF (`voice_on == False`):** Typing in Floating Bar (`Ctrl+Space`), Edge Dock Quick Chat, or Studio Chat strictly accepts typed text ONLY — NEVER opens `SystemAecMicPipeline` or `sounddevice.InputStream`, NEVER shows `MIC READY` or `"Mia is listening..."`, keeps `FloatingCommandBar` open across back-to-back turns, keeps the `mic_enabled=False` Gemini Live session warm (`session_gen` unchanged, zero reconnect/disconnect between turns, `180s` idle timeout), and routes straight to real AI (no canned `LocalReplyEngine` chat replies, no `ScreenAgent` Vision on greetings).
3. **Explicit Stop / Sleep While Mic OFF (`voice_on == False`):** Clicking explicit **Stop** (or `"go to sleep"`) immediately aborts any in-flight reply, stops the `mic_enabled=False` Gemini Live session (actively closing the WebSocket so the thread exits cleanly), and calls `subtitle_hud.reset_and_hide()`.
4. **Mic ON & Wake-Word Mutual Exclusion (from Boot, after Chat Stop, or after `"go to sleep"`):** Single coordinator clears `manual_sleep_locked` & stale HUD text, pauses `wake_ctrl` FIRST (updating Studio `"Hey Mia"` pill to Paused — NEVER active simultaneously with `Mic on`), waits ~200 ms for mic-device release, upgrades/starts `GeminiLiveController(mic_enabled=True)` protected by monotonic `_session_gen`, enforces an `8.0s` `asyncio.wait_for` handshake timeout with 1 automatic retry so `(Connecting Gemini Live)` can never hang forever, and streams real 16 kHz PCM frames.
5. **Mic OFF:** Stops `GeminiLiveController` (thread-safe `SystemAecMicPipeline.stop()` — never concurrent `pa.terminate()`), resets & hides `VoiceSubtitleHUD`, and resumes `wake_ctrl` (`"Hey Mia" Active`) cleanly after ~500 ms.
6. **Quit:** Exits cleanly with code `0` and `0` lingering `run_mia.pyw` / `pythonw.exe` processes.

## 3. Mandatory Pre-Done Self-Verification Gate
Before reporting ANY runtime fix or feature as Done, run and verify ALL 4 gates:
1. **Static Bug Check:** `python -m ruff check --select E9,F63,F7,F82 src/jimmy_desktop` (`0` errors).
2. **Headless Self-Check:** `python run_mia.pyw --self-check` (`SELF_CHECK_OK | passed=10/10`).
3. **Focused Targeted Tests:** Run directly impacted `pytest` modules (`QT_QPA_PLATFORM=offscreen`) — keep tests razor-sharp, zero bloated filler suites.
4. **Real Display-Attached Live Smoke Check:** Run `python scripts/live_smoke_check.py` (NO `QT_QPA_PLATFORM=offscreen`!), inspect the real captured screenshots in `%TEMP%\mia_live_smoke\` AND inspect `%APPDATA%\YukiDesktop\logs\jimmy.log` for zero new errors/tracebacks (`QueueFull`, `0xc0000374`, hangs). If anything fails or looks wrong, fix and re-run until 100% PASS.
