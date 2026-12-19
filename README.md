# Mia Desktop

**Mia Desktop** is a lightweight, local-first 2D anime AI companion for Windows with real-time **Gemini Live** voice, system-wide **WebRTC AEC3** echo cancellation, local neural **"Hey Mia"** wake-word detection, and guarded visual desktop automation.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Platform: Windows 10/11](https://img.shields.io/badge/Platform-Windows%2010%2F11-0078D6.svg)](#quick-start-windows-exe)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](#run-from-source-developers)

---

## Highlights

- **Real-Time Gemini Live Voice (`BidiGenerateContent`):** Ultra-low-latency bidirectional audio WebSocket with live streaming Roman Hinglish / English transcripts, instant barge-in, and tool calling (`desktop`, `save_memory`, `set_reminder`, `list_reminders`).
- **System-Wide WebRTC AEC3 + WASAPI Loopback:** Cancels YouTube, music, and speaker audio in real time so you can talk to Mia hands-free without headphones.
- **Local Neural `"Hey Mia"` Wake Word:** Powered by `sherpa-onnx` (3.3M int8 Zipformer KWS downloaded on demand to `%APPDATA%`), tuned for English and Indian-English accents with automatic 44.1/48 kHz → 16 kHz resampling.
- **Native Fluent UI 3-Tab Studio:** Clean `PySide6-Fluent-Widgets` **Mia / Voice / Settings** hub with Light/Dark/Auto themes, live mood & energy bars, Studio-controlled size slider (`60%–150%`), and 1-click **Test Mic (3s)** with KWS diagnostics.
- **Floating Command Bar (`Ctrl+Space`):** Instant Spotlight-style launcher for text commands, desktop actions, and saved workflows.
- **Guarded Visual Desktop Control:** Windows UI Automation (UIA), `#32770` Save/Open dialog support, **Show Numbers** clickable overlay badges, browser tab control, `Esc` kill-switch, and human mouse-takeover protection.
- **Per-User Long-Term Memory & System-Clock Reminders:** Structured JSON memory triage saves only verified personal facts (never raw chat chatter) and schedules explicit local-clock reminders.
- **Interactive 2D Desktop Companion:** Click Mia for a compact 3-category menu (**Play**: `Throw Ball`, `Magic Wand` · **Move**: `Walk`, `Free Roam`, `Sit`, `Stay` · **Pose**: `Wave`, `Tail Wag`, `Sleep / Wake`), all 100% silent visual animations.

---

## Quick Start (Windows `.exe` — No Python Required)

1. Download **`MiaDesktop-v1.0.0-win64.zip`** from the [GitHub Releases](https://github.com/anishpandey595/mia-desktop/releases) page.
2. Extract the zip to any folder (e.g., `C:\Apps\MiaDesktop\`) and double-click **`MiaDesktop.exe`**.
3. Open **Mia Studio** (double-click Mia or click the right-edge dock) → **Settings → AI & Keys** (or click **Open API Vault** in the welcome banner).
4. Paste your own **Gemini API key** (`AIza...` from [Google AI Studio](https://aistudio.google.com/apikey) or Vertex Express `AQ....`) — optionally add Groq or NVIDIA NIM keys for fallback.
5. Click the Mic icon or enable **"Hey Mia"** and start talking!

---

## Run from Source (Developers)

Requires **Windows 10/11** and **Python 3.11+**.

```powershell
git clone https://github.com/anishpandey595/mia-desktop.git
cd mia-desktop
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Launch Mia Desktop:
```powershell
.\.venv\Scripts\python.exe run_mia.pyw
```

Run verification & tests:
```powershell
.\.venv\Scripts\python.exe -m jimmy_desktop.main --self-check
.\.venv\Scripts\pytest.exe -q
```

Build the lean portable Windows release:
```powershell
.\.venv\Scripts\python.exe scripts\build_release.py
```

---

## Privacy & Security

- **100% Bring-Your-Own-Key (BYOK):** API keys are encrypted per-user with Windows **DPAPI** (`secrets.bin`), never stored in plaintext.
- **Local-First & Private:** All memories, reminders, and settings stay strictly in your own `%APPDATA%\YukiDesktop\` folder with zero telemetry.
- **Guarded Automation:** `Esc` kill-switch, human mouse-takeover guard, local risk policy floor, UIA secret/OTP scrubbing, and minimal 7-var PowerShell environments. See [SECURITY.md](SECURITY.md) for details.

---

## License

Released under the [MIT License](LICENSE) © 2026 Anish Kumar Pandey.
