# Mia Desktop

A local-first 2D anime AI companion for Windows built with Python, PySide6 Fluent UI, bidirectional **Gemini Live** voice, system-wide **WebRTC AEC3** echo cancellation, local `"Hey Mia"` wake-word detection, and guarded visual desktop control.

## What It Actually Solves

- **Hands-free voice with echo cancellation** — Streams audio over Gemini Live WebSocket while cancelling system speaker audio via WASAPI loopback + WebRTC AEC3 so music or YouTube does not interrupt conversation.
- **Local wake word & desktop studio** — On-demand `sherpa-onnx` int8 Zipformer KWS model tuned for English and Indian-English accents, paired with a 3-tab Fluent UI studio (`Mia / Voice / Settings`) and a `Ctrl+Space` floating command bar.
- **Guarded desktop automation & BYOK privacy** — Windows UI Automation with numbered clickable overlays, an `Esc` kill-switch, human mouse-takeover guard, and per-user Windows DPAPI key encryption (`secrets.bin`).

## Quickstart (Windows 10/11)

Prebuilt portable releases live on the [GitHub Releases](https://github.com/anishpandey595/mia-desktop/releases) page, or run directly from source:

```powershell
git clone https://github.com/anishpandey595/mia-desktop.git
cd mia-desktop

python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_mia.pyw
```

Verify and build:

```powershell
.\.venv\Scripts\python.exe -m jimmy_desktop.main --self-check
.\.venv\Scripts\pytest.exe -q
.\.venv\Scripts\python.exe scripts\build_release.py
```

See [SECURITY.md](SECURITY.md) and [LICENSE](LICENSE) (MIT).

---

<p align="center">
  <sub>Part of <a href="https://github.com/anishpandey595">Anish Kumar Pandey's</a> workshop · Also see:
  <a href="https://github.com/anishpandey595/jimmy-website-chatbot">AskJimmy</a> ·
  <a href="https://github.com/anishpandey595/expenseflow-slm-finetune">ExpenseFlow SLM</a> ·
  <a href="https://github.com/anishpandey595/hybrid-abstention-rag">Hybrid Abstention RAG</a> ·
  <a href="https://github.com/anishpandey595/career-autopilot-jobscraper">Career Autopilot</a> ·
  <a href="https://github.com/anishpandey595/quick-shot">QuickShot</a></sub>
</p>
