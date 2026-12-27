<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/header-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="./assets/header-light.svg" />
  <img alt="Mia Desktop — Bilingual Windows Voice Companion" src="./assets/header-light.svg" width="100%" />
</picture>

A lightweight, local-first 2D desktop companion for Windows that actually hears you over YouTube or music, switches smoothly between **English and Hindi**, and can control Windows apps safely without handing over your machine.

![Mia Desktop Studio](./assets/mia-desktop-hero.png)

<!-- MP4_SLOT -->
![Mia Desktop Bilingual Demo (Captioned GIF)](./assets/mia-desktop-demo.gif)

<table>
  <tr>
    <td width="50%"><img src="./assets/mia-desktop-control.png" width="100%" alt="Mia opening Notepad and typing by voice" /></td>
    <td width="50%"><img src="./assets/mia-desktop-bilingual.png" width="100%" alt="Mia natural Hindi conversation" /></td>
  </tr>
</table>

## Why I Built This

- **Hands-free voice without headphones** — System-wide **WebRTC AEC3** + WASAPI loopback cancels speaker audio in real time so you can talk naturally while videos or music play.
- **Bilingual English + Hindi out of the box** — Bidirectional **Gemini Live** streaming handles casual code-switching and instant barge-in, backed by a local `sherpa-onnx` `"Hey Mia"` wake word.
- **Guarded desktop automation** — Opens apps, types notes, navigates `#32770` Save/Open dialogs, and renders numbered clickable overlays via Windows UI Automation—with an immediate `Esc` kill-switch and mouse-takeover protection.

## How It Works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/arch-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="./assets/arch-light.svg" />
  <img alt="Mia Desktop Voice-to-Desktop Architecture" src="./assets/arch-light.svg" width="100%" />
</picture>

## Quickstart (Windows 10 / 11)

Grab the portable release zip from [GitHub Releases](https://github.com/anishpandey595/mia-desktop/releases), or run from source with Python 3.11+:

```powershell
git clone https://github.com/anishpandey595/mia-desktop.git
cd mia-desktop

python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_mia.pyw
```

Open **Mia Studio** (double-click Mia or click the right-edge dock) → **Settings → AI & Keys** to add your own Gemini API key (encrypted locally per-user with Windows DPAPI in `secrets.bin`).

```powershell
# Self-check & portable build
.\.venv\Scripts\python.exe -m jimmy_desktop.main --self-check
.\.venv\Scripts\python.exe scripts\build_release.py
```

## Tradeoffs & Current Limits

- **Windows 10/11 only:** Relies directly on WASAPI loopback, Windows UI Automation, and DPAPI encryption.
- **BYOK Gemini Live key needed for voice:** Wake-word detection and echo cancellation run locally, while bidirectional voice streaming uses your own Gemini API key.
- **Unsigned portable `.exe`:** Windows SmartScreen will ask for one-time confirmation on first launch; you can always audit and build from source via `scripts\build_release.py`.

See [SECURITY.md](SECURITY.md) and [LICENSE](LICENSE) (MIT).

---

<p align="center">
  <sub>Built by <a href="https://github.com/anishpandey595">Anish Kumar Pandey</a> ·
  <a href="https://github.com/anishpandey595/jimmy-website-chatbot">AskJimmy</a> ·
  <a href="https://github.com/anishpandey595/mia-desktop">Mia Desktop</a> ·
  <a href="https://github.com/anishpandey595/hybrid-abstention-rag">Hybrid Abstention RAG</a> ·
  <a href="https://github.com/anishpandey595/expenseflow-slm-finetune">ExpenseFlow SLM</a> ·
  <a href="https://github.com/anishpandey595/career-autopilot-jobscraper">Career Autopilot</a> ·
  <a href="https://github.com/anishpandey595/quick-shot">QuickShot</a></sub>
</p>
