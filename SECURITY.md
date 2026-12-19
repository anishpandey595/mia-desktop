# Security Policy — Mia Desktop

Mia Desktop is designed around **Bring-Your-Own-Key (BYOK)**, **local-first per-user isolation**, and **defense-in-depth desktop safety**.

## Privacy & Credential Architecture

- **Windows DPAPI Vault (`CryptProtectData`):** All API keys (Gemini, Groq, NVIDIA) are encrypted at rest inside `%APPDATA%\YukiDesktop\secrets.bin`, bound strictly to the current Windows user account. Keys are **never** stored in plaintext in `settings.json`, logs, diagnostics exports, or the repository.
- **Per-User Local Storage:** Memory (`user_profile.md`, `memory.sqlite`), reminders (`reminders.json`), and workflows (`workflows.json`) live strictly under the current user's `%APPDATA%\YukiDesktop\` directory. Mia Desktop has **zero telemetry** and **zero shared cloud backend**.
- **Clean Session Hygiene:** Raw chat turns stay strictly in a bounded in-memory session buffer (max 12 turns) and are cleared when a session ends — only explicitly validated durable facts are persisted to `Memories`.

## Desktop Automation Guardrails

- **Instant `Esc` Kill-Switch:** Pressing `Esc` immediately aborts any in-flight desktop automation batch.
- **Human Mouse-Takeover Guard:** If the user moves the mouse during an automated action, Mia immediately yields control.
- **Local `risk_policy` Floor:** Action risk (`none`, `move`, `send`, `run`, `delete`, `pay`) is classified locally from accessible labels, foreground app, and shortcuts. An LLM can **never** downgrade a high-risk action to `none`.
- **Untrusted-Screen Privacy Scrubber:** UI Automation (`clean_label()`) strips emails, URLs, OTPs, and secret-like tokens before sending control context to any model.
- **Zero Sensitive-Field Traversal:** `uia_worker.ps1` strictly skips child traversal inside `ControlType.Edit` and `ControlType.ComboBox` controls to avoid scraping typed text or passwords.
- **Minimal Subprocess Environment:** PowerShell helpers run with `CREATE_NO_WINDOW` and a strict 7-variable allowlisted environment (`SystemRoot`, `APPDATA`, `LOCALAPPDATA`, `USERPROFILE`, `TEMP`, `TMP`, `PATH`) — never inheriting API keys or user secrets.

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities. Instead, report it privately via GitHub Security Advisories on this repository so it can be verified and patched responsibly.
