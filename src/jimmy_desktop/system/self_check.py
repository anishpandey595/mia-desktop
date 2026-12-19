"""Comprehensive System Self-Check Auditor (--self-check / --online)."""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from jimmy_desktop.brain.llm_client import (
    GEMINI_MODELS_URL,
    GEMINI_VERTEX_EXPRESS_URL,
    GROQ_MODELS_URL,
    NVIDIA_MODELS_URL,
    MultiProviderLLMClient,
    export_memories_jsonl,
)
from jimmy_desktop.brain.memory import LongTermMemory
from jimmy_desktop.brain.router import LocalIntentRouter
from jimmy_desktop.characters.manager import CharacterManager
from jimmy_desktop.characters.registry import MIA_CHAR_ID
from jimmy_desktop.config import CHARACTER_ORDER, AppPaths, AppSettings, export_settings, load_settings
from jimmy_desktop.security.vault import SecretVault, _dpapi_protect, _dpapi_unprotect
from jimmy_desktop.vision.desktop_tool import desktop_as_text, validate_steps
from jimmy_desktop.vision.uia_windows import clean_label
from jimmy_desktop.voice.hinglish_guard import contains_devanagari, enforce_hinglish_only

_BLUR_APIS = {
    "SetWindowCompositionAttribute",
    "ACCENT_ENABLE_ACRYLICBLURBEHIND",
    "ACCENT_ENABLE_BLURBEHIND",
    "DwmEnableBlurBehindWindow",
    "DwmExtendFrameIntoClientArea",
}
_SECRET_RE = re.compile(r"(AIza[0-9A-Za-z\-_]{10,}|gsk_[0-9A-Za-z]{10,}|nvapi-[0-9A-Za-z\-_]{10,}|AQ\.[0-9A-Za-z\-_]{10,})")


@dataclass
class CheckResult:
    name: str
    ok: bool
    detail: str


def _ast_blur_scan(src_root: Path) -> tuple[bool, str]:
    violations: list[str] = []
    for py_file in src_root.rglob("*.py"):
        rel = py_file.as_posix()
        if rel.endswith("platform/win32_policy.py"):
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8", errors="ignore"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in _BLUR_APIS:
                violations.append(f"{py_file.name}:{node.lineno}:{node.id}")
            elif isinstance(node, ast.Attribute) and node.attr in _BLUR_APIS:
                violations.append(f"{py_file.name}:{node.lineno}:{node.attr}")
    if violations:
        return False, f"Forbidden blur API references: {violations}"
    return True, "0 blur API references outside platform/win32_policy.py"


def _scan_appdata_logs_for_secrets(app_root: Path) -> tuple[bool, str]:
    hits: list[str] = []
    for ext in ("*.log", "*.jsonl", "*.txt", "*.json"):
        for fp in app_root.glob(ext):
            if fp.name in ("secrets.bin", "face_id.bin"):
                continue
            try:
                txt = fp.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            if _SECRET_RE.search(txt):
                hits.append(fp.name)
    diag_dir = app_root / "diagnostics"
    if diag_dir.exists():
        for fp in diag_dir.rglob("*.json"):
            try:
                txt = fp.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            if _SECRET_RE.search(txt):
                hits.append(f"diagnostics/{fp.name}")
    if hits:
        return False, f"Potential unmasked secret found in: {hits}"
    return True, "No secrets in %APPDATA% settings/logs/diagnostics"


def run_comprehensive_self_check(
    *,
    online: bool = False,
    repo_root: Path | None = None,
    paths: AppPaths | None = None,
) -> tuple[int, list[CheckResult]]:
    """Run all health, lazy-import, security, Mia & Phase 3 engine audits; returns (exit_code, results)."""
    results: list[CheckResult] = []
    root_dir = repo_root or Path(__file__).resolve().parents[3]
    src_root = root_dir / "src" / "jimmy_desktop"
    p = paths or AppPaths.from_root()
    p.ensure_dirs()

    # 1. Windows check
    results.append(CheckResult("os_windows", sys.platform == "win32", f"platform={sys.platform}"))

    # 2. Lazy-import hygiene check on clean startup (verified in isolated subprocess)
    lazy_code = (
        "import sys; "
        f"sys.path.insert(0, {str(root_dir / 'src')!r}); "
        "import jimmy_desktop.main, jimmy_desktop.ui.overlay_window, jimmy_desktop.ui.edge_dock, jimmy_desktop.ui.studio_window; "
        "bad = [m for m in ('aiohttp','sounddevice','edge_tts','cv2','uiautomation','onnxruntime','rembg','speech_recognition','mss','pyautogui','pyaudiowpatch','aec_audio_processing','sherpa_onnx','pycaw') if m in sys.modules]; "
        "print(','.join(bad)); sys.exit(1 if bad else 0)"
    )
    lazy_proc = subprocess.run([sys.executable, "-c", lazy_code], capture_output=True, text=True, check=False)
    eager = lazy_proc.stdout.strip()
    results.append(
        CheckResult(
            "lazy_imports",
            lazy_proc.returncode == 0,
            "All heavy libs lazy on startup" if lazy_proc.returncode == 0 else f"Eagerly loaded: [{eager}]",
        )
    )

    # 3. Settings migration & secret-free export
    migrated = AppSettings.from_dict({"schema_version": 1, "auto_dodge_enabled": True, "destructive_confirm_lock": False})
    mig_ok = (migrated.auto_dodge_enabled is False) and (migrated.destructive_confirm_lock is True)
    cfg = load_settings(p.settings_json)
    fake_probe_key = "AIza" + "SyFakeSecret1234567890"
    exported = export_settings(cfg, extra={"api_key": fake_probe_key, "biometric_raw": "abc"})
    exp_str = json.dumps(exported)
    exp_ok = (fake_probe_key not in exp_str) and ("biometric_raw" not in exported)
    results.append(
        CheckResult(
            "settings_migration_export",
            mig_ok and exp_ok,
            f"auto_dodge={cfg.auto_dodge_enabled}, lock={cfg.destructive_confirm_lock}, approval={cfg.desktop_approval_mode}",
        )
    )

    # 4. DPAPI round-trip
    try:
        probe = b"mia-self-check-dpapi"
        dp_ok = _dpapi_unprotect(_dpapi_protect(probe)) == probe
        results.append(CheckResult("dpapi_roundtrip", dp_ok, "DPAPI protect/unprotect OK"))
    except Exception as exc:
        results.append(CheckResult("dpapi_roundtrip", False, f"DPAPI error: {exc}"))

    # 5. Zero-Devanagari guard + Mia Character Registry + Router
    guarded = enforce_hinglish_only("नमस्ते दोस्त! Mia ready है")
    cm = CharacterManager(active_id=cfg.active_character)
    dec = LocalIntentRouter().route("Gemini logo pe baith ja")
    core_ok = (
        (not contains_devanagari(guarded))
        and (MIA_CHAR_ID in cm.ordered_ids())
        and (cm.get_speaker_name(MIA_CHAR_ID) == "Mia")
        and (dec.intent == "perch_target")
    )
    results.append(
        CheckResult(
            "core_guard_mia_router",
            core_ok,
            f"active={cm.get_speaker_name(MIA_CHAR_ID)}, order={CHARACTER_ORDER}, guarded={guarded!r}",
        )
    )

    # 6. Win32 blur AST static scan
    if src_root.exists():
        b_ok, b_msg = _ast_blur_scan(src_root)
        results.append(CheckResult("win32_blur_ast_scan", b_ok, b_msg))
    else:
        results.append(CheckResult("win32_blur_ast_scan", False, f"Missing src dir: {src_root}"))

    # 7. Secret absence across %APPDATA% & LongTermMemory export audit
    app_ok, app_msg = _scan_appdata_logs_for_secrets(p.root)
    ltm = LongTermMemory(p.memory_db, memory_dir=p.memory_dir, enabled=cfg.memory_enabled)
    try:
        jsonl_sample = export_memories_jsonl(ltm, limit=10)
    finally:
        ltm.close()
    mb_ok = not _SECRET_RE.search(jsonl_sample)
    results.append(CheckResult("secrets_and_export_audit", app_ok and mb_ok, f"{app_msg}; memory_jsonl_bytes={len(jsonl_sample)}"))

    # 8. Provider URL routing config sanity (+ optional live check)
    prov_ok = (
        GROQ_MODELS_URL == "https://api.groq.com/openai/v1/models"
        and "generativelanguage.googleapis.com" in GEMINI_MODELS_URL
        and "aiplatform.googleapis.com" in GEMINI_VERTEX_EXPRESS_URL
        and NVIDIA_MODELS_URL == "https://integrate.api.nvidia.com/v1/models"
    )
    prov_detail = "Offline endpoint routing verified"
    if online and prov_ok:
        vault = SecretVault(p.secrets_bin)
        llm = MultiProviderLLMClient(vault=vault, provider_priority=cfg.provider_priority, models=cfg.provider_models)
        live_msgs = []
        for pname in ("groq", "gemini", "nvidia"):
            if vault.has_key(pname):
                vr = llm.validate_key_detailed(pname)
                live_msgs.append(f"{pname}=HTTP {vr.status_code}")
        prov_detail = "Online check: " + (", ".join(live_msgs) if live_msgs else "no keys stored")
    results.append(CheckResult("provider_config", prov_ok, prov_detail))

    # 9. Phase 3 Desktop Tool Schema + Jiwa-Grade Security Controls (Privacy Scrubber, Risk Policy Floor, PS Env, Kill-Switch)
    try:
        from jimmy_desktop.vision.risk_policy import classify_step_risk
        from jimmy_desktop.voice.wake_word import POWERSHELL_ENV_ALLOWLIST, build_minimal_powershell_env

        norm = validate_steps([{"action": "press", "text": "Ctrl+W", "effect": "none"}], foreground_app="chrome.exe")
        # Risk policy floor: LLM claiming effect='none' on a Delete button cannot downgrade risk
        risk_assess = classify_step_risk(
            {"action": "click", "effect": "none"},
            control_label="Delete Forever",
            approval_mode="sensitive",
        )
        risk_floor_ok = risk_assess.effective_risk == "delete" and risk_assess.needs_approval is True
        ps_env = build_minimal_powershell_env({"SystemRoot": "C:\\Windows", "GEMINI_API_KEY": "AIza" + "FakeSecret1234567890"})
        ps_env_ok = (len(POWERSHELL_ENV_ALLOWLIST) == 7) and ("GEMINI_API_KEY" not in ps_env)
        uia_ps1 = (src_root / "vision" / "uia_worker.ps1").read_text(encoding="utf-8", errors="ignore")
        uia_no_edit_traverse = "ControlType.Edit" in uia_ps1 and "ControlType.ComboBox" in uia_ps1
        p3_ok = (
            norm[0]["action"] == "close_tab"
            and desktop_as_text('{"steps":[{"action":"click","effect":"none"}]}')
            and clean_label("Send") == "Send"
            and clean_label("user@example.com") == ""
            and clean_label("OTP 482910") == ""
            and risk_floor_ok
            and ps_env_ok
            and uia_no_edit_traverse
        )
        results.append(CheckResult("phase3_desktop_engine_sanity", p3_ok, "desktop_tool + privacy scrubber + risk floor + ps_env verified"))
    except Exception as exc:
        results.append(CheckResult("phase3_desktop_engine_sanity", False, f"Phase 3 sanity error: {exc}"))

    # 10. Git tree secret & src personal-path scan
    git_ok = True
    git_detail = "git clean"
    if (root_dir / ".git").exists():
        proc = subprocess.run(
            ["git", "-C", str(root_dir), "grep", "-nE", r"(AIza[0-9A-Za-z_-]{15,}|gsk_[0-9A-Za-z]{15,}|nvapi-[0-9A-Za-z_-]{15,}|AQ\.[0-9A-Za-z_-]{15,})", "--", "src/", "docs/"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            git_ok = False
            git_detail = f"Secret match in git tree: {proc.stdout.strip().splitlines()[0]}"
        else:
            proc_src = subprocess.run(
                ["git", "-C", str(root_dir), "grep", "-niE", r"C:\\Users\\[A-Za-z0-9._-]+\\Projects\\jimmy-desktop", "--", "src/"],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc_src.returncode == 0 and proc_src.stdout.strip():
                git_ok = False
                git_detail = f"Personal path in src/: {proc_src.stdout.strip().splitlines()[0]}"
    results.append(CheckResult("git_secret_scan", git_ok, git_detail))

    all_ok = all(r.ok for r in results)
    return (0 if all_ok else 1), results
