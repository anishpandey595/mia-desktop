"""Phase 3 tests: local risk classifier, approval modes, verified confirm dialog, and DynamicEscKillSwitch."""

from __future__ import annotations

import time

import pytest
from PySide6.QtWidgets import QApplication

from jimmy_desktop.ui.agent_confirm_dialog import ScreenAgentConfirmDialog
from jimmy_desktop.vision.risk_policy import (
    DynamicEscKillSwitch,
    classify_step_risk,
    escape_control_chars,
    format_verified_question,
)


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_local_risk_classifier_en_hinglish_and_no_llm_downgrade() -> None:
    # Pay button in EN & Hinglish — even if LLM falsely claims effect="none", local risk MUST stay "pay"
    r_pay = classify_step_risk(
        {"action": "click", "x": 500, "y": 500, "effect": "none"},
        control_label="Pay Now",
        foreground_app="chrome.exe",
        approval_mode="sensitive",
    )
    assert r_pay.local_risk == "pay"
    assert r_pay.effective_risk == "pay"
    assert r_pay.needs_approval is True
    assert r_pay.voice_approval_allowed is False

    r_hinglish_del = classify_step_risk(
        {"action": "click", "x": 500, "y": 500, "effect": "none"},
        control_label="Sab delete kar do",
        foreground_app="explorer.exe",
        approval_mode="sensitive",
    )
    assert r_hinglish_del.local_risk == "delete"
    assert r_hinglish_del.effective_risk == "delete"
    assert r_hinglish_del.voice_approval_allowed is False

    # LLM effect CAN elevate a locally routine click to require approval
    r_elevated = classify_step_risk(
        {"action": "click", "x": 500, "y": 500, "effect": "send"},
        control_label="Continue",
        foreground_app="chrome.exe",
        approval_mode="sensitive",
    )
    assert r_elevated.local_risk == "none"
    assert r_elevated.effective_risk == "send"
    assert r_elevated.needs_approval is True
    assert r_elevated.voice_approval_allowed is True  # "send" allows voice unless unlabelled

    # Unlabelled click -> unknown risk, voice approval strictly disabled
    r_unlabelled = classify_step_risk(
        {"action": "click", "x": 500, "y": 500, "effect": "none"},
        control_label="",
        foreground_app="chrome.exe",
        approval_mode="sensitive",
    )
    assert r_unlabelled.unlabelled_click is True
    assert r_unlabelled.effective_risk == "unknown"
    assert r_unlabelled.needs_approval is True
    assert r_unlabelled.voice_approval_allowed is False

    # Terminal typing / Enter -> "run", hand-only approval
    r_term = classify_step_risk(
        {"action": "type", "text": "rm -rf build", "effect": "none"},
        foreground_app="powershell.exe",
        approval_mode="sensitive",
    )
    assert r_term.local_risk == "run"
    assert r_term.effective_risk == "run"
    assert r_term.voice_approval_allowed is False

    # Messenger Enter -> "send"
    r_msg = classify_step_risk(
        {"action": "press", "text": "enter", "effect": "none"},
        foreground_app="whatsapp.exe",
        approval_mode="sensitive",
    )
    assert r_msg.local_risk == "send"
    assert r_msg.needs_approval is True


def test_approval_modes_sensitive_hands_free_all() -> None:
    benign_click = {"action": "click", "x": 100, "y": 100, "effect": "none"}

    # sensitive: routine labelled click needs NO approval
    assert classify_step_risk(benign_click, control_label="Search", approval_mode="sensitive").needs_approval is False
    # all: clicks & keys require approval
    assert classify_step_risk(benign_click, control_label="Search", approval_mode="all").needs_approval is True
    # hands_free: suppresses approval prompts (still preserves local_risk metadata)
    hf = classify_step_risk(benign_click, control_label="Delete All", approval_mode="hands_free")
    assert hf.local_risk == "delete"
    assert hf.needs_approval is False


def test_escape_control_chars_and_verified_question_format() -> None:
    escaped = escape_control_chars("hello\nworld\x07\u200b!")
    assert escaped == "hello[U+000A]world[U+0007][U+200B]!"

    title, detail = format_verified_question(
        {"action": "type", "text": "hi\tthere", "effect": "none"},
        control_label="Message Box",
        foreground_app="slack.exe",
    )
    assert "type" in title.lower()
    assert "slack.exe" in detail
    assert "hi[U+0009]there" in detail


def test_confirm_dialog_400ms_click_guard_and_voice_restriction() -> None:
    _app()
    # Hand-only dialog (allow_voice=False)
    dlg = ScreenAgentConfirmDialog(
        "click",
        "Action: click | Label: 'Pay Now' | App: chrome.exe",
        timeout_sec=10,
        allow_voice=False,
        settle_ms=400,
    )
    # Within 400ms click-settle guard, approve button is disabled / ignored
    assert dlg.is_settled is False
    assert dlg.btn_yes.isEnabled() is False
    assert dlg.try_voice_approve() is False
    dlg.close()

    # Voice-allowed dialog with 0ms guard for fast unit check
    dlg_v = ScreenAgentConfirmDialog(
        "click",
        "Action: click | Label: 'Send' | App: slack.exe",
        timeout_sec=10,
        allow_voice=True,
        settle_ms=0,
    )
    assert dlg_v.is_settled is True
    assert dlg_v.try_voice_approve() is True
    dlg_v.close()


def test_dynamic_esc_kill_switch_lifecycle_and_passthrough() -> None:
    aborted_calls: list[bool] = []
    ks = DynamicEscKillSwitch(on_abort=lambda: aborted_calls.append(True))
    assert ks.active is False
    assert ks.is_aborted is False

    # Pass-through context manager suppresses Esc abort while agent itself sends Escape
    with ks.pass_through_escape():
        ks.trigger()
        assert ks.is_aborted is False
    assert len(aborted_calls) == 0

    # Manual trigger invokes callback once and marks aborted
    ks.trigger()
    assert ks.is_aborted is True
    assert len(aborted_calls) == 1
    ks.reset()
    assert ks.is_aborted is False


def test_safe_actions_never_elevated_to_run_and_default_hands_free(tmp_path) -> None:
    import json
    from jimmy_desktop.config import AppSettings, load_settings

    # Default approval mode matches Jiwa UX: hands_free
    assert AppSettings().desktop_approval_mode == "hands_free"
    # Existing v3 settings with old default "sensitive" migrate cleanly to "hands_free"
    old_cfg = tmp_path / "settings_v3.json"
    old_cfg.write_text(
        json.dumps({"schema_version": 3, "desktop_approval_mode": "sensitive"}),
        encoding="utf-8",
    )
    assert load_settings(old_cfg).desktop_approval_mode == "hands_free"

    # Safe navigation / search / launch / window actions must NOT elevate to RUN even with model effect="run"
    for step in (
        {"action": "youtube_search", "query": "Lord Ram bhajan", "effect": "run"},
        {"action": "google_search", "query": "weather delhi", "effect": "run"},
        {"action": "open", "text": "chrome", "effect": "run"},
        {"action": "open", "text": "notepad", "effect": "run"},
        {"action": "snap_left", "text": "active", "effect": "run"},
        {"action": "scroll", "dy": 300, "effect": "run"},
    ):
        r = classify_step_risk(step, foreground_app="chrome.exe", approval_mode="sensitive")
        assert r.effective_risk == "none", f"{step} unexpectedly elevated to {r.effective_risk}"
        assert r.needs_approval is False

    # Shell/terminal launches STILL stay RUN in sensitive mode
    for shell in ("cmd", "powershell", "terminal"):
        r_shell = classify_step_risk(
            {"action": "open", "text": shell, "effect": "none"},
            foreground_app="explorer.exe",
            approval_mode="sensitive",
        )
        assert r_shell.local_risk == "run"
        assert r_shell.effective_risk == "run"
        assert r_shell.needs_approval is True


def test_confirm_dialog_preserves_newlines_without_u000a_literal() -> None:
    _app()
    details = "App: chrome.exe\nRisk: SEND (control label 'Send' matched send)\t[info]\x07\u200b"
    dlg = ScreenAgentConfirmDialog(
        "Click on Send",
        details,
        timeout_sec=10,
        allow_voice=True,
        settle_ms=0,
    )
    try:
        shown = dlg.desc_lbl.text()
        assert "\n" in shown
        assert "\t" in shown
        assert "[U+000A]" not in shown
        assert "[U+0009]" not in shown
        assert "[U+0007]" in shown
        assert "[U+200B]" in shown
    finally:
        dlg.close()


def test_live_system_prompt_specifies_effect_none_for_safe_actions() -> None:
    from jimmy_desktop.voice.gemini_live import build_mia_live_system_instruction

    prompt = build_mia_live_system_instruction(char_name="Mia", approval_mode="hands_free")
    assert "effect: 'none'" in prompt
    assert "youtube_search" in prompt
    assert "effect: 'run'" in prompt
    assert "terminal/shell" in prompt
