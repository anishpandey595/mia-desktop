"""25+ tests for <5ms LocalIntentRouter, ONNX hook, fuzz safety, and JSONL training log."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from jimmy_desktop.brain.router import LocalIntentRouter, OnnxIntentRouter, RouteDecision, anonymize_text


@pytest.mark.parametrize(
    "cmd,expected_intent",
    [
        ("volume kam kar", "volume_down"),
        ("awaz kam karo", "volume_down"),
        ("volume badha de", "volume_up"),
        ("mute kar", "volume_mute"),
        ("Chrome khol de", "open_app"),
        ("open notepad", "open_app"),
        ("calculator khol", "open_app"),
        ("open powershell", "open_app"),
        ("timer 25 min", "focus_timer"),
        ("timer 5 minutes", "focus_timer"),
        ("screen pe ye kya hai", "screen_describe"),
        ("what is on screen", "screen_describe"),
        ("Gemini logo pe baith ja", "perch_target"),
        ("sit on YouTube logo", "perch_target"),
        ("tab pe baith", "perch_tab"),
        ("kisi tab pe baith", "perch_tab"),
        ("free ghoom", "locomotion_free_roam"),
        ("screen pe ghoom", "locomotion_free_roam"),
        ("side hat ja", "locomotion_dodge"),
        ("move aside", "locomotion_dodge"),
        ("snap left", "window_snap"),
        ("snap right", "window_snap"),
        ("notepad gag suna", "notepad_gag"),
    ],
)
def test_local_router_commands_and_sub_5ms_latency(cmd: str, expected_intent: str) -> None:
    router = LocalIntentRouter()
    dec = router.route(cmd)
    assert dec.intent == expected_intent
    assert dec.source == "local_rules"
    assert dec.latency_ms < 5.0


@pytest.mark.parametrize("fuzz_input", ["", "   ", "??!!@@##", "a" * 500, "नमस्ते", "\x00\x01"])
def test_local_router_handles_malformed_and_fuzz_inputs(fuzz_input: str) -> None:
    router = LocalIntentRouter()
    dec = router.route(fuzz_input)
    assert isinstance(dec, RouteDecision)
    assert dec.latency_ms < 10.0


def test_onnx_intent_router_hook_override() -> None:
    class _MockOnnx(OnnxIntentRouter):
        def predict(self, text: str) -> RouteDecision | None:
            return RouteDecision("onnx_custom", {"q": text}, source="onnx_encoder", confidence=0.91)

    router = LocalIntentRouter(onnx_router=_MockOnnx())
    dec = router.route("kuch naya batao")
    assert dec.intent == "onnx_custom"
    assert dec.source == "onnx_encoder"


def test_jsonl_training_log_anonymizes_pii(tmp_path: Path) -> None:
    log_file = tmp_path / "router_training_log.jsonl"
    router = LocalIntentRouter(training_log_path=log_file)
    router.route(r"Mail anish@example.com from C:\Users\demo\secret 9876543210", log_sample=True)

    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    obj = json.loads(lines[0])
    assert "anish@example.com" not in obj["text"]
    assert "9876543210" not in obj["text"]
    assert r"C:\Users\demo" not in obj["text"]
    assert "[REDACTED]" in obj["text"]


def test_anonymize_text_strips_devanagari() -> None:
    out = anonymize_text("मेरा email test@example.com है")
    assert "test@example.com" not in out
    assert "[REDACTED]" in out
