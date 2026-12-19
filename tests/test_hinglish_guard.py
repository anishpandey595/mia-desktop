"""25+ tests for Zero-Devanagari Hinglish Guard & Roman transliterator."""

from __future__ import annotations

import pytest

from jimmy_desktop.voice.hinglish_guard import (
    contains_devanagari,
    enforce_hinglish_only,
    inject_hinglish_system_prompt,
    transliterate_devanagari_to_hinglish,
)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Haan bhai, sab badiya!", False),
        ("Open Chrome and check Gemini", False),
        ("नमस्ते", True),
        ("Hello दोस्त", True),
        ("१२३४५", True),
        ("पूर्ण विराम ।", True),
        ("\uA8E0", True),
        ("\u1CD0", True),
        ("", False),
        ("🔥 100% ready!", False),
    ],
)
def test_contains_devanagari_matrix(text: str, expected: bool) -> None:
    assert contains_devanagari(text) is expected


@pytest.mark.parametrize(
    "raw",
    [
        "नमस्ते भाई, कैसे हो?",
        "आज मौसम बहुत अच्छा है।",
        "क्रोम खोल दो प्लीज़",
        "ज़रा आवाज़ कम करो",
        "फ़ोन चार्ज कर लो १२३",
        "अरे दोस्त पानी पी लो",
        "क्षमा करें और ज्ञान लें",
        "त्रिशूल और ऋषि",
        "मेरा नाम युकी है",
        "सिस्टम तैयार है",
        "Mixed: Hello भाई what's up?",
        "Mixed2: 25 min का timer लगा दो",
        "१० मिनट बाद याद दिलाना",
        "अं और अः test",
        "ग़ज़ल और क़लम",
    ],
)
def test_enforce_hinglish_only_zero_devanagari_survives(raw: str) -> None:
    out = enforce_hinglish_only(raw)
    assert not contains_devanagari(out)
    assert len(out) > 0


@pytest.mark.parametrize(
    "malformed,fallback",
    [
        ("", "Haan bhai, bolo!"),
        ("   \t\n ", "Default"),
        ("\u094d\u093c", "Clean"),
        ("😊👍 123", "😊👍 123"),
    ],
)
def test_enforce_hinglish_edge_and_malformed_inputs(malformed: str, fallback: str) -> None:
    out = enforce_hinglish_only(malformed, fallback=fallback)
    assert not contains_devanagari(out)
    assert len(out) > 0


def test_transliterate_specific_hinglish_forms() -> None:
    assert transliterate_devanagari_to_hinglish("दोस्त").lower() == "dost"
    assert transliterate_devanagari_to_hinglish("१२३") == "123"
    assert transliterate_devanagari_to_hinglish("राम।").endswith(".")


def test_inject_hinglish_system_prompt() -> None:
    p1 = inject_hinglish_system_prompt("You are Yuki.", "hinglish")
    assert "NEVER output Devanagari" in p1
    p2 = inject_hinglish_system_prompt("You are Yuki.", "english")
    assert "clear English" in p2
