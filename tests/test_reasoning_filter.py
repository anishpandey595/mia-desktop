"""Unit tests for streaming ReasoningFilter and LLM client reasoning suppression."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from jimmy_desktop.brain.llm_client import MultiProviderLLMClient
from jimmy_desktop.brain.reasoning_filter import ReasoningFilter, strip_reasoning
from jimmy_desktop.security.vault import SecretVault


def _run_stream(chunks: list[str]) -> str:
    filt = ReasoningFilter()
    out: list[str] = []
    for chunk in chunks:
        cleaned = filt.feed(chunk)
        if cleaned:
            out.append(cleaned)
    tail = filt.flush()
    if tail:
        out.append(tail)
    return "".join(out)


@pytest.mark.parametrize(
    ("open_tag", "close_tag"),
    [
        ("<think>", "</think>"),
        ("<thinking>", "</thinking>"),
        ("<reasoning>", "</reasoning>"),
        ("<THINK>", "</THINK>"),
        ("<Thinking>", "</thinking>"),
        ("<Reasoning>", "</REASONING>"),
    ],
)
def test_split_tags_at_every_character_offset(open_tag: str, close_tag: str) -> None:
    sample = f"  \n{open_tag}private chain\nof thought{close_tag}\n\nHaan bhai, sab set hai!"
    expected = "Haan bhai, sab set hai!"

    # Single-character chunks exercise every open/close boundary across consecutive feeds.
    assert _run_stream(list(sample)) == expected

    # Two-part split at every single character offset i in 0..len(sample).
    for i in range(len(sample) + 1):
        assert _run_stream([sample[:i], sample[i:]]) == expected


def test_inline_split_tags_and_multiple_blocks() -> None:
    sample = (
        "Haan <think>step 1</think>yaar,\n"
        "<thinking>step 2</thinking>   "
        "<reasoning>step 3</reasoning>  chal nikalte hain."
    )
    assert strip_reasoning(sample) == "Haan yaar,\nchal nikalte hain."

    # Also split across chunks at every 2-char boundary inside the inline message.
    for i in range(len(sample) + 1):
        res = _run_stream([sample[:i], sample[i:]])
        assert "<think" not in res.lower()
        assert "<reasoning" not in res.lower()
        assert "step 1" not in res
        assert "step 2" not in res
        assert "step 3" not in res
        assert res.startswith("Haan yaar,")
        assert res.endswith("chal nikalte hain.")


def test_unclosed_tag_dropped_on_flush() -> None:
    for open_tag in ("<think>", "<thinking>", "<reasoning>"):
        full_unclosed = f"{open_tag}ye kabhi close nahi hua aur leak nahi hona chahiye"
        assert _run_stream([full_unclosed]) == ""
        assert _run_stream(list(full_unclosed)) == ""
        assert strip_reasoning(full_unclosed) == ""

        prefix_plus_unclosed = f"Chalo theek hai.{open_tag}secret internal monologue"
        for i in range(len(prefix_plus_unclosed) + 1):
            out = _run_stream([prefix_plus_unclosed[:i], prefix_plus_unclosed[i:]])
            assert out == "Chalo theek hai."


def test_no_tag_and_literal_angle_bracket_passthrough() -> None:
    cases = [
        "Haan bhai! Streaming chal rahi hai.",
        "2 < 5 and 3 < 7",
        "x<y aur a<t hai",
        "  leading spaces preserved  ",
        "Haan<there>",
    ]
    for txt in cases:
        assert strip_reasoning(txt) == txt
        assert _run_stream([txt]) == txt
        assert _run_stream(list(txt)) == txt
        for i in range(len(txt) + 1):
            assert _run_stream([txt[:i], txt[i:]]) == txt


def test_devanagari_and_hinglish_passthrough() -> None:
    deva = "नमस्ते दोस्त, सब बढ़िया है!"
    hing = "Haan yaar, aaj <think>माहौल देखो</think> mausam ekdum mast hai!"
    assert strip_reasoning(deva) == deva
    assert _run_stream(list(deva)) == deva

    cleaned = _run_stream(list(hing))
    assert "<think" not in cleaned
    assert "माहौल" not in cleaned
    assert cleaned == "Haan yaar, aaj mausam ekdum mast hai!"


class _FakeSSEResponse:
    def __init__(self, status_code: int, chunks: list[str] | None = None, body: dict[str, Any] | None = None) -> None:
        self.status_code = status_code
        self._chunks = chunks or []
        self._body = body or {}
        self.closed = False

    def json(self) -> dict[str, Any]:
        return self._body

    def iter_lines(self, decode_unicode: bool = True):
        for chunk in self._chunks:
            yield f'data: {json.dumps({"choices": [{"delta": {"content": chunk}}]})}'
        yield "data: [DONE]"

    def close(self) -> None:
        self.closed = True


class _FakeJSONResponse:
    def __init__(self, status_code: int, body: dict[str, Any]) -> None:
        self.status_code = status_code
        self._body = body

    def json(self) -> dict[str, Any]:
        return self._body


def test_groq_and_nvidia_params_and_stream_and_chat_strip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APPDATA", str(tmp_path))
    vault = SecretVault(tmp_path / "vault.bin")
    vault.set_key("groq", "test-groq-token-001")
    vault.set_key("nvidia", "test-nvidia-token-001")

    seen_payloads: list[tuple[str, dict[str, Any]]] = []

    def fake_post(url: str, headers=None, json=None, timeout=None, stream: bool = False):
        seen_payloads.append((url, dict(json or {})))
        if stream:
            return _FakeSSEResponse(
                200,
                chunks=["<th", "ink>hidden ", "step</thi", "nk>\n\n", "Arre ", "bhai, ", "ready hoon!"],
            )
        return _FakeJSONResponse(
            200,
            {"choices": [{"message": {"content": "<reasoning>internal</reasoning>\nBolo kya scene hai?"}}]},
        )

    # 1. Groq Qwen reasoning model: reasoning_format='hidden' and reasoning_effort='none'
    groq_client = MultiProviderLLMClient(
        vault=vault,
        memory=None,
        provider_priority=["groq"],
        models={"groq": "qwen/qwen3-32b"},
        http_post=fake_post,
    )
    res = groq_client.chat("kya haal hai")
    assert res.text == "Bolo kya scene hai?"
    assert "<reasoning" not in res.text.lower()
    assert seen_payloads[-1][1]["reasoning_format"] == "hidden"
    assert seen_payloads[-1][1]["reasoning_effort"] == "none"

    streamed = "".join(groq_client.stream_chat("chal"))
    assert streamed == "Arre bhai, ready hoon!"
    assert "<think" not in streamed.lower()
    assert seen_payloads[-1][1]["reasoning_format"] == "hidden"
    assert seen_payloads[-1][1]["reasoning_effort"] == "none"

    # Streamed and chat replies are strictly free of reasoning blocks.
    assert "internal" not in res.text
    assert "hidden step" not in streamed
    assert "ready hoon!" in streamed

    # 2. NVIDIA NIM Qwen model: chat_template_kwargs={'enable_thinking': False}
    nvidia_client = MultiProviderLLMClient(
        vault=vault,
        memory=None,
        provider_priority=["nvidia"],
        models={"nvidia": "qwen/qwen3-235b-a22b"},
        http_post=fake_post,
    )
    n_stream = "".join(nvidia_client.stream_chat("kya haal"))
    assert n_stream == "Arre bhai, ready hoon!"
    assert seen_payloads[-1][1]["chat_template_kwargs"] == {"enable_thinking": False}


def test_http_400_retry_remembers_unsupported_params_per_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APPDATA", str(tmp_path))
    vault = SecretVault(tmp_path / "vault.bin")
    vault.set_key("groq", "test-groq-token-002")
    vault.set_key("nvidia", "test-nvidia-token-002")

    calls: list[dict[str, Any]] = []

    def groq_partial_400_post(url: str, headers=None, json=None, timeout=None, stream: bool = False):
        payload = dict(json or {})
        calls.append(payload)
        if "reasoning_effort" in payload:
            return _FakeJSONResponse(400, {"error": {"message": "Unknown parameter: reasoning_effort"}})
        if stream:
            return _FakeSSEResponse(200, chunks=["<think>hmm</think> ", "Haan done!"])
        return _FakeJSONResponse(200, {"choices": [{"message": {"content": "<think>hmm</think> Haan done!"}}]})

    client = MultiProviderLLMClient(
        vault=vault,
        memory=None,
        provider_priority=["groq"],
        models={"groq": "qwen-qwq-32b"},
        http_post=groq_partial_400_post,
    )

    # First call: sends both params -> 400 on reasoning_effort -> retries once with reasoning_format='hidden'.
    r1 = client.chat("hello")
    assert r1.text == "Haan done!"
    assert len(calls) == 2
    assert "reasoning_effort" in calls[0] and "reasoning_format" in calls[0]
    assert "reasoning_effort" not in calls[1] and calls[1]["reasoning_format"] == "hidden"

    # Second call on same model remembers unsupported param: 1 request only, still sends reasoning_format='hidden'.
    s2 = "".join(client.stream_chat("aur batao"))
    assert s2 == "Haan done!"
    assert len(calls) == 3
    assert "reasoning_effort" not in calls[2] and calls[2]["reasoning_format"] == "hidden"

    # Generic HTTP 400 on NVIDIA streaming drops chat_template_kwargs, retries once, and remembers it.
    nvidia_calls: list[dict[str, Any]] = []

    def nvidia_generic_400_post(url: str, headers=None, json=None, timeout=None, stream: bool = False):
        payload = dict(json or {})
        nvidia_calls.append(payload)
        if "chat_template_kwargs" in payload:
            return _FakeJSONResponse(400, {"error": {"message": "Invalid JSON field"}})
        return _FakeSSEResponse(200, chunks=["<thin", "king>skip</thinking>Clean ", "reply!"])

    nv_client = MultiProviderLLMClient(
        vault=vault,
        memory=None,
        provider_priority=["nvidia"],
        models={"nvidia": "qwen/qwen2.5-72b-instruct"},
        http_post=nvidia_generic_400_post,
    )
    nv_1 = "".join(nv_client.stream_chat("test"))
    assert nv_1 == "Clean reply!"
    assert len(nvidia_calls) == 2
    assert "chat_template_kwargs" in nvidia_calls[0]
    assert "chat_template_kwargs" not in nvidia_calls[1]

    nv_2 = "".join(nv_client.stream_chat("test 2"))
    assert nv_2 == "Clean reply!"
    assert len(nvidia_calls) == 3
    assert "chat_template_kwargs" not in nvidia_calls[2]
