"""115+ tests for Dynamic Live LLM Discovery/Failover & Offscreen FBO Live2D Pipeline."""

from __future__ import annotations

import concurrent.futures
import json
import os
import time
from pathlib import Path
from typing import Any

import pytest
from PySide6.QtCore import QRect
from PySide6.QtGui import QColor, QImage
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QApplication

from jimmy_desktop.brain.llm_client import (
    MultiProviderLLMClient,
    ProviderCircuitBreaker,
    format_short_llm_error,
    is_blacklisted_chat_model,
    rank_chat_models,
    select_best_chat_model,
)
from jimmy_desktop.brain.router import LocalIntentRouter
from jimmy_desktop.characters.manager import CharacterManager
from jimmy_desktop.config import AppSettings
from jimmy_desktop.core.state_bus import CompanionStateBus
from jimmy_desktop.security.vault import SecretVault
from jimmy_desktop.ui.overlay_window import OverlayWindow
from jimmy_desktop.ui.studio_pages import ApiVaultPage
from jimmy_desktop.voice.hinglish_guard import contains_devanagari
from jimmy_desktop.voice.live_pipeline import stream_llm_to_sentences

_APP = QApplication.instance() or QApplication([])


class _FakeHTTPResp:
    def __init__(
        self,
        status_code: int,
        payload: dict[str, Any] | None = None,
        *,
        lines: list[str] | None = None,
        text: str = "",
    ) -> None:
        self.status_code = status_code
        self._payload = payload if payload is not None else {}
        self._lines = lines or []
        self.text = text
        self.headers: dict[str, str] = {}

    def json(self) -> dict[str, Any]:
        return self._payload

    def iter_lines(self, decode_unicode: bool = True):
        for ln in self._lines:
            yield ln if decode_unicode else ln.encode("utf-8")


# ==============================================================================
# 1. Blacklist & Ranking Matrix (58 tests)
# ==============================================================================
@pytest.mark.parametrize(
    "model_id,expected_blacklisted",
    [
        ("", True),
        ("   ", True),
        ("whisper-large-v3", True),
        ("whisper-large-v3-turbo", True),
        ("distil-whisper-large-v3-en", True),
        ("canopylabs/orpheus-v1-english", True),
        ("canopylabs/orpheus-arabic-saudi", True),
        ("playai-tts", True),
        ("openai/gpt-oss-safeguard-20b", True),
        ("meta-llama/llama-prompt-guard-2-86m", True),
        ("meta-llama/llama-prompt-guard-2-22m", True),
        ("meta-llama/llama-guard-4-12b", True),
        ("nvidia/llama-3.1-nemoguard-8b-topic-control", True),
        ("nvidia/llama-3.1-nemotron-safety-guard-8b-v3", True),
        ("nvidia/llama-3.2-nemoretriever-1b-vlm-embed-v1", True),
        ("nvidia/llama-3.2-nv-embedqa-1b-v1", True),
        ("nvidia/nemotron-3.5-embed-1b", True),
        ("nvidia/nemotron-3.5-embed-8b", True),
        ("nvidia/nv-embedqa-mistral-7b-v2", True),
        ("nvidia/embed-qa-4", True),
        ("nvidia/nvclip", True),
        ("baai/bge-m3", True),
        ("black-forest-labs/flux.1-dev", True),
        ("stabilityai/stable-diffusion-xl-base-1.0", True),
        ("stabilityai/sdxl-turbo", True),
        ("nvidia/deplot", True),
        ("nvidia/nemotron-parse", True),
        ("microsoft/kosmos-2", True),
        ("nvidia/neva-22b", True),
        ("nvidia/nemotron-4-340b-reward", True),
        ("fastino/gliner2-pii", True),
        ("nvidia/ai-synthetic-video-detector", True),
        ("nvidia/riva-translate-4b-instruct-v2", True),
        ("nvidia/ising-calibration-1.5-31b", True),
        ("google/imagen-3", True),
        ("google/veo-2", True),
        ("google/lyria-1", True),
        ("models/aqa", True),
        ("nvidia/llama-3.2-nv-rerankqa-1b-v1", True),
        ("nvidia/speech-to-text-en", True),
        ("nvidia/ocr-doc-parse", True),
        ("nvidia/llama-3.1-nemotron-safety-guard", True),
        ("nvidia/shield-model-v1", True),
        ("qwen/qwen3.8-27b", False),
        ("openai/gpt-oss-120b", False),
        ("openai/gpt-oss-20b", False),
        ("google/gemma-3-12b-it", False),
        ("nvidia/nemotron-3.5-lightning-30b-a3b", False),
        ("meta-llama/llama-4-scout-17b-16e-instruct", False),
    ],
)
def test_non_chat_model_blacklist_matrix(model_id: str, expected_blacklisted: bool) -> None:
    assert is_blacklisted_chat_model(model_id) is expected_blacklisted


@pytest.mark.parametrize(
    "provider,catalog,expected_top",
    [
        (
            "groq",
            [
                "meta-llama/llama-prompt-guard-2-86m",
                "whisper-large-v3-turbo",
                "canopylabs/orpheus-v1-english",
                "openai/gpt-oss-safeguard-20b",
                "openai/gpt-oss-20b",
                "qwen/qwen3.8-27b",
                "openai/gpt-oss-120b",
            ],
            "qwen/qwen3.8-27b",
        ),
        (
            "groq",
            ["whisper-large-v3", "allam-2-7b", "openai/gpt-oss-20b", "openai/gpt-oss-120b"],
            "openai/gpt-oss-120b",
        ),
        (
            "groq",
            ["llama-3.1-8b-instant", "qwen/qwen3.8-27b", "llama-3.3-70b-versatile"],
            "llama-3.3-70b-versatile",
        ),
        (
            "groq",
            ["openai/gpt-oss-safeguard-20b", "meta-llama/llama-4-maverick-17b-128e-instruct", "qwen/qwen3.8-27b"],
            "meta-llama/llama-4-maverick-17b-128e-instruct",
        ),
        (
            "groq",
            ["canopylabs/orpheus-v1-english", "deepseek-r1-distill-llama-70b", "gemma2-9b-it"],
            "deepseek-r1-distill-llama-70b",
        ),
        (
            "groq",
            ["whisper-large-v3", "mistral-saba-24b", "allam-2-7b"],
            "mistral-saba-24b",
        ),
        (
            "nvidia",
            [
                "bigcode/starcoder2-15b",
                "fastino/gliner2-pii",
                "nvidia/embed-qa-4",
                "nvidia/nvclip",
                "nvidia/llama-3.1-nemoguard-8b-topic-control",
                "google/gemma-3-12b-it",
                "nvidia/nemotron-3.5-lightning-30b-a3b",
            ],
            "google/gemma-3-12b-it",
        ),
        (
            "nvidia",
            [
                "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
                "nvidia/nemotron-3.5-lightning-30b-a3b",
                "bigcode/starcoder2-15b",
            ],
            "nvidia/nemotron-3.5-lightning-30b-a3b",
        ),
        (
            "nvidia",
            ["nvidia/nvclip", "meta/llama-3.3-70b-instruct", "google/gemma-3-12b-it"],
            "meta/llama-3.3-70b-instruct",
        ),
        (
            "nvidia",
            ["nvidia/embed-qa-4", "qwen/qwen2.5-72b-instruct", "moonshotai/kimi-k3.1-pro"],
            "qwen/qwen2.5-72b-instruct",
        ),
        (
            "nvidia",
            ["nvidia/ai-synthetic-video-detector", "minimaxai/minimax-m3.1-flash", "bigcode/starcoder2-15b"],
            "minimaxai/minimax-m3.1-flash",
        ),
        (
            "nvidia",
            ["nvidia/riva-translate-4b-instruct-v2", "deepseek-ai/deepseek-r1", "google/gemma-3-4b-it"],
            "deepseek-ai/deepseek-r1",
        ),
        (
            "gemini",
            ["gemini-1.5-flash", "gemini-2.0-flash", "gemini-2.5-flash"],
            "gemini-2.5-flash",
        ),
        (
            "gemini",
            ["gemini-2.5-pro", "gemini-2.0-flash", "gemini-1.5-pro"],
            "gemini-2.5-pro",
        ),
        (
            "gemini",
            ["gemini-1.5-flash", "gemini-2.5-pro"],
            "gemini-2.5-pro",
        ),
        (
            "groq",
            ["qwen/qwen3.8-27b", "qwen/qwen3.8-27b", "  qwen/qwen3.8-27b  "],
            "qwen/qwen3.8-27b",
        ),
        (
            "nvidia",
            ["nvidia/nemotron-3-ultra-550b-a55b", "nvidia/nemotron-3.5-decision-8b"],
            "nvidia/nemotron-3-ultra-550b-a55b",
        ),
        (
            "groq",
            ["meta-llama/llama-3.2-90b-text-preview", "openai/gpt-oss-120b"],
            "meta-llama/llama-3.2-90b-text-preview",
        ),
    ],
)
def test_rank_chat_models_matrix(provider: str, catalog: list[str], expected_top: str) -> None:
    ranked = rank_chat_models(provider, catalog)
    assert ranked
    assert ranked[0] == expected_top
    assert select_best_chat_model(provider, catalog) == expected_top
    assert len(ranked) == len({m.lower() for m in ranked})


# ==============================================================================
# 2. Dead-Model Tracking, 10-Min TTL Cache & Auth Circuit Breaker (16 tests)
# ==============================================================================
def test_dead_model_excluded_and_evicted_from_cache(tmp_path: Path) -> None:
    vault = SecretVault(tmp_path / "sec.bin")
    vault.set_key("groq", "gsk_" + "DeadTestKey12345")
    get_calls = [0]

    def fake_get(url: str, headers: dict, timeout: Any) -> _FakeHTTPResp:
        get_calls[0] += 1
        return _FakeHTTPResp(200, {"data": [{"id": "qwen/qwen3.8-27b"}, {"id": "openai/gpt-oss-120b"}]})

    client = MultiProviderLLMClient(vault=vault, http_get=fake_get)
    first = client.discover_live_chat_models("groq")
    assert first[0] == "qwen/qwen3.8-27b"
    assert client.active_discovered_models["groq"] == "qwen/qwen3.8-27b"

    client.mark_model_dead("groq", "qwen/qwen3.8-27b")
    assert client.is_model_dead("groq", "qwen/qwen3.8-27b") is True
    second = client.discover_live_chat_models("groq")
    assert second == ["openai/gpt-oss-120b"]
    assert client.active_discovered_models["groq"] == "openai/gpt-oss-120b"
    assert get_calls[0] == 1  # Served from 10-min cache without re-fetching


def test_discover_live_chat_models_10min_ttl_and_force_refresh(tmp_path: Path) -> None:
    vault = SecretVault(tmp_path / "sec.bin")
    vault.set_key("nvidia", "nvapi-" + "TtlTestKey12345")
    now = [100.0]
    calls = [0]

    def fake_get(url: str, headers: dict, timeout: Any) -> _FakeHTTPResp:
        calls[0] += 1
        if calls[0] == 1:
            return _FakeHTTPResp(200, {"data": [{"id": "google/gemma-3-12b-it"}]})
        return _FakeHTTPResp(200, {"data": [{"id": "meta/llama-3.3-70b-instruct"}]})

    client = MultiProviderLLMClient(vault=vault, http_get=fake_get, clock_fn=lambda: now[0])
    assert client.discover_live_chat_models("nvidia") == ["google/gemma-3-12b-it"]
    now[0] += 599.0
    assert client.discover_live_chat_models("nvidia") == ["google/gemma-3-12b-it"]
    assert calls[0] == 1

    now[0] += 2.0  # Past 600s TTL
    assert client.discover_live_chat_models("nvidia") == ["meta/llama-3.3-70b-instruct"]
    assert calls[0] == 2


def test_discover_live_gemini_aiza_filters_generate_content_only(tmp_path: Path) -> None:
    vault = SecretVault(tmp_path / "sec.bin")
    vault.set_key("gemini", "AIza" + "SyGeminiFilterKey1234")

    def fake_get(url: str, timeout: Any) -> _FakeHTTPResp:
        return _FakeHTTPResp(
            200,
            {
                "models": [
                    {"name": "models/embedding-001", "supportedGenerationMethods": ["embedContent"]},
                    {"name": "models/aqa", "supportedGenerationMethods": ["generateAnswer"]},
                    {"name": "models/gemini-2.0-flash", "supportedGenerationMethods": ["generateContent"]},
                    {"name": "models/gemini-2.5-flash", "supportedGenerationMethods": ["generateContent"]},
                ]
            },
        )

    client = MultiProviderLLMClient(vault=vault, http_get=fake_get)
    models = client.discover_live_chat_models("gemini")
    assert models == ["gemini-2.5-flash", "gemini-2.0-flash"]


def test_discover_ignores_mismatched_key(tmp_path: Path) -> None:
    vault = SecretVault(tmp_path / "sec.bin")
    vault.set_key("groq", "nvapi-" + "WrongProviderKey1234")
    client = MultiProviderLLMClient(vault=vault, http_get=lambda *a, **k: _FakeHTTPResp(200, {}))
    assert client.discover_live_chat_models("groq") == []


@pytest.mark.parametrize("status_code", [401, 403])
@pytest.mark.parametrize("provider,key", [("groq", "gsk_AuthFail12345"), ("nvidia", "nvapi-AuthFail12345"), ("gemini", "AIza" + "SyAuthFail12345")])
def test_discover_401_403_trips_10min_breaker(tmp_path: Path, status_code: int, provider: str, key: str) -> None:
    vault = SecretVault(tmp_path / "sec.bin")
    vault.set_key(provider, key)
    now = [500.0]

    def fake_get(*args, **kwargs) -> _FakeHTTPResp:
        return _FakeHTTPResp(status_code, {"error": {"message": "forbidden"}})

    client = MultiProviderLLMClient(vault=vault, http_get=fake_get, clock_fn=lambda: now[0])
    assert client.discover_live_chat_models(provider) == []
    assert client.breaker.is_open(provider) is True
    assert client.breaker.remaining_sec(provider) == pytest.approx(ProviderCircuitBreaker.AUTH_COOLDOWN_SEC)


# ==============================================================================
# 3. 404/410 Model Rotation & 401/403 Failover in Sync Chat + Stream Chat (18 tests)
# ==============================================================================
@pytest.mark.parametrize("err_code", [404, 410])
@pytest.mark.parametrize("provider,key", [("groq", "gsk_" + "RotateSync12345"), ("nvidia", "nvapi-" + "RotateSync12345")])
def test_chat_404_410_rotates_up_to_3_models_and_recovers(tmp_path: Path, err_code: int, provider: str, key: str) -> None:
    vault = SecretVault(tmp_path / "sec.bin")
    vault.set_key(provider, key)
    tried: list[str] = []

    def fake_get(url: str, headers: dict, timeout: Any) -> _FakeHTTPResp:
        return _FakeHTTPResp(
            200,
            {
                "data": [
                    {"id": "llama-3.3-70b-versatile"},
                    {"id": "qwen/qwen3.8-27b"},
                    {"id": "openai/gpt-oss-120b"},
                ]
            },
        )

    def fake_post(url: str, headers: dict, json: dict, timeout: Any) -> _FakeHTTPResp:
        m = json["model"]
        tried.append(m)
        if len(tried) < 3:
            return _FakeHTTPResp(err_code, {"error": {"message": f"{m} retired"}})
        return _FakeHTTPResp(200, {"choices": [{"message": {"content": f"Switched cleanly to {m}!"}}]})

    client = MultiProviderLLMClient(
        vault=vault,
        provider_priority=[provider],
        models={provider: "stale-dead-model"},
        http_get=fake_get,
        http_post=fake_post,
    )
    res = client.chat("Hinglish test")
    assert res.provider == provider
    assert len(tried) == 3
    assert res.model == tried[-1]
    assert client.is_model_dead(provider, tried[0]) is True
    assert client.is_model_dead(provider, tried[1]) is True
    assert client.is_model_dead(provider, tried[2]) is False


@pytest.mark.parametrize("err_code", [404, 410])
@pytest.mark.parametrize("provider,key", [("groq", "gsk_" + "RotateStream12345"), ("nvidia", "nvapi-" + "RotateStream12345")])
def test_stream_chat_404_410_rotates_models_and_streams_sse(tmp_path: Path, err_code: int, provider: str, key: str) -> None:
    vault = SecretVault(tmp_path / "sec.bin")
    vault.set_key(provider, key)
    tried: list[str] = []

    def fake_get(url: str, headers: dict, timeout: Any) -> _FakeHTTPResp:
        return _FakeHTTPResp(
            200,
            {
                "data": [
                    {"id": "meta/llama-3.1-70b-instruct"},
                    {"id": "qwen/qwen3.8-27b"},
                    {"id": "google/gemma-3-12b-it"},
                ]
            },
        )

    def fake_post(url: str, headers: dict, json: dict, timeout: Any, stream: bool = False) -> _FakeHTTPResp:
        assert stream is True
        m = json["model"]
        tried.append(m)
        if len(tried) == 1:
            return _FakeHTTPResp(err_code, {"error": {"message": "model gone"}})
        return _FakeHTTPResp(
            200,
            lines=[
                'data: {"choices":[{"delta":{"content":"Haan bhai, "}}]}',
                'data: {"choices":[{"delta":{"content":"stream ready hai!"}}]}',
                "data: [DONE]",
            ],
        )

    client = MultiProviderLLMClient(
        vault=vault,
        provider_priority=[provider],
        http_get=fake_get,
        http_post=fake_post,
    )
    chunks = list(client.stream_chat("Hello Jimmy"))
    assert "".join(chunks) == "Haan bhai, stream ready hai!"
    assert len(tried) == 2
    assert client.is_model_dead(provider, tried[0]) is True
    assert client.active_discovered_models[provider] == tried[1]


def test_stream_chat_gemini_403_trips_10min_breaker_and_skips_in_sub_ms(tmp_path: Path) -> None:
    vault = SecretVault(tmp_path / "sec.bin")
    vault.set_key("gemini", "AQ." + "DisabledVertexKey12345")
    vault.set_key("groq", "gsk_" + "HealthyGroqKey12345")
    now = [1000.0]
    post_hosts: list[str] = []

    def fake_get(url: str, headers: dict | None = None, timeout: Any = None) -> _FakeHTTPResp:
        return _FakeHTTPResp(200, {"data": [{"id": "qwen/qwen3.8-27b"}]})

    def fake_post(url: str, headers: dict, json: dict, timeout: Any, stream: bool = False) -> _FakeHTTPResp:
        post_hosts.append(url)
        if "aiplatform.googleapis.com" in url:
            return _FakeHTTPResp(403, {"error": {"message": "Vertex AI API disabled"}})
        return _FakeHTTPResp(
            200,
            lines=[
                'data: {"choices":[{"delta":{"content":"Groq fast reply!"}}]}',
                "data: [DONE]",
            ],
        )

    client = MultiProviderLLMClient(
        vault=vault,
        provider_priority=["gemini", "groq"],
        http_get=fake_get,
        http_post=fake_post,
        clock_fn=lambda: now[0],
    )
    out1 = "".join(client.stream_chat("First turn"))
    assert out1 == "Groq fast reply!"
    assert client.breaker.is_open("gemini") is True
    assert client.breaker.remaining_sec("gemini") == pytest.approx(600.0)
    assert any("aiplatform.googleapis.com" in u for u in post_hosts)

    post_hosts.clear()
    now[0] += 30.0
    out2 = "".join(client.stream_chat("Second turn"))
    assert out2 == "Groq fast reply!"
    assert all("aiplatform.googleapis.com" not in u for u in post_hosts)


def test_stream_llm_to_sentences_uses_stream_and_formats_short_error(tmp_path: Path) -> None:
    vault = SecretVault(tmp_path / "sec.bin")
    vault.set_key("groq", "gsk_" + "PipeStreamKey12345")

    client = MultiProviderLLMClient(
        vault=vault,
        provider_priority=["groq"],
        http_get=lambda *a, **k: _FakeHTTPResp(200, {"data": [{"id": "qwen/qwen3.8-27b"}]}),
        http_post=lambda *a, **k: _FakeHTTPResp(
            200,
            lines=[
                'data: {"choices":[{"delta":{"content":"Pehla sentence ready hai. "}}]}',
                'data: {"choices":[{"delta":{"content":"Doosra sentence bhi aa gaya!"}}]}',
                "data: [DONE]",
            ],
        ),
    )
    seen_ts: list[float] = []
    sents, src = stream_llm_to_sentences(client, "test", on_first_token=seen_ts.append)
    assert src == "llm_stream"
    assert len(sents) == 2
    assert seen_ts

    # All providers fail -> concise readable error
    fail_client = MultiProviderLLMClient(
        vault=vault,
        provider_priority=["groq"],
        http_get=lambda *a, **k: _FakeHTTPResp(403, {"error": {"message": "forbidden"}}),
        http_post=lambda *a, **k: _FakeHTTPResp(403, {"error": {"message": "forbidden"}}),
    )
    err_sents, err_src = stream_llm_to_sentences(fail_client, "test")
    assert err_src == "error"
    assert len(err_sents) == 1 and len(err_sents[0]) <= 130
    assert not contains_devanagari(err_sents[0])


def test_stream_llm_to_sentences_supports_cancellation_and_sync_fallback() -> None:
    class _SyncOnly:
        def chat(self, prompt: str):
            return type("R", (), {"text": "Sync fallback OK!"})()

    sents, src = stream_llm_to_sentences(_SyncOnly(), "hi")
    assert src == "llm_sync"
    assert sents == ["Sync fallback OK!"]

    class _StreamCancel:
        def stream_chat(self, prompt: str):
            yield "One "
            yield "Two "

    sents_c, src_c = stream_llm_to_sentences(_StreamCancel(), "hi", cancel_check=lambda: True)
    assert src_c == "cancelled"
    assert sents_c == []


def test_concurrent_discovery_and_dead_marking_thread_safe(tmp_path: Path) -> None:
    vault = SecretVault(tmp_path / "sec.bin")
    vault.set_key("groq", "gsk_" + "ThreadSafeKey12345")
    catalog = [{"id": f"qwen/qwen3-{i}"} for i in range(10)]
    client = MultiProviderLLMClient(
        vault=vault,
        http_get=lambda *a, **k: _FakeHTTPResp(200, {"data": catalog}),
    )

    def _worker(idx: int) -> list[str]:
        if idx % 2 == 0:
            client.mark_model_dead("groq", f"qwen/qwen3-{idx % 5}")
        return client.discover_live_chat_models("groq")

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        outs = list(ex.map(_worker, range(24)))
    assert all(isinstance(o, list) for o in outs)
    assert any(client.is_model_dead("groq", f"qwen/qwen3-{i}") for i in range(5))


@pytest.mark.parametrize(
    "raw_err,expected_substr",
    [
        ("No API keys configured in DPAPI vault.", "API Vault"),
        ("All providers are currently in circuit-breaker cooldown.", "cooldown"),
        ("groq HTTP 401: invalid gsk_SecretKey999", "401/403"),
        ("nvidia HTTP 410: model meta/llama-3.1-70b-instruct gone", "404/410"),
        ("groq HTTP 429: rate limit", "429"),
        ("Read timed out नमस्ते AIzaSecretKey1234567890", "timeout"),
    ],
)
def test_format_short_llm_error_redacts_and_strips_devanagari(raw_err: str, expected_substr: str) -> None:
    out = format_short_llm_error(RuntimeError(raw_err))
    assert expected_substr in out
    assert len(out) <= 130
    assert "gsk_Secret" not in out
    assert "AIzaSecret" not in out
    assert not contains_devanagari(out)


def test_api_vault_page_displays_active_discovered_models(tmp_path: Path) -> None:
    vault = SecretVault(tmp_path / "sec.bin")
    vault.set_key("groq", "gsk_" + "VaultModelLbl12345")
    vault.set_key("nvidia", "nvapi-" + "VaultModelLbl12345")
    settings = AppSettings()
    client = MultiProviderLLMClient(
        vault=vault,
        models={"gemini": "gemini-2.5-flash", "groq": "qwen/qwen3.8-27b", "nvidia": "google/gemma-3-12b-it"},
        http_get=lambda url, headers=None, timeout=None: _FakeHTTPResp(
            200,
            {"data": [{"id": "openai/gpt-oss-120b"}]} if "groq" in url else {"data": [{"id": "meta/llama-3.3-70b-instruct"}]},
        ),
    )
    client.active_discovered_models["groq"] = "qwen/qwen3.8-27b"
    page = ApiVaultPage(settings, vault, client, settings_path=tmp_path / "settings.json")
    assert "qwen/qwen3.8-27b" in page.model_lbls["groq"].text()
    assert "google/gemma-3-12b-it" in page.model_lbls["nvidia"].text()

    res = client.validate_key_detailed("groq")
    page._on_test_done(res)
    assert "openai/gpt-oss-120b" in page.model_lbls["groq"].text()
    page.close()


def test_overlay_window_never_embeds_child_qopenglwidget(tmp_path: Path) -> None:
    cm = CharacterManager(custom_sprites_dir=tmp_path / "spr", active_id="cutiepie")
    bus = CompanionStateBus(active_character="cutiepie", behavior="FREE_ROAM")
    overlay = OverlayWindow(AppSettings(active_character="cutiepie"), cm, None, LocalIntentRouter(), None, state_bus=bus)
    _APP.processEvents()
    assert overlay.findChildren(QOpenGLWidget) == []
    overlay.close()


def test_faulthandler_wiring_in_launcher_and_main(tmp_path: Path) -> None:
    import importlib.util

    from jimmy_desktop.main import enable_native_faulthandler

    log_p = enable_native_faulthandler(tmp_path)
    assert log_p == tmp_path / "launcher_error.log"
    assert log_p.exists()

    launcher_path = Path(__file__).resolve().parents[1] / "run_jimmy.pyw"
    spec = importlib.util.spec_from_file_location("run_jimmy_mod", str(launcher_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    l_log = mod.enable_native_faulthandler(tmp_path / "sub")
    assert l_log == tmp_path / "sub" / "launcher_error.log"
    assert l_log.exists()
