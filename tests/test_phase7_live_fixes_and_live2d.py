"""Phase 7 tests (surviving core): LazyStudioPage, Groq/Failover sanitization, Gemini 403 hints, & API Vault priority."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from PySide6.QtWidgets import QApplication, QLabel

from jimmy_desktop.brain.llm_client import (
    MultiProviderLLMClient,
    _fix_hint_for_status,
    is_blacklisted_chat_model,
    select_best_groq_model,
)
from jimmy_desktop.config import AppSettings, load_settings
from jimmy_desktop.security.vault import SecretVault
from jimmy_desktop.ui.studio_pages import ApiVaultPage
from jimmy_desktop.ui.studio_widgets import LazyStudioPage

_APP = QApplication.instance() or QApplication([])


class _FakeHTTPResp:
    def __init__(self, status_code: int, payload: dict[str, Any] | None = None) -> None:
        self.status_code = status_code
        self._payload = payload or {}
        self.headers: dict[str, str] = {}

    def json(self) -> dict[str, Any]:
        return self._payload


def test_lazy_studio_page_ensure_loaded_alias_and_idempotent() -> None:
    calls = [0]

    def _build():
        calls[0] += 1
        return QLabel("inner")

    page = LazyStudioPage("miaVoiceInterface", _build)
    assert page.is_built is False
    w1 = page.ensure_loaded()
    w2 = page.ensure_built()
    assert w1 is w2
    assert page.is_built is True
    assert calls[0] == 1
    page.release_resources()


@pytest.mark.parametrize(
    "model_id,expected_blacklisted",
    [
        ("openai/gpt-oss-safeguard-20b", True),
        ("meta-llama/llama-guard-4-12b", True),
        ("whisper-large-v3-turbo", True),
        ("playai-tts", True),
        ("llama-3.3-70b-versatile", False),
        ("llama-3.1-8b-instant", False),
        ("gemma2-9b-it", False),
        ("mixtral-8x7b-32768", False),
        ("qwen-qwq-32b", False),
    ],
)
def test_groq_model_blacklist_parametrized(model_id: str, expected_blacklisted: bool) -> None:
    assert is_blacklisted_chat_model(model_id) is expected_blacklisted


@pytest.mark.parametrize(
    "models,expected",
    [
        (
            ["openai/gpt-oss-safeguard-20b", "whisper-large-v3-turbo", "llama-3.1-8b-instant", "llama-3.3-70b-versatile"],
            "llama-3.3-70b-versatile",
        ),
        (
            ["openai/gpt-oss-safeguard-20b", "meta-llama/llama-guard-4-12b", "llama-3.1-8b-instant"],
            "llama-3.1-8b-instant",
        ),
        (
            ["openai/gpt-oss-safeguard-20b", "playai-tts", "mixtral-8x7b-32768"],
            "mixtral-8x7b-32768",
        ),
        (
            ["openai/gpt-oss-safeguard-20b", "whisper-large-v3-turbo", "meta-llama/llama-guard-4-12b"],
            "llama-3.3-70b-versatile",
        ),
    ],
)
def test_select_best_groq_model_rejects_safeguard_and_prefers_llama(models: list[str], expected: str) -> None:
    picked = select_best_groq_model(models)
    assert picked == expected
    assert "safeguard" not in picked.lower()


def test_stale_safeguard_model_sanitized_in_settings_and_llm_client(tmp_path: Path) -> None:
    cfg = AppSettings(
        provider_models={
            "gemini": "gemini-2.5-flash",
            "groq": "openai/gpt-oss-safeguard-20b",
            "nvidia": "meta/llama-3.1-70b-instruct",
        }
    )
    cfg.clamp()
    assert cfg.provider_models["groq"] == "llama-3.3-70b-versatile"

    vault = SecretVault(tmp_path / "sec.bin")
    vault.set_key("groq", "gsk_" + "LiveSanitizeKey12345")
    used_models: list[str] = []

    def fake_post(url: str, headers: dict, json: dict, timeout: Any) -> _FakeHTTPResp:
        used_models.append(str(json.get("model")))
        return _FakeHTTPResp(200, {"choices": [{"message": {"content": "Hello Master!"}}]})

    client = MultiProviderLLMClient(
        vault=vault,
        models={"groq": "openai/gpt-oss-safeguard-20b"},
        http_post=fake_post,
    )
    res = client.chat("hi")
    assert res.provider == "groq"
    assert used_models == ["llama-3.3-70b-versatile"]
    assert res.model == "llama-3.3-70b-versatile"


@pytest.mark.parametrize("fail_code", [401, 403, 404, 429])
def test_live_failover_skips_failing_gemini_to_groq_and_opens_breaker(tmp_path: Path, fail_code: int) -> None:
    vault = SecretVault(tmp_path / "sec.bin")
    vault.set_key("gemini", "AQ." + "DisabledVertexKey99999")
    vault.set_key("groq", "gsk_" + "HealthyGroqKey99999")
    vault.set_key("nvidia", "nvapi-" + "HealthyNvidiaKey99999")

    seen_urls: list[str] = []
    now = [100.0]

    def fake_post(url: str, headers: dict, json: dict, timeout: Any) -> _FakeHTTPResp:
        seen_urls.append(url)
        if "aiplatform.googleapis.com" in url:
            return _FakeHTTPResp(fail_code, {"error": {"message": f"Denied {fail_code}"}})
        return _FakeHTTPResp(200, {"choices": [{"message": {"content": "Groq replied fast!"}}]})

    client = MultiProviderLLMClient(
        vault=vault,
        provider_priority=["gemini", "groq", "nvidia"],
        http_post=fake_post,
        clock_fn=lambda: now[0],
    )
    r1 = client.chat("kaise ho")
    assert r1.provider == "groq"
    assert r1.used_failover is True
    assert client.breaker.is_open("gemini") is True

    # Subsequent chat skips Gemini completely (zero requests to Google!)
    seen_urls.clear()
    r2 = client.chat("second message")
    assert r2.provider == "groq"
    assert r2.used_failover is False
    assert all("googleapis.com" not in u for u in seen_urls)


def test_gemini_403_actionable_fix_hint_vertex_and_aistudio() -> None:
    h_vertex = _fix_hint_for_status(
        "gemini",
        403,
        endpoint="https://aiplatform.googleapis.com/v1/publishers/google/models/gemini-2.5-flash:generateContent",
    )
    assert "403" in h_vertex
    assert "AIza" in h_vertex or "aistudio" in h_vertex.lower()
    assert "Groq" in h_vertex

    h_studio = _fix_hint_for_status(
        "gemini",
        403,
        endpoint="https://generativelanguage.googleapis.com/v1beta/models",
    )
    assert "403" in h_studio
    assert "aistudio" in h_studio.lower()


def test_api_vault_move_up_down_persists_and_updates_live_client_priority(tmp_path: Path) -> None:
    settings_path = tmp_path / "settings.json"
    settings = AppSettings(provider_priority=["gemini", "groq", "nvidia"])
    vault = SecretVault(tmp_path / "sec.bin")
    llm = MultiProviderLLMClient(vault=vault, provider_priority=list(settings.provider_priority))
    page = ApiVaultPage(settings, vault, llm, settings_path=settings_path)

    page.prio_list.setCurrentRow(1)
    page._move_prio(-1)
    assert settings.provider_priority == ["groq", "gemini", "nvidia"]
    assert llm.provider_priority == ["groq", "gemini", "nvidia"]

    reloaded = load_settings(settings_path)
    assert reloaded.provider_priority == ["groq", "gemini", "nvidia"]

    page.prio_list.setCurrentRow(0)
    page._move_prio(1)
    assert settings.provider_priority == ["gemini", "groq", "nvidia"]
    assert llm.provider_priority == ["gemini", "groq", "nvidia"]
    assert load_settings(settings_path).provider_priority == ["gemini", "groq", "nvidia"]

    llm.breaker.record_failure("gemini")
    assert llm.breaker.is_open("gemini") is True
    page.inputs["gemini"].setText("AIza" + "FreshKey123456789")
    page._save_key("gemini")
    assert llm.breaker.is_open("gemini") is False
    page.close()
