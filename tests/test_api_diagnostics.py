"""15+ tests for Fixed Groq (/openai/v1/models), Gemini (AIza & AQ.), NVIDIA NIM validators & error diagnostics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from jimmy_desktop.brain.llm_client import MultiProviderLLMClient, select_best_groq_model
from jimmy_desktop.security.vault import SecretVault


class _Resp:
    def __init__(self, code: int, payload: dict[str, Any], text: str = "") -> None:
        self.status_code = code
        self._payload = payload
        self.text = text

    def json(self) -> dict[str, Any]:
        return self._payload


def test_groq_validator_uses_exact_openai_v1_models_url(tmp_path: Path) -> None:
    vault = SecretVault(tmp_path / "secrets.bin")
    vault.set_key("groq", "gsk_TestGroq99999")
    seen: dict[str, Any] = {}

    def fake_get(url: str, headers: dict, timeout: float) -> _Resp:
        seen["url"] = url
        seen["auth"] = headers.get("Authorization")
        return _Resp(200, {"data": [{"id": "llama-3.1-8b-instant"}, {"id": "llama-3.3-70b-versatile"}]})

    client = MultiProviderLLMClient(vault=vault, http_get=fake_get)
    res = client.validate_key_detailed("groq")
    assert res.ok is True
    assert seen["url"] == "https://api.groq.com/openai/v1/models"
    assert seen["auth"] == "Bearer gsk_TestGroq99999"
    assert res.selected_model == "llama-3.3-70b-versatile"


def test_gemini_aiza_uses_ai_studio_models_query_param(tmp_path: Path) -> None:
    vault = SecretVault(tmp_path / "secrets.bin")
    vault.set_key("gemini", "AIza" + "SyTestDeveloperKey123")
    seen: dict[str, str] = {}

    def fake_get(url: str, timeout: float) -> _Resp:
        seen["url"] = url
        return _Resp(200, {"models": [{"name": "models/gemini-2.5-flash"}]})

    client = MultiProviderLLMClient(vault=vault, http_get=fake_get)
    res = client.validate_key_detailed("gemini")
    assert res.ok is True
    assert res.key_kind == "ai_studio_aiza"
    assert seen["url"] == "https://generativelanguage.googleapis.com/v1beta/models?key=AIzaSyTestDeveloperKey123"


def test_gemini_aq_uses_vertex_ai_express_endpoint(tmp_path: Path) -> None:
    vault = SecretVault(tmp_path / "secrets.bin")
    vault.set_key("gemini", "AQ." + "Ab8RN6VertexExpressKey123")
    seen: dict[str, Any] = {}

    def fake_post(url: str, headers: dict, json: dict, timeout: float) -> _Resp:
        seen["url"] = url
        seen["json"] = json
        return _Resp(200, {"candidates": [{"content": {"parts": [{"text": "hi"}]}}]})

    client = MultiProviderLLMClient(vault=vault, http_post=fake_post)
    res = client.validate_key_detailed("gemini")
    assert res.ok is True
    assert res.key_kind == "vertex_express_aq"
    assert seen["url"].startswith("https://aiplatform.googleapis.com/v1/publishers/google/models/")
    assert "?key=AQ.Ab8RN6Vertex" in seen["url"]


def test_nvidia_nim_uses_exact_models_url(tmp_path: Path) -> None:
    vault = SecretVault(tmp_path / "secrets.bin")
    vault.set_key("nvidia", "nvapi-" + "TestNvidiaKey12345")
    seen: dict[str, str] = {}

    def fake_get(url: str, headers: dict, timeout: float) -> _Resp:
        seen["url"] = url
        seen["auth"] = headers["Authorization"]
        return _Resp(200, {"data": [{"id": "meta/llama-3.1-70b-instruct"}]})

    client = MultiProviderLLMClient(vault=vault, http_get=fake_get)
    res = client.validate_key_detailed("nvidia")
    assert res.ok is True
    assert seen["url"] == "https://integrate.api.nvidia.com/v1/models"
    assert seen["auth"] == "Bearer nvapi-TestNvidiaKey12345"


@pytest.mark.parametrize("status_code", [401, 403, 404, 429])
@pytest.mark.parametrize("provider,key", [("groq", "gsk_BadKey12345"), ("gemini", "AIzaBadKey12345"), ("nvidia", "nvapi-BadKey12345")])
def test_error_diagnostics_and_zero_key_leak(tmp_path: Path, provider: str, key: str, status_code: int) -> None:
    vault = SecretVault(tmp_path / "secrets.bin")
    vault.set_key(provider, key)

    def fake_get(*args, **kwargs) -> _Resp:
        return _Resp(status_code, {"error": {"message": f"Rejected {key}"}})

    client = MultiProviderLLMClient(vault=vault, http_get=fake_get)
    res = client.validate_key_detailed(provider)
    assert res.ok is False
    assert res.status_code == status_code
    assert f"HTTP {status_code}" in res.diagnostic
    assert "Fix:" in res.diagnostic
    assert key not in res.diagnostic


def test_timeout_diagnostic_never_leaks_key(tmp_path: Path) -> None:
    vault = SecretVault(tmp_path / "secrets.bin")
    vault.set_key("groq", "gsk_" + "TimeoutSecret12345")

    def fake_get(*args, **kwargs):
        raise TimeoutError("timed out with gsk_TimeoutSecre")

    client = MultiProviderLLMClient(vault=vault, http_get=fake_get)
    res = client.validate_key_detailed("groq")
    assert res.ok is False
    assert "gsk_" + "TimeoutSecret12345" not in res.diagnostic


def test_select_best_groq_model_priority() -> None:
    assert select_best_groq_model(["llama-3.1-8b-instant", "llama-3.3-70b-versatile"]) == "llama-3.3-70b-versatile"
    assert select_best_groq_model(["llama-3.1-8b-instant"]) == "llama-3.1-8b-instant"
