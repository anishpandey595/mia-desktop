"""20+ tests for DPAPI SecretVault, Gemini->Groq->NVIDIA failover, and secret-free exports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from jimmy_desktop.brain.llm_client import LLMFailoverError, MultiProviderLLMClient, scrub_api_secrets
from jimmy_desktop.brain.memory import LongTermMemory
from jimmy_desktop.config import AppSettings, export_settings, save_settings
from jimmy_desktop.security.vault import SecretVault, VaultError, mask_key
from jimmy_desktop.voice.hinglish_guard import contains_devanagari


class _Resp:
    def __init__(self, code: int, payload: dict[str, Any]) -> None:
        self.status_code = code
        self._payload = payload

    def json(self) -> dict[str, Any]:
        return self._payload


@pytest.mark.parametrize("provider", ["gemini", "groq", "nvidia"])
def test_dpapi_vault_roundtrip_and_zero_plaintext(tmp_path: Path, provider: str) -> None:
    sec_path = tmp_path / "secrets.bin"
    vault = SecretVault(secrets_path=sec_path)
    secret = f"secret-{provider}-ABC123456"
    vault.set_key(provider, secret)
    assert vault.get_key(provider) == secret
    assert secret.encode("utf-8") not in sec_path.read_bytes()
    assert vault.delete_key(provider) is True
    assert vault.get_key(provider) is None


def test_dpapi_corrupt_vault_recovery(tmp_path: Path) -> None:
    sec_path = tmp_path / "secrets.bin"
    sec_path.write_bytes(b"corrupted-random-bytes")
    vault = SecretVault(secrets_path=sec_path)
    assert vault.get_key_safe("gemini") is None
    with pytest.raises(VaultError):
        vault.get_key("gemini")
    # Explicit set recovers cleanly
    vault.set_key("gemini", "AIza" + "RecoveredKey12345")
    assert vault.get_key("gemini") == "AIza" + "RecoveredKey12345"


@pytest.mark.parametrize("fail_code", [429, 500, 503])
def test_failover_gemini_to_groq_to_nvidia(tmp_path: Path, fail_code: int) -> None:
    vault = SecretVault(secrets_path=tmp_path / "secrets.bin")
    vault.set_key("gemini", "AIzaGem12345")
    vault.set_key("groq", "gsk_Groq12345")
    vault.set_key("nvidia", "nvapi-Nvid12345")

    def post_fn(url: str, headers: dict, json: dict, timeout: float) -> _Resp:
        if "googleapis" in url:
            return _Resp(fail_code, {})
        if "groq.com" in url:
            raise TimeoutError("Groq timed out")
        return _Resp(200, {"choices": [{"message": {"content": "NVIDIA NIM se नमस्ते!"}}]})

    client = MultiProviderLLMClient(vault=vault, http_post=post_fn)
    res = client.chat("Kaise ho?")
    assert res.provider == "nvidia"
    assert res.used_failover is True
    assert not contains_devanagari(res.text)


def test_failover_gemini_to_groq_success(tmp_path: Path) -> None:
    vault = SecretVault(secrets_path=tmp_path / "secrets.bin")
    vault.set_key("gemini", "AIzaGem12345")
    vault.set_key("groq", "gsk_Groq12345")

    def post_fn(url: str, headers: dict, json: dict, timeout: float) -> _Resp:
        if "googleapis" in url:
            return _Resp(429, {})
        return _Resp(200, {"choices": [{"message": {"content": "Groq ready hai bhai!"}}]})

    client = MultiProviderLLMClient(vault=vault, http_post=post_fn)
    res = client.chat("Hi")
    assert res.provider == "groq"
    assert res.used_failover is True


def test_all_providers_fail_raises_and_scrubs_keys(tmp_path: Path) -> None:
    vault = SecretVault(secrets_path=tmp_path / "secrets.bin")
    vault.set_key("gemini", "AIza" + "SecretToken99999")
    client = MultiProviderLLMClient(vault=vault, http_post=lambda *a, **kw: _Resp(500, {}))
    with pytest.raises(LLMFailoverError) as ei:
        client.chat("Hello")
    assert "AIza" + "SecretToken99999" not in str(ei.value)


def test_export_settings_never_contains_plaintext_keys(tmp_path: Path) -> None:
    s = AppSettings()
    exported = export_settings(
        s,
        extra={
            "api_keys": {"gemini": "AIza" + "ShouldBeStripped"},
            "gemini_key": "AIzaStrip2",
            "custom_api_key": "gsk_Strip3",
        },
    )
    dump = json.dumps(exported)
    assert "AIza" + "ShouldBeStripped" not in dump
    assert "AIzaStrip2" not in dump
    assert "gsk_Strip3" not in dump

    cfg_path = tmp_path / "settings.json"
    save_settings(s, cfg_path)
    assert cfg_path.exists()


def test_memory_store_and_mask_key(tmp_path: Path) -> None:
    mem = LongTermMemory(tmp_path / "memory.sqlite", memory_dir=tmp_path / "mem", use_thread_pool=False)
    try:
        mem.record_turn("cutiepie", "fact", "नमस्ते मिया", extract_facts=False)
        assert mem.turn_count("cutiepie") == 1
        hits = mem.fts_search("cutiepie", "namaste", limit=5)
        assert all(not contains_devanagari(txt) for _r, txt in hits)
    finally:
        mem.close()
    assert mask_key("AIza1234567890WXYZ") == "AIza...WXYZ"
    assert scrub_api_secrets("err gsk_1234567890") == "err [REDACTED_KEY]"


@pytest.mark.parametrize("bad_prov", ["openai", "anthropic", "", "unknown"])
def test_vault_rejects_unsupported_providers(tmp_path: Path, bad_prov: str) -> None:
    vault = SecretVault(secrets_path=tmp_path / "secrets.bin")
    with pytest.raises(VaultError):
        vault.set_key(bad_prov, "sk-123456")


def test_vault_rejects_empty_key_and_delete_missing(tmp_path: Path) -> None:
    vault = SecretVault(secrets_path=tmp_path / "secrets.bin")
    with pytest.raises(VaultError):
        vault.set_key("gemini", "   ")
    assert vault.delete_key("gemini") is False


def test_vault_status_and_priority_order(tmp_path: Path) -> None:
    vault = SecretVault(secrets_path=tmp_path / "secrets.bin")
    vault.set_key("nvidia", "nvapi-TestKey99999")
    vault.set_key("groq", "gsk_TestKey88888")
    status = vault.list_status()
    assert status["gemini"]["configured"] is False
    assert status["groq"]["configured"] is True
    assert status["nvidia"]["masked"] == "nvap...9999"
    assert vault.ordered_available_providers(["gemini", "nvidia", "groq"]) == ["nvidia", "groq"]


def test_client_test_key_and_nested_export_stripping(tmp_path: Path) -> None:
    vault = SecretVault(secrets_path=tmp_path / "secrets.bin")
    vault.set_key("groq", "gsk_Valid12345")
    client = MultiProviderLLMClient(
        vault=vault,
        http_get=lambda *a, **kw: _Resp(200, {"data": [{"id": "llama-3.3-70b-versatile"}]}),
    )
    ok, msg = client.test_key("groq")
    assert ok is True
    assert "verified" in msg.lower()
    ok_missing, _ = client.test_key("gemini")
    assert ok_missing is False

    nested = export_settings(AppSettings(), extra={"nested": {"secret": "hidden", "ok": 1}})
    assert "hidden" not in json.dumps(nested)

