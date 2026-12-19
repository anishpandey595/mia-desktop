"""Windows DPAPI encrypted key vault (secrets.bin) + provider priority/failover tracker."""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path
from typing import Iterable

from jimmy_desktop.config import SUPPORTED_PROVIDERS, AppPaths

SUPPORTED_VAULT_KEYS = tuple(SUPPORTED_PROVIDERS) + ("gmail",)

ENTROPY_BYTES = b"JimmyDesktop-DPAPI-Secrets-v1"


class VaultError(Exception):
    """Raised when DPAPI vault encryption, decryption, or validation fails."""


def _dpapi_protect(plaintext: bytes, entropy: bytes = ENTROPY_BYTES) -> bytes:
    if sys.platform != "win32":
        raise VaultError("Windows DPAPI is only supported on Windows 10.")
    import win32crypt

    try:
        # CryptProtectData(DataIn, DataDescr, OptionalEntropy, Reserved, PromptStruct, Flags)
        return win32crypt.CryptProtectData(plaintext, "JimmyDesktopSecret", entropy, None, None, 0x01)
    except Exception as exc:
        raise VaultError(f"CryptProtectData failed: {exc}") from exc


def _dpapi_unprotect(ciphertext: bytes, entropy: bytes = ENTROPY_BYTES) -> bytes:
    if sys.platform != "win32":
        raise VaultError("Windows DPAPI is only supported on Windows 10.")
    import win32crypt

    try:
        _descr, data = win32crypt.CryptUnprotectData(ciphertext, entropy, None, None, 0x01)
        return bytes(data)
    except Exception as exc:
        raise VaultError(f"CryptUnprotectData failed: {exc}") from exc


def mask_key(key: str) -> str:
    cleaned = (key or "").strip()
    if not cleaned:
        return ""
    if len(cleaned) <= 8:
        return "*" * len(cleaned)
    return f"{cleaned[:4]}...{cleaned[-4:]}"


class SecretVault:
    """DPAPI-encrypted store at %APPDATA%\\YukiDesktop\\secrets.bin."""

    def __init__(
        self,
        secrets_path: Path | None = None,
        allowed_providers: Iterable[str] = SUPPORTED_VAULT_KEYS,
    ) -> None:
        self.secrets_path = secrets_path or AppPaths.from_root().secrets_bin
        self.allowed_providers = tuple(allowed_providers)

    def _norm_provider(self, provider: str) -> str:
        p = (provider or "").strip().lower()
        if p not in self.allowed_providers:
            raise VaultError(f"Unsupported provider '{provider}'.")
        return p

    def _read_raw(self) -> dict[str, str]:
        if not self.secrets_path.exists():
            return {}
        try:
            blob = self.secrets_path.read_bytes()
            if not blob:
                return {}
            plaintext = _dpapi_unprotect(blob)
            data = json.loads(plaintext.decode("utf-8"))
            if isinstance(data, dict):
                return {str(k): str(v) for k, v in data.items()}
            return {}
        except VaultError:
            raise
        except Exception as exc:
            raise VaultError(f"Corrupt secrets.bin: {exc}") from exc

    def _write_raw(self, data: dict[str, str]) -> None:
        self.secrets_path.parent.mkdir(parents=True, exist_ok=True)
        raw_bytes = json.dumps(data).encode("utf-8")
        encrypted = _dpapi_protect(raw_bytes)
        self.secrets_path.write_bytes(encrypted)

    def set_key(self, provider: str, api_key: str) -> None:
        prov = self._norm_provider(provider)
        secret = (api_key or "").strip()
        if not secret:
            raise VaultError("API key cannot be empty.")
        try:
            data = self._read_raw()
        except VaultError:
            # Recover cleanly from corrupt vault on explicit write
            data = {}
        data[prov] = secret
        self._write_raw(data)

    def get_key(self, provider: str) -> str | None:
        prov = self._norm_provider(provider)
        data = self._read_raw()
        return data.get(prov)

    def get_key_safe(self, provider: str) -> str | None:
        """Return key or None, recovering gracefully if secrets.bin is corrupt."""
        try:
            return self.get_key(provider)
        except VaultError:
            return None

    def delete_key(self, provider: str) -> bool:
        prov = self._norm_provider(provider)
        data = self._read_raw()
        if prov not in data:
            return False
        del data[prov]
        self._write_raw(data)
        return True

    def has_key(self, provider: str) -> bool:
        return bool(self.get_key_safe(provider))

    def list_status(self) -> dict[str, dict[str, object]]:
        try:
            data = self._read_raw()
        except VaultError:
            data = {}
        out: dict[str, dict[str, object]] = {}
        for p in self.allowed_providers:
            val = data.get(p)
            out[p] = {
                "configured": bool(val),
                "masked": mask_key(val) if val else "",
            }
        return out

    def ordered_available_providers(self, priority: list[str] | None = None) -> list[str]:
        llm_set = tuple(SUPPORTED_PROVIDERS)
        order = [p for p in (priority or list(llm_set)) if p in llm_set]
        for p in llm_set:
            if p not in order:
                order.append(p)
        return [p for p in order if self.has_key(p)]
