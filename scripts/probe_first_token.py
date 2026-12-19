"""Live first-token & first-sentence probe across configured LLM providers.

Reads API keys securely from DPAPI SecretVault (never printed) and runs
5 short Hinglish prompts per live provider via MultiProviderLLMClient.stream_chat(),
writing timing and leak diagnostics to %APPDATA%/JimmyDesktop/diagnostics/P0/first_token.json.
"""

from __future__ import annotations

import json
import re
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from jimmy_desktop.brain.llm_client import MultiProviderLLMClient, scrub_api_secrets
from jimmy_desktop.config import AppPaths, DEFAULT_MODELS, SUPPORTED_PROVIDERS, load_settings
from jimmy_desktop.security.vault import SecretVault
from jimmy_desktop.voice.live_pipeline import SentenceStreamSplitter

HINGLISH_PROMPTS: tuple[str, ...] = (
    "Haan bhai, aaj ka din kaisa ja raha hai?",
    "Thoda thak gaya hoon, ek line mein motivate karo.",
    "Chai peene chalein kya sham ko?",
    "Ek chhota sa funny Hinglish joke sunao.",
    "Kaam khatam ho gaya, ab kya karein?",
)

_LEAK_RE = re.compile(r"</?(?:think|thinking|reasoning)\b", re.IGNORECASE)


def _stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"min_ms": 0.0, "p50_ms": 0.0, "avg_ms": 0.0, "max_ms": 0.0}
    ordered = sorted(values)
    return {
        "min_ms": round(ordered[0], 1),
        "p50_ms": round(statistics.median(ordered), 1),
        "avg_ms": round(statistics.mean(ordered), 1),
        "max_ms": round(ordered[-1], 1),
    }


def main() -> int:
    paths = AppPaths.from_root()
    vault = SecretVault(paths.secrets_bin)
    settings = load_settings(paths.settings_json)
    configured_models = dict(DEFAULT_MODELS)
    if isinstance(settings.provider_models, dict):
        configured_models.update({k: v for k, v in settings.provider_models.items() if isinstance(v, str) and v.strip()})

    out_dir = paths.diagnostics_dir / "P0"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "first_token.json"

    available = vault.ordered_available_providers(list(SUPPORTED_PROVIDERS))
    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "configured_providers": available,
        "prompts_per_provider": len(HINGLISH_PROMPTS),
        "providers": {},
    }

    if not available:
        out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"No keys found in vault; wrote empty report to {out_file}")
        return 0

    for prov in available:
        client = MultiProviderLLMClient(
            vault=vault,
            memory=None,
            provider_priority=[prov],
            models=dict(configured_models),
        )
        runs: list[dict[str, Any]] = []
        ttft_list: list[float] = []
        ttfs_list: list[float] = []
        leaks = 0

        for idx, prompt in enumerate(HINGLISH_PROMPTS, start=1):
            splitter = SentenceStreamSplitter()
            t0 = time.perf_counter()
            ttft_ms: float | None = None
            ttfs_ms: float | None = None
            chunks: list[str] = []
            err_msg = ""

            try:
                for tok in client.stream_chat(prompt):
                    if not tok:
                        continue
                    now_ms = (time.perf_counter() - t0) * 1000.0
                    if ttft_ms is None:
                        ttft_ms = now_ms
                    chunks.append(tok)
                    for sent in splitter.feed(tok):
                        if sent and ttfs_ms is None:
                            ttfs_ms = (time.perf_counter() - t0) * 1000.0
                rem = splitter.flush()
                if rem and ttfs_ms is None:
                    ttfs_ms = (time.perf_counter() - t0) * 1000.0
            except Exception as exc:
                err_msg = scrub_api_secrets(str(exc))

            total_ms = (time.perf_counter() - t0) * 1000.0
            full_text = "".join(chunks)
            leaked = bool(_LEAK_RE.search(full_text))
            if leaked:
                leaks += 1

            used_model = client.active_discovered_models.get(prov) or client.models.get(prov, "")
            if err_msg:
                runs.append(
                    {
                        "prompt_index": idx,
                        "status": "error",
                        "model": used_model,
                        "error": err_msg,
                        "elapsed_ms": round(total_ms, 1),
                    }
                )
            else:
                assert ttft_ms is not None
                ttfs_val = ttfs_ms if ttfs_ms is not None else total_ms
                ttft_list.append(ttft_ms)
                ttfs_list.append(ttfs_val)
                runs.append(
                    {
                        "prompt_index": idx,
                        "status": "ok",
                        "model": used_model,
                        "ttft_clean_ms": round(ttft_ms, 1),
                        "ttfs_ms": round(ttfs_val, 1),
                        "total_ms": round(total_ms, 1),
                        "output_chars": len(full_text),
                        "reasoning_leaked": leaked,
                    }
                )

        report["providers"][prov] = {
            "model": client.active_discovered_models.get(prov) or client.models.get(prov, ""),
            "ok_count": len(ttft_list),
            "error_count": len(runs) - len(ttft_list),
            "reasoning_leaks": leaks,
            "ttft_clean_ms": _stats(ttft_list),
            "ttfs_ms": _stats(ttfs_list),
            "runs": runs,
        }

    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Wrote {out_file}")
    for prov, pdata in report["providers"].items():
        ttft = pdata["ttft_clean_ms"]
        ttfs = pdata["ttfs_ms"]
        print(
            f"  {prov} ({pdata['model']}): ok={pdata['ok_count']}/5 err={pdata['error_count']} "
            f"leaks={pdata['reasoning_leaks']} | TTFT p50={ttft['p50_ms']}ms avg={ttft['avg_ms']}ms | "
            f"TTFS p50={ttfs['p50_ms']}ms avg={ttfs['avg_ms']}ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
