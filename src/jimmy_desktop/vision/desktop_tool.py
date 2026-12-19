"""Unified Jiwa-grade `desktop` tool schema, strict step validator, shortcut normalizer & text-as-tool detector."""

from __future__ import annotations

import json
import math
import re
from typing import Any

MAX_DESKTOP_STEPS = 8

DESKTOP_EFFECTS: tuple[str, ...] = (
    "none",
    "pay",
    "delete",
    "run",
    "send",
    "move",
    "agree",
)

DESKTOP_ACTIONS: tuple[str, ...] = (
    "open",
    "focus",
    "close_window",
    "minimize_window",
    "maximize_window",
    "restore_window",
    "snap_left",
    "snap_right",
    "close_tab",
    "move",
    "click",
    "double_click",
    "right_click",
    "scroll",
    "press",
    "type",
    "save_screenshot",
    "select_file",
    "rename_file",
    "attach_file",
    "save_dialog",
    "gmail_compose",
    "show_numbers",
    "box",
    "line",
    "label",
    "clear_overlay",
    "wait",
    "youtube_search",
    "google_search",
    "volume_up",
    "volume_down",
    "volume_mute",
)

_BROWSER_APPS: frozenset[str] = frozenset(
    {
        "chrome",
        "chrome.exe",
        "msedge",
        "msedge.exe",
        "edge",
        "firefox",
        "firefox.exe",
        "brave",
        "brave.exe",
        "opera",
        "opera.exe",
        "vivaldi",
        "vivaldi.exe",
        "arc",
        "arc.exe",
    }
)

_MODIFIER_ALIASES: dict[str, str] = {
    "cmd": "primary",
    "command": "primary",
    "ctrl": "primary",
    "control": "primary",
    "primary": "primary",
    "win": "meta",
    "windows": "meta",
    "super": "meta",
    "meta": "meta",
    "shift": "shift",
    "alt": "alt",
    "option": "alt",
}

_KEY_ALIASES: dict[str, str] = {
    "esc": "escape",
    "escape": "escape",
    "return": "enter",
    "enter": "enter",
    "tab": "tab",
    "space": "space",
    "spacebar": "space",
    "backspace": "backspace",
    "bksp": "backspace",
    "del": "delete",
    "delete": "delete",
    "up": "up",
    "arrowup": "up",
    "down": "down",
    "arrowdown": "down",
    "left": "left",
    "arrowleft": "left",
    "right": "right",
    "arrowright": "right",
    "home": "home",
    "end": "end",
    "pgup": "pageup",
    "pageup": "pageup",
    "page_up": "pageup",
    "pgdn": "pagedown",
    "pagedown": "pagedown",
    "page_down": "pagedown",
}

ALLOWED_SINGLE_KEYS: frozenset[str] = frozenset(
    {
        "enter",
        "tab",
        "escape",
        "backspace",
        "delete",
        "space",
        "up",
        "down",
        "left",
        "right",
        "home",
        "end",
        "pageup",
        "pagedown",
        "f1",
        "f2",
        "f3",
        "f4",
        "f5",
        "f6",
        "f7",
        "f8",
        "f9",
        "f10",
        "f11",
        "f12",
    }
)

ALLOWED_SHORTCUTS: frozenset[str] = frozenset(
    {
        *ALLOWED_SINGLE_KEYS,
        "shift+tab",
        "primary+l",
        "primary+c",
        "primary+v",
        "primary+x",
        "primary+a",
        "primary+z",
        "primary+y",
        "primary+shift+z",
        "primary+f",
        "primary+s",
        "primary+shift+s",
        "primary+p",
        "primary+r",
        "primary+t",
        "primary+n",
        "primary+w",
        "primary+tab",
        "primary+shift+tab",
        "primary+shift+t",
        "primary+backspace",
        "primary+enter",
        "primary+home",
        "primary+end",
        "primary+left",
        "primary+right",
        "primary+up",
        "primary+down",
        "primary+plus",
        "primary+minus",
        "primary+0",
        "alt+left",
        "alt+right",
        "alt+up",
        "alt+tab",
        "alt+f4",
        "meta+d",
        "meta+left",
        "meta+right",
        "meta+up",
        "meta+down",
    }
)

_MODIFIER_ORDER = ("primary", "meta", "alt", "shift")

DESKTOP_TOOL_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "required": ["steps"],
    "properties": {
        "steps": {
            "type": "array",
            "minItems": 1,
            "maxItems": MAX_DESKTOP_STEPS,
            "items": {
                "type": "object",
                "required": ["action", "effect"],
                "properties": {
                    "action": {"type": "string", "enum": list(DESKTOP_ACTIONS)},
                    "x": {"type": "number", "minimum": 0, "maximum": 1000},
                    "y": {"type": "number", "minimum": 0, "maximum": 1000},
                    "w": {"type": "number", "minimum": 0, "maximum": 1000},
                    "h": {"type": "number", "minimum": 0, "maximum": 1000},
                    "x2": {"type": "number", "minimum": 0, "maximum": 1000},
                    "y2": {"type": "number", "minimum": 0, "maximum": 1000},
                    "email": {"type": "string", "description": "Recipient email for gmail_compose."},
                    "subject": {"type": "string", "description": "Optional email subject for gmail_compose."},
                    "body": {"type": "string", "description": "Optional email body for gmail_compose."},
                    "source": {"type": "string", "description": "Optional source basename for rename_file."},
                    "color": {"type": "string", "description": "Optional hex color for overlay box/line/label."},
                    "text": {
                        "type": "string",
                        "description": (
                            "App name for open/focus/window actions ('active' for current window), "
                            "tab selector for close_tab (current, others, right, left, all, last, index:2, title:YouTube), "
                            "shortcut for press (e.g. primary+l, enter, meta+d), literal text for type, "
                            "or query for youtube_search/google_search."
                        ),
                    },
                    "target": {
                        "type": "string",
                        "description": "Visible text or accessible name of UI control to click (e.g. Search, Connect, Send).",
                    },
                    "query": {
                        "type": "string",
                        "description": "Search query for youtube_search or google_search.",
                    },
                    "dy": {
                        "type": "integer",
                        "description": "Scroll amount in wheel units (positive down, negative up).",
                    },
                    "seconds": {
                        "type": "number",
                        "minimum": 0.05,
                        "maximum": 15.0,
                        "description": "Wait duration in seconds.",
                    },
                    "effect": {
                        "type": "string",
                        "enum": list(DESKTOP_EFFECTS),
                        "description": (
                            "Real-world effect of this step: pay, delete, run, send, move, agree, or none. "
                            "Mia handles approvals locally; never ask verbally."
                        ),
                    },
                },
            },
        }
    },
}

DESKTOP_TOOL_DEFINITION: dict[str, Any] = {
    "name": "desktop",
    "description": (
        f"Perform 1-{MAX_DESKTOP_STEPS} ordered desktop actions per call. "
        "Coordinates (x, y, w, h) are normalized 0 to 1000 from top-left. "
        "Inspect the fresh screenshot after each batch."
    ),
    "parametersJsonSchema": DESKTOP_TOOL_PARAMETERS,
    "behavior": "NON_BLOCKING",
}


class DesktopToolValidationError(ValueError):
    """Raised when a model-generated desktop tool call violates schema or safety rules."""


def is_browser_app(app_name: str | None) -> bool:
    low = (app_name or "").strip().lower()
    if not low:
        return False
    base = low.rsplit("\\", 1)[-1].rsplit("/", 1)[-1]
    return base in _BROWSER_APPS or any(b in base for b in ("chrome", "msedge", "firefox", "brave", "opera", "vivaldi"))


def normalize_shortcut(raw: str) -> str:
    """Normalize shortcut syntax ('Ctrl+L' -> 'primary+l', 'Win+D' -> 'meta+d') and validate allowlist."""
    s = (raw or "").strip().lower()
    if not s:
        raise DesktopToolValidationError("Empty shortcut.")
    parts = [p.strip() for p in re.split(r"[+\s]+", s) if p.strip()]
    if not parts or len(parts) > 4:
        raise DesktopToolValidationError(f"Unsupported shortcut: {raw!r}")

    mods: list[str] = []
    main_key = ""
    for idx, tok in enumerate(parts):
        if idx < len(parts) - 1:
            mapped_mod = _MODIFIER_ALIASES.get(tok)
            if not mapped_mod:
                raise DesktopToolValidationError(f"Unsupported modifier {tok!r} in shortcut {raw!r}")
            if mapped_mod not in mods:
                mods.append(mapped_mod)
        else:
            main_key = _KEY_ALIASES.get(tok, tok)

    if not main_key:
        raise DesktopToolValidationError(f"Missing key in shortcut {raw!r}")
    ordered_mods = [m for m in _MODIFIER_ORDER if m in mods]
    norm = "+".join([*ordered_mods, main_key]) if ordered_mods else main_key
    if norm not in ALLOWED_SHORTCUTS:
        raise DesktopToolValidationError(f"Disallowed or unsupported shortcut: {norm!r}")
    return norm


def _validate_coord(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise DesktopToolValidationError(f"Coordinate {name!r} must be a number in 0..1000.")
    fval = float(val)
    if not math.isfinite(fval) or fval < 0.0 or fval > 1000.0:
        raise DesktopToolValidationError(f"Coordinate {name!r}={fval} out of 0..1000 bounds.")
    return fval


def validate_steps(
    steps: Any,
    *,
    foreground_app: str = "",
) -> list[dict[str, Any]]:
    """Strictly validate and normalize 1..8 desktop steps, converting browser primary+w -> close_tab."""
    if not isinstance(steps, list) or not steps:
        raise DesktopToolValidationError("desktop tool requires a non-empty 'steps' list (1..8).")
    if len(steps) > MAX_DESKTOP_STEPS:
        raise DesktopToolValidationError(f"Too many steps ({len(steps)} > {MAX_DESKTOP_STEPS}).")

    normalized: list[dict[str, Any]] = []
    browser_active = is_browser_app(foreground_app)

    for idx, raw in enumerate(steps):
        if not isinstance(raw, dict):
            raise DesktopToolValidationError(f"Step #{idx + 1} must be an object.")
        action = str(raw.get("action") or "").strip().lower()
        if action not in DESKTOP_ACTIONS:
            raise DesktopToolValidationError(f"Step #{idx + 1} has unsupported action {action!r}.")

        effect_raw = raw.get("effect")
        if effect_raw is None or str(effect_raw).strip() == "":
            raise DesktopToolValidationError(f"Step #{idx + 1} ('{action}') missing required 'effect' field.")
        effect = str(effect_raw).strip().lower()
        if effect not in DESKTOP_EFFECTS:
            raise DesktopToolValidationError(f"Step #{idx + 1} has invalid effect {effect!r}.")

        step: dict[str, Any] = {"action": action, "effect": effect}

        for coord in ("x", "y", "w", "h", "x2", "y2"):
            if coord in raw and raw[coord] is not None:
                step[coord] = _validate_coord(raw[coord], coord)

        if "text" in raw and raw["text"] is not None:
            step["text"] = str(raw["text"])
        if "target" in raw and raw["target"] is not None:
            step["target"] = str(raw["target"]).strip()
        if "query" in raw and raw["query"] is not None:
            step["query"] = str(raw["query"]).strip()
        for extra_k in ("email", "subject", "body", "source", "color"):
            if extra_k in raw and raw[extra_k] is not None:
                step[extra_k] = str(raw[extra_k]).strip()

        if action in ("move", "click", "double_click", "right_click"):
            if ("x" not in step or "y" not in step) and not step.get("target"):
                raise DesktopToolValidationError(f"Step #{idx + 1} ('{action}') requires x, y (0..1000) or target.")

        elif action == "scroll":
            dy_raw = raw.get("dy", 360)
            if isinstance(dy_raw, bool) or not isinstance(dy_raw, (int, float)):
                raise DesktopToolValidationError(f"Step #{idx + 1} ('scroll') dy must be an integer.")
            step["dy"] = max(-2400, min(2400, int(round(float(dy_raw)))))

        elif action == "press":
            chord_raw = str(step.get("text") or "").strip()
            norm_chord = normalize_shortcut(chord_raw)
            if norm_chord in ("primary+w", "primary+f4") and browser_active:
                step = {"action": "close_tab", "text": "current", "effect": effect}
            else:
                step["text"] = norm_chord

        elif action == "type":
            txt = step.get("text", "")
            if not txt:
                raise DesktopToolValidationError(f"Step #{idx + 1} ('type') requires non-empty text.")
            if len(txt) > 2000:
                raise DesktopToolValidationError(f"Step #{idx + 1} ('type') text exceeds 2000-char limit.")

        elif action == "wait":
            sec = raw.get("seconds", 0.5)
            if isinstance(sec, bool) or not isinstance(sec, (int, float)):
                raise DesktopToolValidationError(f"Step #{idx + 1} ('wait') seconds must be numeric.")
            step["seconds"] = max(0.05, min(10.0, float(sec)))

        elif action == "close_tab":
            if len(steps) > 1:
                raise DesktopToolValidationError("close_tab must be sent alone in its own batch.")
            step["text"] = (step.get("text") or "current").strip() or "current"

        elif action in ("youtube_search", "google_search"):
            q = (step.get("query") or step.get("text") or "").strip()
            if not q:
                raise DesktopToolValidationError(f"Step #{idx + 1} ('{action}') requires a search query.")
            step["query"] = q

        elif action == "gmail_compose":
            em = (step.get("email") or step.get("text") or "").strip()
            if not em or "@" not in em:
                raise DesktopToolValidationError(f"Step #{idx + 1} ('gmail_compose') requires a valid email.")
            step["email"] = em

        elif action in ("rename_file", "save_dialog"):
            fname = (step.get("text") or step.get("target") or "").strip()
            if not fname:
                raise DesktopToolValidationError(f"Step #{idx + 1} ('{action}') requires a target filename.")
            step["text"] = fname

        normalized.append(step)

    return normalized


_TEXT_TOOL_XML_RE = re.compile(
    r"<\s*(?:tool_call|function_call|invoke|function\s*=\s*['\"]?desktop)\b",
    re.IGNORECASE,
)
_TEXT_TOOL_JSON_RE = re.compile(
    r"""(?:\{\s*"(?:steps|tool|function|name)"\s*:\s*(?:\[|"desktop")|\bdesktop\s*\(\s*\{\s*["']?steps["']?\s*:)""",
    re.IGNORECASE,
)


def desktop_as_text(text: str) -> bool:
    """Return True if assistant plain text contains embedded JSON/XML desktop tool-call markup."""
    s = (text or "").strip()
    if not s:
        return False
    if _TEXT_TOOL_XML_RE.search(s):
        return True
    if _TEXT_TOOL_JSON_RE.search(s):
        return True
    # Also detect fenced JSON blocks containing {"steps": [{"action": ...}]}
    for m in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.DOTALL | re.IGNORECASE):
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict):
                if isinstance(obj.get("steps"), list):
                    if any(isinstance(it, dict) and str(it.get("action", "")).lower() in DESKTOP_ACTIONS for it in obj["steps"]):
                        return True
                elif str(obj.get("action", "")).lower() in DESKTOP_ACTIONS:
                    return True
        except Exception:
            pass
    return False


__all__ = [
    "ALLOWED_SHORTCUTS",
    "ALLOWED_SINGLE_KEYS",
    "DESKTOP_ACTIONS",
    "DESKTOP_EFFECTS",
    "DESKTOP_TOOL_DEFINITION",
    "DESKTOP_TOOL_PARAMETERS",
    "DesktopToolValidationError",
    "MAX_DESKTOP_STEPS",
    "desktop_as_text",
    "is_browser_app",
    "normalize_shortcut",
    "validate_steps",
]
