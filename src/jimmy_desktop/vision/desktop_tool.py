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
    "browser_action",
    "click_element",
    "scan_targets",
    "click_mark",
    "zoom_region",
    "gmail_compose",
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
                    "folder": {"type": "string", "description": "Target known folder for save_dialog (desktop, documents, downloads, pictures, music, videos, home)."},
                    "sub_action": {"type": "string", "description": "Browser fast-path action for browser_action (new_tab, open_url, google_search, switch_tab, list_tabs, close_tab, back, forward, refresh, reopen_tab, find_on_page)."},
                    "url": {"type": "string", "description": "URL or domain for browser_action open_url / new_tab."},
                    "new_tab": {"type": "boolean", "description": "Whether browser_action open_url / google_search should open a new tab first."},
                    "title_contains": {"type": "string", "description": "Tab title substring for browser_action switch_tab / close_tab."},
                    "automation_id": {"type": "string", "description": "Optional UIA AutomationId for click_element."},
                    "control_type": {"type": "string", "description": "Optional UIA ControlType/role for click_element (button, tab, edit, menuitem)."},
                    "span": {"type": "number", "minimum": 60, "maximum": 600, "description": "Normalized 0..1000 crop span for zoom_region (default 250)."},
                    "mark_id": {"type": "integer", "minimum": 1, "maximum": 100, "description": "Numeric mark ID returned by scan_targets for click_mark."},
                    "button": {"type": "string", "enum": ["left", "right"], "description": "Mouse button for click_mark (default 'left')."},
                    "double": {"type": "boolean", "description": "Whether click_mark should double-click (default false)."},
                    "zoom_verified": {"type": "boolean", "description": "Set true on click after verifying exact 0..1000 coords on a 1:1 zoom_region ruler crop."},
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
        if action == "new_tab":
            action = "browser_action"
            raw = {**raw, "action": "browser_action", "sub_action": "new_tab"}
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
        for extra_k in ("email", "subject", "body", "source", "color", "folder", "sub_action", "url", "title_contains", "automation_id", "control_type"):
            if extra_k in raw and raw[extra_k] is not None:
                step[extra_k] = str(raw[extra_k]).strip()
        if "new_tab" in raw and raw["new_tab"] is not None:
            step["new_tab"] = bool(raw["new_tab"])
        if "mark_id" in raw and raw["mark_id"] is not None:
            step["mark_id"] = int(raw["mark_id"])
        elif "id" in raw and raw["id"] is not None and action == "click_mark":
            step["mark_id"] = int(raw["id"])
        if "button" in raw and raw["button"] is not None:
            step["button"] = str(raw["button"]).strip().lower()
        if "double" in raw and raw["double"] is not None:
            step["double"] = bool(raw["double"])
        if "zoom_verified" in raw and raw["zoom_verified"] is not None:
            step["zoom_verified"] = bool(raw["zoom_verified"])
        if "span" in raw and raw["span"] is not None:
            sp = raw["span"]
            if isinstance(sp, bool) or not isinstance(sp, (int, float)):
                raise DesktopToolValidationError(f"Step #{idx + 1} ('zoom_region') span must be numeric.")
            step["span"] = max(60.0, min(600.0, float(sp)))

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

        elif action == "browser_action":
            sub = (step.get("sub_action") or step.get("text") or "").strip().lower()
            if not sub:
                raise DesktopToolValidationError(f"Step #{idx + 1} ('browser_action') requires sub_action.")
            step["sub_action"] = sub

        elif action == "click_element":
            if not (step.get("target") or step.get("text") or step.get("automation_id")):
                raise DesktopToolValidationError(f"Step #{idx + 1} ('click_element') requires target/name or automation_id.")

        elif action == "scan_targets":
            pass

        elif action == "click_mark":
            mid = step.get("mark_id")
            if mid is None and step.get("target"):
                try:
                    mid = int(str(step["target"]).lstrip("#").strip())
                    step["mark_id"] = mid
                except ValueError:
                    mid = None
            if mid is None or int(mid) < 1:
                raise DesktopToolValidationError(f"Step #{idx + 1} ('click_mark') requires positive integer mark_id.")
            step["mark_id"] = int(mid)
            if step.get("button") not in (None, "left", "right"):
                step["button"] = "left"

        elif action == "zoom_region":
            if "x" not in step or "y" not in step:
                raise DesktopToolValidationError(f"Step #{idx + 1} ('zoom_region') requires x and y (0..1000).")
            step.setdefault("span", 250.0)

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


def build_zoom_region_crop(
    frame_img: Any,
    x_norm: float,
    y_norm: float,
    *,
    span_norm: float = 250.0,
    monitor_rect: tuple[int, int, int, int] | None = None,
    jpeg_quality: int = 85,
) -> tuple[Any, dict[str, Any], bytes]:
    """Capture a 1:1 native-resolution crop around (x_norm, y_norm) with a global 0..1000 coordinate ruler."""
    import io
    from PIL import Image, ImageDraw

    if not isinstance(frame_img, Image.Image):
        raise ValueError("frame_img must be a PIL Image.")

    img_w, img_h = max(1, frame_img.width), max(1, frame_img.height)
    span = max(60.0, min(600.0, float(span_norm)))
    cx = max(0.0, min(1000.0, float(x_norm)))
    cy = max(0.0, min(1000.0, float(y_norm)))

    half = span / 2.0
    nx0 = max(0.0, min(1000.0 - span, cx - half))
    ny0 = max(0.0, min(1000.0 - span, cy - half))
    nx1 = min(1000.0, nx0 + span)
    ny1 = min(1000.0, ny0 + span)

    px0 = max(0, min(img_w - 1, int(round((nx0 / 1000.0) * img_w))))
    py0 = max(0, min(img_h - 1, int(round((ny0 / 1000.0) * img_h))))
    px1 = max(px0 + 1, min(img_w, int(round((nx1 / 1000.0) * img_w))))
    py1 = max(py0 + 1, min(img_h, int(round((ny1 / 1000.0) * img_h))))

    crop = frame_img.crop((px0, py0, px1, py1)).convert("RGB")
    ruler_top = 22
    ruler_left = 36
    canvas = Image.new("RGB", (crop.width + ruler_left, crop.height + ruler_top), (15, 23, 42))
    canvas.paste(crop, (ruler_left, ruler_top))

    draw = ImageDraw.Draw(canvas)
    # Draw global 0..1000 X-axis ruler ticks every 50 normalized units
    step_n = 50
    first_x = int(math.ceil(nx0 / step_n) * step_n)
    for gx in range(first_x, int(nx1) + 1, step_n):
        rel_x = int(round(((gx - nx0) / max(1.0, nx1 - nx0)) * crop.width)) + ruler_left
        draw.line([(rel_x, ruler_top - 6), (rel_x, ruler_top)], fill=(56, 189, 248), width=1)
        draw.text((max(ruler_left, rel_x - 10), 4), str(gx), fill=(248, 250, 252))

    # Draw global 0..1000 Y-axis ruler ticks every 50 normalized units
    first_y = int(math.ceil(ny0 / step_n) * step_n)
    for gy in range(first_y, int(ny1) + 1, step_n):
        rel_y = int(round(((gy - ny0) / max(1.0, ny1 - ny0)) * crop.height)) + ruler_top
        draw.line([(ruler_left - 6, rel_y), (ruler_left, rel_y)], fill=(56, 189, 248), width=1)
        draw.text((2, max(ruler_top, rel_y - 5)), str(gy), fill=(248, 250, 252))

    # Crosshair at requested (x_norm, y_norm)
    tx = int(round(((cx - nx0) / max(1.0, nx1 - nx0)) * crop.width)) + ruler_left
    ty = int(round(((cy - ny0) / max(1.0, ny1 - ny0)) * crop.height)) + ruler_top
    draw.line([(tx - 8, ty), (tx + 8, ty)], fill=(250, 204, 21), width=1)
    draw.line([(tx, ty - 8), (tx, ty + 8)], fill=(250, 204, 21), width=1)

    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=max(50, min(95, int(jpeg_quality))))
    meta = {
        "x_norm_min": round(nx0, 2),
        "y_norm_min": round(ny0, 2),
        "x_norm_max": round(nx1, 2),
        "y_norm_max": round(ny1, 2),
        "crop_px": (px0, py0, px1 - px0, py1 - py0),
        "native_size": (img_w, img_h),
        "monitor_rect": monitor_rect or (0, 0, img_w, img_h),
    }
    return canvas, meta, buf.getvalue()


_SOM_CONTAINER_ROLES: frozenset[str] = frozenset(
    {"pane", "document", "window", "group", "custom", "scrollbar", "toolbar", "header"}
)


def build_som_annotated_jpeg(
    frame_img: Any,
    controls: Any,
    monitor_rect: tuple[int, int, int, int] | None = None,
    *,
    max_marks: int = 48,
    max_dim: int = 1280,
    jpeg_quality: int = 78,
    focus_point_px: tuple[float, float] | None = None,
) -> tuple[bytes, dict[int, dict[str, Any]], str]:
    """Silently draw in-memory Set-of-Mark [1]..[N] boxes onto a JPEG for Gemini (ZERO on-screen UI clutter).

    Filters out giant containers and tiny <6x6 / off-screen elements, caps to `max_marks` highest-value
    visible leaf controls, and returns `(jpeg_bytes, marks_by_id, compact_table)`.
    """
    import io
    from PIL import Image, ImageDraw

    if not isinstance(frame_img, Image.Image):
        raise ValueError("frame_img must be a PIL Image.")

    bx, by, bw, bh = monitor_rect or (0, 0, max(1, frame_img.width), max(1, frame_img.height))
    bw = max(1, int(bw))
    bh = max(1, int(bh))

    candidates: list[tuple[float, Any, float, float, float, float]] = []
    fx = float(focus_point_px[0]) if focus_point_px is not None else (bx + bw / 2.0)
    fy = float(focus_point_px[1]) if focus_point_px is not None else (by + bh / 2.0)

    for c in controls or ():
        role = str(getattr(c, "role", "") or "").strip().lower()
        if role in _SOM_CONTAINER_ROLES:
            continue
        cx_left = float(getattr(c, "x", 0.0))
        cy_top = float(getattr(c, "y", 0.0))
        cw = float(getattr(c, "width", 0.0))
        ch = float(getattr(c, "height", 0.0))
        if cw < 6.0 or ch < 6.0:
            continue
        if (cw * ch) > (0.65 * bw * bh):
            continue
        cx = cx_left + cw / 2.0
        cy = cy_top + ch / 2.0
        if not (bx <= cx <= bx + bw and by <= cy <= by + bh):
            continue
        dist = math.hypot(cx - fx, cy - fy)
        candidates.append((dist, c, cx_left, cy_top, cw, ch))

    candidates.sort(key=lambda item: item[0])
    chosen = candidates[: max(1, int(max_marks))]

    work = frame_img.convert("RGB")
    img_w, img_h = max(1, work.width), max(1, work.height)
    scale_x = img_w / float(bw)
    scale_y = img_h / float(bh)

    longest = max(img_w, img_h)
    down = min(1.0, float(max_dim) / float(longest)) if max_dim > 0 else 1.0
    if down < 0.999:
        work = work.resize((max(1, int(round(img_w * down))), max(1, int(round(img_h * down)))), Image.Resampling.BILINEAR)
    eff_sx = scale_x * down
    eff_sy = scale_y * down

    draw = ImageDraw.Draw(work)
    marks: dict[int, dict[str, Any]] = {}
    table_parts: list[str] = []
    placed_pills: list[tuple[int, int, int, int]] = []

    for mark_id, (_dist, ctrl, cx_left, cy_top, cw, ch) in enumerate(chosen, start=1):
        phys_cx = int(round(cx_left + cw / 2.0))
        phys_cy = int(round(cy_top + ch / 2.0))
        name = str(getattr(ctrl, "name", "") or "").strip()[:48]
        role = str(getattr(ctrl, "role", "") or "control").strip().lower()

        x0 = max(0, min(work.width - 1, int(round((cx_left - bx) * eff_sx))))
        y0 = max(0, min(work.height - 1, int(round((cy_top - by) * eff_sy))))
        x1 = max(x0 + 1, min(work.width - 1, int(round((cx_left + cw - bx) * eff_sx))))
        y1 = max(y0 + 1, min(work.height - 1, int(round((cy_top + ch - by) * eff_sy))))

        draw.rectangle([x0, y0, x1, y1], outline=(56, 189, 248), width=2)

        label = str(mark_id)
        pill_w = max(16, 7 * len(label) + 8)
        pill_h = 14
        px = max(0, min(work.width - pill_w - 1, x0))
        py = max(0, y0 - pill_h - 1) if y0 >= pill_h + 1 else min(work.height - pill_h - 1, y0)
        for ox, oy, ox1, oy1 in placed_pills:
            if not (px + pill_w < ox or px > ox1 or py + pill_h < oy or py > oy1):
                py = min(work.height - pill_h - 1, oy1 + 1)
        placed_pills.append((px, py, px + pill_w, py + pill_h))
        draw.rectangle([px, py, px + pill_w, py + pill_h], fill=(220, 38, 38), outline=(255, 255, 255), width=1)
        draw.text((px + 4, py + 1), label, fill=(255, 255, 255))

        marks[mark_id] = {
            "id": mark_id,
            "cx": phys_cx,
            "cy": phys_cy,
            "name": name,
            "role": role,
            "rect": (int(round(cx_left)), int(round(cy_top)), int(round(cw)), int(round(ch))),
        }
        table_parts.append(f"#{mark_id} {name or role} [{role}]")

    buf = io.BytesIO()
    work.save(buf, format="JPEG", quality=max(55, min(92, int(jpeg_quality))))
    summary_table = "; ".join(table_parts) if table_parts else "No clickable UIA leaf targets found in foreground window."
    return buf.getvalue(), marks, summary_table


__all__ = [
    "ALLOWED_SHORTCUTS",
    "ALLOWED_SINGLE_KEYS",
    "DESKTOP_ACTIONS",
    "DESKTOP_EFFECTS",
    "DESKTOP_TOOL_DEFINITION",
    "DESKTOP_TOOL_PARAMETERS",
    "DesktopToolValidationError",
    "MAX_DESKTOP_STEPS",
    "build_som_annotated_jpeg",
    "build_zoom_region_crop",
    "desktop_as_text",
    "is_browser_app",
    "normalize_shortcut",
    "validate_steps",
]
