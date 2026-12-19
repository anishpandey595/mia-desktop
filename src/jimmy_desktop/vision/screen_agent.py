"""Skydive / Freefall Screen-Control Agent: Single-App mss capture, UIA SoM, VLM JSON validator, Guide & Guarded Act Mode."""

from __future__ import annotations

import ctypes
import io
import json
import re
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

from PIL import Image, ImageDraw

from jimmy_desktop.vision.perch_targets import clamp_screen_position
from jimmy_desktop.vision.risk_policy import DynamicEscKillSwitch
from jimmy_desktop.vision.win_input import Win32InputDriver
from jimmy_desktop.voice.hinglish_guard import enforce_hinglish_only

MAX_AGENT_STEPS = 10
MAX_CAPTURE_EDGE = 1280
DEFAULT_JPEG_QUALITY = 70
SOM_MAX_DEPTH = 12
SOM_TIMEOUT_SEC = 1.5

SOM_CONTROL_TYPES = frozenset({
    "ButtonControl",
    "EditControl",
    "HyperlinkControl",
    "MenuItemControl",
    "TabItemControl",
    "ListItemControl",
    "CheckBoxControl",
    "ComboBoxControl",
    "TextControl",
})

ALLOWED_ACT_ACTIONS = frozenset({
    "click",
    "double_click",
    "type",
    "type_text",
    "scroll",
    "hotkey",
    "open_app",
})

DESTRUCTIVE_KEYWORDS = frozenset({
    "rm",
    "del",
    "erase",
    "rmdir",
    "remove-item",
    "format",
    "shutdown",
    "restart",
    "reboot",
    "poweroff",
    "logoff",
    "send_email",
    "send_post",
    "send",
    "delete",
    "delete_file",
    "uninstall",
    "payment",
    "purchase",
    "checkout",
    "pay",
    "transfer",
    "shell_exec",
    "diskpart",
    "taskkill",
    "reg",
    "cipher",
    "drop",
    "truncate",
    "wipe",
})

_DESTRUCTIVE_PHRASES_RE = re.compile(
    r"("
    r"\bremove-item\b|\brm\s+-rf\b|\bformat\s+[a-z]:|\bshutdown\b|\brestart\b|\breboot\b|"
    r"\buninstall\b|\bpayment\b|\bpurchase\b|\bcheckout\b|\btransfer\s+money\b|"
    r"\bsend[\s_]?email\b|\bsend[\s_]?message\b|\bdelete\b|\bdel\s+|\berase\b|\brmdir\b|"
    r"\bdrop\s+table\b|\btruncate\b|\bdiskpart\b|\btaskkill\b|\breg\s+delete\b|"
    # Roman Hinglish destructive / external commands
    r"\bsab\s+delete\b|\bdelete\s+kar|\bfile\s+hata|\bhata\s+do\b|\bmitao\b|\bmitta\s+do\b|"
    r"\bpc\s+band\b|\blaptop\s+band|\bsystem\s+band|\bcomputer\s+band|\bband\s+kar\s+do\b|"
    r"\brestart\s+kar|\bformat\s+kar|\buninstall\s+kar|\bpaise\s+bhej|\bpayment\s+kar|"
    r"\bkhareed|\border\s+place\b|\bmail\s+bhej|\bemail\s+bhej|\bmessage\s+bhej|\bpost\s+kar\s+do"
    r")",
    re.IGNORECASE,
)

ALLOWED_APPS = {
    "chrome": "chrome.exe",
    "notepad": "notepad.exe",
    "calculator": "calc.exe",
    "explorer": "explorer.exe",
    "terminal": "wt.exe",
    "powershell": "powershell.exe",
}


@dataclass(frozen=True)
class SomBox:
    mark_id: int
    label: str
    rect: tuple[int, int, int, int]
    control_type: str = "Control"


@dataclass(frozen=True)
class VlmActionPlan:
    action: str
    target_id: int | None
    rect: tuple[int, int, int, int]
    text: str
    explanation: str
    destructive: bool = False


@dataclass
class AgentExecutionResult:
    ok: bool
    mode: str
    message: str
    aborted: bool = False
    requires_confirmation: bool = False
    highlight_rect: tuple[int, int, int, int] | None = None
    data: dict[str, Any] = field(default_factory=dict)


class EscKillSwitch:
    """Thread-safe global Esc kill-switch backed by Win32 DynamicEscKillSwitch (<100ms abort + held input release)."""

    def __init__(self, release_inputs_fn: Callable[[], None] | None = None) -> None:
        self._aborted = threading.Event()
        self._release_inputs_fn = release_inputs_fn
        self._driver = Win32InputDriver()
        self._dyn = DynamicEscKillSwitch(on_abort=self.trigger)
        self.aborted_at: float | None = None
        self.inputs_released: bool = False

    def trigger(self) -> None:
        self.aborted_at = time.monotonic()
        self._aborted.set()
        self.release_held_inputs()

    def reset(self) -> None:
        self._aborted.clear()
        self._dyn.reset()
        self.aborted_at = None
        self.inputs_released = False

    @property
    def is_aborted(self) -> bool:
        return self._aborted.is_set()

    def release_held_inputs(self) -> None:
        if self.inputs_released:
            return
        self.inputs_released = True
        if self._release_inputs_fn is not None:
            try:
                self._release_inputs_fn()
            except Exception:
                pass
            return
        try:
            self._driver.release_modifiers()
        except Exception:
            pass

    def start_global_listener(self) -> None:
        self._dyn.start()

    def stop_global_listener(self) -> None:
        self._dyn.stop()


def get_foreground_window_rect(exclude_hwnds: set[int] | None = None) -> tuple[int, int, int, int] | None:
    """Return physical (left, top, right, bottom) of active foreground window, skipping excluded Jimmy hwnds."""
    if sys.platform != "win32":
        return None
    try:
        user32 = ctypes.windll.user32
        hwnd = int(user32.GetForegroundWindow() or 0)
        if hwnd <= 0 or (exclude_hwnds and hwnd in exclude_hwnds):
            return None

        class RECT(ctypes.Structure):
            _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long), ("right", ctypes.c_long), ("bottom", ctypes.c_long)]

        r = RECT()
        if user32.GetWindowRect(hwnd, ctypes.byref(r)):
            if (r.right - r.left) >= 32 and (r.bottom - r.top) >= 32:
                return (int(r.left), int(r.top), int(r.right), int(r.bottom))
    except Exception:
        pass
    return None


def capture_screen_image(
    scope: str = "single_app",
    app_rect: tuple[int, int, int, int] | None = None,
    max_width: int = MAX_CAPTURE_EDGE,
    exclude_rects: list[tuple[int, int, int, int]] | None = None,
) -> Image.Image:
    """Capture Single-App (default for privacy) or Full-Screen region via lazy mss, masking excluded Mia rects, max 1280px."""
    import mss  # Lazy import

    with mss.MSS() as sct:
        monitor = sct.monitors[0]
        resolved_rect = app_rect
        if scope == "single_app" and resolved_rect is None:
            resolved_rect = get_foreground_window_rect()

        if scope == "single_app" and resolved_rect is not None:
            l, t, r, b = resolved_rect
            l = max(monitor["left"], int(l))
            t = max(monitor["top"], int(t))
            r = min(monitor["left"] + monitor["width"], int(r))
            b = min(monitor["top"] + monitor["height"], int(b))
            if r - l >= 32 and b - t >= 32:
                region = {"left": l, "top": t, "width": r - l, "height": b - t}
            else:
                region = monitor
        else:
            region = monitor

        raw = sct.grab(region)
        img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")

        # Mask out any Jimmy UI windows (never leak companion/dock pixels into captures)
        if exclude_rects:
            draw = ImageDraw.Draw(img)
            rx0, ry0 = int(region["left"]), int(region["top"])
            for ex in exclude_rects:
                el, et, er, eb = (int(ex[0]) - rx0, int(ex[1]) - ry0, int(ex[2]) - rx0, int(ex[3]) - ry0)
                cl = max(0, el)
                ct = max(0, et)
                cr = min(img.width, er)
                cb = min(img.height, eb)
                if cr > cl and cb > ct:
                    draw.rectangle((cl, ct, cr, cb), fill=(20, 22, 32))

        long_edge = max(img.width, img.height)
        if long_edge > max_width:
            ratio = float(max_width) / float(long_edge)
            nw = max(1, int(round(img.width * ratio)))
            nh = max(1, int(round(img.height * ratio)))
            img = img.resize((nw, nh), Image.Resampling.LANCZOS)
        return img


def encode_screen_jpeg(image: Image.Image, quality: int = DEFAULT_JPEG_QUALITY) -> bytes:
    """In-memory JPEG encode (q70 by default); NEVER writes screenshots to disk."""
    buf = io.BytesIO()
    rgb = image.convert("RGB") if image.mode != "RGB" else image
    rgb.save(buf, format="JPEG", quality=int(quality), optimize=True)
    return buf.getvalue()


def map_physical_rect_to_scaled(
    phys_rect: tuple[int, int, int, int],
    *,
    capture_origin: tuple[int, int] = (0, 0),
    dpi_scale: float = 1.0,
    downscale_ratio: float = 1.0,
) -> tuple[int, int, int, int]:
    """Map physical UIA BoundingRectangle to capture/logical coordinates accurately under mixed DPI."""
    ox, oy = int(capture_origin[0]), int(capture_origin[1])
    inv_dpi = 1.0 / max(0.5, float(dpi_scale))
    s = float(downscale_ratio) * inv_dpi
    l = int(round((phys_rect[0] - ox) * s))
    t = int(round((phys_rect[1] - oy) * s))
    r = int(round((phys_rect[2] - ox) * s))
    b = int(round((phys_rect[3] - oy) * s))
    return (l, t, max(l + 1, r), max(t + 1, b))


def collect_uia_som_boxes(
    hwnd: int | None = None,
    *,
    max_depth: int = SOM_MAX_DEPTH,
    timeout_sec: float = SOM_TIMEOUT_SEC,
    capture_origin: tuple[int, int] = (0, 0),
    dpi_scale: float = 1.0,
    downscale_ratio: float = 1.0,
    root_control: Any | None = None,
) -> list[SomBox]:
    """Walk foreground window UIA tree (lazy import, depth <= 12, <= 1.5s) returning numbered SoM elements."""
    if root_control is None:
        if sys.platform != "win32":
            return []
        try:
            import uiautomation as auto  # Lazy import

            root = auto.ControlFromHandle(hwnd) if hwnd else auto.GetForegroundControl()
        except Exception:
            return []
    else:
        root = root_control

    if root is None:
        return []

    deadline = time.monotonic() + float(timeout_sec)
    queue: deque[tuple[Any, int]] = deque([(root, 0)])
    boxes: list[SomBox] = []
    seen_rects: set[tuple[int, int, int, int, str]] = set()

    while queue and time.monotonic() < deadline and len(boxes) < 120:
        ctrl, depth = queue.popleft()
        try:
            ctype = str(getattr(ctrl, "ControlTypeName", "") or "")
            name = str(getattr(ctrl, "Name", "") or "").strip()
            rect_obj = getattr(ctrl, "BoundingRectangle", None)
        except Exception:
            continue

        if ctype in SOM_CONTROL_TYPES and rect_obj is not None:
            # TextControl only when meaningfully named
            if ctype != "TextControl" or bool(name):
                try:
                    raw_rect = (int(rect_obj.left), int(rect_obj.top), int(rect_obj.right), int(rect_obj.bottom))
                except Exception:
                    raw_rect = (0, 0, 0, 0)
                if (raw_rect[2] - raw_rect[0]) >= 6 and (raw_rect[3] - raw_rect[1]) >= 6:
                    mapped = map_physical_rect_to_scaled(
                        raw_rect,
                        capture_origin=capture_origin,
                        dpi_scale=dpi_scale,
                        downscale_ratio=downscale_ratio,
                    )
                    dedup_key = (*mapped, ctype)
                    if dedup_key not in seen_rects:
                        seen_rects.add(dedup_key)
                        clean_label = enforce_hinglish_only(name[:60], fallback=ctype.replace("Control", ""))
                        boxes.append(
                            SomBox(
                                mark_id=len(boxes) + 1,
                                label=clean_label or ctype.replace("Control", ""),
                                rect=mapped,
                                control_type=ctype.replace("Control", ""),
                            )
                        )

        if depth < max_depth:
            try:
                children = ctrl.GetChildren() or []
            except Exception:
                children = []
            for ch in children:
                queue.append((ch, depth + 1))

    return boxes


def build_som_element_list(boxes: list[SomBox]) -> list[dict[str, Any]]:
    return [
        {"id": b.mark_id, "type": b.control_type, "name": b.label, "rect": list(b.rect)}
        for b in boxes
    ]


def annotate_som_boxes(image: Image.Image, boxes: list[SomBox]) -> Image.Image:
    """Draw Set-of-Mark (SoM) numbered bounding boxes on a copy of the screenshot."""
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    for box in boxes:
        l, t, r, b = box.rect
        draw.rectangle((l, t, r, b), outline=(56, 189, 248), width=2)
        tag = str(box.mark_id)
        tag_w = max(24, len(tag) * 9 + 10)
        top_tag = max(0, t - 16)
        draw.rectangle((l, top_tag, l + tag_w, top_tag + 16), fill=(56, 189, 248))
        draw.text((l + 4, top_tag + 1), tag, fill=(15, 23, 42))
    return annotated


def validate_vlm_action_json(
    raw_json_or_dict: str | dict[str, Any],
    *,
    boxes: list[SomBox],
    bounds_rect: tuple[int, int, int, int],
) -> tuple[VlmActionPlan | None, str]:
    """Validate strict VLM JSON {action, target_id, rect, text, explanation, destructive}."""
    if isinstance(raw_json_or_dict, str):
        txt = raw_json_or_dict.strip()
        if txt.startswith("```"):
            txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.IGNORECASE | re.DOTALL).strip()
        try:
            payload = json.loads(txt)
        except Exception as exc:
            return None, f"Malformed VLM JSON: {exc}"
    elif isinstance(raw_json_or_dict, dict):
        payload = raw_json_or_dict
    else:
        return None, "Invalid VLM response type"

    if not isinstance(payload, dict):
        return None, "VLM JSON must be an object"

    required_keys = {"action", "target_id", "rect", "text", "explanation", "destructive"}
    missing = required_keys - set(payload.keys())
    if missing:
        return None, f"Missing VLM fields: {sorted(missing)}"

    action = str(payload["action"] or "").strip().lower()
    if action not in ALLOWED_ACT_ACTIONS and not is_destructive_action(action, str(payload.get("text", ""))):
        return None, f"Unsupported VLM action: {action!r}"

    target_id = payload["target_id"]
    if target_id is not None:
        if isinstance(target_id, bool) or not isinstance(target_id, int):
            return None, f"Invalid target_id: {target_id!r}"
        known_ids = {b.mark_id for b in boxes}
        if target_id not in known_ids:
            return None, f"Unknown SoM target_id: {target_id}"

    rect_raw = payload["rect"]
    if not isinstance(rect_raw, (list, tuple)) or len(rect_raw) != 4:
        return None, "rect must be [left, top, right, bottom]"
    try:
        rl, rt, rr, rb = (int(rect_raw[0]), int(rect_raw[1]), int(rect_raw[2]), int(rect_raw[3]))
    except Exception:
        return None, "rect coordinates must be integers"

    bl, bt, br, bb = bounds_rect
    if rr <= rl or rb <= rt or rl < bl or rt < bt or rr > br or rb > bb:
        return None, f"rect {(rl, rt, rr, rb)} out of capture bounds {bounds_rect}"

    text = str(payload["text"] or "")
    explanation = enforce_hinglish_only(str(payload["explanation"] or ""), fallback="Action ready.")
    destructive = bool(payload["destructive"]) or is_destructive_action(action, text)

    return (
        VlmActionPlan(
            action=action,
            target_id=target_id,
            rect=(rl, rt, rr, rb),
            text=text,
            explanation=explanation,
            destructive=destructive,
        ),
        "OK",
    )


def plan_screen_action(
    llm_client: Any,
    user_goal: str,
    *,
    boxes: list[SomBox],
    screenshot: Image.Image,
    bounds_rect: tuple[int, int, int, int],
) -> tuple[VlmActionPlan | None, str]:
    """Ask cloud VLM (Gemini vision -> NVIDIA NIM failover) for strict SoM JSON action plan."""
    annotated = annotate_som_boxes(screenshot, boxes)
    jpeg_bytes = encode_screen_jpeg(annotated, quality=DEFAULT_JPEG_QUALITY)
    elements_json = json.dumps(build_som_element_list(boxes), ensure_ascii=True)
    prompt = (
        f"Goal: {enforce_hinglish_only(user_goal)}\n"
        f"Visible UI elements: {elements_json}\n"
        'Respond ONLY with strict JSON: {"action":"click|double_click|type|scroll|hotkey|open_app",'
        '"target_id":<int or null>,"rect":[l,t,r,b],"text":"<string>",'
        '"explanation":"<short Roman Hinglish explanation>","destructive":<bool>}'
    )
    res = llm_client.vision(prompt, jpeg_bytes)
    return validate_vlm_action_json(res.text, boxes=boxes, bounds_rect=bounds_rect)


def is_destructive_action(
    action_type: str,
    command_text: str = "",
    *,
    captured_app: str = "",
    target_app: str = "",
) -> bool:
    """Detect >=30 destructive English/Hinglish phrases + any action escaping the captured app."""
    act = (action_type or "").strip().lower()
    if act in DESTRUCTIVE_KEYWORDS:
        return True
    tokens = set(re.findall(r"[a-z_-]+", (command_text or "").lower()))
    if tokens & DESTRUCTIVE_KEYWORDS:
        return True
    if _DESTRUCTIVE_PHRASES_RE.search(f"{act} {command_text}"):
        return True
    cap_clean = (captured_app or "").strip().lower()
    tgt_clean = (target_app or "").strip().lower()
    if cap_clean and tgt_clean and cap_clean != tgt_clean:
        return True
    return False


class ScreenAgent:
    """Guarded Guide Mode & Act Mode Screen-Control executor with Revalidation, Esc kill-switch & Confirmation Lock."""

    def __init__(
        self,
        kill_switch: EscKillSwitch | None = None,
        click_fn: Callable[[int, int], None] | None = None,
        double_click_fn: Callable[[int, int], None] | None = None,
        type_fn: Callable[[str], None] | None = None,
        scroll_fn: Callable[[int, int, int], None] | None = None,
        hotkey_fn: Callable[[str], None] | None = None,
        revalidate_fn: Callable[[int | None, tuple[int, int, int, int]], tuple[int, int, int, int] | None] | None = None,
        confirm_fn: Callable[[str, str], bool] | None = None,
        step_logger: Callable[[str], None] | None = None,
    ) -> None:
        self.kill_switch = kill_switch or EscKillSwitch()
        self._click_fn = click_fn or self._default_click
        self._double_click_fn = double_click_fn or self._default_double_click
        self._type_fn = type_fn or self._default_type
        self._scroll_fn = scroll_fn or self._default_scroll
        self._hotkey_fn = hotkey_fn or self._default_hotkey
        self._revalidate_fn = revalidate_fn
        self._confirm_fn = confirm_fn
        self._step_logger = step_logger

    def _log(self, line: str) -> None:
        if self._step_logger is not None:
            self._step_logger(enforce_hinglish_only(line))

    @staticmethod
    def _default_click(x: int, y: int) -> None:
        from jimmy_desktop.vision.human_motion import human_path, settle_before_click

        drv = Win32InputDriver()
        for pt in human_path(drv.get_cursor_pos(), (int(x), int(y)), slow=True):
            drv.move(pt.x, pt.y)
        time.sleep(settle_before_click() / 1000.0)
        drv.click("left", 1)

    @staticmethod
    def _default_double_click(x: int, y: int) -> None:
        from jimmy_desktop.vision.human_motion import human_path, settle_before_click

        drv = Win32InputDriver()
        for pt in human_path(drv.get_cursor_pos(), (int(x), int(y)), slow=True):
            drv.move(pt.x, pt.y)
        time.sleep(settle_before_click() / 1000.0)
        drv.click("left", 2)

    @staticmethod
    def _default_type(text: str) -> None:
        Win32InputDriver().type_unicode_text(text, char_delay_ms=15)

    @staticmethod
    def _default_scroll(x: int, y: int, amount: int) -> None:
        from jimmy_desktop.vision.human_motion import wheel_path

        drv = Win32InputDriver()
        drv.move(int(x), int(y))
        for ws in wheel_path(int(amount) * 120 if abs(int(amount)) < 40 else int(amount)):
            if ws.delay_ms > 0:
                time.sleep(ws.delay_ms / 1000.0)
            drv.scroll(ws.dy)

    @staticmethod
    def _default_hotkey(combo: str) -> None:
        Win32InputDriver().press_shortcut(combo)

    def execute_step(
        self,
        action_type: str,
        mode: str = "guide",
        target_rect: tuple[int, int, int, int] | None = None,
        screen_rect: tuple[int, int, int, int] = (0, 0, 1366, 768),
        text: str = "",
        confirmed: bool = False,
        destructive_lock: bool = True,  # Kept for signature compatibility; ALWAYS enforced as True
        target_id: int | None = None,
        captured_app: str = "",
        target_app: str = "",
        explanation: str = "",
    ) -> AgentExecutionResult:
        """Execute Guide highlight or guarded Act step (Destructive Confirmation Lock cannot be disabled)."""
        del destructive_lock  # Destructive Confirmation Lock cannot be disabled (P3/P6 hard guardrail)

        if self.kill_switch.is_aborted:
            self.kill_switch.release_held_inputs()
            return AgentExecutionResult(False, mode, "Aborted by Esc kill-switch.", aborted=True)

        if is_destructive_action(action_type, text, captured_app=captured_app, target_app=target_app):
            is_ok = bool(confirmed)
            if not is_ok and self._confirm_fn is not None:
                is_ok = bool(self._confirm_fn(action_type, explanation or text or f"External/destructive: {action_type}"))
            if not is_ok:
                msg = f"Confirmation required before destructive action '{action_type}'."
                self._log(f"[BLOCKED] {msg}")
                return AgentExecutionResult(False, mode, msg, requires_confirmation=True)

        # Guide Mode NEVER clicks, scrolls, hotkeys, or types
        if mode == "guide":
            msg = enforce_hinglish_only(explanation or f"Guide Mode: highlighting target for '{action_type}'.")
            self._log(f"[GUIDE] {msg}")
            return AgentExecutionResult(ok=True, mode="guide", message=msg, highlight_rect=target_rect)

        # Pre-act UIA target revalidation hook
        active_rect = target_rect
        if self._revalidate_fn is not None and target_rect is not None:
            fresh_rect = self._revalidate_fn(target_id, target_rect)
            if fresh_rect is None:
                msg = "Aborted: target UI element missing or moved before act."
                self._log(f"[ABORT] {msg}")
                return AgentExecutionResult(False, "act", msg, aborted=True)
            dx = abs((fresh_rect[0] + fresh_rect[2]) // 2 - (target_rect[0] + target_rect[2]) // 2)
            dy = abs((fresh_rect[1] + fresh_rect[3]) // 2 - (target_rect[1] + target_rect[3]) // 2)
            if dx > 32 or dy > 32:
                msg = f"Aborted: target moved unexpectedly ({dx}x{dy}px)."
                self._log(f"[ABORT] {msg}")
                return AgentExecutionResult(False, "act", msg, aborted=True)
            active_rect = fresh_rect

        # Act Mode actions
        if action_type in ("click", "double_click") and active_rect is not None:
            cx = (active_rect[0] + active_rect[2]) // 2
            cy = (active_rect[1] + active_rect[3]) // 2
            # Clamp inside target rect AND on-screen
            cx = max(active_rect[0], min(active_rect[2], cx))
            cy = max(active_rect[1], min(active_rect[3], cy))
            clamped_x, clamped_y = clamp_screen_position(cx, cy, 1, 1, screen_rect)
            if self.kill_switch.is_aborted:
                self.kill_switch.release_held_inputs()
                return AgentExecutionResult(False, mode, "Aborted mid-flight by Esc.", aborted=True)
            if action_type == "double_click":
                self._double_click_fn(clamped_x, clamped_y)
            else:
                self._click_fn(clamped_x, clamped_y)
            msg = f"{action_type} at ({clamped_x}, {clamped_y})."
            self._log(f"[ACT] {msg}")
            return AgentExecutionResult(True, "act", msg, data={"x": clamped_x, "y": clamped_y})

        if action_type in ("type", "type_text"):
            if self.kill_switch.is_aborted:
                self.kill_switch.release_held_inputs()
                return AgentExecutionResult(False, mode, "Aborted mid-flight by Esc.", aborted=True)
            self._type_fn(text)
            msg = f"Typed {len(text)} characters."
            self._log(f"[ACT] {msg}")
            return AgentExecutionResult(True, "act", msg)

        if action_type == "scroll":
            cx, cy = (
                ((active_rect[0] + active_rect[2]) // 2, (active_rect[1] + active_rect[3]) // 2)
                if active_rect is not None
                else (screen_rect[2] // 2, screen_rect[3] // 2)
            )
            clamped_x, clamped_y = clamp_screen_position(cx, cy, 1, 1, screen_rect)
            try:
                amount = int(text) if text.strip().lstrip("+-").isdigit() else -3
            except Exception:
                amount = -3
            self._scroll_fn(clamped_x, clamped_y, amount)
            msg = f"Scrolled {amount} at ({clamped_x}, {clamped_y})."
            self._log(f"[ACT] {msg}")
            return AgentExecutionResult(True, "act", msg)

        if action_type == "hotkey":
            if self.kill_switch.is_aborted:
                self.kill_switch.release_held_inputs()
                return AgentExecutionResult(False, mode, "Aborted mid-flight by Esc.", aborted=True)
            self._hotkey_fn(text)
            msg = f"Hotkey {text}."
            self._log(f"[ACT] {msg}")
            return AgentExecutionResult(True, "act", msg)

        if action_type == "open_app":
            exe = ALLOWED_APPS.get(text.strip().lower())
            if not exe:
                return AgentExecutionResult(False, "act", f"App '{text}' not in allowlist.")
            if sys.platform == "win32":
                subprocess.Popen([exe], shell=False)
            msg = f"Launched {exe}."
            self._log(f"[ACT] {msg}")
            return AgentExecutionResult(True, "act", msg)

        return AgentExecutionResult(False, mode, f"Unsupported action '{action_type}'.")

    def execute_sequence(
        self,
        steps: list[dict[str, Any]],
        mode: str = "act",
        screen_rect: tuple[int, int, int, int] = (0, 0, 1366, 768),
        captured_app: str = "",
    ) -> list[AgentExecutionResult]:
        """Run <= 10 steps with global Esc kill-switch listener active during act mode."""
        if len(steps) > MAX_AGENT_STEPS:
            return [
                AgentExecutionResult(
                    False,
                    mode,
                    f"Blocked: {len(steps)} steps exceed safety cap of {MAX_AGENT_STEPS}.",
                )
            ]

        results: list[AgentExecutionResult] = []
        if mode == "act":
            self.kill_switch.start_global_listener()
        try:
            for st in steps:
                if self.kill_switch.is_aborted:
                    self.kill_switch.release_held_inputs()
                    results.append(AgentExecutionResult(False, mode, "Aborted by Esc.", aborted=True))
                    break
                res = self.execute_step(
                    action_type=str(st.get("action_type", st.get("action", ""))),
                    mode=mode,
                    target_rect=st.get("target_rect", st.get("rect")),
                    screen_rect=screen_rect,
                    text=str(st.get("text", "")),
                    confirmed=bool(st.get("confirmed", False)),
                    target_id=st.get("target_id"),
                    captured_app=captured_app,
                    target_app=str(st.get("target_app", "")),
                    explanation=str(st.get("explanation", "")),
                )
                results.append(res)
                if res.aborted or not res.ok:
                    break
        finally:
            if mode == "act":
                self.kill_switch.stop_global_listener()
        return results
