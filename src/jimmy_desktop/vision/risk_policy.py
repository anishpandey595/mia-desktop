"""Local risk classifier (Jiwa cost.js port), approval policy, verified prompt formatter & Dynamic Esc Kill-Switch."""

from __future__ import annotations

import contextlib
import ctypes
import re
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterator

# Risk order: model `effect` can ONLY increase risk rank, NEVER downgrade local risk!
RISK_RANK: dict[str, int] = {
    "none": 0,
    "move": 1,
    "agree": 2,
    "send": 3,
    "unknown": 4,
    "run": 5,
    "delete": 6,
    "pay": 7,
}

# Actions where spoken "Allow" is strictly prohibited (must be confirmed manually)
HAND_ONLY_RISKS: frozenset[str] = frozenset({"pay", "delete", "run", "unknown"})

_PAY_RE = re.compile(
    r"\b(?:pay|pay\s+now|checkout|buy|buy\s+now|purchase|order|place\s+order|subscribe|book\s+now|"
    r"transfer|paise\s+bhej|payment|khareed|kharido|bhugtan)\b",
    re.IGNORECASE,
)
_DELETE_RE = re.compile(
    r"\b(?:delete|remove|erase|trash|uninstall|format|wipe|destroy|empty\s+trash|clear\s+all|"
    r"drop|truncate|hata\s+do|mitao|sab\s+delete|delete\s+kar)\b",
    re.IGNORECASE,
)
_SEND_RE = re.compile(
    r"\b(?:send|post|publish|tweet|submit|reply|share|forward|bhej|bhejo|mail\s+bhej|message\s+bhej)\b",
    re.IGNORECASE,
)
_MOVE_RE = re.compile(
    r"\b(?:move|rename|overwrite|replace|cut|naam\s+badlo)\b",
    re.IGNORECASE,
)
_AGREE_RE = re.compile(
    r"\b(?:agree|accept|allow|grant|install|authorize|confirm\s+terms|trust|enable\s+access|"
    r"manzoor|install\s+kar)\b",
    re.IGNORECASE,
)
_RUN_RE = re.compile(
    r"\b(?:run|execute|terminal|powershell|cmd|bash|script|shutdown|restart|reboot|regedit|diskpart|taskkill)\b",
    re.IGNORECASE,
)

_TERMINAL_APPS: frozenset[str] = frozenset(
    {"cmd.exe", "powershell.exe", "pwsh.exe", "wt.exe", "windowsterminal.exe", "bash.exe", "mintty.exe"}
)
_MESSENGER_MAIL_APPS: frozenset[str] = frozenset(
    {"outlook.exe", "thunderbird.exe", "slack.exe", "discord.exe", "teams.exe", "whatsapp.exe", "telegram.exe"}
)

_SAFE_READ_ONLY_ACTIONS: frozenset[str] = frozenset({"move", "scroll", "wait", "focus", "minimize_window", "maximize_window", "restore_window", "snap_left", "snap_right"})
# Safe read/navigation/app-launch actions that MUST NEVER be elevated to RUN by an LLM effect="run" tag.
_SAFE_NO_RUN_ELEVATION_ACTIONS: frozenset[str] = frozenset({
    "youtube_search",
    "google_search",
    "open",
    "focus",
    "snap_left",
    "snap_right",
    "minimize_window",
    "maximize_window",
    "restore_window",
    "scroll",
    "wait",
    "move",
})
_RISKY_SHORTCUTS: dict[str, str] = {
    "alt+f4": "delete",
    "delete": "delete",
    "primary+enter": "send",
}


@dataclass(frozen=True)
class RiskAssessment:
    local_risk: str
    model_effect: str
    effective_risk: str
    needs_approval: bool
    voice_approval_allowed: bool
    unlabelled_click: bool
    reason: str


def escape_control_chars(text: str, *, preserve_whitespace: bool = False) -> str:
    """Escape control/invisible Unicode chars as [U+XXXX] so approval dialogs show exact literal text.

    When preserve_whitespace=True, standard '\\n' (U+000A) and '\\t' (U+0009) are kept intact so
    pre-formatted multiline dialog descriptions never render literal '[U+000A]'.
    """
    out: list[str] = []
    for ch in str(text or ""):
        if preserve_whitespace and ch in ("\n", "\t"):
            out.append(ch)
            continue
        cp = ord(ch)
        if cp < 0x20 or (0x7F <= cp <= 0x9F) or (0x200B <= cp <= 0x200F) or (0x202A <= cp <= 0x202E) or cp == 0xFEFF:
            out.append(f"[U+{cp:04X}]")
        else:
            out.append(ch)
    return "".join(out)


def _classify_text_keywords(text: str) -> str:
    s = (text or "").strip()
    if not s:
        return "none"
    if _PAY_RE.search(s):
        return "pay"
    if _DELETE_RE.search(s):
        return "delete"
    if _RUN_RE.search(s):
        return "run"
    if _SEND_RE.search(s):
        return "send"
    if _AGREE_RE.search(s):
        return "agree"
    if _MOVE_RE.search(s):
        return "move"
    return "none"


def _max_risk(a: str, b: str) -> str:
    ra = RISK_RANK.get(a, RISK_RANK["unknown"])
    rb = RISK_RANK.get(b, RISK_RANK["unknown"])
    return a if ra >= rb else b


def classify_step_risk(
    step: dict[str, Any],
    *,
    control_label: str = "",
    foreground_app: str = "",
    approval_mode: str = "sensitive",
) -> RiskAssessment:
    """Locally classify step risk from AX label, foreground app & shortcut; LLM effect can ONLY increase risk."""
    action = str(step.get("action") or "").strip().lower()
    model_effect = str(step.get("effect") or "none").strip().lower()
    if model_effect not in RISK_RANK:
        model_effect = "unknown"

    app_base = (foreground_app or "").strip().lower().rsplit("\\", 1)[-1].rsplit("/", 1)[-1]
    label = (control_label or "").strip()
    text_arg = str(step.get("text") or "")

    local_risk = "none"
    reason = "routine action"
    unlabelled_click = False

    if "click" in action:
        if not label:
            unlabelled_click = True
            local_risk = "unknown"
            reason = "unlabelled click target"
        else:
            kw_risk = _classify_text_keywords(label)
            if kw_risk != "none":
                local_risk = kw_risk
                reason = f"control label '{label[:32]}' matched {kw_risk}"
    elif action == "type":
        if app_base in _TERMINAL_APPS:
            local_risk = "run"
            reason = f"typing into terminal ({app_base})"
        else:
            kw_risk = _classify_text_keywords(text_arg)
            if kw_risk in ("delete", "run", "pay"):
                local_risk = kw_risk
                reason = f"typed text matched {kw_risk}"
    elif action == "press":
        chord = text_arg.strip().lower()
        if chord in _RISKY_SHORTCUTS:
            local_risk = _RISKY_SHORTCUTS[chord]
            reason = f"shortcut '{chord}' classified as {local_risk}"
        elif chord == "enter" and app_base in _TERMINAL_APPS:
            local_risk = "run"
            reason = f"Enter in terminal ({app_base})"
        elif chord == "enter" and app_base in _MESSENGER_MAIL_APPS:
            local_risk = "send"
            reason = f"Enter in messaging/mail app ({app_base})"
    elif action == "close_window":
        local_risk = "none"
    elif action == "open":
        target_app = text_arg.strip().lower()
        if target_app in ("cmd", "powershell", "terminal"):
            local_risk = "run"
            reason = f"launching shell '{target_app}'"

    # Hard security invariant: LLM effect can ONLY increase scrutiny, NEVER downgrade local risk.
    # Exception: never let an accidental model effect="run" turn safe navigation/launch/read actions into RUN prompts.
    model_effect_for_merge = model_effect
    if model_effect == "run" and action in _SAFE_NO_RUN_ELEVATION_ACTIONS and local_risk != "run":
        model_effect_for_merge = "none"
    effective_risk = _max_risk(local_risk, model_effect_for_merge)
    if effective_risk != local_risk and model_effect_for_merge != "none":
        reason = f"elevated by model effect={model_effect_for_merge}"

    mode_norm = (approval_mode or "hands_free").strip().lower()
    mode_norm = {"matters": "sensitive", "never": "hands_free"}.get(mode_norm, mode_norm)

    if mode_norm == "hands_free":
        needs_app = False
    elif mode_norm == "all":
        needs_app = action not in _SAFE_READ_ONLY_ACTIONS or effective_risk != "none"
    else:  # "sensitive"
        needs_app = (effective_risk != "none") or unlabelled_click

    voice_ok = (effective_risk not in HAND_ONLY_RISKS) and (not unlabelled_click)

    return RiskAssessment(
        local_risk=local_risk,
        model_effect=model_effect,
        effective_risk=effective_risk,
        needs_approval=needs_app,
        voice_approval_allowed=voice_ok,
        unlabelled_click=unlabelled_click,
        reason=reason,
    )


def format_verified_question(
    step: dict[str, Any],
    *,
    control_label: str = "",
    foreground_app: str = "",
    risk: RiskAssessment | None = None,
) -> tuple[str, str]:
    """Build (headline, verified_details) using ONLY locally observed facts (zero model-supplied narration)."""
    action = str(step.get("action") or "action").strip().lower()
    app_txt = escape_control_chars(foreground_app or "Active Window")
    label_txt = escape_control_chars(control_label) if control_label else "(unlabelled)"

    if "click" in action:
        headline = f"{action.replace('_', ' ').title()} on {label_txt}"
        details = f"App: {app_txt}\nControl: {label_txt}"
    elif action == "type":
        raw_txt = escape_control_chars(str(step.get("text") or ""))
        headline = f"Type text in {app_txt}"
        details = f"App: {app_txt}\nExact text: {raw_txt}"
    elif action == "press":
        chord = escape_control_chars(str(step.get("text") or ""))
        headline = f"Press shortcut {chord}"
        details = f"App: {app_txt}\nShortcut: {chord}"
    else:
        target = escape_control_chars(str(step.get("text") or step.get("target") or ""))
        headline = f"{action.replace('_', ' ').title()}" + (f" ({target})" if target else "")
        details = f"App: {app_txt}"

    if risk is not None:
        details += f"\nRisk: {risk.effective_risk.upper()} ({risk.reason})"
        if not risk.voice_approval_allowed:
            details += "\nManual confirmation required (voice approval disabled)."
    return headline, details


class DynamicEscKillSwitch:
    """Global Esc abort monitor active ONLY while desktop automation runs, with pass-through for agent Escape."""

    VK_ESCAPE = 0x1B

    def __init__(
        self,
        *,
        on_abort: Callable[[], None] | None = None,
        key_state_fn: Callable[[int], int] | None = None,
        poll_interval_sec: float = 0.02,
    ) -> None:
        self._on_abort = on_abort
        self._key_state_fn = key_state_fn
        self._poll_interval = max(0.005, float(poll_interval_sec))
        self._aborted = threading.Event()
        self._stop_poll = threading.Event()
        self._pass_through = threading.Event()
        self._thread: threading.Thread | None = None
        self._active = False
        self._lock = threading.Lock()

    @property
    def active(self) -> bool:
        return self._active

    @property
    def is_aborted(self) -> bool:
        return self._aborted.is_set()

    def reset(self) -> None:
        self._aborted.clear()

    def trigger(self) -> None:
        if self._pass_through.is_set():
            return
        self._aborted.set()
        if self._on_abort is not None:
            try:
                self._on_abort()
            except Exception:
                pass

    def _is_esc_down(self) -> bool:
        if self._key_state_fn is not None:
            return bool(int(self._key_state_fn(self.VK_ESCAPE)) & 0x8000)
        if sys.platform != "win32":
            return False
        return bool(int(ctypes.windll.user32.GetAsyncKeyState(self.VK_ESCAPE)) & 0x8000)

    def start(self) -> None:
        with self._lock:
            if self._active:
                return
            self._aborted.clear()
            self._stop_poll.clear()
            self._active = True
            t = threading.Thread(target=self._poll_loop, name="MiaEscKillSwitch", daemon=True)
            self._thread = t
            t.start()

    def stop(self) -> None:
        with self._lock:
            self._active = False
            self._stop_poll.set()
            t = self._thread
            self._thread = None
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=0.5)

    def _poll_loop(self) -> None:
        while not self._stop_poll.is_set():
            if not self._pass_through.is_set() and self._is_esc_down():
                self.trigger()
                return
            self._stop_poll.wait(self._poll_interval)

    @contextlib.contextmanager
    def pass_through_escape(self) -> Iterator[None]:
        """Temporarily suspend Esc kill-switch while the agent itself legitimately presses Escape."""
        self._pass_through.set()
        try:
            yield
        finally:
            time.sleep(0.04)
            self._pass_through.clear()


__all__ = [
    "DynamicEscKillSwitch",
    "HAND_ONLY_RISKS",
    "RISK_RANK",
    "RiskAssessment",
    "classify_step_risk",
    "escape_control_chars",
    "format_verified_question",
]
