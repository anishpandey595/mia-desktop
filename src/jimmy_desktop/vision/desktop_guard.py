"""Closed-loop DesktopGuard & fast numpy 240x108 pixel-diff verification (Jiwa guard.js & review.js port)."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from jimmy_desktop.vision.uia_windows import UIAControl, UIASnapshot
from jimmy_desktop.vision.win_input import UserTakeoverError, WindowChangedError

PATCH_W = 240
PATCH_H = 108
CHANNEL_SUM_DIFF_THRESH = 84
MAX_DIFF_PIXELS_CAP = 320
DIFF_RATIO_THRESH = 0.003
REPEAT_CLICK_DIST_PX = 5.0

NO_CHANGE_CLICK_MSG = (
    "No visible change near the click. Inspect the new image for effects elsewhere. "
    "Do not repeat the click or assume it worked."
)
NO_CHANGE_OTHER_MSG = "No visible change on screen. Inspect the new image before continuing."


class GuardChangedError(RuntimeError):
    """Raised when screen pixels or target control shifted before input was sent."""

    def __init__(self, message: str, *, recover: str | None = None) -> None:
        super().__init__(message)
        self.changed = True
        self.recover = recover


class DuplicateClickBlockedError(RuntimeError):
    """Raised when the model attempts to repeat an unverified click on the same spot/control."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.recover = message


MAX_CONSECUTIVE_CLICK_MISSES = 2


class AntiLoopRecoveryError(RuntimeError):
    """Raised after 2 consecutive raw clicks with negligible pixel diff; returns structured recovery hints."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.recover = message


def _to_rgb_array(image: Any) -> np.ndarray | None:
    if image is None:
        return None
    if isinstance(image, np.ndarray):
        arr = image
    elif hasattr(image, "convert"):
        arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
    else:
        return None
    if arr.ndim != 3 or arr.shape[2] < 3 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return None
    return arr[:, :, :3].astype(np.int16, copy=False)


def _crop_patch_bounds(width: int, height: int, step: dict[str, Any]) -> tuple[int, int, int, int]:
    action = str(step.get("action") or "").lower()
    if "click" not in action or step.get("x") is None or step.get("y") is None:
        return (0, 0, width, height)
    pw = min(PATCH_W, width)
    ph = min(PATCH_H, height)
    cx = int(round((float(step["x"]) * width) / 1000.0))
    cy = int(round((float(step["y"]) * height) / 1000.0))
    left = min(max(0, width - pw), max(0, cx - pw // 2))
    top = min(max(0, height - ph), max(0, cy - ph // 2))
    return (left, top, left + pw, top + ph)


def patch_matches(
    before_img: Any,
    after_img: Any,
    step: dict[str, Any],
    ignore_boxes: list[dict[str, float] | tuple[float, float, float, float]] | None = None,
) -> bool:
    """Return True if before & after patches match within Jiwa's 240x108 RGB channel-sum diff threshold (>84)."""
    a_full = _to_rgb_array(before_img)
    b_full = _to_rgb_array(after_img)
    if a_full is None or b_full is None:
        return False
    if a_full.shape != b_full.shape:
        return False

    h, w, _ = a_full.shape
    l, t, r, b = _crop_patch_bounds(w, h, step)
    patch_a = a_full[t:b, l:r, :]
    patch_b = b_full[t:b, l:r, :]
    ph, pw, _ = patch_a.shape
    total_pixels = ph * pw
    if total_pixels <= 0:
        return False

    # RGB channel-sum diff > 84
    diff_sum = np.abs(patch_a - patch_b).sum(axis=2)
    changed_mask = diff_sum > CHANNEL_SUM_DIFF_THRESH

    # Exclude cursor ignore boxes (normalized 0..1000 coordinates)
    if ignore_boxes:
        for box in ignore_boxes:
            if isinstance(box, dict):
                bl = float(box.get("left", 0.0))
                bt = float(box.get("top", 0.0))
                br = float(box.get("right", 0.0))
                bb = float(box.get("bottom", 0.0))
            elif isinstance(box, (tuple, list)) and len(box) == 4:
                bl, bt, br, bb = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
            else:
                continue
            ix0 = max(0, int(math.floor((bl * w) / 1000.0)) - l)
            iy0 = max(0, int(math.floor((bt * h) / 1000.0)) - t)
            ix1 = min(pw, int(math.ceil((br * w) / 1000.0)) - l)
            iy1 = min(ph, int(math.ceil((bb * h) / 1000.0)) - t)
            if ix1 > ix0 and iy1 > iy0:
                changed_mask[iy0:iy1, ix0:ix1] = False

    different = int(np.count_nonzero(changed_mask))
    limit = min(MAX_DIFF_PIXELS_CAP, int(math.ceil(total_pixels * DIFF_RATIO_THRESH)))
    return different <= limit


def _norm_label(s: str) -> str:
    return " ".join((s or "").strip().lower().split())


def name_score(target: str, label: str) -> int:
    """Jiwa nameScore: exact match = 3, substring match = 2, else 0."""
    t = _norm_label(target)
    l = _norm_label(label)
    if not t or not l:
        return 0
    if t == l:
        return 3
    if t in l or l in t:
        return 2
    return 0


def _to_norm(px: float, py: float, bounds: tuple[int, int, int, int]) -> tuple[float, float]:
    bx, by, bw, bh = bounds
    nx = max(0.0, min(1000.0, ((px - bx) / max(1.0, float(bw))) * 1000.0))
    ny = max(0.0, min(1000.0, ((py - by) / max(1.0, float(bh))) * 1000.0))
    return (round(nx, 2), round(ny, 2))


def _to_phys(nx: float, ny: float, bounds: tuple[int, int, int, int]) -> tuple[float, float]:
    bx, by, bw, bh = bounds
    return (bx + (float(nx) * bw) / 1000.0, by + (float(ny) * bh) / 1000.0)


@dataclass
class _AttemptRecord:
    action: str
    px: float
    py: float
    control_id: str = ""
    target: str = ""


class DesktopGuard:
    """Closed-loop aiming, pre-click freshness, post-move recheck, post-action pixel-diff & self-correction."""

    def __init__(self, *, sleep_fn: Callable[[float], None] | None = None) -> None:
        self._sleep = sleep_fn or time.sleep
        self.last_frame: Any = None
        self.last_snapshot: UIASnapshot | None = None
        self.unverified: bool = False
        self._blocked_repeat: _AttemptRecord | None = None
        self._current_attempt: _AttemptRecord | None = None
        self._last_aimed_control: UIAControl | None = None
        self._consecutive_click_misses: int = 0

    @property
    def consecutive_click_misses(self) -> int:
        return self._consecutive_click_misses

    def reset_turn(self) -> None:
        self.unverified = False
        self._blocked_repeat = None
        self._current_attempt = None
        self._last_aimed_control = None
        self._consecutive_click_misses = 0

    @staticmethod
    def build_recovery_guidance(snapshot: UIASnapshot | None = None) -> str:
        """Build structured recovery hints listing active UIA controls + Layer 0/1/2 alternatives."""
        names: list[str] = []
        if snapshot is not None:
            for c in getattr(snapshot, "controls", ()) or ():
                nm = str(getattr(c, "name", "") or "").strip()
                if nm and nm not in names:
                    names.append(nm)
                if len(names) >= 8:
                    break
        ctrl_hint = f" Active UIA controls: {', '.join(names)}." if names else ""
        return (
            "2 consecutive clicks had no effect — stopping blind clicks. "
            "Use save_dialog (for #32770 Save As), browser_action (for tabs/URLs/Google), "
            "click_element (for named Windows controls), or zoom_region (for small webpage icons)."
            f"{ctrl_hint}"
        )

    def observe(self, frame: Any, snapshot: UIASnapshot | None = None) -> None:
        self.last_frame = frame
        if snapshot is not None:
            self.last_snapshot = snapshot

    @property
    def last_aimed_control(self) -> UIAControl | None:
        return self._last_aimed_control

    def aim(
        self,
        step: dict[str, Any],
        snapshot: UIASnapshot | None,
        screen_bounds: tuple[int, int, int, int],
    ) -> dict[str, Any]:
        """Snap clicks onto the center of the best-matching UIA control (exact=3, substring=2, or smallest containing)."""
        self._last_aimed_control = None
        action = str(step.get("action") or "").lower()
        if "click" not in action or snapshot is None or not snapshot.controls:
            return dict(step)

        bx, by, bw, bh = screen_bounds
        max_dim = float(max(bw, bh, 1))
        has_xy = step.get("x") is not None and step.get("y") is not None
        px, py = _to_phys(float(step["x"]), float(step["y"]), screen_bounds) if has_xy else (bx + bw / 2.0, by + bh / 2.0)
        target = str(step.get("target") or "").strip()

        _CONTAINER_ROLES = frozenset({"pane", "document", "window", "group", "custom", "scrollbar", "toolbar", "header"})
        _LEAF_CLICK_ROLES = frozenset({"button", "menuitem", "tabitem", "listitem", "checkbox", "radiobutton", "hyperlink", "treeitem", "combobox", "edit"})

        best_ctrl: UIAControl | None = None
        if target:
            best_rank: tuple[int, float] = (0, float("inf"))
            for ctrl in snapshot.controls:
                role_low = str(getattr(ctrl, "role", "") or "").strip().lower()
                if role_low in _CONTAINER_ROLES:
                    continue
                sc = name_score(target, ctrl.name)
                if sc == 0:
                    continue
                cx, cy = ctrl.center
                dist = math.hypot(cx - px, cy - py) if has_xy else 0.0
                # Exact match allowed within 20% of max screen dim; substring within 8%
                max_dist = (0.20 if sc == 3 else 0.08) * max_dim
                if has_xy and dist > max_dist:
                    continue
                cand_rank = (sc, -dist)
                if sc > best_rank[0] or (sc == best_rank[0] and dist < -best_rank[1]):
                    best_rank = cand_rank
                    best_ctrl = ctrl

        if best_ctrl is None and has_xy:
            # ONLY snap to a small interactive leaf widget whose center is within 32px of (px, py);
            # NEVER snap raw webpage/YouTube clicks to a giant Pane/Document/Group container!
            containing = []
            for c in snapshot.controls:
                if not c.contains(px, py):
                    continue
                role_low = str(getattr(c, "role", "") or "").strip().lower()
                if role_low and role_low not in _LEAF_CLICK_ROLES:
                    continue
                cw = float(getattr(c, "width", 9999.0))
                ch = float(getattr(c, "height", 9999.0))
                if cw > 260.0 or ch > 72.0:
                    continue
                cx, cy = c.center
                if math.hypot(cx - px, cy - py) <= 32.0:
                    containing.append(c)
            if containing:
                best_ctrl = min(containing, key=lambda c: c.area)

        out = dict(step)
        if best_ctrl is not None:
            self._last_aimed_control = best_ctrl
            nx, ny = _to_norm(*best_ctrl.center, screen_bounds)
            out["x"] = nx
            out["y"] = ny
            if not out.get("target"):
                out["target"] = best_ctrl.name
            out["_control_id"] = best_ctrl.id
            out["_control_label"] = best_ctrl.name
            out["_control_role"] = best_ctrl.role
        return out

    def _is_duplicate_repeat(self, step: dict[str, Any], screen_bounds: tuple[int, int, int, int]) -> bool:
        prev = self._blocked_repeat
        if prev is None:
            return False
        action = str(step.get("action") or "").lower()
        if "click" not in action or action != prev.action:
            return False
        cid = str(step.get("_control_id") or "")
        if prev.control_id and cid and cid == prev.control_id:
            return True
        if step.get("x") is not None and step.get("y") is not None:
            px, py = _to_phys(float(step["x"]), float(step["y"]), screen_bounds)
            if math.hypot(px - prev.px, py - prev.py) < REPEAT_CLICK_DIST_PX:
                return True
        return False

    def before(
        self,
        step: dict[str, Any],
        current_frame: Any,
        screen_bounds: tuple[int, int, int, int],
        *,
        ignore_boxes: list[Any] | None = None,
    ) -> Any:
        """Check duplicate repeat blocker & pre-input patch freshness; returns baseline frame."""
        if self._is_duplicate_repeat(step, screen_bounds):
            raise DuplicateClickBlockedError(
                "Blocked repeating the exact same click that had no effect. "
                "Try another way: the correct element, a slightly different point inside it, "
                "double_click, the keyboard, or scrolling."
            )

        action = str(step.get("action") or "").lower()
        if "click" in action and self.last_frame is not None and current_frame is not None:
            if not patch_matches(self.last_frame, current_frame, step, ignore_boxes=ignore_boxes):
                raise GuardChangedError("Screen changed before click could be sent.")

        if "click" in action and step.get("x") is not None and step.get("y") is not None:
            px, py = _to_phys(float(step["x"]), float(step["y"]), screen_bounds)
            self._current_attempt = _AttemptRecord(
                action=action,
                px=px,
                py=py,
                control_id=str(step.get("_control_id") or ""),
                target=str(step.get("target") or ""),
            )
        else:
            self._current_attempt = None

        return current_frame if current_frame is not None else self.last_frame

    def recheck(
        self,
        before_frame: Any,
        current_frame: Any,
        step: dict[str, Any],
        *,
        probe_fn: Callable[[], UIAControl | None] | None = None,
        ignore_boxes: list[Any] | None = None,
    ) -> None:
        """Verify target control / pixels did not shift after the curved mouse move finished."""
        expected_id = str(step.get("_control_id") or "")
        if probe_fn is not None and expected_id:
            probed = probe_fn()
            if probed is not None and probed.id and probed.id != expected_id:
                raise GuardChangedError("Target control moved under the cursor before clicking.")
        if before_frame is not None and current_frame is not None:
            if not patch_matches(before_frame, current_frame, step, ignore_boxes=ignore_boxes):
                raise GuardChangedError("Screen changed right before clicking.")

    @staticmethod
    def should_defer_click_diff(step: dict[str, Any], next_step: dict[str, Any] | None = None) -> bool:
        """Return True for focus-clicks on blank input fields or clicks immediately followed by 'type'."""
        action = str(step.get("action") or "").lower()
        if "click" not in action:
            return False
        if str(step.get("_control_role") or "").lower() == "field":
            return True
        if next_step is not None and str(next_step.get("action") or "").lower() == "type":
            return True
        return False

    def after(
        self,
        before_frame: Any,
        capture_fn: Callable[[], Any],
        step: dict[str, Any],
        *,
        ignore_boxes: list[Any] | None = None,
        retry_delay_ms: int = 120,
    ) -> tuple[bool, str, Any]:
        """Compare fresh screenshot (retrying once after 120ms if unchanged); returns (changed, note, fresh_frame)."""
        fresh = capture_fn()
        if before_frame is None or fresh is None:
            self.unverified = False
            self._blocked_repeat = None
            return True, "", fresh

        unchanged = patch_matches(before_frame, fresh, step, ignore_boxes=ignore_boxes)
        if unchanged and retry_delay_ms > 0:
            self._sleep(float(retry_delay_ms) / 1000.0)
            fresh = capture_fn()
            unchanged = patch_matches(before_frame, fresh, step, ignore_boxes=ignore_boxes)

        self.last_frame = fresh
        if unchanged:
            self.unverified = True
            self._blocked_repeat = self._current_attempt
            action = str(step.get("action") or "").lower()
            if "click" in action:
                self._consecutive_click_misses += 1
            note = NO_CHANGE_CLICK_MSG if "click" in action else NO_CHANGE_OTHER_MSG
            return False, note, fresh

        self.unverified = False
        self._blocked_repeat = None
        self._consecutive_click_misses = 0
        return True, "", fresh

    def refind(
        self,
        step: dict[str, Any],
        snapshot_fn: Callable[[], UIASnapshot | None],
        screen_bounds: tuple[int, int, int, int],
    ) -> dict[str, Any] | None:
        """In hands_free mode, re-locate a moved control once via a fresh UIA snapshot."""
        target = str(step.get("target") or step.get("_control_label") or "").strip()
        if not target:
            return None
        fresh_snap = snapshot_fn()
        if fresh_snap is None or not fresh_snap.controls:
            return None
        self.last_snapshot = fresh_snap
        best: UIAControl | None = None
        best_sc = 0
        for ctrl in fresh_snap.controls:
            sc = name_score(target, ctrl.name)
            if sc > best_sc:
                best_sc = sc
                best = ctrl
        if best is None:
            return None
        nx, ny = _to_norm(*best.center, screen_bounds)
        updated = dict(step)
        updated["x"] = nx
        updated["y"] = ny
        updated["_control_id"] = best.id
        updated["_control_label"] = best.name
        updated["_control_role"] = best.role
        return updated

    @staticmethod
    def stopped_by_person(error: BaseException) -> bool:
        if isinstance(error, UserTakeoverError):
            return True
        msg = str(error or "").lower()
        return any(tok in msg for tok in ("took control", "aborted by esc", "cancelled", "action cancelled"))

    def recover_change(
        self,
        error: BaseException,
        step: dict[str, Any],
        *,
        approval_mode: str = "sensitive",
        remaining: bool = False,
    ) -> str | None:
        """Return model-facing recovery note for recoverable errors in hands_free/sensitive modes, else None to re-raise."""
        if self.stopped_by_person(error):
            return None
        skipped = " Remaining actions were skipped." if remaining else ""
        rec = getattr(error, "recover", None)
        if isinstance(rec, str) and rec and approval_mode in ("hands_free", "sensitive"):
            return rec + skipped
        if isinstance(error, (GuardChangedError, WindowChangedError)):
            action = str(step.get("action") or "").lower()
            if action == "type":
                base = "The active window changed while typing, so typing stopped. Some text may already be entered."
            elif action == "press":
                base = "The active window changed, so the shortcut was not sent."
            else:
                base = "The screen changed before the click. Locate the control again in the fresh screenshot."
            return base + skipped
        if approval_mode == "hands_free":
            return f"Step '{step.get('action')}' failed ({error}). Inspect the new screenshot and try another safe control.{skipped}"
        return None


__all__ = [
    "AntiLoopRecoveryError",
    "CHANNEL_SUM_DIFF_THRESH",
    "DIFF_RATIO_THRESH",
    "DesktopGuard",
    "DuplicateClickBlockedError",
    "GuardChangedError",
    "MAX_CONSECUTIVE_CLICK_MISSES",
    "MAX_DIFF_PIXELS_CAP",
    "NO_CHANGE_CLICK_MSG",
    "NO_CHANGE_OTHER_MSG",
    "PATCH_H",
    "PATCH_W",
    "REPEAT_CLICK_DIST_PX",
    "name_score",
    "patch_matches",
]
