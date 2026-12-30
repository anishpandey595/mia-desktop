"""End-to-end Jiwa-grade DesktopExecutor combining desktop_tool, human_motion, win_input, uia_windows, desktop_guard & risk_policy."""

from __future__ import annotations

import io
import logging
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from jimmy_desktop.vision.desktop_guard import (
    MAX_CONSECUTIVE_CLICK_MISSES,
    DesktopGuard,
    DuplicateClickBlockedError,
    GuardChangedError,
)
from jimmy_desktop.vision.desktop_tool import (
    DesktopToolValidationError,
    build_som_annotated_jpeg,
    build_zoom_region_crop,
    is_browser_app,
    validate_steps,
)
from jimmy_desktop.vision.human_motion import human_path, settle_before_click, wheel_path
from jimmy_desktop.vision.risk_policy import (
    DynamicEscKillSwitch,
    classify_step_risk,
    format_verified_question,
)
from jimmy_desktop.vision.uia_windows import (
    UIASnapshot,
    WarmBrowserTabReader,
    capture_uia_snapshot,
    probe_uia_point,
)
from jimmy_desktop.vision.win_input import (
    InputGuard,
    UserTakeoverError,
    Win32InputDriver,
    get_primary_monitor_physical_bounds,
    norm_to_physical,
)
from jimmy_desktop.voice.hinglish_guard import enforce_hinglish_only

log = logging.getLogger(__name__)


@dataclass
class DesktopExecutionResult:
    ok: bool
    summary: str
    fresh_jpeg: bytes | None = None
    aborted: bool = False
    stopped_by_user: bool = False
    step_messages: list[str] = field(default_factory=list)
    active_window_title: str = ""
    current_file: str = ""


def extract_current_file_from_title(title: str) -> str:
    """Extract an active filename (e.g. 'notes.txt' from '*notes.txt - Notepad') or '' if none."""
    raw = (title or "").strip()
    if not raw:
        return ""
    # Split common editor/app title suffixes (' - ', ' — ', ' – ')
    head = raw
    for sep in (" - ", " \u2014 ", " \u2013 "):
        if sep in head:
            head = head.split(sep, 1)[0].strip()
            break
    head = head.lstrip("*\u25cf ").strip()
    if not head or head.lower() in ("untitled", "notepad", "new tab", "document1"):
        return ""
    # Return filename if it has a file extension (e.g. .txt, .md, .py, .docx)
    if "." in head and not head.endswith(".") and len(head) <= 120:
        ext = head.rsplit(".", 1)[-1]
        if 1 <= len(ext) <= 8 and ext.isalnum():
            return head
    return ""


def _get_foreground_window_title() -> str:
    if sys.platform != "win32":
        return ""
    try:
        import ctypes

        u32 = ctypes.windll.user32
        hwnd = u32.GetForegroundWindow()
        if not hwnd:
            return ""
        length = int(u32.GetWindowTextLengthW(hwnd) or 0)
        if length <= 0:
            return ""
        buf = ctypes.create_unicode_buffer(length + 1)
        u32.GetWindowTextW(hwnd, buf, length + 1)
        return str(buf.value or "").strip()
    except Exception:
        return ""


def _primary_screen_bounds() -> tuple[int, int, int, int]:
    return get_primary_monitor_physical_bounds()


def _capture_primary_pil_image() -> Any:
    try:
        import mss  # Lazy import
        from PIL import Image  # Lazy import

        with mss.mss() as sct:
            mon = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
            raw = sct.grab(mon)
            return Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
    except Exception:
        return None


def _pil_to_jpeg(img: Any, *, max_dim: int = 1440, quality: int = 78) -> bytes | None:
    if img is None:
        return None
    try:
        from PIL import Image  # Lazy import

        cap_dim = max(320, min(1440, int(max_dim)))
        work = img.copy()
        w, h = work.size
        longest = max(w, h)
        if longest > cap_dim:
            scale = cap_dim / float(longest)
            work = work.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        work.convert("RGB").save(buf, format="JPEG", quality=int(quality))
        return buf.getvalue()
    except Exception:
        return None


def _cursor_ignore_box(pos: tuple[int, int], bounds: tuple[int, int, int, int]) -> dict[str, float]:
    bx, by, bw, bh = bounds
    w = max(1.0, float(bw))
    h = max(1.0, float(bh))
    cx = ((pos[0] - bx) / w) * 1000.0
    cy = ((pos[1] - by) / h) * 1000.0
    pad_x = (24.0 / w) * 1000.0
    pad_y = (24.0 / h) * 1000.0
    return {
        "left": max(0.0, cx - pad_x),
        "top": max(0.0, cy - pad_y),
        "right": min(1000.0, cx + pad_x),
        "bottom": min(1000.0, cy + pad_y),
    }


class DesktopExecutor:
    """Unified closed-loop Jiwa-grade desktop executor with UIA aiming, Bezier motion, takeover & Esc kill-switch."""

    def __init__(
        self,
        *,
        driver: Win32InputDriver | None = None,
        desktop_guard: DesktopGuard | None = None,
        approval_mode_getter: Callable[[], str] | None = None,
        takeover_mode_getter: Callable[[], str] | None = None,
        confirm_fn: Callable[[str, str, bool], bool] | None = None,
        capture_fn: Callable[[], Any] | None = None,
        snapshot_fn: Callable[[], UIASnapshot] | None = None,
        probe_fn: Callable[[str, int, int], Any] | None = None,
        tab_reader: WarmBrowserTabReader | None = None,
        task_files: Any = None,
        vision_overlay: Any = None,
        bounds_fn: Callable[[], tuple[int, int, int, int]] | None = None,
        step_logger: Callable[[str], None] | None = None,
        slow_motion: bool = True,
        sleep_fn: Callable[[float], None] | None = None,
        enable_esc_hook: bool = True,
        auto_zoom_gate: bool = True,
        som_ttl_sec: float = 8.0,
        clock_fn: Callable[[], float] | None = None,
    ) -> None:
        self.driver = driver or Win32InputDriver()
        self.guard = desktop_guard or DesktopGuard(sleep_fn=sleep_fn)
        self._approval_mode_getter = approval_mode_getter or (lambda: "sensitive")
        self._takeover_mode_getter = takeover_mode_getter or (lambda: "standard")
        self._confirm_fn = confirm_fn
        self._capture_fn = capture_fn or _capture_primary_pil_image
        self._snapshot_fn = snapshot_fn or capture_uia_snapshot
        self._probe_fn = probe_fn or probe_uia_point
        self._tab_reader = tab_reader or WarmBrowserTabReader()
        if task_files is None:
            from jimmy_desktop.vision.task_files import TaskFiles

            task_files = TaskFiles()
        self.task_files = task_files
        self._vision_overlay = vision_overlay
        self._bounds_fn = bounds_fn or _primary_screen_bounds
        self._step_logger = step_logger
        self.slow_motion = bool(slow_motion)
        self._sleep = sleep_fn or time.sleep
        self._enable_esc_hook = bool(enable_esc_hook)
        self._auto_zoom_gate = bool(auto_zoom_gate)
        self._som_ttl_sec = max(1.0, float(som_ttl_sec))
        self._clock = clock_fn or time.monotonic
        self._som_cache_marks: dict[int, dict[str, Any]] = {}
        self._som_cache_hwnd: int = 0
        self._som_cache_ts: float = 0.0
        self.kill_switch = DynamicEscKillSwitch(on_abort=self.driver.release_modifiers)

    def _log(self, line: str) -> None:
        if self._step_logger is not None:
            try:
                self._step_logger(enforce_hinglish_only(line))
            except Exception:
                pass

    def close(self) -> None:
        self.kill_switch.stop()
        self._tab_reader.close()

    def _save_screenshot(self, dest_hint: str) -> str:
        img = self._capture_fn()
        if img is None:
            raise RuntimeError("Could not capture screenshot.")
        out_path = self.task_files.save_screenshot(img, folder=(dest_hint or None))
        return f"Screenshot saved to {out_path.name}"

    def _move_human(self, end_px: tuple[int, int], bounds: tuple[int, int, int, int], input_guard: InputGuard) -> tuple[int, int]:
        start = self.driver.get_cursor_pos()
        input_guard.set_expected_cursor(start)
        route = human_path(start, end_px, slow=self.slow_motion, bounds=bounds)
        t0 = time.perf_counter()
        last = start
        for pt in route:
            wait_sec = (pt.t_ms / 1000.0) - (time.perf_counter() - t0)
            if wait_sec > 0.001:
                self._sleep(wait_sec)
            input_guard.check(last)
            last = (pt.x, pt.y)
            self.driver.move(pt.x, pt.y)
            input_guard.set_expected_cursor(last)
        return last

    def _close_browser_tab(self, selector: str, bounds: tuple[int, int, int, int], input_guard: InputGuard) -> str:
        from jimmy_desktop.vision.browser_tabs import close_browser_tabs

        _ok, msg, _count = close_browser_tabs(
            selector,
            tab_reader=self._tab_reader,
            driver=self.driver,
            bounds=bounds,
            input_guard=input_guard,
            slow_motion=self.slow_motion,
            sleep_fn=self._sleep,
        )
        return msg

    def execute_steps(self, raw_steps: list[dict[str, Any]], *, include_fresh_jpeg: bool = True) -> DesktopExecutionResult:
        """Validate and execute 1..8 desktop steps with full Jiwa closed-loop safety."""
        from jimmy_desktop.brain.router import build_safe_search_url
        from jimmy_desktop.system.quick_actions import execute_desktop_quick_action

        approval_mode = (self._approval_mode_getter() or "sensitive").strip().lower()
        takeover_mode = (self._takeover_mode_getter() or "standard").strip().lower()
        bounds = self._bounds_fn()

        # Performance optimization for low-CPU laptops: only walk the full Windows UIA tree when a step
        # actually needs UIA controls/aiming; otherwise use a <1ms Win32 foreground-title snapshot.
        _UIA_ACTIONS = frozenset({"click", "double_click", "right_click", "click_element", "scan_targets", "youtube_search", "close_tab"})
        needs_uia = any(
            isinstance(s, dict) and str(s.get("action") or "").strip().lower() in _UIA_ACTIONS
            for s in (raw_steps or [])
        )
        if needs_uia or self._snapshot_fn is not capture_uia_snapshot:
            snapshot = self._snapshot_fn()
        else:
            fg_t = _get_foreground_window_title()
            snapshot = UIASnapshot(window=fg_t, app=fg_t.rsplit(" - ", 1)[-1] if " - " in fg_t else fg_t, controls=())
        fg_app = snapshot.app if snapshot else ""

        try:
            steps = validate_steps(raw_steps, foreground_app=fg_app)
        except DesktopToolValidationError as exc:
            return DesktopExecutionResult(ok=False, summary=enforce_hinglish_only(str(exc)))

        self.guard.reset_turn()
        needs_frame = any(
            s.get("action") in ("click", "double_click", "right_click", "type", "move")
            for s in steps
        )
        base_frame = self._capture_fn() if needs_frame else None
        if base_frame is not None:
            self.guard.observe(base_frame, snapshot)

        input_guard = InputGuard(
            mode=takeover_mode,
            cursor_pos_fn=self.driver.get_cursor_pos,
            abort_check_fn=lambda: self.kill_switch.is_aborted,
        )

        messages: list[str] = []
        stopped_by_user = False
        aborted = False
        ok_all = True
        retried_idx = -1
        zoom_jpeg_override: bytes | None = None

        if self._enable_esc_hook:
            self.kill_switch.start()
        try:
            idx = 0
            retry_step: dict[str, Any] | None = None
            pending_type_before_frame: Any = None
            pending_type_ignore: list[Any] | None = None
            while idx < len(steps):
                step = retry_step if retry_step is not None else steps[idx]
                retry_step = None
                next_step = steps[idx + 1] if (idx + 1) < len(steps) else None
                action = step["action"]
                remaining = idx < (len(steps) - 1)
                input_sent = False

                try:
                    if self.kill_switch.is_aborted:
                        raise UserTakeoverError("Paused · Aborted by Esc")

                    # Snap clicks to UIA controls before risk classification & input
                    if "click" in action:
                        step = self.guard.aim(step, snapshot, bounds)

                    ctrl_label = str(step.get("_control_label") or "")
                    risk = classify_step_risk(
                        step,
                        control_label=ctrl_label,
                        foreground_app=fg_app,
                        approval_mode=approval_mode,
                    )
                    if risk.needs_approval:
                        headline, details = format_verified_question(
                            step,
                            control_label=ctrl_label,
                            foreground_app=fg_app,
                            risk=risk,
                        )
                        approved = False
                        if self._confirm_fn is not None:
                            approved = bool(self._confirm_fn(headline, details, risk.voice_approval_allowed))
                        if not approved:
                            msg = f"Confirmation cancelled or required: {headline}."
                            self._log(f"[BLOCKED] {msg}")
                            messages.append(msg)
                            ok_all = False
                            break

                    # Quick OS / window / search / volume actions
                    if action in ("open", "focus"):
                        tgt = (step.get("text") or step.get("target") or "").strip().lower()
                        qres = execute_desktop_quick_action("open_app", {"app": tgt})
                        messages.append(qres.message)
                        ok_all = ok_all and qres.ok
                    elif action == "close_window":
                        qres = execute_desktop_quick_action("window_close", {"target": step.get("text") or step.get("target") or "active"})
                        messages.append(qres.message)
                        ok_all = ok_all and qres.ok
                    elif action == "minimize_window":
                        qres = execute_desktop_quick_action("window_minimize", {"target": step.get("text") or step.get("target") or "active"})
                        messages.append(qres.message)
                        ok_all = ok_all and qres.ok
                    elif action == "maximize_window":
                        qres = execute_desktop_quick_action("window_maximize", {"target": step.get("text") or step.get("target") or "active"})
                        messages.append(qres.message)
                        ok_all = ok_all and qres.ok
                    elif action == "restore_window":
                        qres = execute_desktop_quick_action("window_restore", {"target": step.get("text") or step.get("target") or "active"})
                        messages.append(qres.message)
                        ok_all = ok_all and qres.ok
                    elif action == "snap_left":
                        qres = execute_desktop_quick_action("window_snap", {"side": "left", "target": step.get("text") or step.get("target") or "active"})
                        messages.append(qres.message)
                        ok_all = ok_all and qres.ok
                    elif action == "snap_right":
                        qres = execute_desktop_quick_action("window_snap", {"side": "right", "target": step.get("text") or step.get("target") or "active"})
                        messages.append(qres.message)
                        ok_all = ok_all and qres.ok
                    elif action == "youtube_search":
                        from jimmy_desktop.system.quick_actions import (
                            is_youtube_foreground,
                            search_youtube_in_current_tab,
                        )

                        q = str(step.get("query") or step.get("text") or "").strip()
                        # Never search the literal word "youtube" inside YouTube's search bar — open YouTube home instead
                        if q.lower() in ("", "youtube", "youtube.com", "you tube", "youtube home", "youtube homepage"):
                            qres = execute_desktop_quick_action("open_url", {"url": "https://www.youtube.com"})
                            messages.append(qres.message)
                            ok_all = ok_all and qres.ok
                        else:
                            fg_title = str(
                                getattr(snapshot, "title", "")
                                or getattr(snapshot, "window_title", "")
                                or _get_foreground_window_title()
                            )
                            if is_youtube_foreground(fg_title):
                                ok_yt = search_youtube_in_current_tab(
                                    q, driver=self.driver, snapshot=snapshot, sleep_fn=self._sleep
                                )
                                messages.append(f"Searched YouTube in current tab for '{q}'." if ok_yt else "YouTube search failed.")
                                ok_all = ok_all and ok_yt
                            else:
                                qres = execute_desktop_quick_action("web_search", {"site": "youtube", "query": q, "url": build_safe_search_url("youtube", q)})
                                messages.append(qres.message)
                                ok_all = ok_all and qres.ok
                    elif action == "google_search":
                        q = step.get("query") or step.get("text") or ""
                        qres = execute_desktop_quick_action("web_search", {"site": "google", "query": q, "url": build_safe_search_url("google", q)})
                        messages.append(qres.message)
                        ok_all = ok_all and qres.ok
                    elif action in ("volume_up", "volume_down", "volume_mute"):
                        qres = execute_desktop_quick_action(action, {})
                        messages.append(qres.message)
                        ok_all = ok_all and qres.ok
                    elif action == "save_screenshot":
                        messages.append(self._save_screenshot(step.get("text") or ""))
                    elif action == "select_file":
                        chosen = self.task_files.select_file(step.get("text") or step.get("target") or None)
                        messages.append(f"Selected file '{chosen.name}'.")
                    elif action == "rename_file":
                        renamed = self.task_files.rename_file(
                            step.get("text") or "",
                            source_name=step.get("source") or None,
                        )
                        messages.append(f"Renamed file to '{renamed.name}'.")
                    elif action == "attach_file":
                        a_ok, a_msg = self.task_files.attach_file()
                        messages.append(a_msg)
                        ok_all = ok_all and a_ok
                    elif action == "save_dialog":
                        s_ok, s_msg = self.task_files.save_dialog(
                            step.get("text") or "",
                            folder=step.get("folder") or None,
                        )
                        messages.append(s_msg)
                        ok_all = ok_all and s_ok
                    elif action == "browser_action":
                        from jimmy_desktop.vision.browser_tabs import execute_browser_action

                        b_ok, b_msg = execute_browser_action(
                            step.get("sub_action") or "",
                            url=step.get("url") or "",
                            query=step.get("query") or step.get("text") or "",
                            title_contains=step.get("title_contains") or "",
                            new_tab=bool(step.get("new_tab", False)),
                            driver=self.driver,
                            tab_reader=self._tab_reader,
                            sleep_fn=self._sleep,
                        )
                        messages.append(b_msg)
                        ok_all = ok_all and b_ok
                    elif action == "click_element":
                        want_name = (step.get("target") or step.get("text") or "").strip().lower()
                        want_aid = (step.get("automation_id") or "").strip().lower()
                        want_role = (step.get("control_type") or "").strip().lower()
                        matched_ctrl = None
                        for c in getattr(snapshot, "controls", ()) or ():
                            c_name = str(getattr(c, "name", "") or "").lower()
                            c_id = str(getattr(c, "id", "") or "").lower()
                            c_role = str(getattr(c, "role", "") or "").lower()
                            if want_role and want_role not in c_role:
                                continue
                            if want_aid and want_aid == c_id:
                                matched_ctrl = c
                                break
                            if want_name and (want_name == c_name or want_name in c_name):
                                matched_ctrl = c
                                break
                        if matched_ctrl is None:
                            messages.append(f"Element '{step.get('target') or step.get('automation_id')}' not found in UIA snapshot.")
                            ok_all = False
                        else:
                            cx, cy = matched_ctrl.center
                            end_pos = self._move_human((int(round(cx)), int(round(cy))), bounds, input_guard)
                            self._sleep(settle_before_click() / 1000.0)
                            input_guard.check(end_pos)
                            self.driver.click("left", 1)
                            if self._vision_overlay is not None:
                                self._vision_overlay.show_click_pulse(end_pos[0], end_pos[1])
                            messages.append(f"Clicked element '{matched_ctrl.name}'.")
                    elif action == "scan_targets":
                        raw_frame = self._capture_fn()
                        if raw_frame is None:
                            messages.append("Target scan unavailable: screen frame could not be captured.")
                            ok_all = False
                        else:
                            som_jpeg, marks, summary_table = build_som_annotated_jpeg(
                                raw_frame,
                                getattr(snapshot, "controls", ()) or (),
                                bounds,
                                max_marks=48,
                                max_dim=1280,
                                jpeg_quality=78,
                                focus_point_px=self.driver.get_cursor_pos(),
                            )
                            self._som_cache_marks = marks
                            self._som_cache_hwnd = self.driver.get_foreground_hwnd()
                            self._som_cache_ts = self._clock()
                            zoom_jpeg_override = som_jpeg
                            messages.append(f"Scanned {len(marks)} targets: {summary_table}")
                    elif action == "click_mark":
                        mid = int(step.get("mark_id") or 0)
                        cur_hwnd = self.driver.get_foreground_hwnd()
                        age = self._clock() - self._som_cache_ts
                        if (
                            not self._som_cache_marks
                            or age > self._som_ttl_sec
                            or (self._som_cache_hwnd and cur_hwnd and cur_hwnd != self._som_cache_hwnd)
                        ):
                            self._som_cache_marks.clear()
                            messages.append("Target marks expired or foreground window changed — call scan_targets again.")
                            ok_all = False
                            break
                        entry = self._som_cache_marks.get(mid)
                        if entry is None:
                            messages.append(f"Mark #{mid} not found in scanned targets — call scan_targets again.")
                            ok_all = False
                            break
                        tx, ty = int(entry["cx"]), int(entry["cy"])
                        end_pos = self._move_human((tx, ty), bounds, input_guard)
                        self._sleep(settle_before_click() / 1000.0)
                        input_guard.check(end_pos)
                        input_sent = True
                        btn = "right" if step.get("button") == "right" else "left"
                        cnt = 2 if step.get("double") else 1
                        self.driver.click(btn, cnt)
                        if self._vision_overlay is not None:
                            try:
                                self._vision_overlay.show_click_pulse(end_pos[0], end_pos[1], duration_ms=240)
                            except Exception:
                                pass
                        if self.slow_motion:
                            self._sleep(0.15)
                        label = str(entry.get("name") or f"#{mid}")
                        messages.append(f"Clicked mark #{mid} ({label}).")
                    elif action == "zoom_region":
                        raw_frame = self._capture_fn()
                        if raw_frame is None:
                            messages.append("Zoom region unavailable: screen frame could not be captured.")
                            ok_all = False
                        else:
                            _z_img, z_meta, z_jpeg = build_zoom_region_crop(
                                raw_frame,
                                float(step["x"]),
                                float(step["y"]),
                                span_norm=float(step.get("span", 250.0)),
                                monitor_rect=bounds,
                            )
                            zoom_jpeg_override = z_jpeg
                            messages.append(
                                f"Zoomed 1:1 region x=[{z_meta['x_norm_min']}..{z_meta['x_norm_max']}], "
                                f"y=[{z_meta['y_norm_min']}..{z_meta['y_norm_max']}]. Read global 0..1000 ruler and click."
                            )
                    elif action == "gmail_compose":
                        self.task_files.gmail_compose(
                            step.get("email") or step.get("text") or "",
                            subject=step.get("subject") or None,
                            body=step.get("body") or None,
                        )
                        messages.append(f"Opened Gmail compose for {step.get('email') or step.get('text')}.")
                        idx += 1
                        break  # gmail_compose always ends batch
                    elif action == "box":
                        if self._vision_overlay is not None:
                            self._vision_overlay.add_box(
                                float(step.get("x", 0.0)),
                                float(step.get("y", 0.0)),
                                float(step.get("w", 80.0)),
                                float(step.get("h", 40.0)),
                                text=str(step.get("text") or ""),
                                color=str(step.get("color") or "#38BDF8"),
                            )
                        messages.append("Highlighted box on screen.")
                    elif action == "line":
                        if self._vision_overlay is not None:
                            self._vision_overlay.add_line(
                                float(step.get("x", 0.0)),
                                float(step.get("y", 0.0)),
                                float(step.get("x2", step.get("w", 0.0))),
                                float(step.get("y2", step.get("h", 0.0))),
                                color=str(step.get("color") or "#38BDF8"),
                            )
                        messages.append("Drew line on screen.")
                    elif action == "label":
                        if self._vision_overlay is not None:
                            self._vision_overlay.add_label(
                                float(step.get("x", 0.0)),
                                float(step.get("y", 0.0)),
                                str(step.get("text") or ""),
                                color=str(step.get("color") or "#38BDF8"),
                            )
                        messages.append("Drew label on screen.")
                    elif action == "clear_overlay":
                        if self._vision_overlay is not None:
                            self._vision_overlay.clear_overlay()
                        messages.append("Cleared screen overlay.")
                    elif action == "wait":
                        sec = float(step.get("seconds", 0.5))
                        deadline = time.perf_counter() + sec
                        while time.perf_counter() < deadline:
                            input_guard.check()
                            self._sleep(min(0.025, max(0.0, deadline - time.perf_counter())))
                        messages.append(f"Waited {sec:.1f}s.")
                    elif action == "close_tab":
                        messages.append(self._close_browser_tab(step.get("text") or "current", bounds, input_guard))
                    elif action in ("move", "click", "double_click", "right_click"):
                        if step.get("x") is None or step.get("y") is None:
                            raise RuntimeError(f"Could not resolve screen coordinates for '{step.get('target', action)}'.")
                        tx, ty = norm_to_physical(float(step["x"]), float(step["y"]), bounds)

                        cur_frame = self._capture_fn()
                        if (
                            "click" in action
                            and self._auto_zoom_gate
                            and not step.get("zoom_verified")
                            and self.guard.last_aimed_control is None
                            and cur_frame is not None
                            and hasattr(cur_frame, "crop")
                            and (self.guard.consecutive_click_misses >= 1 or is_browser_app(fg_app))
                        ):
                            _z_img, z_meta, z_jpeg = build_zoom_region_crop(
                                cur_frame,
                                float(step["x"]),
                                float(step["y"]),
                                span_norm=250.0,
                                monitor_rect=bounds,
                            )
                            zoom_jpeg_override = z_jpeg
                            messages.append(
                                f"Target not UIA-verified — inspect 1:1 zoomed ruler crop "
                                f"x=[{z_meta['x_norm_min']}..{z_meta['x_norm_max']}], y=[{z_meta['y_norm_min']}..{z_meta['y_norm_max']}] "
                                "and re-issue click with zoom_verified=True (or call scan_targets + click_mark)."
                            )
                            break
                        ignore = [_cursor_ignore_box(self.driver.get_cursor_pos(), bounds)]
                        before_frame = self.guard.before(step, cur_frame, bounds, ignore_boxes=ignore)

                        end_pos = self._move_human((tx, ty), bounds, input_guard)
                        if "click" in action:
                            self._sleep(settle_before_click() / 1000.0)
                            input_guard.check(end_pos)
                            recheck_frame = self._capture_fn()
                            ignore.append(_cursor_ignore_box(end_pos, bounds))
                            self.guard.recheck(
                                before_frame,
                                recheck_frame,
                                step,
                                probe_fn=(lambda: self._probe_fn(snapshot.window, end_pos[0], end_pos[1])) if snapshot.window else None,
                                ignore_boxes=ignore,
                            )
                            input_sent = True
                            btn = "right" if action == "right_click" else "left"
                            cnt = 2 if action == "double_click" else 1
                            self.driver.click(btn, cnt)
                            if self._vision_overlay is not None:
                                try:
                                    self._vision_overlay.show_click_pulse(end_pos[0], end_pos[1], duration_ms=240)
                                except Exception:
                                    pass
                            if self.slow_motion:
                                self._sleep(0.18)
                            if self.guard.should_defer_click_diff(step, next_step):
                                pending_type_before_frame = before_frame
                                pending_type_ignore = ignore
                                messages.append(f"Focused {ctrl_label or f'({tx},{ty})'}.")
                            else:
                                changed, note, _fresh = self.guard.after(before_frame, self._capture_fn, step, ignore_boxes=ignore)
                                if not changed:
                                    if self.guard.consecutive_click_misses >= MAX_CONSECUTIVE_CLICK_MISSES:
                                        messages.append(self.guard.build_recovery_guidance(snapshot))
                                    else:
                                        messages.append(note)
                                    break
                                messages.append(f"Clicked {ctrl_label or f'({tx},{ty})'}.")
                        else:
                            messages.append(f"Moved pointer to ({tx},{ty}).")
                    elif action == "scroll":
                        if step.get("x") is not None and step.get("y") is not None:
                            bx, by, bw, bh = bounds
                            tx = bx + min(bw - 1, int(round((float(step["x"]) * bw) / 1000.0)))
                            ty = by + min(bh - 1, int(round((float(step["y"]) * bh) / 1000.0)))
                            self._move_human((tx, ty), bounds, input_guard)
                        dy = int(step.get("dy", 360))
                        input_sent = True
                        for ws in wheel_path(dy):
                            if ws.delay_ms > 0:
                                self._sleep(ws.delay_ms / 1000.0)
                            input_guard.check()
                            self.driver.scroll(ws.dy)
                        messages.append(f"Scrolled {dy}.")
                    elif action == "press":
                        chord = str(step.get("text") or "")
                        input_guard.check()
                        input_sent = True
                        if chord == "escape":
                            with self.kill_switch.pass_through_escape():
                                self.driver.press_shortcut(chord)
                        else:
                            self.driver.press_shortcut(chord)
                        messages.append(f"Pressed {chord}.")
                    elif action == "type":
                        txt = str(step.get("text") or "")
                        input_guard.check()
                        input_sent = True
                        type_before = pending_type_before_frame if pending_type_before_frame is not None else self._capture_fn()
                        type_ignore = pending_type_ignore
                        pending_type_before_frame = None
                        pending_type_ignore = None
                        # Fast path on low-CPU laptops: paste >=32-char text in ~40ms (preserving clipboard),
                        # falling back to crisp 4ms/char SendInput for short strings or when paste isn't supported.
                        if len(txt) >= 32 and hasattr(self.driver, "paste_text_preserving_clipboard"):
                            pasted = self.driver.paste_text_preserving_clipboard(txt, guard=input_guard)
                            if pasted > 0:
                                changed, note, _fresh = self.guard.after(
                                    type_before,
                                    self._capture_fn,
                                    step,
                                    ignore_boxes=type_ignore,
                                    retry_delay_ms=60,
                                )
                                if changed:
                                    messages.append(f"Typed {pasted} chars.")
                                else:
                                    n_typed = self.driver.type_unicode_text(txt, char_delay_ms=4, guard=input_guard)
                                    messages.append(f"Typed {n_typed} chars.")
                            else:
                                n_typed = self.driver.type_unicode_text(txt, char_delay_ms=4, guard=input_guard)
                                messages.append(f"Typed {n_typed} chars.")
                        else:
                            n_typed = self.driver.type_unicode_text(txt, char_delay_ms=4, guard=input_guard)
                            # Verify visual change after typing; for long web contenteditable (>100 chars) fall back to safe Ctrl+V
                            changed, note, _fresh = self.guard.after(
                                type_before,
                                self._capture_fn,
                                step,
                                ignore_boxes=type_ignore,
                                retry_delay_ms=60,
                            )
                            if not changed and len(txt) > 100 and hasattr(self.driver, "paste_text_preserving_clipboard"):
                                pasted = self.driver.paste_text_preserving_clipboard(txt, guard=input_guard)
                                if pasted > 0:
                                    changed, note, _fresh = self.guard.after(
                                        type_before,
                                        self._capture_fn,
                                        step,
                                        ignore_boxes=type_ignore,
                                        retry_delay_ms=60,
                                    )
                                    messages.append(f"Pasted {pasted} chars (clipboard preserved).")
                                else:
                                    messages.append(f"Typed {n_typed} chars.")
                            else:
                                messages.append(f"Typed {n_typed} chars.")

                    self._log(f"[STEP] {action}: {messages[-1] if messages else 'ok'}")
                    idx += 1

                except UserTakeoverError as exc:
                    stopped_by_user = True
                    aborted = True
                    ok_all = False
                    self.driver.release_modifiers()
                    messages.append(str(exc))
                    self._log(f"[TAKEOVER] {exc}")
                    break
                except Exception as exc:
                    if (
                        isinstance(exc, GuardChangedError)
                        and not input_sent
                        and approval_mode == "hands_free"
                        and "click" in action
                        and retried_idx != idx
                    ):
                        retried_idx = idx
                        refound = self.guard.refind(step, self._snapshot_fn, bounds)
                        if refound is not None:
                            retry_step = refound
                            continue
                    rec_msg = self.guard.recover_change(exc, step, approval_mode=approval_mode, remaining=remaining)
                    if rec_msg is not None:
                        messages.append(rec_msg)
                        ok_all = False
                        break
                    ok_all = False
                    messages.append(str(exc))
                    break
        finally:
            if self._enable_esc_hook:
                self.kill_switch.stop()

        fresh_jpeg = (
            zoom_jpeg_override
            if zoom_jpeg_override is not None
            else (_pil_to_jpeg(self._capture_fn(), max_dim=1280, quality=78) if include_fresh_jpeg else None)
        )
        # Fast <1ms Win32 foreground title lookup instead of a second full 700ms UIA tree walk
        after_title = _get_foreground_window_title()
        if not after_title and self._snapshot_fn is not capture_uia_snapshot:
            try:
                after_snap = self._snapshot_fn()
                after_title = str(getattr(after_snap, "title", "") or getattr(after_snap, "window_title", "") or "").strip()
            except Exception:
                after_title = ""
        if not after_title:
            after_title = str(getattr(snapshot, "title", "") or getattr(snapshot, "window_title", "") or "").strip()
        current_file = extract_current_file_from_title(after_title) or self.task_files.current_filename
        summary = enforce_hinglish_only(" ".join(m for m in messages if m) or "Done!")
        return DesktopExecutionResult(
            ok=ok_all,
            summary=summary,
            fresh_jpeg=fresh_jpeg,
            aborted=aborted,
            stopped_by_user=stopped_by_user,
            step_messages=messages,
            active_window_title=after_title,
            current_file=current_file,
        )


__all__ = [
    "DesktopExecutionResult",
    "DesktopExecutor",
    "extract_current_file_from_title",
]
