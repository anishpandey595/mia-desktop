"""Phase 3 tests: UIA privacy scrubber, untrusted hints prefix, numpy patch_matches, and DesktopGuard."""

from __future__ import annotations

import numpy as np
import pytest

from jimmy_desktop.vision.desktop_guard import (
    DesktopGuard,
    DuplicateClickBlockedError,
    GuardChangedError,
    NO_CHANGE_CLICK_MSG,
    name_score,
    patch_matches,
)
from jimmy_desktop.vision.uia_windows import (
    UIAControl,
    UIASnapshot,
    UNTRUSTED_HINTS_PREFIX,
    clean_label,
    format_control_hints,
)
from jimmy_desktop.vision.win_input import UserTakeoverError


@pytest.mark.parametrize(
    "unsafe_label",
    [
        "a" * 97,  # > 96 chars
        "Hello\x07World",  # control char
        "user@example.com",  # email
        "https://bank.example.com/login",  # URL
        "www.secret.example",  # www.
        "sk-proj-1234567890abcdef",  # OpenAI key prefix
        "AIza" + "SyD1234567890abcdef",  # Google AI Studio key
        "AQ." + "Ab8RN6abcdef123456",  # Vertex key
        "gsk_" + "1234567890abcdef",  # Groq key
        "ghp_1234567890abcdef",  # GitHub token
        "xoxb-1234567890",  # Slack token
        "Enter your password here",  # sensitive word
        "Your OTP is 1234",  # OTP
        "Verification code",  # verification code
        "API key settings",  # api key
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ01",  # 26+ char token
        "Account 123456",  # 6+ digits
    ],
)
def test_clean_label_rejects_secrets_pii_urls_and_long_strings(unsafe_label: str) -> None:
    assert clean_label(unsafe_label) == ""


def test_clean_label_preserves_safe_ui_labels_and_untrusted_prefix() -> None:
    assert clean_label("  Connect  ") == "Connect"
    assert clean_label("New Tab") == "New Tab"
    assert clean_label("Save Changes") == "Save Changes"

    snap = UIASnapshot(
        window="win1",
        app="chrome.exe",
        dpi_aware=True,
        controls=(
            UIAControl(id="c1", role="button", name="Connect", x=100, y=200, width=80, height=40),
            UIAControl(id="c2", role="tab", name="Home", x=10, y=10, width=100, height=30),
        ),
    )
    hints = format_control_hints(snap, (0, 0, 1000, 1000))
    assert hints.startswith(UNTRUSTED_HINTS_PREFIX + "\n")
    assert '"Connect"' in hints


def test_patch_matches_240x108_crop_channel_sum_and_cursor_ignore_boxes() -> None:
    before = np.full((600, 800, 3), 100, dtype=np.uint8)
    after_same = before.copy()
    step = {"action": "click", "x": 500, "y": 500, "effect": "none"}

    assert patch_matches(before, after_same, step) is True

    # Small noise (channel-sum diff <= 84, e.g. +20 per channel = 60) still matches
    after_noise = before.copy()
    after_noise[260:340, 340:460, :] = 120
    assert patch_matches(before, after_noise, step) is True

    # Significant pixel change near click (channel-sum diff > 84) -> patch does NOT match
    after_changed = before.copy()
    after_changed[280:320, 380:420, :] = 200  # diff sum = 300 > 84, 1600 pixels > 320
    assert patch_matches(before, after_changed, step) is False

    # If the ONLY changed region is inside cursor ignore_box, patch STILL matches
    ignore_cursor = [{"left": 470.0, "top": 460.0, "right": 530.0, "bottom": 540.0}]
    assert patch_matches(before, after_changed, step, ignore_boxes=ignore_cursor) is True

    # Change far away from the 240x108 click patch does NOT register as change near click
    after_far = before.copy()
    after_far[0:40, 0:40, :] = 250
    assert patch_matches(before, after_far, step) is True


def test_desktop_guard_aim_recheck_after_and_duplicate_click_blocker() -> None:
    bounds = (0, 0, 1000, 1000)
    ctrl_exact = UIAControl(id="btn_exact", role="button", name="Connect", x=400, y=400, width=100, height=40)
    ctrl_sub = UIAControl(id="btn_sub", role="button", name="Connect Wallet", x=100, y=100, width=140, height=40)
    snap = UIASnapshot(window="win1", app="app.exe", dpi_aware=True, controls=(ctrl_sub, ctrl_exact))

    assert name_score("Connect", "Connect") == 3
    assert name_score("Connect", "Connect Wallet") == 2
    assert name_score("Connect", "Cancel") == 0

    guard = DesktopGuard(sleep_fn=lambda _s: None)
    frame = np.full((600, 800, 3), 120, dtype=np.uint8)
    guard.observe(frame, snap)

    # Aim snaps to center of exact match (450, 420)
    aimed = guard.aim({"action": "click", "x": 410, "y": 410, "target": "Connect", "effect": "none"}, snap, bounds)
    assert aimed["x"] == 450.0
    assert aimed["y"] == 420.0
    assert aimed["_control_id"] == "btn_exact"

    # Simulate pre-click check
    baseline = guard.before(aimed, frame.copy(), bounds)

    # Recheck detects shifted control if probe returns a different control ID
    moved_ctrl = UIAControl(id="other_btn", role="button", name="Cancel", x=400, y=400, width=100, height=40)
    with pytest.raises(GuardChangedError):
        guard.recheck(
            baseline,
            frame.copy(),
            aimed,
            probe_fn=lambda: moved_ctrl,
        )

    # After click with NO visible change (even after 120ms retry) -> returns NO_CHANGE_CLICK_MSG and blocks repeat click
    changed, note, _fresh = guard.after(baseline, lambda: frame.copy(), aimed)
    assert changed is False
    assert note == NO_CHANGE_CLICK_MSG
    assert guard.unverified is True

    # Repeating click on the same spot (< 5px) or same control ID is BLOCKED
    with pytest.raises(DuplicateClickBlockedError):
        guard.before(aimed, frame.copy(), bounds)

    # Hands-free refind locates moved control once on fresh snapshot
    moved_connect = UIAControl(id="btn_exact_new", role="button", name="Connect", x=600, y=400, width=100, height=40)
    fresh_snap = UIASnapshot(window="win1", app="app.exe", dpi_aware=True, controls=(moved_connect,))
    refound = guard.refind(aimed, lambda: fresh_snap, bounds)
    assert refound is not None
    assert refound["x"] == 650.0

    # recover_change MUST NOT swallow UserTakeoverError
    assert guard.recover_change(UserTakeoverError("Paused · You took control"), aimed, approval_mode="hands_free") is None
    rec = guard.recover_change(GuardChangedError("Control moved", recover="Re-inspect screen"), aimed, approval_mode="hands_free")
    assert rec is not None and "Re-inspect" in rec
