"""Lightweight zero-dependency mutex coordinating exclusive webcam access across Face ID & Hand Gestures."""

from __future__ import annotations

import threading

_LOCK = threading.Lock()
_OWNER: str = ""


def try_acquire_camera(owner: str) -> bool:
    """Attempt non-blocking claim of the shared webcam slot for `owner`. Returns True if claimed."""
    global _OWNER
    with _LOCK:
        if not _OWNER or _OWNER == owner:
            _OWNER = str(owner)
            return True
        return False


def release_camera(owner: str) -> None:
    """Release the shared webcam slot if currently held by `owner`."""
    global _OWNER
    with _LOCK:
        if _OWNER == owner:
            _OWNER = ""


def current_camera_owner() -> str:
    """Return the active webcam owner name, or '' when free."""
    with _LOCK:
        return _OWNER


def force_release_all() -> None:
    """Test/shutdown helper clearing camera ownership."""
    global _OWNER
    with _LOCK:
        _OWNER = ""
