"""External media/browser auto-ducking guard using lazy `pycaw`.

Gently ducks external browser/media volume to 25% during an active Mia voice turn
and ALWAYS restores the exact original volume on turn end, error, or shutdown.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
from typing import Any, Callable, Iterable

log = logging.getLogger(__name__)

DEFAULT_DUCK_LEVEL = 0.25

EXTERNAL_MEDIA_PROCESSES: frozenset[str] = frozenset(
    {
        "chrome.exe",
        "msedge.exe",
        "firefox.exe",
        "brave.exe",
        "opera.exe",
        "vivaldi.exe",
        "arc.exe",
        "spotify.exe",
        "vlc.exe",
        "music.ui.exe",
        "wmplayer.exe",
        "itunes.exe",
        "applemusic.exe",
        "foobar2000.exe",
        "potplayermini64.exe",
        "mpv.exe",
        "discord.exe",
    }
)


def _is_duckable_process(proc_name: str, pid: int, self_pid: int) -> bool:
    if pid and pid == self_pid:
        return False
    low = (proc_name or "").strip().lower()
    if not low:
        return False
    if low in ("python.exe", "pythonw.exe", "jimmy-desktop.exe", "mia.exe", "yuki.exe"):
        return False
    return low in EXTERNAL_MEDIA_PROCESSES


class MediaAudioGuard:
    """Lazy-pycaw audio ducking guard that ducks external media to 25% and restores exact volume in `finally`."""

    def __init__(
        self,
        *,
        media_auto_duck: bool = False,
        enabled_getter: Callable[[], bool] | None = None,
        duck_level: float = DEFAULT_DUCK_LEVEL,
        session_provider: Callable[[], Iterable[Any]] | None = None,
        self_pid: int | None = None,
    ) -> None:
        self.media_auto_duck = bool(media_auto_duck)
        self._enabled_getter = enabled_getter
        self.duck_level = max(0.05, min(0.95, float(duck_level)))
        self._session_provider = session_provider
        self._self_pid = int(self_pid if self_pid is not None else os.getpid())

        self._lock = threading.Lock()
        self._ducked = False
        # Map session_key -> (volume_iface, original_master_volume)
        self._saved_volumes: dict[Any, tuple[Any, float]] = {}

    @property
    def enabled(self) -> bool:
        if self._enabled_getter is not None:
            try:
                return bool(self._enabled_getter())
            except Exception:
                return self.media_auto_duck
        return self.media_auto_duck

    @property
    def is_ducked(self) -> bool:
        with self._lock:
            return self._ducked

    def _iter_sessions(self) -> list[Any]:
        if self._session_provider is not None:
            return list(self._session_provider() or [])
        if sys.platform != "win32":
            return []
        try:
            try:
                import comtypes  # Lazy import

                comtypes.CoInitialize()
            except Exception:
                pass
            from pycaw.pycaw import AudioUtilities  # Lazy import

            return list(AudioUtilities.GetAllSessions() or [])
        except Exception as exc:
            log.debug("MediaAudioGuard pycaw session enumeration skipped: %s", type(exc).__name__)
            return []

    def duck(self) -> int:
        """Duck external browser/media sessions to `duck_level` (25%). Returns count of ducked sessions."""
        if not self.enabled:
            return 0
        with self._lock:
            if self._ducked:
                return len(self._saved_volumes)
            sessions = self._iter_sessions()
            count = 0
            for idx, sess in enumerate(sessions):
                try:
                    proc = getattr(sess, "Process", None)
                    if proc is None:
                        continue
                    pname = proc.name() if callable(getattr(proc, "name", None)) else str(getattr(proc, "name", "") or "")
                    pid = int(getattr(proc, "pid", 0) or 0)
                    if not _is_duckable_process(pname, pid, self._self_pid):
                        continue
                    vol_iface = getattr(sess, "SimpleAudioVolume", None)
                    if vol_iface is None:
                        continue
                    orig = float(vol_iface.GetMasterVolume())
                    if orig <= self.duck_level:
                        continue
                    vol_iface.SetMasterVolume(float(self.duck_level), None)
                    key = (pid or idx, pname.lower())
                    self._saved_volumes[key] = (vol_iface, orig)
                    count += 1
                except Exception:
                    continue
            if count > 0:
                self._ducked = True
            return count

    def restore(self) -> int:
        """Always restore exact original volumes for all ducked sessions (safe in `finally` / shutdown)."""
        with self._lock:
            saved = list(self._saved_volumes.values())
            self._saved_volumes.clear()
            self._ducked = False
        restored = 0
        for vol_iface, orig in saved:
            try:
                vol_iface.SetMasterVolume(float(orig), None)
                restored += 1
            except Exception:
                continue
        return restored

    def __enter__(self) -> "MediaAudioGuard":
        self.duck()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.restore()


__all__ = [
    "DEFAULT_DUCK_LEVEL",
    "EXTERNAL_MEDIA_PROCESSES",
    "MediaAudioGuard",
]
